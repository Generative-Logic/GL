/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/statement_registry_operations.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include "../memory_infra/witness_names.hpp"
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
class CaseLedger;
class EquivalenceQueries;
class ProofHistory;
namespace tests { struct CaseProcessorFixture; }
/// @brief Case Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class CaseProcessor {
friend struct tests::CaseProcessorFixture;
public:
/// @brief Bind inputs for case processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param anchorInfo Borrowed ce::AnchorInfo interface or state; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
CaseProcessor(AdmissionPolicy& admissionPolicy, const ce::AnchorInfo& anchorInfo, CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters, CaseLedger& caseLedger, EquivalenceQueries& equivalenceQueries, ProofHistory& proofHistory);

/// @brief Result of probing an `_ordis_` branch's scope chain for its asserted
///        disjunct's negation.
///
/// @details
/// Holds the scope along the ancestor walk at which the disjunct's negation is
/// established — either literally at @ref scopeId (`canonicalized == false`,
/// `sourceScopeId == scopeId`) or by canonicalizing the raw negation under
/// @ref scopeId's equivalence classes (`canonicalized == true`) so it matches a
/// registered `intKnownStatements` row `(knownExprId, sourceScopeId)` at
/// @ref scopeId or an ancestor. A zero `scopeId` means no refutation was found.
///
/// @see CaseProcessor::findOrDisjunctRefutation
struct OrDisjunctRefutation {
    NameId scopeId = 0;
    NameId knownExprId = 0;
    NameId sourceScopeId = 0;
    bool canonicalized = false;
};

/// @brief Probe an ancestor scope chain for an `_ordis_` disjunct refutation,
///        literally or up to each scope's complete equivalence classes.
///
/// @details
/// Walks the validity chain upward from @p startScopeId to `NameMap::MAIN_ID`.
/// At each scope `a`, first probes `intKnownStatements` directly for `disjNeg`.
/// If not literally known and canonical equivalence rewriting applies
/// (`!parameters.skip_eq_classes` and @p disjNeg is neither an equality nor a
/// negated equality) while `a` carries a non-empty class bucket, canonicalizes
/// @p disjNeg under `a`'s complete equivalence classes (`canonicalFormAtScope`)
/// without minting or collecting evidence and checks `intKnownStatements` for
/// that canonical form across `a` up to `NameMap::MAIN_ID` (recording the
/// shallowest matching owner `sourceScopeId`). If that direct canonical form
/// misses because equivalence classes grew after an equivalent known row was
/// written, queries `body.lbMemory.canonicalUses.statementMatches` via
/// `canonicalTemplates.matchingCanonicalTemplatesPrepared` to match any known
/// spelling at `a` or an ancestor sharing @p disjNeg's canonical form at `a`
/// (selecting the shallowest owning ancestor, breaking ties by decoded text).
/// When @p shallowest is false, returns immediately on the first hit; when
/// @p shallowest is true, continues up to `NameMap::MAIN_ID` so the shallowest
/// qualifying scope wins — preventing branch-local `equality1` echoes from
/// shadowing a canonicalized parent contradiction receipt during dead-branch
/// retirement.
///
/// @param body         Owning logical block carrying `nameMap`,
///                     `intKnownStatements`, `canonicalEquivalenceClassesMap`,
///                     and `lbMemory.canonicalUses.statementMatches`.
/// @param disjNeg      Negation of the `_ordis_` branch's asserted disjunct.
/// @param startScopeId Starting scope for the ancestor walk (typically the
///                     branch scope or parent cohort scope).
/// @param shallowest   Whether to keep walking to `NameMap::MAIN_ID` after a
///                     match in order to select the shallowest qualifying scope.
/// @return Matching `OrDisjunctRefutation`, or zero-initialized result on miss.
/// @invariant Does not mint into `body.nameMap` (`NameMap::lookup` only),
///            zero-heap, deterministic (`I-84`), and thread-safe over per-worker
///            scratch arenas while called single-threaded per block; fallback
///            may synchronize `canonicalUses.statementMatches`.
/// @see OrDisjunctRefutation, refutedOrBranchAtOrAbove, ordisMerge,
///      drainDeadOrBranches, drainPendingOrReleases.
inline OrDisjunctRefutation findOrDisjunctRefutation(
    Memory& body, StrSpan disjNeg, NameId startScopeId, bool shallowest) const;

/// @brief Slow-path ancestor scan for an `_ordis_` disjunct refutation whose
///        stored known row is non-canonical under the scope's current classes.
///
/// @details
/// Called by `drainDeadOrBranches` only when the O(1) `findOrDisjunctRefutation`
/// fast path returns zero — for example, when an equivalence class gained a
/// smaller representative between staging and draining, leaving the previously
/// matched `intKnownStatements` row under the old spelling. Walks `a` upward
/// from @p startScopeId to `NameMap::MAIN_ID`; for each scope carrying a
/// non-empty canonical class bucket, canonicalizes @p disjNeg at `a` and scans
/// `intEncodedStatements` for a known row at `a` or an ancestor with the same
/// polarity, core head, and canonical form at `a`, keeping the shallowest
/// matching scope `a` (and shallowest owning row `sourceScopeId`).
///
/// @param body         Owning logical block carrying `nameMap`,
///                     `intEncodedStatements`, `intKnownStatements`, and
///                     `canonicalEquivalenceClassesMap`.
/// @param disjNeg      Negation of the `_ordis_` branch's asserted disjunct.
/// @param startScopeId Starting scope for the ancestor walk (the branch scope).
/// @return Matching `OrDisjunctRefutation` with `canonicalized == true`, or
///         zero-initialized result on miss.
/// @invariant Non-minting (`NameMap::lookup` only), zero-heap, and thread-safe
///            over per-worker scratch arenas.
/// @see OrDisjunctRefutation, findOrDisjunctRefutation, drainDeadOrBranches.
OrDisjunctRefutation findEquivalentOrDisjunctRefutation(
    Memory& body, StrSpan disjNeg, NameId startScopeId) const;

private:
/// @brief Whether one OR disjunct already holds at a scope, so that a
        ///        case split on its OR could only reproduce that scope
        ///        (D-438).
        ///
        /// @details
        /// True when the disjunct is known at @p scopeId or an ancestor —
        /// literally, as a reflexive equality, or up to the complete classes
        /// of @p scopeId (`elementKnownAtOrAbove`) — or when it is a positive
        /// conjunction (an `and`-category compact, named or numbered) whose
        /// flattened elements all hold by the same test, e.g. the literally
        /// true `(and27[m,m,p,p])` of two reflexive equalities. A negated
        /// disjunct holds only through its own known row. The branch of a
        /// disjunct that already holds equals its parent scope, so
        /// convergence through that branch can only conclude what the parent
        /// scope already proves; `consumeOrLeavesCohort` therefore neither
        /// opens nor parks an OR with such a disjunct.
        ///
        /// @param clean   Clean (u_-stripped) disjunct text on caller-owned
        ///                storage.
        /// @param scopeId Minted scope of the OR statement.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @param depth   Conjunction nesting depth of this call (0 at the
        ///                top; bounded by `MAX_INSTRUCTION_ELEMENTS`).
        /// @return True iff the disjunct holds at @p scopeId or an ancestor.
        /// @invariant Creates no proof row and mints nothing in the NameMap;
        ///            only `elementKnownAtOrAbove`'s arena-backed derived
        ///            comparison indexes are synchronized.
        /// @see elementKnownAtOrAbove, consumeOrLeavesCohort, orDisjunctTier.
bool orDisjunctTrueAt(StrSpan clean, NameId scopeId, Memory& mb,
                              int32_t depth = 0);

/// @brief The cohort of one live `_ordis_` case, with its signature and
///        its assumption.
///
/// @details
/// Classifies the case scope (it must be an `_ordis_` scope with a
/// wrapped `(disjunct)` payload and a parent, asserted) and recovers the
/// cohort id from the interned parent text and signature without
/// minting (`lookupOrCohortId`). The out-spans alias the NameMap's
/// sub-table bytes and stay valid until the next mint into the NameMap
/// (I-3).
///
/// @param body          Owning resident block.
/// @param vid           A case scope of `orLiveBranches`.
/// @param signatureOut  Receives the OR signature of the case scope.
/// @param disjunctOut   Receives the case's assumption, unwrapped.
/// @return The cohort id, never 0 (asserted): a case scope exists only
///         for an opened cohort, whose parent and signature were
///         interned when it opened.
/// @see retireSatisfiedOrCohorts, retireHeldOrCohorts, retireOrCohortSet.
int32_t liveOrCaseCohort(Memory& body, NameId vid, StrSpan& signatureOut,
                         StrSpan& disjunctOut);

/// @brief Retire a set of open OR cohorts with the steps shared by
///        `retireSatisfiedOrCohorts` and `retireHeldOrCohorts`.
///
/// @details
/// Every live case of a cohort in @p retired that is not filtered is
/// queued on `pendingWipeScopes`; every case queued there leaves
/// `orLiveBranches`; the cohorts' `orDisjunctCount`,
/// `orPendingBranches`, `orPendingLevels` and `orStarterPick` rows leave
/// (a stale `pendingOrReleases` staging is the release drain's defined
/// skip on the missing count row); the block is marked mutated. The
/// processed-or ledger row, frozen cases, `orBookkeeping` runs,
/// `orRetiredDisjuncts` and every history line stay.
///
/// @param body    Owning resident block.
/// @param retired The cohort ids to retire; not empty (asserted).
/// @return (void)
/// @invariant Mints nothing into the NameMap or the `lbStateInterner`.
/// @see retireSatisfiedOrCohorts, retireHeldOrCohorts,
///      retireDuplicateOrCohorts.
void retireOrCohortSet(Memory& body, ColdHashSet<PodKeyStore<int32_t>>& retired);

/// @brief Remove every parked record of one OR at one parent scope from
///        `rejectedMapOrdis2`, under any key.
///
/// @details
/// A parked OR is filed under each eligible disjunct's key at its scope
/// (`consumeOrLeavesCohort`); a wake erases only the woken key and
/// re-deposits the OR after clearing its processed-or ledger row
/// (`RejectedSourceReplay::revisitRejectedOrdis2`), and a class merge that
/// rewrites a parked copy clears the row too. Called by
/// `retireHeldOrCohorts` for each cohort it retires, so that no remaining
/// record can open the retired OR again. Each key of @p parent loses, by
/// `HashMap::eraseBlobFromRun`, the records whose OR statement is
/// @p signature; a key left empty is erased (`eraseBlobIf`), a key that
/// keeps other records is reported to `canonicalUses.ordis2Sources`. An OR
/// that was never parked (its text not in the `valueInterner`) has no
/// record: nothing to remove.
///
/// @param body      Owning resident block.
/// @param parent    The cohort's parent scope (NameMap id).
/// @param signature The OR's clean signature text, the parked statement.
/// @return (void)
/// @invariant Mints nothing; touches only `rejectedMapOrdis2` and its
///            source index.
/// @see retireHeldOrCohorts, consumeOrLeavesCohort,
///      RejectedSourceReplay::revisitRejectedOrdis2.
void removeParkedOrRecords(Memory& body, NameId parent, StrSpan signature);

/// @brief Whether one OR disjunct is refuted at a scope: it is false
        ///        there, so a case that must prove it can close only by
        ///        becoming contradictory (D-789).
        ///
        /// @details
        /// True when the disjunct's negation is known at @p scopeId or an
        /// ancestor — literally or up to the complete classes of
        /// @p scopeId (`elementKnownAtOrAbove` on the negated text, built
        /// by `DefinitionExpansion::negateScratch`: a leading `!` is
        /// dropped, otherwise one is added) — or when the disjunct is a
        /// positive conjunction (an `and`-category compact, named or
        /// numbered) one of whose flattened elements is refuted by the same
        /// test, e.g. `(and23[0,n,r,p])` = (0 = n ∧ r = p) under a known
        /// `!(=[0,n])`. The mirror of `orDisjunctTrueAt`, which needs every
        /// element; one refuted element refutes the conjunction. A negated
        /// disjunct is refuted only through its own positive row.
        ///
        /// @param clean   Clean (u_-stripped) disjunct text on caller-owned
        ///                storage.
        /// @param scopeId Minted scope where the disjunct is tested.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @param depth   Conjunction nesting depth of this call (0 at the
        ///                top; bounded by `MAX_INSTRUCTION_ELEMENTS`).
        /// @return True iff the disjunct is refuted at @p scopeId or an
        ///         ancestor.
        /// @invariant Creates no proof row and mints nothing in the NameMap;
        ///            only `elementKnownAtOrAbove`'s arena-backed derived
        ///            comparison indexes are synchronized. Delegates directly
        ///            to `EquivalenceQueries::orDisjunctRefutedAt`.
        /// @see EquivalenceQueries::orDisjunctRefutedAt, orDisjunctTrueAt,
        ///      elementKnownAtOrAbove, retireRefutedOrIntegrationCases.
bool orDisjunctRefutedAt(StrSpan clean, NameId scopeId, Memory& mb,
                              int32_t depth = 0);

public:
/// @brief Whether a positive OR or ground implication statement is implied
///        by a disjunct that is already a known statement at its scope while
///        no rule of the block reads its compact as a premise
///        (D-771).
///
/// @details
/// The statement is an instance of an `or`-category compact or of an
/// `implication`-category compact. Its disjuncts are the OR's elements, or,
/// for an implication `E1 => ... => En-1 => head`, the negations of its
/// premises `E1 .. En-1` and its head. Each element is instantiated with the statement's arguments
/// (`replaceKeysScratch`, the substitution `orDisjunctTrueAt` applies to
/// conjunctions), a premise is negated (`DefinitionExpansion::negateScratch`),
/// and the disjuncts are checked in three cheap-to-expensive passes at
/// @p scopeId: literal lookup (and shared anchor facts when
/// `mb.readsSharedFacts` is set) before initializing canonical classes,
/// canonical-text literal lookup before touching the canonical template index,
/// and finally a single `ensureCanonicalTemplateIndex` plus
/// `matchingCanonicalTemplatesPrepared` across relevant disjuncts. An
/// implication whose elements carry a bound variable (an argument that is
/// not one of its signature's) is not ground and never implied.
///
/// Such a statement follows from that row. An OR opens no case split
/// (D-438). A rule that concludes the known disjunct (an OR's exclusion
/// implication, an implication's head by modus ponens, a refuted premise
/// by contraposition) writes a known statement again; one that concludes
/// anything else needs the negation of the known disjunct, which then meets
/// its row as a literal contradiction. When the block's rule premise index
/// holds no positive premise of the compact (`usedAsPremiseCore`), no rule
/// reads the statement either. The deposit door then does not admit it.
///
/// A disjunct that is true without being a row does not count: a positive
/// conjunction whose elements are rows, or a reflexive equality. Its
/// negation may already be known, and then the statement's own rule is the
/// step that writes the disjunct down, so that the two meet as a
/// contradiction (the reductio of `x, y in N, not x<y, not x=y => y<x`
/// needs `(or17[m,n,N,+])` to write `n<m`, a strict order whose elements
/// `n<=m` and `n!=m` are rows).
///
/// @param expr    Deposited expression text (clean, canonical MPL).
/// @param scopeId Minted scope of the deposit.
/// @param mb      Owning block: its classes, known statements and premise
///                index.
/// @return True iff @p expr is a positive OR compact instance or a positive
///         ground implication compact instance with a disjunct that is a
///         known statement at @p scopeId or an ancestor, and its compact is
///         not a positive premise core of the block; false for every other
///         expression.
/// @invariant Creates no proof row and mints nothing in the NameMap.
/// @see EquivalenceQueries::statementKnownAtOrAbove, orDisjunctTrueAt,
///      usedAsPremiseCore, StatementMemory::addExprToMemoryBlock.
bool compactStatementImplied(StrSpan expr, NameId scopeId, Memory& mb);

/// @brief Whether a positive compiled existence statement already has an
///        existing witness fulfilling every element at @p scopeId or above.
///
/// @details
/// Instantiates the existence definition's elements with the statement's actual
/// arguments and renames every bound witness token to `pi_<i>`, ordering non-`(in[`
/// constraints before domain `(in[` constraints so narrow relational rows drive
/// the search. Then backtracks across known rows (and shared anchor facts when
/// `mb.readsSharedFacts` is set) via `EquivalenceQueries` to test whether one
/// consistent witness tuple already satisfies every element up to the complete
/// classes of @p scopeId. Used in primed incubator contradiction blocks to avoid
/// minting redundant `force_lev_` witnesses for already-witnessed existences.
///
/// @param expr    Deposited expression text (clean, canonical MPL).
/// @param scopeId Minted scope of the target deposit.
/// @param mb      Owning block, its classes, known statements and shared-fact flag.
/// @return True iff @p expr is a positive flat compiled `existence` compact whose
///         elements already hold for some witness tuple at @p scopeId or an ancestor.
/// @invariant Creates no proof row and mints nothing in the NameMap.
/// @see EquivalenceQueries::collectOpenElementRows,
///      EquivalenceQueries::elementKnownAtOrAbove,
///      OrImplicationProcessor::materializeOrImplication.
bool existenceAlreadyWitnessed(StrSpan expr, NameId scopeId, Memory& mb);

/// @brief Return the refuted `_ordis_` branch scope at or above a
        ///        validity scope, staging it for retirement — or 0 when the
        ///        chain holds no refuted branch.
        ///
        /// @details
        /// Walks the validity ancestor chain from @p validityId to the root.
        /// At each node two checks decide:
        ///
        /// 1. **Already staged** — a node present in
        ///    `Memory::pendingDeadOrBranches` is a branch already proven
        ///    dead this burst; it is returned immediately, no re-probe.
        /// 2. **Refutation probe** — at an `_ordis_` DISINTEGRATION scope
        ///    (`classifyOrScopeView`), the branch's asserted disjunct is
        ///    negated (a leading `!` sliced off, otherwise a `!`-prefixed
        ///    form built on the string-scratch arena) and probed `known` at
        ///    the branch scope or any ancestor — the exact staging predicate
        ///    `ordisMerge` uses (D-242): a scope's fact set is monotone and
        ///    the `known` record immortal (I-58), so a once-derived
        ///    refutation stays a refutation. On a hit the branch is minted
        ///    into `pendingDeadOrBranches` so the SAME burst's
        ///    `drainDeadOrBranches` retires it, and its id is returned. A
        ///    branch already retired (its scope is in
        ///    `intValidityNamesToFilter`) is returned the same way but not
        ///    staged again — the `ordisMerge` probe skips it alike — so each
        ///    branch retires once and its cohort count drops once (I-172).
        ///
        /// Every probe is non-minting (`NameMap::lookup`,
        /// `intKnownStatements` reads, `parentOf` metadata walks); the ONLY
        /// write is the `pendingDeadOrBranches` staging mint — the drain's
        /// own inbox, whose record step re-runs this predicate and asserts a
        /// hit, so a staged id always satisfies it.
        ///
        /// Consumed by `applyEquiClasses` Pass 1: a delta class whose
        /// validity sits at or below a refuted branch is ex-falso content in
        /// a subtree the drain wipes this same burst, so back-applying it
        /// across the registry is pure waste (the A20 runtime explosion —
        /// D-262,
        /// I-181).
        ///
        /// @param validityId  The scope whose ancestor chain is examined.
        /// @param memoryBlock The LB owning the scope forest and registries.
        /// @return The dead branch's validity id, or 0 when no `_ordis_`
        ///         branch at or above @p validityId is refuted.
        /// @invariant Single-threaded (phase-1/3) — writes only the LB-local
        ///            `pendingDeadOrBranches`.
        /// @see ordisMerge — the staging peer on the deposit path.
        /// @see drainDeadOrBranches — the consumer of the staged id.
inline NameId refutedOrBranchAtOrAbove(NameId validityId,
                                               Memory& memoryBlock);

public:
/// @brief Stage the sequenced-release goal probe (I-174) for a
        ///        deposit REFUSED by the ancestor-known dedup gate.
        ///
        /// @details
        /// The or-cohort sequenced release is deposit-driven: `ordisMerge`
        /// mints `pendingOrReleases` when a branch deposit's expression
        /// matches an open `toBeProved` goal of the innermost goal scope on the
        /// branch's parent chain (D-549).
        /// An ancestor-known refusal (D-273)
        /// suppresses the deposit — but the branch still DERIVED the
        /// expression, so the resolution signal must survive, or a live
        /// branch whose goal-matching derivation happens to be
        /// ancestor-known (the goal sitting shallower than the knowing
        /// scope) would never release its cohort's next branch — an I-174
        /// stall that loses theorems. This helper runs exactly
        /// `ordisMerge`'s probe on the refused (expression, scope) pair.
        ///
        /// Entirely non-minting: a scope that is not an `_ordis_` branch,
        /// or whose parent / signature / packed cohort key was never
        /// interned, means no cohort ever opened here — a defined miss
        /// (I-83), never a fallback. The only mutation is the
        /// `pendingOrReleases` mint itself (the intended signal; the
        /// pod-set mint dedups repeats).
        ///
        /// @param memoryBlock Owning LB.
        /// @param origId      Minted NameMap id of the refused expression.
        /// @param valId       Minted NameMap id of the refused deposit
        ///                    scope.
        /// @invariant [I-174](../../docs/agentic_swdd/30_invariants.md#i-174)
        ///            — sequenced release; the probe mirrors `ordisMerge`'s
        ///            byte-for-byte (pending-row gate, dedup gate, innermost
        ///            goal scope of the parent chain).
        /// @see ordisMerge — the deposit-driven twin of this probe;
        ///      drainPendingOrReleases — the end-of-burst consumer.
inline void stageOrReleaseForRefusedDeposit(Memory& memoryBlock,
                                                    NameId origId,
                                                    NameId valId);

private:
/// @brief Count the argument tokens of an MPL expression — the
        ///        structural-complexity measure of the sequenced
        ///        or-disintegration ranking.
        ///
        /// @details
        /// Fires `collectExprTokens`'s flat `[...]` bracket scan with a
        /// counting sink: every comma-separated token inside every bracket
        /// group contributes one, so a nested compound counts the tokens of
        /// all its levels. A bare equality `(=[a,b])` counts 2; an
        /// `(existence3[x,y,z])` counts 3; a De-Morgan compound counts every
        /// nested argument. Zero-allocation, pure function of the bytes.
        ///
        /// @param expr Span over one disjunct in clean (u_-stripped) form.
        /// @return The token count (>= 0).
        /// @see collectExprTokens, pickTopOrDisjunct.
static inline int32_t orDisjunctTokenCount(StrSpan expr);

private:
/// @brief Rank tier of one or-disjunct for the sequenced release
        ///        order.
        ///
        /// @details
        /// Tier 0 — everything that is not a positive equality (compounds,
        /// existence forms, negations): released first, most complex first.
        /// Tier 1 — a positive equality `(=[a,b])` with no anchor-slot
        /// argument. Tier 2 — a positive equality with at least one
        /// anchor-slot argument (e.g. `(=[m,2])` where `2` is the anchor's
        /// zero slot): dead last — an assumed equality against an anchor
        /// constant feeds the equivalence-class machinery hardest, so it
        /// opens only after every other branch resolved. A NEGATED equality
        /// is tier 0: assuming `!(=[a,b])` expands one-sidedly (I-12) and
        /// carries none of the class-merge pathology.
        ///
        /// A positive conjunction (an `and`-category compact, named or
        /// numbered) whose flattened elements are all positive equalities
        /// assumes equalities just as a bare equality does (e.g. `and27` =
        /// two equalities), so it takes the highest tier among its elements:
        /// tier 1, or tier 2 when an element carries an anchor-slot argument
        /// (D-437). One non-equality element keeps the
        /// whole conjunction in tier 0; a negated conjunction is tier 0.
        ///
        /// @param clean      Span over the disjunct in clean form.
        /// @param anchorArgs The LB's anchor argument spans
        ///                   (`collectAnchorArgs`); may be null when
        ///                   `anchorArgN` is 0.
        /// @param anchorArgN Number of anchor argument spans.
        /// @param depth      Conjunction nesting depth of this call (0 at the
        ///                   top; bounded by `MAX_INSTRUCTION_ELEMENTS`).
        /// @return 0, 1, or 2 (lower releases earlier).
        /// @invariant Mints nothing; the element instances ride a
        ///            `ScratchScope` on the string-scratch arena.
        /// @see pickTopOrDisjunct, collectAnchorArgs.
inline int32_t orDisjunctTier(StrSpan clean,
                                      const StrSpan* anchorArgs,
                                      int32_t anchorArgN,
                                      int32_t depth = 0);

private:
/// @brief Pick the disjunct the sequenced or-disintegration releases
        ///        next — the argmin under the deterministic rank order.
        ///
        /// @details
        /// Rank order (best first): ascending tier (`orDisjunctTier` — non-
        /// equalities before bare equalities before anchor-argument
        /// equalities; a positive conjunction of equalities ranks as an
        /// equality), then DESCENDING token count (most structurally
        /// complicated first), then ascending byte-lex (`compareSpans`) as
        /// the tie-breaker. A pure function of the disjunct bytes plus the
        /// anchor argument set — the same inputs at cohort mint time and at
        /// every later release, so the release sequence is deterministic
        /// (I-84) and never stored.
        ///
        /// @param disjuncts  `n` spans over the candidate disjuncts in clean
        ///                   form.
        /// @param n          Candidate count (>= 1, asserted).
        /// @param anchorArgs The LB's anchor argument spans.
        /// @param anchorArgN Number of anchor argument spans.
        /// @return The index (0-based) of the top-ranked disjunct.
        /// @see orDisjunctTier, orDisjunctTokenCount, collectAnchorArgs.
inline int32_t pickTopOrDisjunct(const StrSpan* disjuncts, int32_t n,
                                         const StrSpan* anchorArgs,
                                         int32_t anchorArgN);

public:
/// @brief Collect the LB's anchor arguments — the ranking's
        ///        anchor-slot set.
        ///
        /// @details
        /// Walks the `parentMemory` chain from the given LB to the root and
        /// returns the argument spans of the first exprKey of the form
        /// `(<anchor name>[...])` — the batch's anchor element (the
        /// `createAuxyImplication` untouchables idiom). The spans alias the
        /// process-wide never-deloaded `skeletonInterner` cold pages (frozen
        /// through the parallel phase, D-186), so they survive every NameMap
        /// / per-LB interner mint. An LB whose chain carries no anchor
        /// element (or a batch without an anchor) yields 0 — a defined
        /// empty set, which simply makes ranking tier 2 unreachable.
        ///
        /// @param memoryBlock The LB whose chain is walked.
        /// @param out         Caller stack array receiving the spans.
        /// @param cap         Capacity of `out` (anchor arity <= MAX_ARITY).
        /// @return The number of anchor argument spans written.
        /// @see orDisjunctTier, pickTopOrDisjunct.
inline int32_t collectAnchorArgs(const Memory& memoryBlock,
                                         StrSpan* out, int32_t cap);

public:
/// @brief Record an OR-branch contribution and promote a complete cohort.
        ///
        /// @details
        /// Tracks each expression in its exact parent/signature cohort, retains
        /// branch derivation history, and promotes a conclusion when every live
        /// disjunct contributes. During mail absorption, the caller supplies the
        /// opposite output channel so the input clear cannot discard the new
        /// parent statement or its convergence history. Other callers use the
        /// ordinary same-iteration destination. Refutation routing is unchanged.
        ///
        /// @param addExpression The derived branch expression.
        /// @param effectiveValidity Its exact branch scope.
        /// @param addExpressionLevels Caller-owned ascending derivation levels.
        /// @param addExpressionLevelCount Number of derivation levels.
        /// @param memoryBlock The owning logical block.
        /// @param convergenceMailOut Optional output for convergence and branch
        ///        refutation during absorption;
        ///        nullptr selects the same-iteration channel outside absorption.
        /// @param rowRemovals Optional batch that records the converged
        ///        expression's branch-row removals for the caller to apply
        ///        after its drain; nullptr removes the rows immediately.
        /// @return Nothing; records contributions and emits complete conclusions.
        /// @invariant Contributions never mix cohort parents or OR signatures.
        /// @invariant At convergence every counted case has a current or a
        ///            saved level row (asserted, I-291).
        /// @see standardProcessing, addExprToMemoryBlock, drainDeadOrBranches,
        ///      freezeResolvedOrBranches, StatementRegistryOperations::RowRemovalBatch.
inline void ordisMerge(StrSpan addExpression,
                               StrSpan effectiveValidity,
                               const int* addExpressionLevels,
                               int32_t addExpressionLevelCount,
                               Memory& memoryBlock,
                               ColdMail* convergenceMailOut = nullptr,
                               StatementRegistryOperations::RowRemovalBatch* rowRemovals = nullptr);

public:
/// @brief Count statements beneath one exact parent/signature OR cohort or
///        OR-integration family.
///
/// @details Counts every statement whose scope is a branch of the cohort or a
/// case of the family, `<parent>_boundary_ordis_<signature>_(...)` or
/// `<parent>_boundary_orint_<signature>_(...)` by @p kind, or a scope nested
/// below one. Equal-looking signatures under other parents and goal-qualified
/// main families (`<goal>_subproof_orint_...`) never match the prefix. The
/// scan is read-only and uses no interner mint.
/// @param body Owning resident block.
/// @param parent Parent validity text.
/// @param signature Original OR signature.
/// @param kind `Disintegration` for an `_ordis_` cohort, `Integration` for an
///        `_orint_` family; `NotOrScope` asserts.
/// @return Statement count of the branches or cases and their nested scopes.
/// @see retireDuplicateOrCohorts; retireDuplicateOrIntegrationFamilies;
///      retireDuplicateOrSources.
int32_t orCohortStatementCount(const Memory& body, StrSpan parent,
            StrSpan signature, OrScopeKind kind) const;

public:
/// @brief Tally statement counts for all `_ordis_` cohorts in one pass over `intEncodedStatements`.
///
/// @details
/// Aggregates `body.intEncodedStatements` by `validityId` first (pure integer loop,
/// zero string decoding), then walks each unique scope's `NameMap::parentOf` chain
/// and credits every ancestor whose raw final boundary segment begins with `"ordis_"`
/// (excluding `<goal>_subproof_ordis_...` payloads, matching `orCohortStatementCount`
/// exactly) and whose signature is already interned in `body.lbStateInterner`.
/// The output map is keyed by `packInt32Pair(parentId, sigStateId)`.
///
/// @param body      Owning resident block.
/// @param gArena    General-tier scratch arena hosting temporary maps (caller owns frame).
/// @param outCounts Output map populated with non-zero `(parentId, sigStateId) -> count` entries.
/// @return Nothing.
/// @invariant Zero heap allocation; read-only on @p body; exact match with
///            `orCohortStatementCount(..., OrScopeKind::Disintegration)` for every interned cohort.
/// @see orCohortStatementCount, retireHeldOrCohorts.
void buildOrDisintegrationStatementCounts(const Memory& body, ScratchArena& gArena,
            ColdHashMap<PodKeyStore<int64_t>, int32_t>& outCounts) const;

/// @brief Capture the transient input-version stamp for `retireHeldOrCohorts`.
///
/// @details Reads every container write epoch (including `intToBeProved` and
/// `closedOrGoalLevels`), equivalence-class version, and scalar flag
/// (including `goalPending`) consumed by `retireHeldOrCohorts`,
/// `commonOrCaseAt`, and `orDisjunctTrueAt`.
///
/// @param body Owning resident block.
/// @return Populated `Memory::RetireHeldOrStamp` with `valid == true`.
/// @invariant Pure read; zero heap allocation.
/// @see retireHeldOrCohorts, Memory::RetireHeldOrStamp.
Memory::RetireHeldOrStamp captureRetireHeldOrStamp(const Memory& body) const;

/// @brief End-of-burst drain of the dead OR-branch inbox — retire every
///        `_ordis_` branch whose asserted disjunct is refuted, shrink
///        its cohort's bookkeeping, and re-check convergence at the
///        reduced disjunct count.
///
/// @details
/// `ordisMerge`'s dead-branch probe stages a branch scope's NameMap vid
/// on `Memory::pendingDeadOrBranches` when the branch's asserted
/// disjunct has its negation `known` at the branch scope or one of its
/// ancestors — a refuted assumption makes every fact the branch
/// derives ex falso, so the branch only burns runtime and memory and
/// blocks its cohort's convergence forever. This drain — running
/// under the owning worker claim at standard-processing completion, after
/// `drainDisprovedGoals` (so cohorts retired wholesale by a goal
/// disproof are gone first) and immediately BEFORE the
/// `pendingWipeScopes` drain so the branch wipes land in the same
/// call — retires each staged branch:
///
/// 1. the branch scope is queued on `pendingWipeScopes` and inserted
///    into `intValidityNamesToFilter`, so the radical subtree wipe
///    removes its statements and no future deposit revives it (a
///    filtered scope also never re-stages — the `ordisMerge` probe and
///    `refutedOrBranchAtOrAbove` both skip it — and the drain asserts that
///    a staged branch is not one its cohort already retired, I-172);
/// 2. the cohort's `orDisjunctCount` drops by the number of its dead
///    branches; ZERO survivors retires the cohort wholesale — the
///    count row leaves the container and every bookkeeping run of the
///    cohort empties in step 3 (a fully-refuted disjunction implies a
///    joint contradiction at the disjunction's scope, which the
///    parent-scope K mutual-exclusion rules and the contradiction
///    machinery surface: primed reductio discharge; the
///    vacuous-premise flag plus the global-theorem reversion for a
///    normal LB at main; and for a cohort under a deeper
///    hypothetical scope of a normal LB, nothing at the LB level —
///    the refuted disjunction only proves that scope's assumption
///    unsatisfiable, the enclosing clause is vacuously true, and the
///    LB and its theorems stay valid);
/// 3. every `orBookkeeping` row of the cohort loses the dead branches'
///    disjunct entries (a run holding only dead entries leaves the
///    container) — required for soundness: a stale dead entry would
///    let the reduced count fire a convergence no surviving branch
///    ever derived;
/// 4. convergence is re-checked: a surviving row whose run already
///    reaches the reduced count re-fires through `ordisMerge` (the
///    canonical promotion path — parent-scope emission via
///    `sameIterationInternalMail`, `or convergence` history citing the
///    surviving branches, per-branch collapse of the converged copy),
///    deposited from the row's first surviving case with that case's
///    current level row or, for a frozen case, the levels saved at its
///    freeze. A row that converged before re-fires too: convergence keeps
///    every case's level row. The first survivor has one of the two
///    rows (asserted, I-291).
///
/// A staged branch whose cohort has no `orDisjunctCount` row is a
/// defined skip: the cohort was retired wholesale by this same seam's
/// `drainDisprovedGoals` (its parent scope lies in a disproof-wiped
/// subtree, which covers the branch scope too).
///
/// Branch-subtree `exprOriginMap` history is KEPT (I-44 preserve rule):
/// earlier full-cohort convergences cite dead-branch derivations as
/// `or convergence` ingredients, and the chapter walker must still
/// resolve them.
///
/// @param memoryBlock The LB whose inbox is drained (its containers
///                    are resident — the drain runs inside the LB's
///                    own burst).
/// @invariant Deterministic: staged vids process in decoded-name
///            byte-lex order; every erase predicate and the rebuilt
///            run contents are pure functions of container content.
/// @see Memory::pendingDeadOrBranches, ordisMerge, mintOrCohortId,
///      Memory::orBookkeeping, Memory::orDisjunctCount.
void drainDeadOrBranches(Memory& memoryBlock);

public:
/// @brief End-of-burst retirement of duplicate or cohorts — when a
///        class merge makes two OPEN cohorts at one parent equi
///        variants of each other, keep the most advanced and retire
///        the rest (the or-uniqueness gate's merge-seam companion).
///
/// @details
/// The deposit-door gate stops NEW duplicates; cohorts opened
/// BEFORE their signatures became class-equal both keep running.
/// This drain walks the `processedOrLedger` (a snapshot — the
/// clears below restructure it): per scope with two or more
/// recorded ors, each spelling is canonicalized under the scope's
/// complete class bucket (`canonicalFormAtScope`, the gate's own test)
/// and grouped; a group holding two or more OPEN cohorts (an
/// `orDisjunctCount` row via the non-minting `lbStateInterner`
/// recovery) is a duplicate case split. The KEEPER is the cohort
/// with the most statements already registered under its
/// `_ordis_` branch scopes (one pass over `intEncodedStatements`,
/// prefix match on `<parent>_boundary_ordis_<sig>_(`), ties to the
/// byte-lex-smaller signature — deterministic. Every loser is
/// retired: its LIVE branches (still in `orLiveBranches`) are
/// queued on `pendingWipeScopes` and leave the live registry (the
/// freeze sweep runs after this drain and never sees them), its
/// scheduling rows leave (`orDisjunctCount`, `orPendingBranches`,
/// `orPendingLevels`, `orStarterPick` — a stale `pendingOrReleases`
/// staging is the release drain's defined skip on the missing
/// count row), and its ledger row is cleared so a re-deposit of
/// that spelling suppresses against the keeper. FROZEN branches,
/// `orBookkeeping` runs, `orRetiredDisjuncts` and every history
/// line are KEPT — a frozen branch's derivations are load-bearing
/// (I-206), and with the count row gone the loser can never
/// converge. Retired work re-derives under the keeper when needed
/// (the maintainer-accepted trade-off). Parked-only duplicates
/// need no handling here: the ordis park hooks rewrite and re-mail
/// them, and the door's gate makes the re-file passive.
///
/// Runs in `standardProcessing` between `drainDeadOrBranches` and
/// `freezeResolvedOrBranches`; the queued wipes land in this same
/// burst's `pendingWipeScopes` drain. Heap-free (Rule 28): the
/// ledger snapshot and canonical texts ride the gen-scratch and
/// string tiers, reclaimed at exit. Mints nothing into any
/// interner (canonicalization, recovery probes and the wipe-queue
/// staging are all non-minting), so held `decodeView` spans stay
/// valid throughout (I-3).
///
/// @param body The LB whose ledger is swept (containers resident —
///             the drain runs inside the LB's own burst).
/// @return (void)
/// @invariant Scopes and group members process in ledger snapshot
///            order (deterministic single-threaded insert order);
///            the keeper is a pure function of container content.
/// @invariant Never retires a cohort that is the only open one in
///            its equi group.
/// @see orEquiRepresentativeRecorded — the deposit-side gate;
///      drainPendingOrReleases — the defined skips the retirement
///      relies on; Memory::processedOrLedger.
void retireDuplicateOrCohorts(Memory& body);

public:
/// @brief End-of-burst retirement of duplicate OR-integration families —
///        of two open families under one parent whose ORs became
///        class-equal after both opened, the one with the most statements
///        survives (D-550).
///
/// @details
/// To integrate an OR at a parent scope, Case OR of
/// `prepareIntegrationCore2` opens one case scope per disjunct,
/// `<parent>_boundary_orint_<signature>_(<disjunct>)`, which assumes the
/// other disjuncts false and holds its own disjunct as goal. The cases of
/// one parent and one signature form a family; the first case that reaches
/// its goal emits the OR at the parent and `cleanUpOrIntegrationBranches`
/// wipes the family. The opening's prepared-template gate is class-aware,
/// so two families of class-equal ORs coexist only when the equality
/// arrived after both opened; both would then search to the end.
///
/// Candidates are the case scopes that hold a goal row in `intToBeProved`
/// (an open case always does: its goal leaves only with the family), whose
/// payload is bare (`orint_` first; a goal-qualified main family
/// `<goal>_subproof_orint_...` follows its goal's lifecycle, as D-414 keeps
/// goal-driven subproofs), and which are neither wiped nor queued, itself
/// or through an ancestor. Families of one parent whose signatures have the
/// same canonical form there (`canonicalFormAtScope`, text only) form one
/// group. The KEEPER has the most statements in its cases and every scope
/// nested below them (`orCohortStatementCount`, `Integration`); ties go to
/// the byte-lex smaller signature. Every case scope of every other member
/// is queued on `pendingWipeScopes`, so this burst's wipe drain removes it
/// with its nested scopes. `cleanUpOrIntegrationBranches` is not used: on
/// main it would also take goal-qualified families of the same signature.
///
/// The parent's prepared key stays, so a retired family never reopens, and
/// the wipe adds its scopes to `intValidityNamesToFilter`, so it is never
/// queued again. Proof history is untouched (I-44). Whatever the retired
/// family had derived re-derives under the keeper, whose OR every
/// class-equal consumer matches through the classes (I-254).
///
/// Runs in `standardProcessing` immediately after
/// `retireSettledImplicationSubproofs`, before the wipe drain. Heap-free
/// (Rule 28): the case and family runs ride the gen-scratch page tier and
/// the canonical texts the string tier, reclaimed at exit. Mints nothing
/// into any interner, so the held `decodeView` signature spans stay valid
/// (I-3).
///
/// @param body The LB whose open OR-integration families are swept
///             (containers resident — the sweep runs inside the LB's own
///             burst).
/// @return (void)
/// @invariant The retired set is a pure function of container content
///            (I-84): grouping and keeper choice sort by parent id,
///            canonical text and signature bytes.
/// @invariant Never retires the only open family of its group.
/// @see orCohortStatementCount; cleanUpOrIntegrationBranches;
///      retireDuplicateOrCohorts — the `_ordis_` twin;
///      ImplicationSubproofs::retireSettledImplicationSubproofs — the
///      implication-subproof twin.
void retireDuplicateOrIntegrationFamilies(Memory& body);

/// @brief Retire every open OR-integration case whose head is refuted at
///        its parent scope (D-789).
///
/// @details
/// An `_orint_` case of the OR `D_1 ∨ … ∨ D_K` assumes the other
/// disjuncts false and has its own disjunct `D_k` (the wrapped payload
/// `_((D_k))`) as its goal. When `D_k` is refuted at the case's parent
/// scope or above (`orDisjunctRefutedAt`: its negation is known there, or
/// one element of a positive conjunction `D_k` is refuted), the case can
/// prove `D_k` only by deriving a contradiction from its assumptions and
/// the parent's facts. That contradiction means the parent proves one of
/// the other disjuncts, and the sibling case of that disjunct, whose extra
/// assumption `!D_k` the parent already proves, reaches the same goal
/// without the detour. The refuted case can only add scopes: under
/// its false goal the integration of the goal's definition spawns subproofs
/// and nested cases that cannot succeed (ENT2 row E4: two cases assuming
/// 0 = n held 13,360 of 124,269 step-block statements at burst 12).
///
/// Candidates are the case scopes that hold a goal row in `intToBeProved`
/// with a bare payload (`orint_` first, as in
/// `retireDuplicateOrIntegrationFamilies`), neither wiped nor queued,
/// itself or through an ancestor. The refutation is tested at the parent,
/// never at the case itself: a refutation derived inside the case may
/// depend on the case's own assumptions, and then the case is the
/// reductio of the whole OR. A retired case is queued on
/// `pendingWipeScopes`; the wipe drain removes it with its nested scopes
/// and filters it, so it never receives a deposit again. The siblings stay
/// open, the parent's prepared key stays, so the family never reopens, and
/// nothing is proved or refuted: the wipe abandons search only, and
/// history is kept (I-44). A later `cleanUpOrIntegrationBranches` of a
/// winning sibling may queue the retired case again; the wipe drain takes
/// repeated and already-filtered roots. A block primed for contradiction is
/// skipped: there the parent is meant to be inconsistent.
///
/// Runs in `standardProcessing` immediately before
/// `retireDuplicateOrIntegrationFamilies`, before the wipe drain. Heap-free
/// (Rule 28): the negated texts ride the string scratch tier inside
/// `orDisjunctRefutedAt`. Mints nothing into any interner, so the held
/// `decodeView` payload spans stay valid (I-3).
///
/// @param body The LB whose open OR-integration cases are swept
///             (containers resident — the sweep runs inside the LB's own
///             burst).
/// @return (void)
/// @invariant The retired set is a pure function of container content
///            (I-84); a scope already closed or queued is skipped.
/// @see orDisjunctRefutedAt, retireDuplicateOrIntegrationFamilies,
///      cleanUpOrIntegrationBranches, retireRefutedGoalSubproofs.
void retireRefutedOrIntegrationCases(Memory& body);

public:
/// @brief Retire every open OR cohort one of whose still-open
///        disjuncts has come to hold at the cohort's parent scope
///        (D-438, the retire-later half).
///
/// @details
/// The deposit-side gate in `consumeOrLeavesCohort` opens no case
/// split for an OR whose disjunct already holds; this sweep covers a
/// disjunct that comes to hold after its cohort opened. The
/// still-open disjuncts of a cohort are the disjuncts of its live
/// branches (one per cohort, except while a branch that reached a goal
/// waits for its freeze, I-174) and its queued disjuncts
/// (`orPendingBranches`); each is tested with `orDisjunctTrueAt` at
/// the cohort's parent scope. The branch of a disjunct that holds is
/// the parent scope itself, so the cohort can no longer conclude
/// anything the parent does not prove by itself.
///
/// A satisfied cohort is retired exactly like a duplicate loser in
/// `retireDuplicateOrCohorts`, through `retireOrCohortSet`: its live
/// branch is queued on `pendingWipeScopes` and leaves `orLiveBranches`,
/// and its scheduling rows leave (`orDisjunctCount`, `orPendingBranches`,
/// `orPendingLevels`, `orStarterPick`; a stale `pendingOrReleases`
/// staging is the release drain's defined skip on the missing count
/// row). Frozen branches, `orBookkeeping` runs, `orRetiredDisjuncts`
/// and every history line are kept. The processed-or ledger row
/// stays, so a re-deposit of the OR at that scope stays suppressed.
///
/// Runs in `standardProcessing` after `retireDuplicateOrCohorts` and
/// before `freezeResolvedOrBranches`, `retireHeldOrCohorts` and
/// `drainPendingOrReleases`, so a retired cohort is neither evaluated
/// nor released and its wipes land in this same call's
/// `pendingWipeScopes` drain. Heap-free (Rule 28): the satisfied-cohort
/// set rides the gen-scratch page tier, reclaimed at exit. Mints
/// nothing into the NameMap or the `lbStateInterner`, so held
/// `decodeView` spans stay valid (I-3).
///
/// @param body The LB whose open cohorts are swept (containers
///             resident — the sweep runs inside the LB's own burst).
/// @return (void)
/// @invariant Only cohorts with a still-open disjunct that holds at
///            the parent scope are retired; the decision is a pure
///            function of container content (I-84).
/// @see orDisjunctTrueAt, consumeOrLeavesCohort,
///      retireDuplicateOrCohorts, retireOrCohortSet,
///      drainPendingOrReleases.
void retireSatisfiedOrCohorts(Memory& body);

/// @brief Retire open OR cohorts subsumed by another open cohort of the
///        same parent — single-live-case held cohorts (D-1125),
///        complete-live partition-refining cohorts (D-1197), and goal-complete
///        held cohorts (D-1263).
///
/// @details
/// Part 1 (D-1125): among open cohorts with exactly one live case and equal
/// other-leaves keys at the parent, if live case scope Sx holds Y's live
/// assumption, Y is retired in D-331 order.
///
/// Part 2 (D-1197): among remaining
/// non-closing open cohorts at the same parent (excluding experiment, twin,
/// and forced targets), Pass 2a lets keeper X with all of its branches live
/// (at least one live case, zero pending, zero frozen) retire Y when for
/// every live case scope vid of X there exists a non-retired disjunct D of Y
/// (live, pending, or frozen, unwrapped) such that
/// `orDisjunctTrueAt(D, vid, body)` holds, in D-331 order (descending
/// `orCohortStatementCount`, ties to byte-lex smaller signature).
///
/// Part 2b (D-1263): when
/// `!body.goalPending` and the parent's innermost goal scope has at least one
/// open goal (not `ancestorKnown` at the parent), a remaining non-closing
/// cohort X is `goalComplete` when it has at least one live case, zero
/// pending branches, at least one frozen branch, and every frozen branch of X
/// carries a `closedOrGoalLevels` row for every open goal at that goal scope.
/// In D-331 order after Pass 2a, each still-open `goalComplete` X retires
/// every still-open non-forced, non-`completeLive`, non-`readyToClose` cohort Y
/// (with at least one non-retired disjunct; a zero-live cohort whose frozen
/// branches cover every open goal and whose pending disjuncts all match a
/// completed common case at the parent is skipped so `drainPendingOrReleases`
/// can close Y via `reuseOrCase`) when (1) for every live case scope vid of X
/// some non-retired disjunct D of Y holds at vid (`orDisjunctTrueAt`), and
/// (2) every non-frozen non-retired disjunct D of Y either holds at some live
/// case scope of X or matches a completed common case at Y's parent
/// (`commonOrCaseAt(..., true) != 0`).
///
/// Retired cohorts leave through `retireOrCohortSet` and have their parked
/// records stripped from `rejectedMapOrdis2` via `removeParkedOrRecords`.
/// Heap-free (Rule 28) and non-minting (I-3).
///
/// @param body The LB whose open cohorts are swept (containers
///             resident — the sweep runs inside the LB's own burst).
/// @return (void)
/// @invariant Deterministic, independent of id order (I-84). A forced
///            cohort may retire others but is never retired.
/// @see orDisjunctTrueAt, commonOrCaseAt, orCohortStatementCount,
///      retireDuplicateOrCohorts, retireSatisfiedOrCohorts,
///      retireOrCohortSet, removeParkedOrRecords, freezeResolvedOrBranches.
void retireHeldOrCohorts(Memory& body);

/// @brief Retire every implication subproof one of whose live OR cases
///        holds the negation of a goal of the subproof
///        (D-549).
///
/// @details
/// A live case serves the goals of its innermost goal scope
/// (`StatementKnowledge::innermostGoalScope`). When that scope is a
/// numbered implication subproof (its payload, bare or behind a
/// `<goal>_subproof_` prefix, is `(implication...)`) and the exact
/// negation of one of its goals is known at the case or above, the case
/// can reach that goal only by becoming contradictory: its cohort
/// cannot converge, so the subproof cannot close. The subproof scope is
/// queued on `pendingWipeScopes`, as `retireEqualInputImplicationSubproofs`
/// does, and its live cases leave `orLiveBranches`, as
/// `retireDuplicateOrCohorts` drops a loser's live branch, so the freeze
/// sweep never evaluates them. The prepared key survives, so the subproof
/// does not reopen. Nothing is proved or refuted: the wipe abandons search
/// only, and history is kept. Main's goals, integration subproofs and
/// OR-integration scopes are never retired here. A block primed for
/// contradiction is skipped: there the parent is meant to be inconsistent.
///
/// Runs in `standardProcessing` after `retireSatisfiedOrCohorts` and
/// before `freezeResolvedOrBranches`; the wipes land in this same call's
/// `pendingWipeScopes` drain. Heap-free (Rule 28): the retired-scope run
/// rides the gen-scratch page tier and the negated goal texts the string
/// tier, both reclaimed at exit. Mints nothing.
///
/// @param body The LB whose live cases are swept (containers resident —
///             the sweep runs inside the LB's own burst).
/// @return (void)
/// @invariant The decision is a pure function of container content
///            (I-84); a scope already closed or queued is skipped.
/// @see StatementKnowledge::innermostGoalScope,
///      ImplicationSubproofs::retireEqualInputImplicationSubproofs,
///      retireDuplicateOrCohorts, freezeResolvedOrBranches.
void retireRefutedGoalSubproofs(Memory& body);

public:
/// @brief Test whether this block has work that can require OR cases.
///
/// @details
/// Explicit goals retain their usual eligibility. An active primed
/// contradiction block also has proof work even without explicit goals;
/// its obligation is discharged by a registered main-scope contradiction.
/// A conjecture's goal block has proof work while its last premise is
/// seeded, before its goal is registered (`Memory::goalPending`,
/// D-495).
///
/// @param body The resident logical block whose proof state is inspected.
/// @return True for explicit goals, a pending conjecture goal, or an active
///         primed contradiction block.
/// @invariant Does not allocate or change proof, history or scheduling state.
/// @see consumeOrLeavesCohort, drainPendingOrReleases.
bool hasOrProofWork(const Memory& body) const;

private:
/// @brief Test whether an OR branch covers every goal of its innermost goal
///        scope.
///
/// @details
/// Relevant goals are those of the deepest goal-holding scope on the branch's
/// chain (`StatementKnowledge::innermostGoalScope`, D-549);
/// goals further up are shadowed, and goals in sibling and descendant scopes
/// do not participate. Each relevant goal must be known at the branch or
/// above, or supported up to equality at the branch. A chain without any goal
/// remains unresolved in an active primed contradiction block, whose main owns
/// the contradiction as its implicit goal; otherwise it qualifies.
///
/// @param body The resident logical block whose registries are read.
/// @param branchId A minted OR-disintegration branch root.
/// @return True when no relevant goal remains unknown.
/// @invariant The predicate neither mints names nor reads proof history.
/// @see ancestorKnown, innermostGoalScope, collectPhase3IgnoredOrRoots,
///      freezeResolvedOrBranches.
bool orBranchGoalsResolved(const Memory& body, NameId branchId);

public:
/// @brief Snapshot the OR roots eligible for Phase 3 inference exclusion.
///
/// @details
/// Walk existing scope identifiers, including roots whose seeds are still
/// queued. The result is fixed before any Phase 3 inference runs; descendants
/// are covered by the later ancestry test without extending this root set.
///
/// @param body The resident logical block, read without mutation.
/// @param roots An initially empty arena-backed output set.
/// @return Nothing.
/// @invariant No goal, branch marker, name or wipe queue is changed.
/// @see orBranchGoalsResolved, Memory::phase3IgnoresScope.
void collectPhase3IgnoredOrRoots(const Memory& body,
            ColdHashSet<PodKeyStore<NameId>>& roots);

public:
/// @brief Queue resolved OR-disintegration branches for subtree wipeout.
///
/// @details
/// Evaluate every live branch against the goals of its innermost goal scope,
/// the deepest goal-holding scope on its chain (D-549). A goal must be known
/// at the branch or above; shadowed and unrelated goals are ignored and a
/// chain without goals qualifies outside an active primed contradiction block.
/// The resolved marker and pending wipe queue are updated after the read-only
/// predicate completes.
///
/// The ordered end-of-burst wipe removes runtime state throughout each queued
/// subtree, preserving convergence bookkeeping, cohort counts and history.
/// Before the wipe, the derivation levels of every expression a frozen case
/// has booked in its cohort (`orBookkeeping`), goal or not, converged or not,
/// are saved into `closedOrGoalLevels` under (expression, case scope): every
/// later convergence of the cohort that counts the case, and the reduced-count
/// re-check, read them (I-291, D-922). A
/// booking with equality support already has its saved row and keeps it. The
/// bookings of all cases frozen by one call are found in one walk over
/// `orBookkeeping`. Parent-chain goals close through the ordinary convergence
/// deposit path.
///
/// @param body The resident logical block whose live branches are evaluated.
/// @return Nothing.
/// @invariant The predicate reads statement membership, never origin history.
/// @invariant No runtime registry is erased while the goal snapshot is scanned.
/// @invariant Every booked expression of a frozen case has a current or a
///            saved level row (asserted).
/// @see Memory::wipeSubtree, Memory::pendingWipeScopes, ancestorKnown, ordisMerge.
void freezeResolvedOrBranches(Memory& memoryBlock);

public:
/// @brief Test whether an explicit induction ancestor still awaits its hypothesis.
///
/// @details A settled tree keeps its winning scopes, so scope syntax alone is
/// insufficient. Unopened OR queues wait until the existing settlement drain
/// records the firing; ordinary scopes and an induction block's main stay open.
/// Encountering an `_if_` hypothesis-firing fence (`ScopeSyntax::isIfScope`) on
/// the upward walk proves the enclosing induction hypothesis already fired on
/// this branch, so OR splits inside that `_if_` scope (and its descendants,
/// such as positive-product contradiction scopes) are no longer blocked by the
/// outer induction tree; although I-380 currently forbids opening `_is_` below
/// `_if_`, the upward walk naturally checks child scopes before reaching `_if_`
/// and would still block any unsettled inner `_is_` scope.
/// @param body Resident owning block.
/// @param parent Minted parent of the proposed case.
/// @return True while an unsettled induction scope sits between @p parent and the nearest `_if_` firing fence (or root).
/// @invariant Reads runtime settlement state, never proof history.
/// @see Memory::settleInductionTrees, drainPendingOrReleases, ScopeSyntax::isIfScope.
bool orSplitBlockedByInduction(const Memory& body, NameId parent) const;

/// @brief Whether one of an OR leaf's matched demands is a missing expression
///        of the block's induction hypothesis.
///
/// @details
/// The route-(c) probe of `consumeOrLeavesCohort` matches a leaf against the
/// ordis2 demand keys of the OR's scope. A key holds one record per demanding
/// rule; a record whose source is an induction hypothesis rule of the block
/// (`Memory::isInductionHypothesisRule`) is the hypothesis's missing
/// expression (D-575). A cohort opened by such a demand is
/// released below an unsettled induction scope, the I-328 exemption that lets
/// the hypothesis fire in its case. The records are read in place, heap-free.
///
/// @param mb    The block owning the demand map.
/// @param keys  The matched demand keys, each present in `admissionMapOrdis2`
///              (asserted).
/// @param arena The per-slot page-tier scratch arena for record reads.
/// @return `true` iff some record of some key has a hypothesis rule as source.
/// @invariant Pure read; mints nothing.
/// @see consumeOrLeavesCohort, drainPendingOrReleases,
///      AdmissionMemory::fileHypothesisOrDemand.
static bool inductionHypothesisDemanded(const Memory& mb, const PagedVector<int64_t>& keys,
    ScratchArena& arena);

/// @brief Whether the block's induction hypothesis demands one ground
///        disjunct text at one scope.
///
/// @details
/// The exact demand key of the text at the scope is looked up without
/// minting: a text or scope never interned, or a key without records in
/// `admissionMapOrdis2`, has no demand, a defined answer. Otherwise the
/// key's records are read as `inductionHypothesisDemanded` reads them. Route
/// (c) (`consumeOrLeavesCohort`), waking a parked free disjunction
/// (`RejectedSourceReplay::revisitRejectedOrdis2`), and building or
/// re-offering deferred `OrHead` instances
/// (`RejectedSourceReplay::buildDemandedOrCaseInstances`,
/// `RejectedSourceReplay::buildWaitingInstances`) all accept either
/// `inductionHypothesisDemanded` / `inductionHypothesisDemandedAt` or
/// `goalRuleDemanded` / `goalRuleDemandedAt` (D-727,
/// D-1224), while `hypothesisDemandHit`
/// (I-328, D-575) stays strictly induction-hypothesis-only.
///
/// @param mb           The block owning the demand map.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @param arena        The per-slot page-tier scratch arena for the key list
///                     and the record reads.
/// @return `true` iff the key exists and one of its records has a hypothesis
///         rule of the block as source.
/// @invariant Pure read; mints nothing.
/// @see inductionHypothesisDemanded,
///      goalRuleDemanded,
///      goalRuleDemandedAt,
///      RejectedSourceReplay::buildDemandedOrCaseInstances,
///      RejectedSourceReplay::buildWaitingInstances,
///      RejectedSourceReplay::revisitRejectedOrdis2.
static bool inductionHypothesisDemandedAt(const Memory& mb, StrSpan groundText, StrSpan validityName,
    ScratchArena& arena);

/// @brief Whether a rule concluding an open goal of the block demands any of
///        the matched demand keys in `admissionMapOrdis2`.
///
/// @details
/// Iterates every matched demand key returned by canonical template lookup
/// against `admissionMapOrdis2`, asserts that the key is present in the demand
/// map, decodes its ground disjunct text and scope, and delegates to
/// `goalRuleDemandedAt`. Route (c) (`consumeOrLeavesCohort`) asks this after
/// `inductionHypothesisDemanded` misses so that a free disjunction opens for
/// an open-goal rule demand without widening the induction-hypothesis release
/// exemption (`hypothesisDemandHit`, I-328, D-575) and without opening for
/// ordinary non-goal demands (D-1224).
///
/// @param mb    The block owning the demand map, open goals, and statements.
/// @param keys  The matched demand keys, each present in `admissionMapOrdis2`
///              (asserted).
/// @param arena The per-slot page-tier scratch arena for record reads and head
///              copies.
/// @return `true` iff some matched demand key satisfies `goalRuleDemandedAt`.
/// @invariant Pure read; mints nothing; heap-free; non-recursive.
/// @see goalRuleDemandedAt, inductionHypothesisDemanded, consumeOrLeavesCohort.
static bool goalRuleDemanded(const Memory& mb, const PagedVector<int64_t>& keys,
    ScratchArena& arena);

/// @brief Whether a rule that concludes a goal of the block demands one
///        ground disjunct text at one scope.
///
/// @details
/// D-751. The exact demand key of the
/// text at the scope is looked up without minting, as
/// `inductionHypothesisDemandedAt` looks it up: a text or scope never
/// interned, or a key without records in `admissionMapOrdis2`, has no
/// demand, a defined answer. Otherwise each record's source rule is read
/// from the rule interner and taken apart into its premises (every premise
/// of the chain, the anchor premise included, in chain order) and its head.
/// The head is read in one of two ways.
///
/// As spelled, for a head whose every argument has the `u_` prefix: with
/// the prefixes removed, the head is the statement the rule concludes. The
/// demand is a goal's demand when that statement is a goal of the block
/// (`intToBeProved`) at the demand scope or one of its ancestors.
///
/// As an instance, for a head that holds a rule variable (an argument
/// without the `u_` prefix), such as the head of a theorem of the store
/// (D-1056); such a head is never read
/// as spelled, since a variable's number can equal a name of the block. The
/// demand is a goal's demand when the rule has one instance, one value for
/// each of its rule variables, in which
/// 1. one premise with the demand's sign and operator is the demand text
///    (the demanded premise);
/// 2. the head is a goal of the block at the demand scope or one of its
///    ancestors;
/// 3. every other premise, the anchor premise included, is a statement
///    known at the demand scope or one of its ancestors: an entry of
///    `intEncodedStatements` with the premise's operator, sign and arguments
///    (`argFullId`) whose scope is on that chain and whose row is in
///    `intKnownStatements`. A positive equality whose two arguments have one
///    value holds without a statement (x = x; the join keeps no such row).
///
/// The demanded premise is bound to the demand and the head, read under that
/// binding, to each goal by text (`IntegrationProcessor::bindRuleHeadToTarget`;
/// each bound variable is written `u_<value>`, `replaceKeysScratch`). The
/// other premises are read under both bindings and matched against the known
/// statements by a backtracking search over name ids: next the premise with
/// the fewest open variables (the first in chain order on a tie); a positive
/// equality with one open side may also give that side the other side's
/// value; a positive equality between two open variables waits until a
/// premise binds one of them, and when only such equalities are left, one
/// common value satisfies them all. A premise that is no flat atom, or that
/// names an operator or a fixed name the block never interned, has no known
/// instance.
///
/// Either way the rule that would prove the goal waits for the disjunct. Gated
/// OR rules' case builds (`RejectedSourceReplay::buildGatedOrCaseInstances`,
/// D-751), registered OR-head case builds and re-offers
/// (`RejectedSourceReplay::buildDemandedOrCaseInstances`,
/// `RejectedSourceReplay::buildWaitingInstances`), and free-disjunction
/// opening and waking (`consumeOrLeavesCohort` via `goalRuleDemanded`, and
/// `RejectedSourceReplay::revisitRejectedOrdis2`,
/// D-1224) all take such a demand;
/// `hypothesisDemandHit` (I-328, D-575) stays strictly
/// induction-hypothesis-only.
///
/// @param mb           The block owning the demand map, the goals and the
///                     statements.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @param arena        The per-slot page-tier scratch arena for the record
///                     reads and the head copies; the bound texts ride the
///                     slot's string-tier scratch arena.
/// @return `true` iff the key exists and one of its records has a source
///         rule whose head, as spelled, is a goal of the block on the demand
///         scope's chain, or a source rule with an instance as above.
/// @invariant Pure read; mints nothing; heap-free (stack arrays and the
///            slot's scratch arenas, every use inside a `ScratchScope`).
/// @see inductionHypothesisDemandedAt,
///      goalRuleDemanded,
///      IntegrationProcessor::bindRuleHeadToTarget,
///      RejectedSourceReplay::buildGatedOrCaseInstances,
///      RejectedSourceReplay::buildDemandedOrCaseInstances,
///      RejectedSourceReplay::buildWaitingInstances,
///      RejectedSourceReplay::revisitRejectedOrdis2.
static bool goalRuleDemandedAt(const Memory& mb, StrSpan groundText, StrSpan validityName,
    ScratchArena& arena);

/// @brief Find an existing execution of a case at exactly the requested scope.
///
/// @details Compare assumptions using only the parent's visible equalities.
/// Live executions include queued seeds. Completed executions qualify only
/// when saved results cover the still-unknown goals on the common parent chain.
/// Ties use decoded scope order. Wiped parents and retiring live cases cannot
/// supply work; a completed case may survive its own runtime wipe.
/// @param body Resident owning block.
/// @param parent Minted common parent scope.
/// @param assumption Unwrapped case expression.
/// @param completed Select completed cases instead of live executions.
/// @return Matching case scope, or zero for a defined cache miss.
/// @invariant No sibling or child equality can identify two cases.
/// @see freezeResolvedOrBranches, reuseOrCase.
NameId commonOrCaseAt(Memory& body, NameId parent,
    StrSpan assumption, bool completed);

/// @brief Collect exactly the parent equalities that identify two case assumptions.
///
/// @details A differing argument contributes the directed equality from the
/// destination argument to the source argument, together with that pair's
/// recorded derivation levels. Equal argument positions contribute nothing.
/// Repeated pairs are deduplicated. All evidence comes from the common parent's
/// complete class view; no history is read and no interner is minted.
/// @param body Resident owning block.
/// @param source Source case scope.
/// @param target Destination case at the same parent, with an equal assumption.
/// @param arena String arena retaining output equality text for the caller.
/// @param equalities Caller output buffer for directed equality expressions.
/// @param capacity Number of entries available in the output buffer.
/// @param levels Caller level buffer, ascending and unique, with capacity 256.
/// @param levelCount Current level count, extended by only the used equalities.
/// @return Number of directed equalities; zero for identical assumptions.
/// @invariant Unchanged arguments never add premise credit.
/// @see commonOrCaseAt, copySharedOrCaseHistory, reuseOrCase.
int32_t collectSharedOrCaseEqualities(Memory& body, NameId source,
    NameId target, ScratchArena& arena, StrSpan* equalities, int32_t capacity,
    int* levels, int32_t& levelCount);

/// @brief Write a cohort's own proof history for a reused case derivation.
///
/// @details Copy the completed source's scoped history with one structural
/// prefix substitution. Parent evidence remains at its original scope. Replace
/// the source case assumption by the destination cohort's own OR source and,
/// for parent-equal assumptions, an explicit equality bridge. This function
/// writes documentation only; no inference or scheduling reads its results.
/// @param body Resident block containing both named cases.
/// @param source Completed case scope.
/// @param target Destination cohort's case scope, at the same parent.
/// @return Nothing.
/// @invariant Every exported case retains the existing verifier contract.
/// @see reuseOrCase, ProofHistory::findEqualityCiteScope.
void copySharedOrCaseHistory(Memory& body, NameId source, NameId target);

/// @brief Reuse a completed case without creating a second runtime subtree.
///
/// @details Save the destination's goal contributions and derivation levels,
/// including the parent equalities identifying the case. The destination
/// cohort adds its own OR-source levels only at convergence.
/// Equality-supported goals retain their actual fact and equality evidence.
/// Each contribution enters ordinary cohort convergence; the destination is
/// frozen before booking so it can never become a live inference branch.
/// @param body Resident owning block.
/// @param source Completed execution at the common parent.
/// @param target Newly named destination case at that same parent.
/// @return Nothing.
/// @invariant Reuse never imports a sibling assumption or reads history to prove a goal.
/// @see copySharedOrCaseHistory, commonOrCaseAt, ordisMerge.
void reuseOrCase(Memory& body, NameId source, NameId target);

public:
/// @brief End-of-burst release drain of the sequenced
        ///        or-disintegration cohorts — mint the next pending branch of
        ///        every cohort whose live branch resolved this burst.
        ///
        /// @details
        /// Consumes `Memory::pendingOrReleases` (staged by the cohort
        /// bootstrap in `disintegrateExprCore2` — the INITIAL release, since
        /// the bootstrap itself may not touch the mail channel being
        /// drained around it; by `ordisMerge`'s goal probe when a
        /// branch-scope deposit matches a `toBeProved` goal on the branch's
        /// parent chain; and by `drainDeadOrBranches` when a live branch
        /// retires refuted). Per staged cohort, in decoded cohort-identity
        /// order (parent bytes, then signature bytes — I-84):
        ///
        /// 1. **Defined skips.** No `orDisjunctCount` row (the cohort retired
        ///    wholesale — a stale staging), no `orPendingBranches` row
        ///    (nothing left to release), or the cohort's parent scope sits in
        ///    `intValidityNamesToFilter` (a retired region — the queue is
        ///    left untouched).
        /// 2. **Wait or reuse.** An unfired induction ancestor parks the
        ///    release, except for a cohort in `LbMemory::hypothesisOrCohorts`
        ///    (opened by the induction hypothesis's missing expression,
        ///    D-575), whose cases release beneath it.
        ///    Any live same-parent case contained in the remaining
        ///    cohort blocks the whole cohort, irrespective of rank. Completed
        ///    shared cases contribute their saved results and own scoped proof.
        /// 3. **Rank.** The pending disjuncts are re-ranked by
        ///    `pickTopOrDisjunct` over their clean forms plus the LB's anchor
        ///    arguments (`collectAnchorArgs`) — the release order is a pure
        ///    function of the remaining set, never stored.
        /// 4. **Release.** The top-ranked disjunct's branch scope name
        ///    `<parent>_boundary_ordis_<orSig>_(<disjunct>)` is built on the
        ///    string tier; the seed statement plus its `or disintegration`
        ///    origin ride `sameIterationInternalMail` (the `ordisMerge`
        ///    promotion channel) as a level-free hypothetical assumption;
        ///    `orPendingLevels` supplies this cohort's source levels at convergence, so the next absorb runs the seed through
        ///    the full kernel pipeline — a compound disjunct decomposes there
        ///    like any deposited statement.
        /// 5. **Queue update.** The released disjunct leaves
        ///    `orPendingBranches` (erase + reinsert through the canonical
        ///    doors); `orPendingLevels` stays until the cohort retires.
        ///    One release or reuse per staged cohort per burst.
        ///
        /// Runs in `standardProcessing` between `drainDeadOrBranches` (so a
        /// refuted live branch releases its successor in the same burst) and
        /// the `pendingWipeScopes` drain. Heap-free (Rule 28): the cohort
        /// snapshot rides the gen-scratch tier, the branch-validity strings
        /// the string tier, both reclaimed at exit.
        ///
        /// @param memoryBlock The LB whose release inbox is drained (its
        ///                    containers are resident — the drain runs inside
        ///                    the LB's own burst).
        /// @invariant A block without explicit goals or active contradiction
        ///            work releases nothing; its staging drops.
        /// @invariant At most one branch is released per cohort per burst;
        ///            the staged-cohort processing order and the released
        ///            disjunct are pure functions of container content.
        /// @see Memory::pendingOrReleases, Memory::orPendingBranches,
        ///      Memory::orPendingLevels, pickTopOrDisjunct,
        ///      collectAnchorArgs, ordisMerge, drainDeadOrBranches.
void drainPendingOrReleases(Memory& memoryBlock);

public:
/// @brief Join the table facts of one scope that share a variable into
///        one table, before any of them releases a case.
///
/// @details
/// Runs at the head of `drainPendingOrReleases`, over the staged cohorts.
/// A cohort is a candidate when its source is a finite table fact
/// (`CompiledDefinitionRegistry::isFiniteTable`), every one of its cases is
/// still pending, and its parent scope is neither filtered nor closing.
/// Candidates of one parent scope belong to one group when they share an
/// argument that is not an anchor argument of the block. For every group of
/// two or more tables:
///
/// 1. **Key.** The group's tables in text order, their arguments numbered by
///    first appearance, and the numbers of the anchor arguments
///    (`CompiledDefinitionRegistry::tableJoin`).
/// 2. **No entry.** The key is requested from the next barrier
///    (`CompiledDefinitionRegistry::requestTableJoin`) and the group's
///    cohorts are staged again without a release.
/// 3. **Entry "no join".** Nothing happens: the cohorts release their cases
///    in the drain as before.
/// 4. **A needed inequality is unknown.** The entry's needed pairs are anchor
///    arguments; while the inequality of one pair is not known at the parent
///    scope or above, the group's cohorts are staged again without a release.
/// 5. **Join.** The joined table (the entry's compact with the group's
///    arguments for the placeholders) is deposited at the parent scope
///    through `sameIterationInternalMail` with the unconditional case-split
///    signal and the union of the levels of its dependencies; with history
///    its `table join` row cites the group's tables and the needed
///    inequalities, each at the scope closest to main that knows it. The
///    group's cohorts lose their pending cases and level rows and keep
///    their count rows, so a later deposit of a source table opens no new
///    cohort and none of them ever releases a case.
/// 6. **The join is one of the group's tables.** When the joined table of 5
///    is, text for text, the signature of one of the group's own tables
///    (checked before the deposit), that table is the join: nothing is
///    deposited and no history row is
///    written (the table is already a statement, and a known statement
///    opens no cohort). That table keeps its pending cases, its level rows
///    and its entry in @p cids, so it releases its case in this drain; the
///    other tables of the group lose their pending cases and level rows and
///    keep their count rows, as in 5. At the next drain the kept table has
///    no candidate left in its group, so it is not joined again
///    (D-923).
///
/// A handled cohort's entry in @p cids is set to 0, except the entry of a
/// table that is its group's join; the drain skips the zero entries
/// (D-807).
///
/// @param body    The block whose release inbox is drained.
/// @param cids    The staged cohort ids in drain order; handled entries
///                become 0, except the entry of a table that is its group's
///                join.
/// @param stagedN Number of staged cohorts.
/// @param sArena  The drain's string scratch arena.
/// @return The number of joined tables deposited (a group whose join is one
///         of its own tables deposits none).
/// @invariant Heap-free; at most `kMaxTableJoinCandidates` table cohorts are
///            considered per drain, further ones release as before; a
///            group's key fits `kMaxTableJoinKeyBytes` and its arguments
///            `kMaxTableJoinArguments` (asserted).
/// @see drainPendingOrReleases, StructuralCompiler::buildTableJoin.
int32_t joinTableCohorts(Memory& body, int32_t* cids, int32_t stagedN, ScratchArena& sArena);

/// @brief The most table cohorts one release drain considers for joins.
static constexpr int32_t kMaxTableJoinCandidates = 32;
/// @brief The most distinct arguments one group of tables may have.
static constexpr int32_t kMaxTableJoinArguments = 64;

// Turn optimizations OFF for just this section
//#pragma optimize("", off)


/// @brief Queue every sibling branch of one proved OR-integration cohort for
///        radical subtree cleanup.
///
/// @details
/// Selects only validity scopes that classify as OR integration, carry the
/// exact outer signature @p orExprSig, and have @p parentValidityId as their
/// direct NameMap parent. The victims are synchronously filtered for the rest
/// of the current burst and queued for the end-of-burst `Memory::wipeSubtree`
/// drain. Because parent validity participates in selection, equal OR
/// signatures at another stack position remain live.
///
/// The scan stores ids on the request-generation scratch page tier and mints
/// no NameMap entries, preserving the caller-owned signature span and every
/// classify-view slice throughout both loops.
///
/// @param orExprSig Outer compiled OR signature shared by the cohort.
/// @param parentValidityId Exact direct parent of the proving goal scope.
/// @param mb Owning logic-block memory.
/// @return Nothing.
/// @invariant Every queued victim is a direct child of
///            @p parentValidityId and belongs to @p orExprSig.
/// @see Memory::wipeSubtree, ScopeSyntax::classifyOrScopeView.
void cleanUpOrIntegrationBranches(StrSpan orExprSig,
            NameId parentValidityId,
            Memory& memoryBlock);

public:
/// @brief Open or park one case-split leaf cohort.
/// @details Ordered flattened leaves share one parent-scope identity.
/// Proof work, depth, demand, and disintegration permission control cases;
/// an OR with a disjunct that already holds at the scope (`orDisjunctTrueAt`)
/// neither opens a case split nor parks (D-438). The depth is the number of
/// `_ordis_` case scopes on the scope's ancestry; `_orint_` branches do not
/// count (D-458). A source is a positive category-or
/// entity, or a negated conjunction deposited as an integration premise,
/// whose leaves are its complemented conjuncts and which always carries
/// route-(b) permission (D-460). A cohort opened through a demand whose
/// source is an induction hypothesis rule (`inductionHypothesisDemanded`) is
/// recorded in `LbMemory::hypothesisOrCohorts`: its cases are exempt from the
/// I-328 release block below an unsettled induction scope
/// (D-575). A free disjunction also opens through route (c) when a matched
/// demand satisfies `goalRuleDemanded`, without marking
/// `LbMemory::hypothesisOrCohorts`
/// (D-1224).
/// Exclusion is handled separately by finalized source registration and
/// the on-demand evaluator; this consumer installs no exclusion rules.
/// @param expr Deposited OR expression for history.
/// @param entSignature Instantiated source signature with u-prefixed
///        arguments: an OR compact, or the negated conjunction.
/// @param orLeaves Ordered disjunct spans at their true polarity.
/// @param orLeafN Number of flattened disjuncts.
/// @param currentStatement Collected OR key.
/// @param memoryBlock Owning block.
/// @param collected Disintegration product sink.
/// @param validityName Parent scope.
/// @param trackHistoryLocal History permission.
/// @param allowOrDisintegration Unconditional case-opening signal.
/// @param orSeedLevels Ordered seed levels.
/// @param orSeedLevelCount Number of seed levels.
/// @param allowOrProbe Real-deposit demand-probe permission.
/// @param negatedConjunction The source is a negated conjunction integration
///        premise; false for a category-or entity.
/// @param forcedAssumptions The OR came from a conjecture premise (in place or
///        on a flag-6 arrival) or a fired induction hypothesis (`recursionHead`):
///        a freshly opened cohort is recorded in `LbMemory::forcedOrCohorts`, so
///        each released case is disintegrated with `force_` witnesses (D-527).
/// @param sArena Caller string scratch.
/// @param instructions Caller instruction context.
/// @param iteration Caller witness iteration.
/// @param newVarMap Caller witness map.
/// @param parentWitness Caller parent witness.
/// @param witnessMeta Caller witness metadata.
/// @param experimentLeaf The leaf a twin block's case experiment releases
///        first (`twinExperimentLeaf`), or -1. A freshly opened cohort then
///        starts with that leaf. A zero block's cohort is recorded in
///        `LbMemory::experimentOrCohorts`, so `drainPendingOrReleases`
///        releases that one case only; the weak step block's cohort is
///        recorded as `Memory::twinCohortId` and follows the ordinary order
///        (D-588). The caller passes
///        route-(b) permission with it.
/// @return Void.
/// @invariant Only category-or entities and route-(b) negated conjunction
///            premises enter this consumer; all writes are block-local.
/// @see registerOrImplicationSource, evaluateOrImplication, flattenOrLeaves.
void consumeOrLeavesCohort(StrSpan expr,
            StrSpan entSignature,
            const StrSpan* orLeaves, int32_t orLeafN,
            StrSpan currentStatement,
            Memory& memoryBlock,
            CollectedArena& collected,
            StrSpan validityName,
            bool trackHistoryLocal,
            bool allowOrDisintegration,
            const int* orSeedLevels, int32_t orSeedLevelCount,
            bool allowOrProbe,
            bool negatedConjunction,
            bool forcedAssumptions,
            ScratchArena& sArena,
            WorkInstruction& instructions,
            int iteration,
            NewVarStore& newVarMap,
            StrSpan parentWitness,
            WitnessMetaStore* witnessMeta,
            int32_t experimentLeaf = -1);

/// @brief The leaf a twin block's case experiment releases first from an
///        OR, or -1 (D-588).
///
/// @details
/// A block armed for a case experiment (`Memory::twinExperiment`) opens the
/// zero-or-successor OR of its twin partner l at `main`: an OR of exactly two
/// leaves, the positive equality of l and the anchor's zero
/// (`Memory::twinZeroId`, either order), and a positive existence whose
/// compiled body holds `in2[w, l, s]` for its witness w and the anchor's
/// successor s (`Memory::twinSuccessorId`); FTA's `or1`, `inSequence[N,l,s]`
/// or `l = 0`. Both armed kinds release the existence leaf first: the weak
/// step block follows it with the zero leaf in the ordinary order, a zero
/// block releases nothing else. Any other OR, scope or block gives -1.
///
/// @param mb           The block whose OR is deposited.
/// @param orLeaves     The OR's flattened leaves, true polarity, `u_` form.
/// @param orLeafN      Number of leaves.
/// @param validityName The OR's scope.
/// @param sArena       String scratch for the cleaned and instantiated texts.
/// @return The index of the leaf to release, or -1.
/// @invariant Mints nothing; reads the compiled configuration and the block's
///            NameMap only.
/// @see consumeOrLeavesCohort, drainPendingOrReleases,
///      AdmissionMemory::updateAdmissionMap (arms the step block).
int32_t twinExperimentLeaf(const Memory& mb, const StrSpan* orLeaves, int32_t orLeafN,
            StrSpan validityName, ScratchArena& sArena) const;

/// @brief Whether every permanent witness named in @p expression is visible at
///        @p targetScope (`I-422`).
///
/// @details Scans @p expression linearly on identifier delimiters `(`, `)`, `[`,
/// `]`, `,`, `!`, `>`, `&` without allocating, stripping any leading `u_`
/// prefix and testing tokens classified as permanent witness names against
/// `Memory::witnessOriginScope` via non-minting `NameMap::lookup`. A witness
/// with a recorded introduction scope is visible at @p targetScope only when
/// that scope equals @p targetScope or is a strict ancestor of it; unrecorded
/// witnesses (introduced at `main` or ambient ancestors) remain visible
/// everywhere. Used by `CaseProcessor::ordisMerge` so facts naming witnesses
/// minted strictly inside an `_ordis_` branch never converge to the branch's
/// parent scope where those witnesses would be unbound.
/// @param memoryBlock Owning resident logic block.
/// @param expression  Candidate expression text to check.
/// @param targetScope Target scope `NameId` where visibility is required (non-zero, asserted).
/// @return `true` iff every permanent witness named in @p expression is visible at @p targetScope.
/// @invariant Pure, read-only, non-minting, zero heap or arena allocations.
/// @see DisintegrationProcessor::recordWitnessOriginScope, ordisMerge.
static bool expressionWitnessesVisibleAt(const Memory& memoryBlock, StrSpan expression,
            NameId targetScope);

/// @brief Strip leading negative sentinel levels from a sorted level run in place.
///
/// @details Shifts non-negative entries left while preserving their ascending
/// order. When @p keepNonDerivedFallback is `true` and no non-negative level
/// remains after stripping, writes the single non-derived sentinel `-1` at
/// index `0` and returns `1`.
///
/// @param levels                 Caller-owned sorted level buffer (non-null whenever @p levelCount > 0 or @p keepNonDerivedFallback is `true`).
/// @param levelCount             Number of valid entries currently in @p levels (non-negative, asserted).
/// @param keepNonDerivedFallback Whether an emptied run falls back to `{-1}`.
/// @return Resulting level count in @p levels.
/// @invariant Pure in-place shift; zero heap or arena allocation and zero recursion.
/// @see insertLevelSorted, drainDeadOrBranches, joinTableCohorts.
static GL_FORCEINLINE int32_t stripNegativeLevelsInPlace(
    int* levels, int32_t levelCount, bool keepNonDerivedFallback = false) {
    assert(levelCount >= 0 && "stripNegativeLevelsInPlace: levelCount must be non-negative");
    assert((levels != nullptr || (levelCount == 0 && !keepNonDerivedFallback))
        && "stripNegativeLevelsInPlace: levels buffer is required");
    int32_t nonDerivedIndex = 0;
    while (nonDerivedIndex < levelCount && levels[nonDerivedIndex] < 0) ++nonDerivedIndex;
    if (nonDerivedIndex > 0) {
        for (int32_t index = nonDerivedIndex; index < levelCount; ++index)
            levels[index - nonDerivedIndex] = levels[index];
        levelCount -= nonDerivedIndex;
    }
    if (keepNonDerivedFallback && levelCount == 0) {
        levels[0] = -1;
        levelCount = 1;
    }
    return levelCount;
}
private:

/// @brief Per-node dispatch result for `walkAndConjunctionTree`.
///
/// @details Directs the iterative conjunction walker to accept a node as
/// settled (`Done`), expand its compiled `EntityCategory::And` definition
/// (`Descend`), or terminate the walk with `false` (`Abort`).
///
/// @see AndConjunctionFrame, walkAndConjunctionTree.
enum class ConjunctionNodeAction { Done, Descend, Abort };

/// @brief Explicit stack frame for iterative `EntityCategory::And` expansion.
///
/// @details Stores one compiled conjunction definition, its positional formal-
/// to-actual substitution table (left uninitialized until `initializeFrame` populates
/// `0..count-1` to avoid wasted zero-filling ahead of early exits), current
/// element cursor, and string-arena rewind mark.
///
/// @see walkAndConjunctionTree.
struct AndConjunctionFrame {
    const StaticLogicalEntity* definition;
    StrReplacement substitution[ExecutionParameters::MAX_ARITY];
    int32_t count;
    int32_t elementIndex;
    ArenaOffset childMark;
};

/// @brief Unwrap a parenthesized `(disjunct)` payload span into its inner disjunct text.
///
/// @details Asserts that @p wrappedDisjunct starts with `'('`, ends with `')'`,
/// and has length at least `2`, then returns the interior slice without
/// copying or allocating.
///
/// @param wrappedDisjunct Parenthesized OR case payload span.
/// @return Borrowed interior `StrSpan` excluding the outer parentheses.
/// @invariant Zero allocation; non-minting; loud assertion on malformed payload.
/// @see liveOrCaseCohort, drainPendingOrReleases, retireSatisfiedOrCohorts.
static GL_FORCEINLINE StrSpan unwrapOrDisjunctSpan(StrSpan wrappedDisjunct) {
    assert(wrappedDisjunct.len >= 2 && wrappedDisjunct.ptr[0] == '('
        && wrappedDisjunct.ptr[wrappedDisjunct.len - 1] == ')'
        && "unwrapOrDisjunctSpan: payload must be a wrapped (disjunct)");
    return StrSpan(wrappedDisjunct.ptr + 1, wrappedDisjunct.len - 2);
}

/// @brief Whether @p scopeId itself is filtered or any ancestor is queued for wiping.
///
/// @details Preserves the exact self-filter plus ancestor pending-wipe contract
/// used by `joinTableCohorts` and `drainPendingOrReleases`, distinct from
/// `gl::scopeClosedOrQueued` which checks both sets on every ancestor.
///
/// @param memoryBlock Owning resident logic block.
/// @param scopeId     Target parent validity identifier.
/// @return `true` iff @p scopeId is in `intValidityNamesToFilter` or an ancestor is in `pendingWipeScopes`.
/// @invariant Pure read; zero allocation and zero minting.
/// @see gl::scopeClosedOrQueued, joinTableCohorts, drainPendingOrReleases.
static GL_FORCEINLINE bool isScopeFilteredOrPendingWipeAncestor(
    const Memory& memoryBlock, NameId scopeId) {
    if (memoryBlock.intValidityNamesToFilter.lookup(scopeId) != 0) return true;
    for (NameId ancestorId = scopeId; ancestorId != 0;
         ancestorId = memoryBlock.nameMap.parentOf(ancestorId)) {
        if (memoryBlock.pendingWipeScopes.lookup(ancestorId) != 0) return true;
    }
    return false;
}

/// @brief Whether @p cohortId belongs to a base-case experiment or weak-step twin cohort.
///
/// @details Twin experiment cohorts release their designated starter case for
/// twin demand resolution and must be skipped by satisfaction and subsumption
/// retirement sweeps.
///
/// @param memoryBlock Owning resident logic block.
/// @param cohortId    Interned OR cohort identifier.
/// @return `true` iff @p cohortId appears in `experimentOrCohorts` or matches a non-zero `twinCohortId`.
/// @invariant Pure read; zero allocation and zero minting.
/// @see retireSatisfiedOrCohorts, retireHeldOrCohorts.
static GL_FORCEINLINE bool isExperimentOrTwinCohort(
    const Memory& memoryBlock, int32_t cohortId) {
    return memoryBlock.lbMemory.experimentOrCohorts.lookup(cohortId) != 0
        || (memoryBlock.twinCohortId != 0 && cohortId == memoryBlock.twinCohortId);
}

/// @brief Whether @p scopeId is a bare `_orint_` integration case scope.
///
/// @details Classifies @p scopeId via `ScopeSyntax::classifyOrScopeView` and
/// checks both `OrScopeKind::Integration` and that the trailing scope segment
/// starts with `"orint_"`, excluding goal-qualified `<goal>_subproof_orint_`
/// scopes.
///
/// @param nameMap      Owning block name map (non-minting read).
/// @param scopeId      Candidate validity scope identifier.
/// @param signatureOut Receives the OR signature slice on match.
/// @param wrappedOut   Receives the wrapped disjunct slice on match.
/// @return `true` iff @p scopeId is a bare OR-integration case scope.
/// @invariant Non-minting, zero heap or arena allocation.
/// @see retireDuplicateOrIntegrationFamilies, retireRefutedOrIntegrationCases.
static GL_FORCEINLINE bool isBareOrIntegrationScope(
    const NameMap& nameMap, NameId scopeId, StrSpan& signatureOut, StrSpan& wrappedOut) {
    return ScopeSyntax::classifyOrScopeView(nameMap, scopeId, signatureOut, wrappedOut)
            == OrScopeKind::Integration
        && startsWithSpan(nameMap.decodeSubView(nameMap.stackBack(scopeId)), "orint_", 6);
}

/// @brief Format `<parentScopeText>_boundary_ordis_<orSignatureText>_` on @p stringArena.
///
/// @details Allocates the exact prefix length once and copies the parent scope,
/// `"_boundary_ordis_"`, signature, and trailing underscore sequentially so
/// callers can append multiple wrapped disjuncts without rebuilding the prefix.
///
/// @param stringArena     String-tier scratch arena owning the returned buffer.
/// @param parentScopeText Parent scope text span.
/// @param orSignatureText OR signature text span.
/// @return Borrowed `StrSpan` pointing into @p stringArena.
/// @invariant Zero heap allocation; exact byte-length assertion.
/// @see formatOrdisBranchValidityScratch, formatFullOrdisBranchValidityScratch, ordisMerge.
static GL_FORCEINLINE StrSpan formatOrdisBranchPrefixScratch(
    ScratchArena& stringArena, StrSpan parentScopeText, StrSpan orSignatureText) {
    const StrSpan boundaryOrdis("_boundary_ordis_", 16);
    const int32_t prefixLength =
        parentScopeText.len + boundaryOrdis.len + orSignatureText.len + 1;
    char* prefixBuffer = stringArena.allocBytes(prefixLength);
    int32_t writeOffset = 0;
    std::memcpy(prefixBuffer + writeOffset, parentScopeText.ptr,
        static_cast<std::size_t>(parentScopeText.len));
    writeOffset += parentScopeText.len;
    std::memcpy(prefixBuffer + writeOffset, boundaryOrdis.ptr,
        static_cast<std::size_t>(boundaryOrdis.len));
    writeOffset += boundaryOrdis.len;
    std::memcpy(prefixBuffer + writeOffset, orSignatureText.ptr,
        static_cast<std::size_t>(orSignatureText.len));
    writeOffset += orSignatureText.len;
    prefixBuffer[writeOffset++] = '_';
    assert(writeOffset == prefixLength
        && "formatOrdisBranchPrefixScratch: prefix length mismatch");
    return StrSpan(prefixBuffer, prefixLength);
}

/// @brief Concatenate a prebuilt `_boundary_ordis_` prefix with a wrapped disjunct payload.
///
/// @details Allocates `branchPrefix.len + wrappedDisjunct.len` bytes on
/// @p stringArena and copies both slices verbatim.
///
/// @param stringArena     String-tier scratch arena owning the returned buffer.
/// @param branchPrefix    Prefix produced by `formatOrdisBranchPrefixScratch`.
/// @param wrappedDisjunct Wrapped disjunct payload span `(<disjunct>)`.
/// @return Borrowed `StrSpan` pointing into @p stringArena.
/// @invariant Zero heap allocation; lifetime matches caller's `ScratchScope`.
/// @see formatOrdisBranchPrefixScratch, ordisMerge.
static GL_FORCEINLINE StrSpan formatOrdisBranchValidityScratch(
    ScratchArena& stringArena, StrSpan branchPrefix, StrSpan wrappedDisjunct) {
    const int32_t validityLength = branchPrefix.len + wrappedDisjunct.len;
    char* validityBuffer = stringArena.allocBytes(validityLength);
    std::memcpy(validityBuffer, branchPrefix.ptr,
        static_cast<std::size_t>(branchPrefix.len));
    std::memcpy(validityBuffer + branchPrefix.len, wrappedDisjunct.ptr,
        static_cast<std::size_t>(wrappedDisjunct.len));
    return StrSpan(validityBuffer, validityLength);
}

/// @brief Format `<parentScopeText>_boundary_ordis_<orSignatureText>_<wrappedDisjunct>` in one allocation.
///
/// @details Single-allocation companion to `formatOrdisBranchPrefixScratch` for
/// call sites that construct a single branch scope validity string.
///
/// @param stringArena     String-tier scratch arena owning the returned buffer.
/// @param parentScopeText Parent scope text span.
/// @param orSignatureText OR signature text span.
/// @param wrappedDisjunct Wrapped disjunct payload span `(<disjunct>)`.
/// @return Borrowed `StrSpan` pointing into @p stringArena.
/// @invariant Zero heap allocation; exact byte-length assertion.
/// @see formatOrdisBranchPrefixScratch, drainDeadOrBranches, drainPendingOrReleases.
static GL_FORCEINLINE StrSpan formatFullOrdisBranchValidityScratch(
    ScratchArena& stringArena, StrSpan parentScopeText,
    StrSpan orSignatureText, StrSpan wrappedDisjunct) {
    const StrSpan boundaryOrdis("_boundary_ordis_", 16);
    const int32_t validityLength = parentScopeText.len + boundaryOrdis.len
        + orSignatureText.len + 1 + wrappedDisjunct.len;
    char* validityBuffer = stringArena.allocBytes(validityLength);
    int32_t writeOffset = 0;
    std::memcpy(validityBuffer + writeOffset, parentScopeText.ptr,
        static_cast<std::size_t>(parentScopeText.len));
    writeOffset += parentScopeText.len;
    std::memcpy(validityBuffer + writeOffset, boundaryOrdis.ptr,
        static_cast<std::size_t>(boundaryOrdis.len));
    writeOffset += boundaryOrdis.len;
    std::memcpy(validityBuffer + writeOffset, orSignatureText.ptr,
        static_cast<std::size_t>(orSignatureText.len));
    writeOffset += orSignatureText.len;
    validityBuffer[writeOffset++] = '_';
    std::memcpy(validityBuffer + writeOffset, wrappedDisjunct.ptr,
        static_cast<std::size_t>(wrappedDisjunct.len));
    writeOffset += wrappedDisjunct.len;
    assert(writeOffset == validityLength
        && "formatFullOrdisBranchValidityScratch: validity length mismatch");
    return StrSpan(validityBuffer, validityLength);
}

/// @brief Format a positive `(=[left,right])` or negated `!(=[left,right])` equality on @p stringArena.
///
/// @details Allocates the exact formatted byte count on @p stringArena and
/// writes the canonical binary equality or inequality text without touching the
/// heap or any interner.
///
/// @param stringArena  String-tier scratch arena owning the returned buffer.
/// @param leftOperand  Left operand text span.
/// @param rightOperand Right operand text span.
/// @param negated      `true` for `!(=[left,right])`, `false` for `(=[left,right])`.
/// @return Borrowed `StrSpan` pointing into @p stringArena.
/// @invariant Zero heap allocation; exact byte-length assertion.
/// @see drainDeadOrBranches, collectSharedOrCaseEqualities, joinTableCohorts.
static GL_FORCEINLINE StrSpan formatBinaryEqualityScratch(
    ScratchArena& stringArena, StrSpan leftOperand, StrSpan rightOperand, bool negated) {
    const int32_t prefixLength = negated ? 4 : 3;
    const int32_t totalLength = prefixLength + leftOperand.len + 1 + rightOperand.len + 2;
    char* outputBuffer = stringArena.allocBytes(totalLength);
    int32_t writeOffset = 0;
    std::memcpy(outputBuffer + writeOffset, negated ? "!(=[" : "(=[",
        static_cast<std::size_t>(prefixLength));
    writeOffset += prefixLength;
    std::memcpy(outputBuffer + writeOffset, leftOperand.ptr,
        static_cast<std::size_t>(leftOperand.len));
    writeOffset += leftOperand.len;
    outputBuffer[writeOffset++] = ',';
    std::memcpy(outputBuffer + writeOffset, rightOperand.ptr,
        static_cast<std::size_t>(rightOperand.len));
    writeOffset += rightOperand.len;
    outputBuffer[writeOffset++] = ']';
    outputBuffer[writeOffset++] = ')';
    assert(writeOffset == totalLength
        && "formatBinaryEqualityScratch: formatted length mismatch");
    return StrSpan(outputBuffer, totalLength);
}

/// @brief Merge recorded non-negative derivation levels for one equivalent member pair into @p levels.
///
/// @details Scans the canonical equivalence-class bucket @p classBucketId
/// inside per-record `ScratchScope` frames on @p generalArena, locates the
/// single class containing both @p fromMemberId and @p toMemberId, inserts each
/// non-negative level via `insertLevelSorted` (capacity `256`), and asserts
/// that the class was found.
///
/// @param memoryBlock   Owning resident logic block holding `canonicalEquivalenceClassesMap`.
/// @param classBucketId Non-zero bucket row returned by `canonicalEquivalenceClassesMap.lookup`.
/// @param fromMemberId  Source member `NameId`.
/// @param toMemberId    Target member `NameId`.
/// @param generalArena  General-tier scratch arena for transient record peeks.
/// @param levels        Caller-owned ascending level buffer (capacity `256`).
/// @param levelCount    Current level count updated in place.
/// @return Nothing.
/// @invariant Non-minting, zero heap allocation; loud assertion when the pair shares no class.
/// @see drainDeadOrBranches, collectSharedOrCaseEqualities.
static GL_FORCEINLINE void mergePairClassLevels(
    const Memory& memoryBlock, int32_t classBucketId, NameId fromMemberId,
    NameId toMemberId, ScratchArena& generalArena, int* levels, int32_t& levelCount) {
    assert(classBucketId != 0 && "mergePairClassLevels: class bucket must exist");
    const int32_t classCount = memoryBlock.canonicalEquivalenceClassesMap.runLen(classBucketId);
    bool foundClass = false;
    for (int32_t classIndex = 0; classIndex < classCount && !foundClass; ++classIndex) {
        ScratchScope recordScope(generalArena);
        int32_t recordLength = 0;
        const char* recordBytes = memoryBlock.canonicalEquivalenceClassesMap.peekRecordBytes(
            classBucketId, classIndex, recordLength, generalArena);
        const EquivalenceClassView classView{ recordBytes, recordLength };
        bool hasFromMember = false;
        bool hasToMember = false;
        for (int32_t memberIndex = 0; memberIndex < classView.memberCount(); ++memberIndex) {
            const NameId memberId = classView.memberId(memberIndex);
            hasFromMember = hasFromMember || memberId == fromMemberId;
            hasToMember = hasToMember || memberId == toMemberId;
        }
        if (!hasFromMember || !hasToMember) continue;
        classView.forEachLevel(packEqPairKey(fromMemberId, toMemberId), [&](int levelValue) {
            if (levelValue >= 0) levelCount = insertLevelSorted(levels, levelCount, levelValue, 256);
        });
        foundClass = true;
    }
    assert(foundClass && "mergePairClassLevels: differing argument pair not in one class");
}

/// @brief Deterministic cohort survival ordering (statement count descending, then signature ascending).
///
/// @details Compares two competing OR cohorts or families sharing one parent
/// scope: higher statement count wins, breaking ties by byte-lexicographically
/// smaller signature (`compareSpans`).
///
/// @param leftStatements  Statement count beneath the left cohort or family.
/// @param leftSignature   OR signature span of the left cohort or family.
/// @param rightStatements Statement count beneath the right cohort or family.
/// @param rightSignature  OR signature span of the right cohort or family.
/// @return `true` iff the left candidate ranks ahead of the right candidate.
/// @invariant Pure read; deterministic (`I-84`); zero allocation.
/// @see retireDuplicateOrCohorts, retireHeldOrCohorts.
static GL_FORCEINLINE bool ranksBeforeOrCohort(
    int32_t leftStatements, StrSpan leftSignature,
    int32_t rightStatements, StrSpan rightSignature) {
    if (leftStatements != rightStatements) return leftStatements > rightStatements;
    return compareSpans(leftSignature, rightSignature) < 0;
}

/// @brief Active origin-history retention cap for the current run mode.
///
/// @details Returns `compressor_max_origins_per_expr` under compressor mode and
/// `max_origin_per_expr` otherwise.
///
/// @return Positive maximum origins retained per expression key.
/// @invariant Pure read; zero allocation.
/// @see drainDeadOrBranches, copySharedOrCaseHistory, joinTableCohorts, ordisMerge.
GL_FORCEINLINE int maxOriginsCap() const {
    return parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr
        : parameters.max_origin_per_expr;
}

/// @brief Stage an OR cohort for sequenced release when @p expressionId matches an open chain goal.
///
/// @details Checks that @p cohortId still has pending branches and is not
/// already staged, then (when @p expressionId is non-zero) probes
/// `intToBeProved` at `StatementKnowledge::innermostGoalScope(memoryBlock, parentScopeId)`
/// and mints @p cohortId into `pendingOrReleases` on a hit.
///
/// @param memoryBlock   Owning resident logic block.
/// @param cohortId      Interned OR cohort identifier.
/// @param expressionId  Minted expression identifier (zero skips the probe).
/// @param parentScopeId Interned parent scope of the cohort.
/// @return Nothing.
/// @invariant Non-minting on `nameMap`; mutates only `pendingOrReleases`.
/// @see stageOrReleaseForRefusedDeposit, ordisMerge.
static GL_FORCEINLINE void probeCohortGoalRelease(
    Memory& memoryBlock, int32_t cohortId, NameId expressionId, NameId parentScopeId) {
    if (memoryBlock.orPendingBranches.lookup(cohortId) == 0
        || memoryBlock.pendingOrReleases.lookup(cohortId) != 0
        || expressionId == 0) {
        return;
    }
    const NameId goalScopeId = StatementKnowledge::innermostGoalScope(memoryBlock, parentScopeId);
    if (goalScopeId != 0 && memoryBlock.intToBeProved.lookup(
            packStatementKey(expressionId, goalScopeId)) != 0) {
        memoryBlock.pendingOrReleases.mint(cohortId);
    }
}

/// @brief Iteratively traverse an expression and any nested compiled `EntityCategory::And` definitions.
///
/// @details Evaluates @p onNode on @p rootExpression before touching either
/// worker scratch arena so non-conjunction fast paths pay zero arena setup
/// cost. On `ConjunctionNodeAction::Descend`, expands the definition iteratively
/// with an explicit arena-backed stack of `AndConjunctionFrame` entries,
/// rewinding string scratch on every settled or completed child frame and
/// asserting cyclic-definition depth and arity contracts identically to the
/// original `orDisjunctTrueAt` and `orDisjunctTier` loops.
///
/// @tparam OnNode Callable accepting `(StrSpan expression, const StaticLogicalEntity*& conjunctionOut)` and returning `ConjunctionNodeAction`.
/// @param rootExpression Root expression span in clean form.
/// @param baseDepth      Initial conjunction nesting depth (must be `< MAX_INSTRUCTION_ELEMENTS`).
/// @param onNode         Node classifier invoked on the root and each instantiated child element.
/// @return `true` iff every visited branch terminated with `ConjunctionNodeAction::Done`; `false` on `ConjunctionNodeAction::Abort`.
/// @invariant Zero heap allocation, zero recursion, uninitialized substitution array per frame.
/// @see orDisjunctTrueAt, orDisjunctTier.
template <class OnNode>
GL_FORCEINLINE bool walkAndConjunctionTree(
    StrSpan rootExpression, int32_t baseDepth, OnNode&& onNode) const {
    assert(baseDepth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
        && "walkAndConjunctionTree: cyclic conjunction definition");
    const StaticLogicalEntity* rootDefinition = nullptr;
    const ConjunctionNodeAction rootAction = onNode(rootExpression, rootDefinition);
    if (rootAction == ConjunctionNodeAction::Done) return true;
    if (rootAction == ConjunctionNodeAction::Abort) return false;
    assert(rootDefinition != nullptr && rootDefinition->category == EntityCategory::And
        && "walkAndConjunctionTree: Descend requires a compiled And definition");

    ScratchArena& stringArena = workerStringScratch();
    ScratchScope stringScope(stringArena);
    ScratchArena& frameArena = workerGenScratch();
    ScratchScope frameScope(frameArena);
    AndConjunctionFrame* frames = allocScratchArray<AndConjunctionFrame>(
        frameArena, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
    int32_t stackPointer = 0;

    const auto initializeFrame = [&](int32_t frameIndex, StrSpan currentExpression,
                                     const StaticLogicalEntity* definition) {
        assert(baseDepth + frameIndex < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "walkAndConjunctionTree: cyclic conjunction definition");
        AndConjunctionFrame& frame = frames[frameIndex];
        frame.definition = definition;
        StrSpan formalArguments[ExecutionParameters::MAX_ARITY];
        StrSpan actualArguments[ExecutionParameters::MAX_ARITY];
        frame.count = getArgsSpans(definition->signature,
            formalArguments, ExecutionParameters::MAX_ARITY);
        assert(frame.count == getArgsSpans(currentExpression,
            actualArguments, ExecutionParameters::MAX_ARITY)
            && "walkAndConjunctionTree: conjunction arity differs from its definition");
        for (int32_t argIndex = 0; argIndex < frame.count; ++argIndex) {
            frame.substitution[argIndex] = { formalArguments[argIndex], actualArguments[argIndex] };
        }
        assert(!definition->elements.empty()
            && "walkAndConjunctionTree: conjunction definition without elements");
        frame.elementIndex = 0;
        frame.childMark = stringArena.cursor();
    };

    initializeFrame(0, rootExpression, rootDefinition);
    while (stackPointer >= 0) {
        AndConjunctionFrame& frame = frames[stackPointer];
        const int32_t elementCount = frame.definition->elements.size();
        bool descended = false;
        while (frame.elementIndex < elementCount) {
            frame.childMark = stringArena.cursor();
            const ScratchString childText = replaceKeysScratch(stringArena,
                frame.definition->elements[frame.elementIndex++],
                frame.substitution, frame.count);
            const StrSpan childSpan(childText);
            assert(baseDepth + stackPointer + 1 < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "walkAndConjunctionTree: cyclic conjunction definition");
            const StaticLogicalEntity* childDefinition = nullptr;
            const ConjunctionNodeAction childAction = onNode(childSpan, childDefinition);
            if (childAction == ConjunctionNodeAction::Done) {
                stringArena.popTo(frame.childMark);
                continue;
            }
            if (childAction == ConjunctionNodeAction::Abort) return false;
            assert(childDefinition != nullptr && childDefinition->category == EntityCategory::And
                && "walkAndConjunctionTree: Descend requires a compiled And definition");
            ++stackPointer;
            initializeFrame(stackPointer, childSpan, childDefinition);
            descended = true;
            break;
        }
        if (!descended) {
            --stackPointer;
            if (stackPointer >= 0) stringArena.popTo(frames[stackPointer].childMark);
        }
    }
    return true;
}

AdmissionPolicy& admissionPolicy;
const ce::AnchorInfo& anchorInfo;
CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
CaseLedger& caseLedger;
EquivalenceQueries& equivalenceQueries;
ProofHistory& proofHistory;
};
}
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/proof_history.hpp"
namespace gl {

/// @brief Whether one OR disjunct already holds at a scope, so that a
        ///        case split on its OR could only reproduce that scope
        ///        (D-438).
        ///
        /// @details
        /// True when the disjunct is known at @p scopeId or an ancestor —
        /// literally, as a reflexive equality, or up to the complete classes
        /// of @p scopeId (`elementKnownAtOrAbove`) — or when it is a positive
        /// conjunction (an `and`-category compact, named or numbered) whose
        /// flattened elements all hold by the same test, e.g. the literally
        /// true `(and27[m,m,p,p])` of two reflexive equalities. A negated
        /// disjunct holds only through its own known row. The branch of a
        /// disjunct that already holds equals its parent scope, so
        /// convergence through that branch can only conclude what the parent
        /// scope already proves; `consumeOrLeavesCohort` therefore neither
        /// opens nor parks an OR with such a disjunct.
        ///
        /// @param clean   Clean (u_-stripped) disjunct text on caller-owned
        ///                storage.
        /// @param scopeId Minted scope of the OR statement.
        /// @param mb      Owning block, its classes and known-statement store.
        /// @param depth   Conjunction nesting depth of this call (0 at the
        ///                top; bounded by `MAX_INSTRUCTION_ELEMENTS`).
        /// @return True iff the disjunct holds at @p scopeId or an ancestor.
        /// @invariant Creates no proof row and mints nothing in the NameMap;
        ///            only `elementKnownAtOrAbove`'s arena-backed derived
        ///            comparison indexes are synchronized.
        /// @see elementKnownAtOrAbove, consumeOrLeavesCohort, orDisjunctTier.
inline bool CaseProcessor::orDisjunctTrueAt(StrSpan clean, NameId scopeId, Memory& mb,
                              int32_t depth) {
            return walkAndConjunctionTree(clean, depth,
                [&](StrSpan nodeExpression, const StaticLogicalEntity*& conjunctionOut) -> ConjunctionNodeAction {
                    if (equivalenceQueries.elementKnownAtOrAbove(nodeExpression, scopeId, mb))
                        return ConjunctionNodeAction::Done;
                    if (nodeExpression.len == 0 || nodeExpression.ptr[0] != '(')
                        return ConjunctionNodeAction::Abort;
                    conjunctionOut = this->definitions.staticImage().compiledEntity(
                        extractExpressionUniversalSpan(nodeExpression));
                    if (conjunctionOut == nullptr || conjunctionOut->category != EntityCategory::And)
                        return ConjunctionNodeAction::Abort;
                    return ConjunctionNodeAction::Descend;
                });
        }

/// @brief Whether a positive OR or ground implication statement is implied
///        by a disjunct that is already a known statement at its scope while
///        no rule of the block reads its compact as a premise
///        (D-771).
///
/// @details
/// The statement is an instance of an `or`-category compact or of an
/// `implication`-category compact. Its disjuncts are the OR's elements, or,
/// for an implication `E1 => ... => En-1 => head`, the negations of its
/// premises `E1 .. En-1` and its head. Each element is instantiated with the statement's arguments
/// (`replaceKeysScratch`, the substitution `orDisjunctTrueAt` applies to
/// conjunctions), a premise is negated (`DefinitionExpansion::negateScratch`),
/// and the disjuncts are checked in three cheap-to-expensive passes at
/// @p scopeId: literal lookup (and shared anchor facts when
/// `mb.readsSharedFacts` is set) before initializing canonical classes,
/// canonical-text literal lookup before touching the canonical template index,
/// and finally a single `ensureCanonicalTemplateIndex` plus
/// `matchingCanonicalTemplatesPrepared` across relevant disjuncts. An
/// implication whose elements carry a bound variable (an argument that is
/// not one of its signature's) is not ground and never implied.
///
/// Such a statement follows from that row. An OR opens no case split
/// (D-438). A rule that concludes the known disjunct (an OR's exclusion
/// implication, an implication's head by modus ponens, a refuted premise
/// by contraposition) writes a known statement again; one that concludes
/// anything else needs the negation of the known disjunct, which then meets
/// its row as a literal contradiction. When the block's rule premise index
/// holds no positive premise of the compact (`usedAsPremiseCore`), no rule
/// reads the statement either. The deposit door then does not admit it.
///
/// A disjunct that is true without being a row does not count: a positive
/// conjunction whose elements are rows, or a reflexive equality. Its
/// negation may already be known, and then the statement's own rule is the
/// step that writes the disjunct down, so that the two meet as a
/// contradiction (the reductio of `x, y in N, not x<y, not x=y => y<x`
/// needs `(or17[m,n,N,+])` to write `n<m`, a strict order whose elements
/// `n<=m` and `n!=m` are rows).
///
/// @param expr    Deposited expression text (clean, canonical MPL).
/// @param scopeId Minted scope of the deposit.
/// @param mb      Owning block: its classes, known statements and premise
///                index.
/// @return True iff @p expr is a positive OR compact instance or a positive
///         ground implication compact instance with a disjunct that is a
///         known statement at @p scopeId or an ancestor, and its compact is
///         not a positive premise core of the block; false for every other
///         expression.
/// @invariant Creates no proof row and mints nothing in the NameMap.
/// @see EquivalenceQueries::statementKnownAtOrAbove, orDisjunctTrueAt,
///      usedAsPremiseCore, StatementMemory::addExprToMemoryBlock.
inline bool CaseProcessor::compactStatementImplied(StrSpan expr, NameId scopeId, Memory& mb) {
            if (expr.len == 0 || expr.ptr[0] != '(') return false;
            const StrSpan core = extractExpressionUniversalSpan(expr);
            const StaticLogicalEntity* definition = this->definitions.staticImage().compiledEntity(core);
            if (definition == nullptr) return false;
            const bool implication = definition->category == EntityCategory::Implication;
            if (!implication && definition->category != EntityCategory::Or) return false;
            const NameId coreId = mb.nameMap.lookup(core);
            if (coreId != 0 && usedAsPremiseCore(mb, coreId, 0)) return false;
            StrSpan formal[ExecutionParameters::MAX_ARITY];
            StrSpan actual[ExecutionParameters::MAX_ARITY];
            const int32_t count = getArgsSpans(definition->signature,
                formal, ExecutionParameters::MAX_ARITY);
            assert(count == getArgsSpans(expr, actual, ExecutionParameters::MAX_ARITY)
                && "compactStatementImplied: arity differs from the compact's definition");
            assert(definition->elements.size() >= 2
                && "compactStatementImplied: definition with fewer than two elements");
            if (implication) {
                // A bound variable makes the implication a universal statement,
                // not a disjunction of ground statements.
                for (const StrSpan element : definition->elements) {
                    StrSpan tokens[ExecutionParameters::MAX_ARITY];
                    const int32_t tokenCount = getArgsSpans(element, tokens,
                        ExecutionParameters::MAX_ARITY);
                    for (int32_t t = 0; t < tokenCount; ++t) {
                        bool signatureArgument = false;
                        for (int32_t f = 0; f < count && !signatureArgument; ++f)
                            signatureArgument = equalSpans(tokens[t], formal[f]);
                        if (!signatureArgument) return false;
                    }
                }
            }
            StrReplacement substitution[ExecutionParameters::MAX_ARITY];
            for (int32_t i = 0; i < count; ++i) substitution[i] = { formal[i], actual[i] };
            ScratchArena& arena = workerStringScratch();
            ScratchArena& genArena = workerGenScratch();
            ScratchScope scope(arena);
            ScratchScope genScope(genArena);
            const int32_t elementN = definition->elements.size();
            StrSpan* disjuncts = allocScratchArray<StrSpan>(genArena, elementN);
            // Pass 1: literal known rows and shared facts, without initializing
            // canonical classes or building the canonical template index.
            for (int32_t i = 0; i < elementN; ++i) {
                const ScratchString element = replaceKeysScratch(arena,
                    definition->elements[i], substitution, count);
                // An implication's premise enters the disjunction negated.
                const StrSpan disjunct = (implication && i + 1 < elementN)
                    ? gl::DefinitionExpansion::negateScratch(arena, StrSpan(element))
                    : StrSpan(element);
                disjuncts[i] = disjunct;
                const NameId origId = mb.nameMap.lookup(disjunct);
                if (origId != 0 && gl::StatementKnowledge::ancestorKnown(mb, origId, scopeId, true)) return true;
                if (mb.readsSharedFacts && gl::sharedFactStore().factOfText(disjunct) >= 0) return true;
            }
            // Pass 2a: canonicalized literal rows before touching the template index.
            equivalenceQueries.initializeCanonicalScope(mb, scopeId);
            const int32_t scopeView = mb.canonicalEquivalenceClassesMap.lookup(scopeId);
            const bool hasCanonClasses = scopeView != 0 && mb.canonicalEquivalenceClassesMap.runLen(scopeView) > 0;
            if (!hasCanonClasses) return false;
            StrSpan* canonicals = allocScratchArray<StrSpan>(genArena, elementN);
            uint8_t* relevantFlags = allocScratchArray<uint8_t>(genArena, elementN);
            bool anyRelevant = false;
            for (int32_t i = 0; i < elementN; ++i) {
                bool relevant = false;
                bool queryChanged = false;
                const StrSpan canonical = canonicalTemplates.canonicalAdmissionTextAndRelevance(
                    mb, disjuncts[i], scopeId, arena, /*prefixed=*/false, StrSpan(), relevant, queryChanged);
                canonicals[i] = canonical;
                relevantFlags[i] = relevant ? 1 : 0;
                if (!relevant) continue;
                anyRelevant = true;
                if (queryChanged) {
                    const NameId canonId = mb.nameMap.lookup(canonical);
                    if (canonId != 0 && gl::StatementKnowledge::ancestorKnown(mb, canonId, scopeId, true)) return true;
                }
            }
            if (!anyRelevant) return false;
            // Pass 2b: single template-index preparation across all relevant disjuncts.
            auto& index = mb.lbMemory.canonicalUses.statementMatches;
            canonicalTemplates.ensureCanonicalTemplateIndex(mb, mb.intKnownStatements, index, genArena, true);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&genArena, &dirty);
            const int32_t ancN = mb.nameMap.ancLen(scopeId);
            for (int32_t i = 0; i < elementN; ++i) {
                if (relevantFlags[i] == 0) continue;
                const StrSpan canonical = canonicals[i];
                int32_t headLen = 0;
                while (headLen < canonical.len && canonical[headLen] != '[') ++headLen;
                const int32_t label = index.labels.lookup(StrSpan(canonical.ptr, headLen));
                if (label == 0) continue;
                for (int32_t k = 0; k < ancN; ++k) {
                    const NameId anc = mb.nameMap.ancAt(scopeId, k);
                    if (!index.keysByShape.containsKey(packInt32Pair(label, anc))) continue;
                    matches.clear();
                    canonicalTemplates.matchingCanonicalTemplatesPrepared(mb, mb.intKnownStatements,
                        index, canonical, label, anc, scopeId, matches, genArena, arena, true, false);
                    if (matches.size() > 0) return true;
                }
            }
            return false;
        }

/// @brief Whether a positive compiled existence statement already has an
///        existing witness fulfilling every element at @p scopeId or above.
///
/// @details
/// Instantiates the existence definition's elements with the statement's actual
/// arguments and renames every bound witness token to `pi_<i>`, ordering non-`(in[`
/// constraints before domain `(in[` constraints so narrow relational rows drive
/// the search. Then backtracks across known rows (and shared anchor facts when
/// `mb.readsSharedFacts` is set) via `EquivalenceQueries` to test whether one
/// consistent witness tuple already satisfies every element up to the complete
/// classes of @p scopeId.
///
/// @param expr    Deposited expression text (clean, canonical MPL).
/// @param scopeId Minted scope of the target deposit.
/// @param mb      Owning block, its classes, known statements and shared-fact flag.
/// @return True iff @p expr is a positive flat compiled `existence` compact whose
///         elements already hold for some witness tuple at @p scopeId or an ancestor.
/// @invariant Creates no proof row and mints nothing in the NameMap.
/// @see EquivalenceQueries::collectOpenElementRows,
///      EquivalenceQueries::elementKnownAtOrAbove,
///      OrImplicationProcessor::materializeOrImplication.
inline bool CaseProcessor::existenceAlreadyWitnessed(StrSpan expr, NameId scopeId, Memory& mb) {
            if (expr.len == 0 || expr.ptr[0] != '(') return false;
            const StrSpan core = extractExpressionUniversalSpan(expr);
            const StaticLogicalEntity* definition = this->definitions.staticImage().compiledEntity(core);
            if (definition == nullptr || definition->category != EntityCategory::Existence) return false;
            StrSpan formal[ExecutionParameters::MAX_ARITY];
            StrSpan actual[ExecutionParameters::MAX_ARITY];
            const int32_t arity = getArgsSpans(definition->signature,
                formal, ExecutionParameters::MAX_ARITY);
            const int32_t actualN = getArgsSpans(expr, actual, ExecutionParameters::MAX_ARITY);
            assert(arity == actualN
                && "existenceAlreadyWitnessed: arity differs from the compact's definition");
            const int32_t elementCount = definition->elements.size();
            if (elementCount == 0 || elementCount > ExecutionParameters::MAX_INSTRUCTION_ELEMENTS)
                return false;

            const auto isFlatElement = [](const StrSpan& elem) -> bool {
                int32_t bracket = -1;
                for (int32_t i = 0; i < elem.len; ++i) {
                    if (elem[i] == '[') { bracket = i; break; }
                }
                if (bracket <= 0 || elem[elem.len - 1] != ')') return false;
                for (int32_t i = bracket + 1; i + 1 < elem.len; ++i) {
                    if (elem[i] == '(' || elem[i] == '[' || elem[i] == '!') return false;
                }
                return elem[elem.len - 2] == ']';
            };

            StrSpan boundTokens[ExecutionParameters::MAX_ARITY];
            int32_t boundTokenN = 0;
            for (int32_t e = 0; e < elementCount; ++e) {
                const StrSpan elem = definition->elements[e];
                if (!isFlatElement(elem)) return false;
                StrSpan tokens[ExecutionParameters::MAX_ARITY];
                const int32_t tokenN = getArgsSpans(elem, tokens, ExecutionParameters::MAX_ARITY);
                for (int32_t t = 0; t < tokenN; ++t) {
                    bool isFormal = false;
                    for (int32_t f = 0; f < arity && !isFormal; ++f)
                        isFormal = equalSpans(tokens[t], formal[f]);
                    if (isFormal) continue;
                    bool seen = false;
                    for (int32_t b = 0; b < boundTokenN && !seen; ++b)
                        seen = equalSpans(tokens[t], boundTokens[b]);
                    if (!seen) {
                        if (boundTokenN >= ExecutionParameters::MAX_ARITY) return false;
                        boundTokens[boundTokenN++] = tokens[t];
                    }
                }
            }
            if (boundTokenN == 0) return false;

            char piBuf[ExecutionParameters::MAX_ARITY][16];
            StrReplacement subs[2 * ExecutionParameters::MAX_ARITY];
            int32_t subN = 0;
            for (int32_t f = 0; f < arity; ++f) subs[subN++] = { formal[f], actual[f] };
            for (int32_t b = 0; b < boundTokenN; ++b) {
                const int32_t len = std::snprintf(piBuf[b], sizeof(piBuf[b]), "pi_%d", b + 1);
                subs[subN++] = { boundTokens[b], StrSpan(piBuf[b], len) };
            }

            ScratchArena& strings = workerStringScratch();
            ScratchArena& gen = workerGenScratch();
            ScratchScope strFrame(strings);
            ScratchScope genFrame(gen);

            StrSpan probes[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t order[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t orderN = 0;
            for (int32_t e = 0; e < elementCount; ++e) {
                probes[e] = StrSpan(replaceKeysScratch(
                    strings, StrSpan(definition->elements[static_cast<std::size_t>(e)]), subs, subN));
                if (!startsWithSpan(probes[e], "(in[", 4)) order[orderN++] = e;
            }
            for (int32_t e = 0; e < elementCount; ++e) {
                if (startsWithSpan(probes[e], "(in[", 4)) order[orderN++] = e;
            }

            const auto isOpenProbe = [](StrSpan text) -> bool {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a)
                    if (startsWithSpan(args[a], "pi_", 3)) return true;
                return false;
            };
            const auto probeKnown = [&](StrSpan probe) -> bool {
                if (equivalenceQueries.elementKnownAtOrAbove(probe, scopeId, mb)) return true;
                return mb.readsSharedFacts && gl::sharedFactStore().factOfText(probe) >= 0;
            };
            return equivalenceQueries.matchOpenElementChain(mb, scopeId, probes, order, elementCount,
                isOpenProbe, probeKnown, /*assertPositiveBinding=*/false, gen, strings);
        }

/// @brief Probe an ancestor scope chain for an `_ordis_` disjunct refutation,
///        literally or up to each scope's complete equivalence classes.
///
/// @details
/// Walks the validity chain upward from @p startScopeId to `NameMap::MAIN_ID`.
/// At each scope `a`, first probes `intKnownStatements` directly for `disjNeg`.
/// If not literally known and canonical equivalence rewriting applies
/// (`!parameters.skip_eq_classes` and @p disjNeg is neither an equality nor a
/// negated equality) while `a` carries a non-empty class bucket, canonicalizes
/// @p disjNeg under `a`'s complete equivalence classes (`canonicalFormAtScope`)
/// without minting or collecting evidence. Only when `cf.changed` is true
/// (preserving the `watch_ledger` contract for already-canonical queries whose
/// negation is stored under a non-canonical alias), checks `intKnownStatements`
/// for that canonical form across `a` up to `NameMap::MAIN_ID` (recording the
/// shallowest matching owner `sourceScopeId`). If that direct canonical form
/// misses because equivalence classes grew after an equivalent known row was
/// written, queries `body.lbMemory.canonicalUses.statementMatches` via
/// `canonicalTemplates.matchingCanonicalTemplatesPrepared` to match any known
/// spelling at `a` or an ancestor sharing @p disjNeg's canonical form at `a`
/// (selecting the shallowest owning ancestor, breaking ties by decoded text).
/// When @p shallowest is false, returns immediately on the first hit; when
/// @p shallowest is true, continues up to `NameMap::MAIN_ID` so the shallowest
/// qualifying scope wins — preventing branch-local `equality1` echoes from
/// shadowing a canonicalized parent contradiction receipt during dead-branch
/// retirement.
///
/// @param body         Owning logical block carrying `nameMap`,
///                     `intKnownStatements`, `canonicalEquivalenceClassesMap`,
///                     and `lbMemory.canonicalUses.statementMatches`.
/// @param disjNeg      Negation of the `_ordis_` branch's asserted disjunct.
/// @param startScopeId Starting scope for the ancestor walk (typically the
///                     branch scope or parent cohort scope).
/// @param shallowest   Whether to keep walking to `NameMap::MAIN_ID` after a
///                     match in order to select the shallowest qualifying scope.
/// @return Matching `OrDisjunctRefutation`, or zero-initialized result on miss.
/// @invariant Does not mint into `body.nameMap` (`NameMap::lookup` only),
///            zero-heap, deterministic (`I-84`), and thread-safe over per-worker
///            scratch arenas while called single-threaded per block; fallback
///            may synchronize `canonicalUses.statementMatches`.
/// @see OrDisjunctRefutation, refutedOrBranchAtOrAbove, ordisMerge,
///      drainDeadOrBranches, drainPendingOrReleases.
inline CaseProcessor::OrDisjunctRefutation CaseProcessor::findOrDisjunctRefutation(
    Memory& body, StrSpan disjNeg, NameId startScopeId, bool shallowest) const {
    OrDisjunctRefutation hit{};
    const NameId negId = body.nameMap.lookup(disjNeg);
    const bool canCanon = !parameters.skip_eq_classes
        && !canonicalizer.isEquality(disjNeg)
        && !canonicalizer.isNegatedEquality(disjNeg);
    ScratchArena& tmpArena = workerStringScratch();

    for (NameId a = startScopeId; a != 0; a = body.nameMap.parentOf(a)) {
        if (negId != 0
            && body.intKnownStatements.find(StatementKey{ negId, a }) != nullptr) {
            hit = OrDisjunctRefutation{ a, negId, a, false };
            if (!shallowest) return hit;
        } else if (canCanon) {
            const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(a);
            if (bucket != 0 && body.canonicalEquivalenceClassesMap.runLen(bucket) > 0) {
                ScratchScope tmpScope(tmpArena);
                const StrSpan aView = body.nameMap.decodeView(a);
                const ScratchString aCopy = ScratchString::copyFrom(tmpArena, aView.ptr, aView.len);
                int32_t dummyN = 0;
                const CanonicalForm cf = canonicalizer.canonicalFormAtScope(
                    disjNeg, StrSpan(aCopy), body, tmpArena,
                    nullptr, dummyN, 0,
                    /*rewriteEqualities=*/false,
                    /*collectEvidence=*/false,
                    /*collectLevels=*/false,
                    /*rejectKnownDeposit=*/false);
                bool matchedHere = false;
                if (cf.changed) {
                    const NameId canonId = body.nameMap.lookup(cf.text);
                    if (canonId != 0) {
                        NameId srcScope = 0;
                        for (NameId s = a; s != 0; s = body.nameMap.parentOf(s)) {
                            if (body.intKnownStatements.find(StatementKey{ canonId, s }) != nullptr)
                                srcScope = s;
                            if (s == NameMap::MAIN_ID) break;
                        }
                        if (srcScope != 0) {
                            hit = OrDisjunctRefutation{ a, canonId, srcScope, true };
                            matchedHere = true;
                            if (!shallowest) return hit;
                        }
                    }
                }
                if (!matchedHere && cf.changed) {
                    // Classes may have grown since an equivalent known row was written,
                    // moving the canonical form away from that stored spelling. Match
                    // via the canonical template index only when `disjNeg` itself is
                    // non-canonical, keeping `watch_ledger`'s contract for canonical
                    // queries whose negation is stored under a non-canonical alias.
                    canonicalizer.initializeCanonicalScope(body, a);
                    bool relevant = false;
                    bool queryChanged = false;
                    const StrSpan canonical = canonicalTemplates.canonicalAdmissionTextAndRelevance(
                        body, disjNeg, a, tmpArena, /*prefixed=*/false, StrSpan(), relevant, queryChanged);
                    if (relevant) {
                        ScratchArena& genArena = workerGenScratch();
                        ScratchScope genFrame(genArena);
                        auto& index = body.lbMemory.canonicalUses.statementMatches;
                        canonicalTemplates.ensureCanonicalTemplateIndex(
                            body, body.intKnownStatements, index, genArena, true);
                        const int32_t label = index.labels.lookup(
                            CanonicalTemplateMatcher::shapePrefixSpan(canonical));
                        if (label != 0) {
                            DirtyState dirty = DirtyState::Clean;
                            PagedVector<int64_t> matches(&genArena, &dirty);
                            const int32_t ancN = body.nameMap.ancLen(a);
                            NameId bestSrc = 0;
                            int32_t bestSrcDepth = ancN + 1;
                            NameId bestExprId = 0;
                            for (int32_t k = 0; k < ancN; ++k) {
                                const NameId anc = body.nameMap.ancAt(a, k);
                                if (!index.keysByShape.containsKey(packInt32Pair(label, anc))) continue;
                                const int32_t ancDepth = body.nameMap.ancLen(anc);
                                if (bestSrc != 0 && ancDepth >= bestSrcDepth) continue;
                                matches.clear();
                                canonicalTemplates.matchingCanonicalTemplatesPrepared(
                                    body, body.intKnownStatements, index, canonical,
                                    label, anc, a, matches, genArena, tmpArena, true, false);
                                if (matches.size() == 0) continue;
                                NameId pickOrig = 0;
                                for (int32_t m = 0; m < matches.size(); ++m) {
                                    const StatementKey mk = Codec<StatementKey>::decode(matches[m]);
                                    if (pickOrig == 0
                                        || compareSpans(body.nameMap.decodeView(mk.orig),
                                                        body.nameMap.decodeView(pickOrig)) < 0) {
                                        pickOrig = mk.orig;
                                    }
                                }
                                bestSrc = anc;
                                bestSrcDepth = ancDepth;
                                bestExprId = pickOrig;
                            }
                            if (bestSrc != 0) {
                                hit = OrDisjunctRefutation{ a, bestExprId, bestSrc, true };
                                if (!shallowest) return hit;
                            }
                        }
                    }
                }
            }
        }
        if (a == NameMap::MAIN_ID) break;
    }
    return hit;
}

/// @brief Return the refuted `_ordis_` branch scope at or above a
        ///        validity scope, staging it for retirement — or 0 when the
        ///        chain holds no refuted branch.
        ///
        /// @details
        /// Walks the validity ancestor chain from @p validityId to the root.
        /// At each node two checks decide:
        ///
        /// 1. **Already staged** — a node present in
        ///    `Memory::pendingDeadOrBranches` is a branch already proven
        ///    dead this burst; it is returned immediately, no re-probe.
        /// 2. **Refutation probe** — at an `_ordis_` DISINTEGRATION scope
        ///    (`classifyOrScopeView`), the branch's asserted disjunct is
        ///    negated (a leading `!` sliced off, otherwise a `!`-prefixed
        ///    form built on the string-scratch arena) and probed `known` at
        ///    the branch scope or any ancestor via `findOrDisjunctRefutation`
        ///    (literally or canonicalized under the scope's equivalence
        ///    classes). On a hit the branch is minted
        ///    into `pendingDeadOrBranches` so the SAME burst's
        ///    `drainDeadOrBranches` retires it, and its id is returned. A
        ///    branch already retired (its scope is in
        ///    `intValidityNamesToFilter`) is returned the same way but not
        ///    staged again — the `ordisMerge` probe skips it alike — so each
        ///    branch retires once and its cohort count drops once (I-172).
        ///
        /// Every probe is non-minting (`NameMap::lookup`,
        /// `intKnownStatements` reads, `parentOf` metadata walks); the ONLY
        /// write is the `pendingDeadOrBranches` staging mint — the drain's
        /// own inbox, whose record step re-runs this predicate and asserts a
        /// hit, so a staged id always satisfies it.
        ///
        /// Consumed by `applyEquiClasses` Pass 1: a delta class whose
        /// validity sits at or below a refuted branch is ex-falso content in
        /// a subtree the drain wipes this same burst, so back-applying it
        /// across the registry is pure waste (the A20 runtime explosion —
        /// D-262,
        /// I-181).
        ///
        /// @param validityId  The scope whose ancestor chain is examined.
        /// @param memoryBlock The LB owning the scope forest and registries.
        /// @return The dead branch's validity id, or 0 when no `_ordis_`
        ///         branch at or above @p validityId is refuted.
        /// @invariant Single-threaded (phase-1/3) — writes only the LB-local
        ///            `pendingDeadOrBranches`.
        /// @see findOrDisjunctRefutation, ordisMerge, drainDeadOrBranches.
inline NameId CaseProcessor::refutedOrBranchAtOrAbove(NameId validityId,
                                               Memory& memoryBlock) {
            if (validityId == NameMap::MAIN_ID && memoryBlock.pendingDeadOrBranches.count() == 0)
                return 0;
            for (NameId scopeId = validityId; scopeId != 0;
                 scopeId = memoryBlock.nameMap.parentOf(scopeId)) {
                if (memoryBlock.pendingDeadOrBranches.lookup(scopeId) != 0)
                    return scopeId;
                StrSpan orSigView;
                StrSpan branchBodyView;
                if (gl::ScopeSyntax::classifyOrScopeView(memoryBlock.nameMap, scopeId,
                                        orSigView, branchBodyView)
                        == OrScopeKind::Disintegration) {
                    ScratchArena& negArena = workerStringScratch();
                    ScratchScope negScope(negArena);
                    const StrSpan disjNeg = negateOrCaseAssumption(branchBodyView, negArena);
                    const OrDisjunctRefutation rHit = findOrDisjunctRefutation(memoryBlock, disjNeg, scopeId,
                            /*shallowest=*/false);
                    if (rHit.scopeId != 0) {
                        // A branch retired earlier sits in the filter: still
                        // refuted, but drainDeadOrBranches already retired it,
                        // so it is not staged again (each branch retires once,
                        // I-172).
                        if (memoryBlock.intValidityNamesToFilter.lookup(scopeId) == 0) {
                            memoryBlock.pendingDeadOrBranches.mint(scopeId);
                        }
                        return scopeId;
                    }
                }
                if (scopeId == NameMap::MAIN_ID) break;
            }
            return 0;
        }

/// @brief Whether every permanent witness named in @p expression is visible at
///        @p targetScope (`I-422`).
///
/// @details Scans @p expression linearly on identifier delimiters `(`, `)`, `[`,
/// `]`, `,`, `!`, `>`, `&` without allocating, stripping any leading `u_`
/// prefix and testing tokens classified as permanent witness names against
/// `Memory::witnessOriginScope` via non-minting `NameMap::lookup`. A witness
/// with a recorded introduction scope is visible at @p targetScope only when
/// that scope equals @p targetScope or is a strict ancestor of it; unrecorded
/// witnesses (introduced at `main` or ambient ancestors) remain visible
/// everywhere. Used by `CaseProcessor::ordisMerge` so facts naming witnesses
/// minted strictly inside an `_ordis_` branch never converge to the branch's
/// parent scope where those witnesses would be unbound.
/// @param memoryBlock Owning resident logic block.
/// @param expression  Candidate expression text to check.
/// @param targetScope Target scope `NameId` where visibility is required (non-zero, asserted).
/// @return `true` iff every permanent witness named in @p expression is visible at @p targetScope.
/// @invariant Pure, read-only, non-minting, zero heap or arena allocations.
/// @see DisintegrationProcessor::recordWitnessOriginScope, ordisMerge.
inline bool CaseProcessor::expressionWitnessesVisibleAt(const Memory& memoryBlock,
                                                        StrSpan expression,
                                                        NameId targetScope) {
            assert(targetScope != 0 && "expressionWitnessesVisibleAt: targetScope must be interned");
            if (memoryBlock.witnessOriginScope.count() == 0) return true;
            int32_t i = 0;
            while (i < expression.len) {
                while (i < expression.len && (expression.ptr[i] == '(' || expression.ptr[i] == ')'
                    || expression.ptr[i] == '[' || expression.ptr[i] == ']' || expression.ptr[i] == ','
                    || expression.ptr[i] == '!' || expression.ptr[i] == '>' || expression.ptr[i] == '&')) {
                    ++i;
                }
                const int32_t start = i;
                while (i < expression.len && expression.ptr[i] != '(' && expression.ptr[i] != ')'
                    && expression.ptr[i] != '[' && expression.ptr[i] != ']' && expression.ptr[i] != ','
                    && expression.ptr[i] != '!' && expression.ptr[i] != '>' && expression.ptr[i] != '&') {
                    ++i;
                }
                if (i == start) continue;
                StrSpan tok(expression.ptr + start, i - start);
                if (tok.len > 2 && tok.ptr[0] == 'u' && tok.ptr[1] == '_') {
                    tok = StrSpan(tok.ptr + 2, tok.len - 2);
                }
                if (gl::classifyWitnessName(tok, /*decodeIdentity=*/false).kind
                    == gl::WitnessNameKind::Ordinary) {
                    continue;
                }
                const NameId wid = memoryBlock.nameMap.lookup(tok);
                if (wid == 0) continue;
                const int64_t* intro = memoryBlock.witnessOriginScope.find(static_cast<int64_t>(wid));
                if (intro == nullptr) continue;
                const NameId introScope = static_cast<NameId>(*intro);
                assert(introScope != 0
                    && "expressionWitnessesVisibleAt: witnessOriginScope holds valid scope NameId");
                if (introScope != targetScope
                    && !memoryBlock.nameMap.isStrictAncestor(introScope, targetScope)) {
                    return false;
                }
            }
            return true;
        }

/// @brief Stage the sequenced-release goal probe (I-174) for a
        ///        deposit REFUSED by the ancestor-known dedup gate.
        ///
        /// @details
        /// The or-cohort sequenced release is deposit-driven: `ordisMerge`
        /// mints `pendingOrReleases` when a branch deposit's expression
        /// matches an open `toBeProved` goal of the innermost goal scope on the
        /// branch's parent chain (D-549).
        /// An ancestor-known refusal (D-273)
        /// suppresses the deposit — but the branch still DERIVED the
        /// expression, so the resolution signal must survive, or a live
        /// branch whose goal-matching derivation happens to be
        /// ancestor-known (the goal sitting shallower than the knowing
        /// scope) would never release its cohort's next branch — an I-174
        /// stall that loses theorems. This helper runs exactly
        /// `ordisMerge`'s probe on the refused (expression, scope) pair.
        ///
        /// Entirely non-minting: a scope that is not an `_ordis_` branch,
        /// or whose parent / signature / packed cohort key was never
        /// interned, means no cohort ever opened here — a defined miss
        /// (I-83), never a fallback. The only mutation is the
        /// `pendingOrReleases` mint itself (the intended signal; the
        /// pod-set mint dedups repeats).
        ///
        /// @param memoryBlock Owning LB.
        /// @param origId      Minted NameMap id of the refused expression.
        /// @param valId       Minted NameMap id of the refused deposit
        ///                    scope.
        /// @invariant [I-174](../../docs/agentic_swdd/30_invariants.md#i-174)
        ///            — sequenced release; the probe mirrors `ordisMerge`'s
        ///            byte-for-byte (pending-row gate, dedup gate, innermost
        ///            goal scope of the parent chain).
        /// @see ordisMerge — the deposit-driven twin of this probe;
        ///      drainPendingOrReleases — the end-of-burst consumer.
inline void CaseProcessor::stageOrReleaseForRefusedDeposit(Memory& memoryBlock,
                                                    NameId origId,
                                                    NameId valId) {
            StrSpan orSigV, branchBodyV;
            if (gl::ScopeSyntax::classifyOrScopeView(memoryBlock.nameMap, valId,
                                    orSigV, branchBodyV)
                    != OrScopeKind::Disintegration) {
                return;
            }
            const NameId parentVid = memoryBlock.nameMap.parentOf(valId);
            if (parentVid == 0) return;
            const StrSpan parentV = memoryBlock.nameMap.decodeView(parentVid);
            const int32_t parentId =
                memoryBlock.lbStateInterner.lookup(parentV);
            if (parentId == 0) return;
            const int32_t sigId = memoryBlock.lbStateInterner.lookup(orSigV);
            if (sigId == 0) return;
            const int32_t cohortId = lookupOrCohortId(
                memoryBlock.lbStateInterner, parentId, sigId);
            if (cohortId == 0) return;
            probeCohortGoalRelease(memoryBlock, cohortId, origId, parentVid);
        }

/// @brief Count the argument tokens of an MPL expression — the
        ///        structural-complexity measure of the sequenced
        ///        or-disintegration ranking.
        ///
        /// @details
        /// Fires `collectExprTokens`'s flat `[...]` bracket scan with a
        /// counting sink: every comma-separated token inside every bracket
        /// group contributes one, so a nested compound counts the tokens of
        /// all its levels. A bare equality `(=[a,b])` counts 2; an
        /// `(existence3[x,y,z])` counts 3; a De-Morgan compound counts every
        /// nested argument. Zero-allocation, pure function of the bytes.
        ///
        /// @param expr Span over one disjunct in clean (u_-stripped) form.
        /// @return The token count (>= 0).
        /// @see collectExprTokens, pickTopOrDisjunct.
inline int32_t CaseProcessor::orDisjunctTokenCount(StrSpan expr) {
            int32_t n = 0;
            collectExprTokens(expr, [&](StrSpan) { ++n; });
            return n;
        }

/// @brief Rank tier of one or-disjunct for the sequenced release
        ///        order.
        ///
        /// @details
        /// Tier 0 — everything that is not a positive equality (compounds,
        /// existence forms, negations): released first, most complex first.
        /// Tier 1 — a positive equality `(=[a,b])` with no anchor-slot
        /// argument. Tier 2 — a positive equality with at least one
        /// anchor-slot argument (e.g. `(=[m,2])` where `2` is the anchor's
        /// zero slot): dead last — an assumed equality against an anchor
        /// constant feeds the equivalence-class machinery hardest, so it
        /// opens only after every other branch resolved. A NEGATED equality
        /// is tier 0: assuming `!(=[a,b])` expands one-sidedly (I-12) and
        /// carries none of the class-merge pathology.
        ///
        /// A positive conjunction (an `and`-category compact, named or
        /// numbered) whose flattened elements are all positive equalities
        /// assumes equalities just as a bare equality does (e.g. `and27` =
        /// two equalities), so it takes the highest tier among its elements:
        /// tier 1, or tier 2 when an element carries an anchor-slot argument
        /// (D-437). One non-equality element keeps the
        /// whole conjunction in tier 0; a negated conjunction is tier 0.
        ///
        /// @param clean      Span over the disjunct in clean form.
        /// @param anchorArgs The LB's anchor argument spans
        ///                   (`collectAnchorArgs`); may be null when
        ///                   `anchorArgN` is 0.
        /// @param anchorArgN Number of anchor argument spans.
        /// @param depth      Conjunction nesting depth of this call (0 at the
        ///                   top; bounded by `MAX_INSTRUCTION_ELEMENTS`).
        /// @return 0, 1, or 2 (lower releases earlier).
        /// @invariant Mints nothing; the element instances ride a
        ///            `ScratchScope` on the string-scratch arena.
        /// @see pickTopOrDisjunct, collectAnchorArgs.
inline int32_t CaseProcessor::orDisjunctTier(StrSpan clean,
                                      const StrSpan* anchorArgs,
                                      int32_t anchorArgN,
                                      int32_t depth) {
            int32_t maxTier = 0;
            const bool allEqualities = walkAndConjunctionTree(clean, depth,
                [&](StrSpan nodeExpression, const StaticLogicalEntity*& conjunctionOut) -> ConjunctionNodeAction {
                    if (canonicalizer.isEquality(nodeExpression)) {
                        StrSpan equalityArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t equalityArgCount =
                            getArgsSpans(nodeExpression, equalityArgs, ExecutionParameters::MAX_ARITY);
                        int32_t leafTier = 1;
                        for (int32_t argIndex = 0; argIndex < equalityArgCount && leafTier == 1; ++argIndex) {
                            for (int32_t anchorIndex = 0; anchorIndex < anchorArgN; ++anchorIndex) {
                                if (equalSpans(equalityArgs[argIndex], anchorArgs[anchorIndex])) {
                                    leafTier = 2;
                                    break;
                                }
                            }
                        }
                        if (leafTier > maxTier) maxTier = leafTier;
                        return ConjunctionNodeAction::Done;
                    }
                    if (nodeExpression.len == 0 || nodeExpression.ptr[0] != '(')
                        return ConjunctionNodeAction::Abort;
                    conjunctionOut = this->definitions.staticImage().compiledEntity(
                        extractExpressionUniversalSpan(nodeExpression));
                    if (conjunctionOut == nullptr || conjunctionOut->category != EntityCategory::And)
                        return ConjunctionNodeAction::Abort;
                    return ConjunctionNodeAction::Descend;
                });
            return allEqualities ? maxTier : 0;
        }

/// @brief Pick the disjunct the sequenced or-disintegration releases
        ///        next — the argmin under the deterministic rank order.
        ///
        /// @details
        /// Rank order (best first): ascending tier (`orDisjunctTier` — non-
        /// equalities before bare equalities before anchor-argument
        /// equalities; a positive conjunction of equalities ranks as an
        /// equality), then DESCENDING token count (most structurally
        /// complicated first), then ascending byte-lex (`compareSpans`) as
        /// the tie-breaker. A pure function of the disjunct bytes plus the
        /// anchor argument set — the same inputs at cohort mint time and at
        /// every later release, so the release sequence is deterministic
        /// (I-84) and never stored.
        ///
        /// @param disjuncts  `n` spans over the candidate disjuncts in clean
        ///                   form.
        /// @param n          Candidate count (>= 1, asserted).
        /// @param anchorArgs The LB's anchor argument spans.
        /// @param anchorArgN Number of anchor argument spans.
        /// @return The index (0-based) of the top-ranked disjunct.
        /// @see orDisjunctTier, orDisjunctTokenCount, collectAnchorArgs.
inline int32_t CaseProcessor::pickTopOrDisjunct(const StrSpan* disjuncts, int32_t n,
                                         const StrSpan* anchorArgs,
                                         int32_t anchorArgN) {
            assert(n >= 1 && "pickTopOrDisjunct needs at least one candidate");
            int32_t best = 0;
            int32_t bestTier = orDisjunctTier(disjuncts[0], anchorArgs, anchorArgN);
            int32_t bestTokens = orDisjunctTokenCount(disjuncts[0]);
            for (int32_t i = 1; i < n; ++i) {
                const int32_t tier =
                    orDisjunctTier(disjuncts[i], anchorArgs, anchorArgN);
                const int32_t tokens = orDisjunctTokenCount(disjuncts[i]);
                bool better;
                if (tier != bestTier) better = tier < bestTier;
                else if (tokens != bestTokens) better = tokens > bestTokens;
                else better = compareSpans(disjuncts[i], disjuncts[best]) < 0;
                if (better) {
                    best = i;
                    bestTier = tier;
                    bestTokens = tokens;
                }
            }
            return best;
        }

/// @brief Collect the LB's anchor arguments — the ranking's
        ///        anchor-slot set.
        ///
        /// @details
        /// Walks the `parentMemory` chain from the given LB to the root and
        /// returns the argument spans of the first exprKey of the form
        /// `(<anchor name>[...])` — the batch's anchor element (the
        /// `createAuxyImplication` untouchables idiom). The spans alias the
        /// process-wide never-deloaded `skeletonInterner` cold pages (frozen
        /// through the parallel phase, D-186), so they survive every NameMap
        /// / per-LB interner mint. An LB whose chain carries no anchor
        /// element (or a batch without an anchor) yields 0 — a defined
        /// empty set, which simply makes ranking tier 2 unreachable.
        ///
        /// @param memoryBlock The LB whose chain is walked.
        /// @param out         Caller stack array receiving the spans.
        /// @param cap         Capacity of `out` (anchor arity <= MAX_ARITY).
        /// @return The number of anchor argument spans written.
        /// @see orDisjunctTier, pickTopOrDisjunct.
inline int32_t CaseProcessor::collectAnchorArgs(const Memory& memoryBlock,
                                         StrSpan* out, int32_t cap) {
            return gl::ScopeSyntax::anchorArgumentSpans(memoryBlock, anchorInfo.nameSpan(), out, cap);
        }

/// @brief Record an OR-branch contribution and promote a complete cohort.
        ///
        /// @details
        /// Tracks each expression in its exact parent/signature cohort, retains
        /// branch derivation history, and promotes a conclusion when every live
        /// disjunct contributes. During mail absorption, the caller supplies the
        /// opposite output channel so the input clear cannot discard the new
        /// parent statement or its convergence history. Other callers use the
        /// ordinary same-iteration destination. Refutation routing is unchanged.
        ///
        /// @param addExpression The derived branch expression.
        /// @param effectiveValidity Its exact branch scope.
        /// @param addExpressionLevels Caller-owned ascending derivation levels.
        /// @param addExpressionLevelCount Number of derivation levels.
        /// @param memoryBlock The owning logical block.
        /// @param convergenceMailOut Optional output for convergence and branch
        ///        refutation during absorption;
        ///        nullptr selects the same-iteration channel outside absorption.
        /// @param rowRemovals Optional batch that records the converged
        ///        expression's branch-row removals for the caller to apply
        ///        after its drain; nullptr removes the rows immediately.
        /// @return Nothing; records contributions and emits complete conclusions.
        /// @invariant Contributions never mix cohort parents or OR signatures.
        /// @invariant At convergence every counted case has a current or a
        ///            saved level row (asserted, I-291).
        /// @see standardProcessing, addExprToMemoryBlock, drainDeadOrBranches,
        ///      freezeResolvedOrBranches, StatementRegistryOperations::RowRemovalBatch.
inline void CaseProcessor::ordisMerge(StrSpan addExpression,
                               StrSpan effectiveValidity,
                               const int* addExpressionLevels,
                               int32_t addExpressionLevelCount,
                               Memory& memoryBlock,
                               ColdMail* convergenceMailOut,
                               StatementRegistryOperations::RowRemovalBatch* rowRemovals) {
            if (equalSpans(effectiveValidity, StrSpan("main", 4))) return;

            NameId mergeValId = memoryBlock.nameMap.encode(effectiveValidity);
            // (orSig, branchBody) via the span twin: both are slices of the
            // validity payload (nameMap sub-table cold bytes). They feed the
            // lbStateInterner mints below BEFORE any NameMap mint
            // (insertInternalStatement, step 1), so the spans stay valid to last
            // use (I-3); mergeOrSig's later string uses recover the bytes from its
            // interned id via lbStateInterner.decodeView, which survives that mint.
            StrSpan mergeOrSigView;
            StrSpan mergeBranchBodyView;
            OrScopeKind mergeKind = gl::ScopeSyntax::classifyOrScopeView(memoryBlock.nameMap,
                                                        mergeValId,
                                                        mergeOrSigView,
                                                        mergeBranchBodyView);
            if (mergeKind != OrScopeKind::Disintegration) return;

            // During input absorption the caller supplies the opposite output
            // channel. Other callers retain the same-iteration destination.
            ColdMail& resultMail = convergenceMailOut != nullptr
                ? *convergenceMailOut : memoryBlock.sameIterationInternalMail;


            // Parent scope = effectiveValidity stripped of trailing
            // _boundary_<payload>. Same shape the legacy trackOrBookkeeping
            // computed and D-30 uses for _orint_. Only the payload LENGTH is
            // needed, so read it as a span (decodeSubView), not an owned copy;
            // the parent name is a prefix slice of the stable input.
            assert(!memoryBlock.nameMap.stackEmpty(mergeValId));
            const int32_t mergePayloadLen = memoryBlock.nameMap.decodeSubView(
                memoryBlock.nameMap.stackBack(mergeValId)).len;
            const std::size_t mergeParentEnd =
                static_cast<std::size_t>(effectiveValidity.len)
                    - (NameMap::BOUNDARY_LEN + static_cast<std::size_t>(mergePayloadLen));
            const StrSpan mergeParentView(effectiveValidity.ptr,
                                          static_cast<int32_t>(mergeParentEnd));

            // Dead-branch probe: the branch's asserted disjunct refuted at the
            // branch scope or an ancestor makes every branch fact ex falso —
            // stage the branch vid for the end-of-burst drainDeadOrBranches
            // retirement. The probe is non-minting on every path (a negation
            // lookup miss means the refutation was never derived — a live
            // branch, the contracted negative). `known` is the right bit: the
            // record is immortal (I-58), and a scope's fact set is monotone,
            // so a once-derived refutation stays a refutation. The pod-set
            // mint dedups; an already-staged or already-filtered branch skips
            // the probe outright.
            const NameId contributionId = memoryBlock.nameMap.lookup(addExpression);
            const bool equalitySupport = contributionId != 0
                && memoryBlock.lbMemory.orSupportFacts.lookup(
                    StatementKey{ contributionId, mergeValId }) != 0;
            if (!equalitySupport
                && memoryBlock.pendingDeadOrBranches.lookup(mergeValId) == 0
                && memoryBlock.intValidityNamesToFilter.lookup(mergeValId) == 0) {
                ScratchArena& probeArena = workerStringScratch();
                ScratchScope probeScope(probeArena);
                // negate(assertedDisjunct): slice off a leading '!' or build
                // the '!'-prefixed form on the string tier (held for both the
                // staging probe and the refutation emission below).
                const StrSpan disjNeg = negateOrCaseAssumption(mergeBranchBodyView, probeArena);
                bool disjunctRefuted = false;
                const OrDisjunctRefutation mHit = findOrDisjunctRefutation(memoryBlock, disjNeg, mergeValId,
                        /*shallowest=*/false);
                if (mHit.scopeId != 0) {
                    memoryBlock.pendingDeadOrBranches.mint(mergeValId);
                    disjunctRefuted = true;
                }

                // Branch-contradiction refutation: the DEPOSIT's negation
                // `known` at the branch scope or an ancestor means the branch
                // holds a contradiction — parent facts plus the asserted
                // disjunct derive both X and !X, so the parent refutes the
                // disjunct. EMIT negate(assertedDisjunct) at the cohort
                // parent (internal mail, two-antecedent `contradiction`
                // origin — the dischargeContradictionScopes row shape); once
                // absorbed and `known` there, the staging probe above
                // retires the branch on its next deposit (D-242). Only when
                // the refutation is not already known (the emission is the
                // producer, not a duplicate); non-minting probes throughout.
                if (!disjunctRefuted) {
                    const StrSpan depNeg = gl::DefinitionExpansion::negateScratch(probeArena, addExpression);
                    const NameId depNegId = memoryBlock.nameMap.lookup(depNeg);
                    NameId negKnownScope = 0;
                    if (depNegId != 0) {
                        for (NameId s = mergeValId; s != 0;
                             s = memoryBlock.nameMap.parentOf(s)) {
                            const StatementFlags* row =
                                memoryBlock.intKnownStatements.find(
                                    StatementKey{ depNegId, s });
                            if (row != nullptr) { negKnownScope = s; break; }
                            if (s == NameMap::MAIN_ID) break;
                        }
                    }
                    if (negKnownScope != 0) {
                        // The refutation's levels: the branch derivation's
                        // levels UNIONED with the ambient negation's — both
                        // antecedents feed the reductio (the
                        // dischargeContradictionScopes level contract). The
                        // {-1} non-derived tier is transparent: it never
                        // enters the union (an all-non-derived union stays
                        // empty and re-enters as {-1} at the addStatement
                        // door).
                        int refutRun[256];
                        int32_t refutN = 0;
                        assert(addExpressionLevelCount <= 256);
                        for (int32_t j = 0; j < addExpressionLevelCount; ++j) {
                            if (addExpressionLevels[j] < 0) continue;
                            refutRun[refutN++] = addExpressionLevels[j];
                        }
                        {
                            const int32_t negLvlsId = lookupStatementLevels(
                                memoryBlock.intStatementLevelsMap,
                                memoryBlock.nameMap, depNeg,
                                memoryBlock.nameMap.decodeView(negKnownScope));
                            assert(negLvlsId != 0
                                && memoryBlock.intStatementLevelsMap.runLen(negLvlsId) > 0
                                && "ordis branch-contradiction: known "
                                   "ambient negation without a non-empty level row");
                            int negRun[256];
                            const int32_t negN = coldIntRunAt(
                                memoryBlock.intStatementLevelsMap, negLvlsId,
                                negRun, 256);
                            for (int32_t j = 0; j < negN; ++j)
                                refutN = insertLevelSorted(
                                    refutRun, refutN, negRun[j], 256);
                        }
                        insertInternalStatement(
                            resultMail,
                            memoryBlock.nameMap, disjNeg, mergeParentView,
                            refutRun, refutN);
                        if (parameters.trackHistory) {
                            // Antecedents: the branch derivation and the
                            // ambient negation at its shallowest-found scope.
                            // The scope decodeView runs AFTER the statement
                            // door's NameMap mints (I-3); the origin door
                            // mints originInterner only.
                            const OriginDep contraDeps[2] = {
                                { addExpression, effectiveValidity },
                                { depNeg, memoryBlock.nameMap.decodeView(
                                      negKnownScope) } };
                            addInternalMailOrigin(
                                resultMail,
                                memoryBlock.originInterner, disjNeg,
                                mergeParentView, OriginTag::contradiction,
                                contraDeps, 2, maxOriginsCap());
                        }
                    }
                }
            }

            // Live-branch sighting (I-206): every deposit at
            // the branch scope reaches this site, the seed first, so the branch
            // registers as live here for the end-of-burst freeze sweep. The
            // guards keep a frozen branch frozen (equi-class products and the
            // retirement re-fire still route through ordisMerge) and a
            // dead-staged or filtered branch out; the pod-set mint dedups.
            if (memoryBlock.frozenOrBranches.lookup(mergeValId) == 0
                && memoryBlock.pendingDeadOrBranches.lookup(mergeValId) == 0
                && memoryBlock.intValidityNamesToFilter.lookup(mergeValId) == 0) {
                memoryBlock.orLiveBranches.mint(mergeValId);
            }

            // Branch-local witness guard (I-422):
            // a statement naming an existential or integration witness minted
            // strictly inside this branch is meaningless at the cohort's parent
            // scope, so block it from entering `orBookkeeping` or converging on
            // a reduced cohort while keeping witness-free conclusions eligible.
            {
                const NameId mergeParentId = memoryBlock.nameMap.lookup(mergeParentView);
                assert(mergeParentId != 0 && "ordisMerge: parent scope must be interned");
                if (!expressionWitnessesVisibleAt(memoryBlock, addExpression, mergeParentId)) return;
            }

            // Register this branch's deposit. Single-threaded site — minting into
            // the LB-state space is allowed here. Parent and signature form one
            // canonical cohort id, so identical signatures at different stack
            // positions cannot contribute to each other's convergence count.
            // The (parent, orSig, branchBody) spans feed the interner mints
            // directly (span overloads), no heap string.
            const int32_t mergeExprId =
                memoryBlock.lbStateInterner.encode(addExpression);
            const int32_t mergeParentId =
                memoryBlock.lbStateInterner.encode(mergeParentView);
            const int32_t mergeSigId =
                memoryBlock.lbStateInterner.encode(mergeOrSigView);
            const int32_t mergeCohortId = mintOrCohortId(
                memoryBlock.lbStateInterner, mergeParentId, mergeSigId);
            const int32_t mergeObId = memoryBlock.orBookkeeping.insertSorted(
                LbStatePairKey{ mergeExprId, mergeCohortId },
                memoryBlock.lbStateInterner.encode(mergeBranchBodyView),
                DecodedIdLess{ &memoryBlock.lbStateInterner });

            // Sequenced-release goal probe: the live branch RESOLVES when it
            // derives an expression matching a `toBeProved` goal of the
            // innermost goal scope on its parent chain
            // (D-549) — stage the cohort so the
            // end-of-burst drainPendingOrReleases mints the next pending
            // branch. Non-minting on every path (an un-interned expression
            // cannot be a registered goal — a defined miss, I-83); gated on
            // an existing pending row so cohorts with nothing left to
            // release never stage; the pod-set mint dedups repeats.
            if (memoryBlock.orPendingBranches.lookup(mergeCohortId) != 0
                && memoryBlock.pendingOrReleases.lookup(mergeCohortId) == 0) {
                const NameId goalExprId =
                    memoryBlock.nameMap.lookup(addExpression);
                if (goalExprId != 0) {
                    const NameId goalParentId =
                        memoryBlock.nameMap.lookup(mergeParentView);
                    assert(goalParentId != 0
                        && "ordis branch parent scope must be interned");
                    probeCohortGoalRelease(memoryBlock, mergeCohortId, goalExprId, goalParentId);
                }
            }

            // Convergence test.
            const int* mergeCount = memoryBlock.orDisjunctCount.find(mergeCohortId);
            if (mergeCount == nullptr) return;
            const int32_t mergeRunLen = memoryBlock.orBookkeeping.runLen(mergeObId);
            if (static_cast<int>(mergeRunLen) < *mergeCount) return;

            // 1. Promote to the parent scope through the selected output. The
            //    expression + parent-scope key go straight to the StrSpan door
            //    as spans over the stable inputs (addExpression, and the
            //    mergeParentView slice of effectiveValidity) — no transient
            //    ExpressionWithValidity, no heap std::string. Both spans alias
            //    caller-owned ScratchString buffers, NOT the NameMap the door
            //    mints into, so they survive the encode (I-3).
            // Branch-scope prefix "<parent>_boundary_ordis_<orSig>_" on the
            // per-slot string-scratch arena; each branch validity is this prefix
            // plus the disjunct payload. mergeOrSig bytes are recovered from its
            // interned id (post-mint; no lbStateInterner mint occurs after
            // insertSorted, so the span is stable for the rest of the call). The
            // ScratchScope spans both loops below.
            ScratchArena& sArena = workerStringScratch();
            ScratchScope sScope(sArena);
            const StrSpan mergeOrSigSpan =
                memoryBlock.lbStateInterner.decodeView(mergeSigId);
            const StrSpan branchPrefix = formatOrdisBranchPrefixScratch(
                sArena, mergeParentView, mergeOrSigSpan);

            // The promoted conclusion depends on every case, so it carries the
            // union of the triggering derivation's levels, every contributing
            // case's current or saved derivation levels, and every refuted
            // case's refutation levels saved at its retirement
            // (D-470). A live case has its current level row; a frozen case
            // has the row its freeze saved for every expression it booked
            // (D-922).
            int mergedLevels[256];
            int32_t mergedLevelCount = 0;
            const auto mergeLevelRun = [&](const auto& table, int32_t row) {
                for (int32_t k = 0; k < table.runLen(row); ++k) {
                    const int level = table.valueAt(row, k);
                    if (level >= 0) mergedLevelCount = insertLevelSorted(
                        mergedLevels, mergedLevelCount, level, 256);
                }
            };
            for (int32_t k = 0; k < addExpressionLevelCount; ++k) {
                if (addExpressionLevels[k] >= 0) mergedLevelCount = insertLevelSorted(
                    mergedLevels, mergedLevelCount, addExpressionLevels[k], 256);
            }
            // The cases are conditional proofs. Discharging this cohort
            // uses its own OR source, independently of who executed a case.
            const int32_t sourceLevels = memoryBlock.orPendingLevels.lookup(mergeCohortId);
            if (sourceLevels != 0) mergeLevelRun(memoryBlock.orPendingLevels, sourceLevels);
            for (int32_t j = 0; j < mergeRunLen; ++j) {
                const StrSpan disjunct = memoryBlock.lbStateInterner.decodeView(
                    memoryBlock.orBookkeeping.valueAt(mergeObId, j));
                const StrSpan branchScope = formatOrdisBranchValidityScratch(
                    sArena, branchPrefix, disjunct);
                const NameId branch = memoryBlock.nameMap.lookup(branchScope);
                const StatementKey key{ contributionId, branch };
                const int32_t current = memoryBlock.intStatementLevelsMap.lookup(key);
                const int32_t saved = memoryBlock.lbMemory.closedOrGoalLevels.lookup(key);
                assert((current != 0 || saved != 0)
                    && "I-291: every counted OR case has a current or a saved level row at convergence");
                if (current != 0) mergeLevelRun(memoryBlock.intStatementLevelsMap, current);
                else mergeLevelRun(memoryBlock.lbMemory.closedOrGoalLevels, saved);
            }
            const int32_t retiredRow = memoryBlock.orRetiredDisjuncts.lookup(mergeCohortId);
            if (retiredRow != 0) {
                for (int32_t j = 0; j < memoryBlock.orRetiredDisjuncts.runLen(retiredRow); ++j) {
                    const LbStatePairKey record = Codec<LbStatePairKey>::decode(
                        memoryBlock.orRetiredDisjuncts.valueAt(retiredRow, j));
                    const StrSpan disjunct = memoryBlock.lbStateInterner.decodeView(
                        static_cast<int32_t>(record.high));
                    const StrSpan branchScope = formatOrdisBranchValidityScratch(
                        sArena, branchPrefix, disjunct);
                    const NameId branch = memoryBlock.nameMap.lookup(branchScope);
                    assert(branch != 0 && "a retired case keeps its interned scope");
                    const NameId refutation = memoryBlock.nameMap.lookup(
                        negateOrCaseAssumption(disjunct, sArena));
                    assert(refutation != 0 && "a retired case keeps its interned refutation");
                    const int32_t saved = memoryBlock.lbMemory.closedOrGoalLevels.lookup(
                        StatementKey{ refutation, branch });
                    assert(saved != 0
                        && "a retired case's refutation levels are saved at its retirement");
                    mergeLevelRun(memoryBlock.lbMemory.closedOrGoalLevels, saved);
                }
            }
            if (mergedLevelCount == 0)
                mergedLevels[mergedLevelCount++] = -1;
            insertInternalStatement(resultMail, memoryBlock.nameMap,
                addExpression, mergeParentView, mergedLevels, mergedLevelCount);

            // The seen-disjunct payloads are read straight off the orBookkeeping
            // run in decoded-lex storage order (I-93) via valueAt — byte-identical
            // to the former std::set<std::string> (DecodedIdLess == std::string
            // lex, and lbStateInterner dedups so the ids, hence the strings, are
            // unique). No lbStateInterner mint occurs after insertSorted, and
            // removeExpressionFromMemoryBlock does only non-minting nameMap.lookup,
            // so the decodeView spans and the run stay stable across both loops.

            if (parameters.trackHistory) {
                // D-36 spec'd `or convergence` row layout:
                //   <C> <parent> or convergence <OR> <parent>
                //                                <C> <branch_D1>
                //                                <C> <branch_D2>
                //                                ...
                //                                <C> <branch_DK>
                // The verifier (check_or_convergence) requires each
                // (C, branch_Di) ingredient to have its own chapter row.
                // Branch derivations of C remain in exprOriginMap because
                // removeExpressionFromMemoryBlock(state=0) below touches
                // only intEncodedStatements; buildStack therefore renders
                // them naturally when it recurses on each new ingredient.
                // L3: "or convergence" antecedents into a bounded stack
                // OriginDep[]. Antecedent 0 spans mergeOrSigSpan / mergeParentView
                // directly; each branch antecedent concats branchPrefix + djView
                // onto the string-scratch arena (explicit length), all coexisting
                // under one ScratchScope live to the single door call below. The
                // door mints into originInterner, never these stores (I-3).
                OriginDep mergeDeps[ExecutionParameters::kMaxOriginDeps];
                int mergeDepN = 0;
                mergeDeps[mergeDepN++] = { mergeOrSigSpan, mergeParentView };
                ScratchScope mcScope(sArena);
                for (int32_t j = 0; j < mergeRunLen; ++j) {
                    const int32_t djId = memoryBlock.orBookkeeping.valueAt(mergeObId, j);
                    const StrSpan djView = memoryBlock.lbStateInterner.decodeView(djId);
                    const StrSpan branchValidity = formatOrdisBranchValidityScratch(
                        sArena, branchPrefix, djView);
                    assert(mergeDepN < ExecutionParameters::kMaxOriginDeps && "or convergence origin chain exceeds kMaxOriginDeps");
                    const NameId branch = memoryBlock.nameMap.lookup(branchValidity);
                    assert(branch != 0);
                    const StatementKey target{ contributionId, branch };
                    const int64_t* support = memoryBlock.lbMemory.orSupportFacts.find(target);
                    if (support == nullptr) {
                        mergeDeps[mergeDepN++] = { addExpression, branchValidity };
                    } else {
                        const StatementKey fact = Codec<StatementKey>::decode(*support);
                        mergeDeps[mergeDepN++] = { memoryBlock.nameMap.decodeView(fact.orig),
                                                  memoryBlock.nameMap.decodeView(fact.validity) };
                        // The bridging equalities are booked only with history.
                        const int32_t row = parameters.trackHistory
                            ? memoryBlock.lbMemory.orSupportEqualities.lookup(target) : 0;
                        assert((row != 0) == parameters.trackHistory);
                        for (int32_t k = 0; row != 0 && k < memoryBlock.lbMemory.orSupportEqualities.runLen(row); ++k) {
                            const StatementKey equality = Codec<StatementKey>::decode(
                                memoryBlock.lbMemory.orSupportEqualities.valueAt(row, k));
                            assert(mergeDepN < ExecutionParameters::kMaxOriginDeps && "or convergence origin chain exceeds kMaxOriginDeps");
                            mergeDeps[mergeDepN++] = { memoryBlock.nameMap.decodeView(equality.orig),
                                                      memoryBlock.nameMap.decodeView(equality.validity) };
                        }
                    }
                }
                // Retired-branch ingredients: a reduced cohort (dead-branch
                // retirement shrank the count) still accounts for every
                // flattened disjunct — each retired branch contributes the
                // reductio ingredient (its asserted disjunct's negation at
                // the recorded shallowest known scope) instead of a branch
                // derivation of C. Spans: the negation rides mcArena (live to
                // the door call), the scope is a NameMap decodeView (the door
                // mints into originInterner only, I-3), the disjunct bytes
                // are lbStateInterner cold pages (append-stable).
                {
                    const int32_t retRow =
                        memoryBlock.orRetiredDisjuncts.lookup(mergeCohortId);
                    if (retRow != 0) {
                        const int32_t retN =
                            memoryBlock.orRetiredDisjuncts.runLen(retRow);
                        for (int32_t j = 0; j < retN; ++j) {
                            const LbStatePairKey rec =
                                Codec<LbStatePairKey>::decode(
                                    memoryBlock.orRetiredDisjuncts.valueAt(
                                        retRow, j));
                            const StrSpan retDj =
                                memoryBlock.lbStateInterner.decodeView(
                                    static_cast<int32_t>(rec.high));
                            const StrSpan retNeg = negateOrCaseAssumption(retDj, sArena);
                            assert(mergeDepN < ExecutionParameters::kMaxOriginDeps
                                && "or convergence origin chain exceeds kMaxOriginDeps");
                            mergeDeps[mergeDepN++] = { retNeg,
                                memoryBlock.nameMap.decodeView(
                                    static_cast<NameId>(rec.low)) };
                        }
                    }
                }
                // Shared ancestor support can occur in several cases. Keep
                // each exact cited pair once; case reconstruction is scoped.
                int uniqueCount = 0;
                for (int j = 0; j < mergeDepN; ++j) {
                    bool seen = false;
                    for (int k = 0; k < uniqueCount; ++k)
                        seen = seen || (equalSpans(mergeDeps[j].original, mergeDeps[k].original)
                            && equalSpans(mergeDeps[j].validity, mergeDeps[k].validity));
                    if (!seen) mergeDeps[uniqueCount++] = mergeDeps[j];
                }
                mergeDepN = uniqueCount;
                // KEY as spans (addExpression + the mergeParentView slice).
                addInternalMailOrigin(resultMail,
                          memoryBlock.originInterner,
                          addExpression, mergeParentView,
                          OriginTag::orConvergence, mergeDeps, mergeDepN,
                          maxOriginsCap());
            }

            // 2. Remove `addExpression` from each of the N branch scopes via the
            //    standard removal procedure. The bookkeeping run holds the disjunct
            //    payload bodies (e.g. "((=[2,repl_lev_1_0]))"); each branch
            //    validity "<prefix><dj>" is built on the scratch arena and fed to
            //    the StrSpan door — no transient EncodedExpression, no per-branch
            //    heap std::string.
            const int mergeMaxOrigins = maxOriginsCap();
            for (int32_t j = 0; j < mergeRunLen; ++j) {
                const int32_t djId = memoryBlock.orBookkeeping.valueAt(mergeObId, j);
                const StrSpan djView = memoryBlock.lbStateInterner.decodeView(djId);
                const StrSpan branchValidity = formatOrdisBranchValidityScratch(
                    sArena, branchPrefix, djView);
                // Ship the branch derivation's history BEFORE the removal
                // erases its delta row: fillMailOut walks only the per-step
                // delta, and the cohort's last-released branch converges in
                // the step it derives, so its `equality1` (or other) line
                // would otherwise never reach a descendant that later walks
                // this convergence row (D-286 contract; I-64 sanctioned
                // writer; D-311).
                const NameId branch = memoryBlock.nameMap.lookup(branchValidity);
                const StatementKey target{ contributionId, branch };
                const int64_t* support = memoryBlock.lbMemory.orSupportFacts.find(target);
                if (support != nullptr) {
                    const StatementKey fact = Codec<StatementKey>::decode(*support);
                    proofHistory.copyOriginRowsToMailOut(memoryBlock, memoryBlock.nameMap.decodeView(fact.orig),
                        memoryBlock.nameMap.decodeView(fact.validity), mergeMaxOrigins);
                    // The bridging equalities are booked only with history.
                    const int32_t row = parameters.trackHistory
                        ? memoryBlock.lbMemory.orSupportEqualities.lookup(target) : 0;
                    assert((row != 0) == parameters.trackHistory);
                    for (int32_t k = 0; row != 0 && k < memoryBlock.lbMemory.orSupportEqualities.runLen(row); ++k) {
                        const StatementKey equality = Codec<StatementKey>::decode(
                            memoryBlock.lbMemory.orSupportEqualities.valueAt(row, k));
                        proofHistory.copyOriginRowsToMailOut(memoryBlock, memoryBlock.nameMap.decodeView(equality.orig),
                            memoryBlock.nameMap.decodeView(equality.validity), mergeMaxOrigins);
                    }
                } else {
                    proofHistory.copyOriginRowsToMailOut(memoryBlock, addExpression,
                        branchValidity, mergeMaxOrigins);
                }
                if (rowRemovals != nullptr) {
                    rowRemovals->stage(addExpression, branchValidity, memoryBlock);
                } else {
                    gl::StatementRegistryOperations::removeExpressionFromMemoryBlock(
                        addExpression, branchValidity,
                        memoryBlock, /*state=*/0);
                }
            }
        }
}
