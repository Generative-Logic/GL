/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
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
#include <cstdlib>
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
class CaseProcessor;
class DisintegrationProcessor;
class ProofHistory;
class WatchProcessor;
namespace tests { struct OrImplicationProcessorFixture; }

/// @brief The representative of an OR entry with several fact carriers: the
///        one carrier the refuter choice can take from it.
///
/// @details
/// `OrImplicationProcessor::orEntryRepresentative` computes it; a drain pass
/// keeps it per entry in an `OrCarrierMemo`. `owner` is the carrier's packed
/// (original, scope) key, zero when phase 3 ignores the scope of every
/// carrier; `local` is one when the carrier is local (its own flag, or the
/// equalities rewriting it into the entry's form are the block's own);
/// `carriers` is the entry's fact carrier count when it was computed, which a
/// reuse inside the pass asserts unchanged. Trivially copyable, sixteen
/// bytes, no padding.
struct OrCarrierChoice {
    int64_t owner;
    int32_t local;
    int32_t carriers;
};

/// @brief Entry key -> representative, for one drain pass of the OR
///        exclusion (`OrImplicationProcessor::drainOrImplications`): scratch,
///        released with the pass.
using OrCarrierMemo = TypedColdMap<int64_t, OrCarrierChoice>;

/// @brief Or Implication Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class OrImplicationProcessor {
friend struct tests::OrImplicationProcessorFixture;
public:
/// @brief Bind inputs for or implication processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param blockIdentity Borrowed LogicBlockIdentity interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
OrImplicationProcessor(LogicBlockIdentity& blockIdentity, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, HashRuleClassifier& hashRuleClassifier, const ProverParameters& parameters, CaseLedger& caseLedger, CaseProcessor& caseProcessor, DisintegrationProcessor& disintegrationProcessor, ProofHistory& proofHistory, WatchProcessor& watchProcessor);

private:
/// @brief Retire symmetric duplicate exclusion sources before matching.
///
/// @details Reuses source canonical ids and paged scratch sorting. Groups never
/// cross source scopes. The source of the largest open cohort wins, with the
/// existing signature tie-break; absent open cohorts, source insertion order wins.
/// @param body Owning resident block with current equality classes.
/// @param trackInIndex True when incremental symmetric-source indexes in `OrImplicationMatchIndex` are maintained.
/// @return Void.
/// @invariant Original leaves, levels, locality and history are never transferred.
/// @see canonicalOrIdAtScope; retireOrImplicationSource.
void retireDuplicateOrSources(Memory& body, bool trackInIndex = true);

public:
/// @brief Preserve a finalized OR and its ordered complementary leaves.
/// @details Only an admitted positive category-or row can be a source. Levels
/// and locality come from the paired known registries after canonical admission.
/// Existing sources keep their payload; a newly local owner queues a recheck.
/// @param mb Owning block and finalized known-statement registries.
/// @param statement Admitted positive compiled OR with actual argument ids.
/// @param publicationMail Retained for caller signature compatibility; ignored because conjunction refutations evaluate on demand.
/// @return Void.
void registerOrImplicationSource(Memory& mb, const IntEncodedExpr& statement,
            ColdMail* publicationMail = nullptr);

private:
/// @brief Build newly needed signed-core views and reconcile staged changes.
/// @details Source events are collected before one scan for all new cores.
/// Existing core arrivals avoid that scan. Canonical changes settle before
/// exact complementary-template buckets queue comparable source scopes.
/// @param mb Owning block and its canonical and derived OR state.
/// @return Void.
void prepareOrImplicationMatches(Memory& mb);

private:
/// @brief Unlink one active source and facts no longer used by any source.
/// @details Watch views and ordinary fact views sharing an owner are distinct.
/// Every posting loses reachability immediately; payload compaction is batched.
/// @param mb Owning block and canonical/derived OR state.
/// @param sourceKey Active original OR and source scope.
/// @return Void.
void retireOrImplicationSource(Memory& mb, int64_t sourceKey);

public:


public:
/// @brief Activate a residual OR only after its deposit is admitted.
/// @details An existing ancestor supplies the continuation at its own scope.
/// Canonical duplicate refusals reuse the deposit chooser; other refused
/// deposits remain absent. Case-disintegration flags are independent.
/// @param mb Owning block.
/// @param original Stable original residual text.
/// @param scope Offered scope.
/// @param registeredOriginal Canonical id returned by the deposit door, or zero.
/// @param publicationMail Retained for caller signature compatibility; ignored because conjunction refutations evaluate on demand.
/// @return True if an admitted form supplies the source.
bool activateOrImplicationContinuation(Memory& mb, StrSpan original,
            NameId scope, NameId registeredOriginal = 0, ColdMail* publicationMail = nullptr);

private:
/// @brief Select deterministic refuters and compatible scopes for one reduction.
/// @details Canonical views may be prepared, but no known facts, proof history,
/// mail or source retirement are produced. A negative match leaves no firing.
/// Candidates are the fact carriers of the matching entries; the locality of
/// a spelling's rewrite equalities, and of the source's own, is computed here.
/// An entry with several carriers contributes its representative
/// (`orEntryRepresentative`), computed once per drain pass when @p memo is
/// given.
/// @param mb Owning block with prepared canonical matching state.
/// @param sourceKey Original OR and source scope.
/// @param lookupScope Candidate effective scope.
/// @param selection Stack-owned result, consumed only when this returns true.
/// @param memo The drain pass's representatives, or null outside a drain pass.
/// @return True when a scope-compatible reduction was selected.
bool selectOrImplication(Memory& mb, int64_t sourceKey, NameId lookupScope,
            OrImplicationSelection& selection, OrCarrierMemo* memo = nullptr);

/// @brief The representative of an OR entry: the first carrier of the tie
///        order that is local, else the first whose scope phase 3 does not
///        ignore.
///
/// @details
/// The tie order is the carriers' spelling, then their owner scope (a strict
/// total order: distinct carriers differ in one of them). The walk visits the
/// carriers in that order and ends at the first local one: a carrier at a
/// scope phase 3 ignores is skipped, any other one is local when its own
/// known-statement flag says so or when the equalities rewriting its
/// spelling into the entry's form are the block's own (`rewriteLocalAt`,
/// computed only for a carrier the walk reaches). Every candidate an entry
/// offers has the entry's scope and form, and among non-local candidates the
/// refuter order of `selectOrImplication` is the tie order, so the full walk
/// (every visited carrier offered in turn) leaves the same choice as offering
/// this representative alone. The first few carriers are found by one scan
/// each; a longer walk sorts the carriers once. Reads the block only (the
/// locality check reads the classes); scratch on @p arena, released on
/// return.
///
/// @param mb            Owning block with prepared canonical matching state.
/// @param index         The block's OR matching index.
/// @param entryKey      A live entry with a fact posting.
/// @param scope         The entry's scope.
/// @param canonicalId   The entry's canonical form.
/// @param carrierCount  The entry's fact carrier count (asserted).
/// @param arena         Page-tier scratch of the calling slot.
/// @return The representative with @p carrierCount; `owner` zero when phase 3
///         ignores the scope of every carrier.
/// @invariant Heap-free; no ScratchScope of @p arena opened by the caller is
///            touched.
/// @see selectOrImplication, OrCarrierMemo.
OrCarrierChoice orEntryRepresentative(Memory& mb, const OrImplicationMatchIndex& index,
            int64_t entryKey, NameId scope, NameId canonicalId, int32_t carrierCount,
            ScratchArena& arena);

private:
/// @brief Materialize a selection through the existing checked firing path.
/// @details Applies ordinary hypothetical-scope gates, creates only selected
/// equality/proof records and mail, and retains the original retirement order.
/// @param mb The unchanged block from the successful selection call.
/// @param selection Successful selection for immediate consumption.
/// @param output Live internal-mail output for this processing phase.
/// @return True when the head is known or accepted for delivery.
bool materializeOrImplication(Memory& mb,
            const OrImplicationSelection& selection, ColdMail& output);

private:
/// @brief Select and materialize one scoped OR reduction without repeat matching.
/// @details The stack record contains ids and bounded values only. Selection
/// and materialization run consecutively against the same block state.
/// @param mb Owning block with prepared matching views.
/// @param sourceKey Original OR and source scope.
/// @param lookupScope Candidate effective scope.
/// @param output Live internal-mail output for this processing phase.
/// @param memo The drain pass's entry representatives, or null.
/// @return True when the selected head is known or accepted for delivery.
bool evaluateOrImplication(Memory& mb, int64_t sourceKey,
            NameId lookupScope, ColdMail& output, OrCarrierMemo* memo = nullptr);

public:
/// @brief Reconcile and evaluate staged OR work until no fresh event remains.
/// @details Stable logical identities survive source retirement and index
/// recycling. Parent scopes are considered before their descendants; new
/// canonical twins are reconciled in the next pass through the same drain.
/// Each pass deduplicates its current events, but a later fact or class change
/// can require evaluating the same source and scope again. Each pass evaluates
/// staged on-demand conjunction refutations (`evaluateConjunctionRefutations`,
/// D-1166) before ordinary OR exclusions so
/// refutations fire even if an exclusion retires the source in the same pass.
/// Each pass keeps each entry's representative (`OrCarrierMemo`). Its carriers stay: inside a pass
/// no fact view is bound (arrivals and twins bind at the next preparation),
/// and a source retirement erases only the fact views of a core no source
/// watches any more, whose entries no later evaluation of the pass visits.
/// The locality it was chosen by stays too, although a materialization
/// commits rows. A carrier's own flag keeps its first value
/// (`upsertStatementKey`). The rewrite locality (`rewriteLocalAt` ->
/// `WatchProcessor::canonicalWatchFormAt` -> `appliedEqualityIsLocal` ->
/// `equalityRowVerdict`) reads only the local flag of positive equality rows
/// `(=[x,y])` between two distinct members of one class of the scope's view
/// (a member and its representative, or two members) on the scope chain;
/// negated rows are not read. The classes do not change inside a pass, and
/// the only rows a materialization commits there are the canonical twins of
/// rewritten refuters and the mirrors of negated-equality twins. The twin of
/// a positive equality refuter is its canonical form at the entry's scope,
/// and both sides of a known equality lie in one class of that view (the
/// class door refreshes the canonical view at every membership change, and
/// earlier twins are canonical themselves), so the twin is reflexive,
/// `(=[c,c])`, and never a row the locality check reads.
/// @param mb Owning block and staged OR state.
/// @param output Caller-selected live internal-mail output.
/// @return Void.
void drainOrImplications(Memory& mb, ColdMail& output);

private:
/// @brief Test whether @p expr is a syntactically reflexive bare-token equality `(=[t,t])`.
/// @details Exact C++ mirror of Python's `is_reflexive_equality_expression` and
/// `_is_reflexive_equality`: accepts only `(=[t,t])` with a non-empty token `t`
/// containing no `(`, `)`, `[`, `]`, or `,`.
/// @param expr Candidate expression span (without `u_` stripping or allocation).
/// @return True iff @p expr is a bare-token reflexive equality `(=[t,t])`.
/// @invariant Pure read; allocates and mints nothing.
static bool isReflexiveEqualitySpan(StrSpan expr);

private:
/// @brief Select the best visible fact refuter matching a canonical complementary template.
/// @details Walks `FactScopes` and `FactKey` at @p lookupScope and its ancestors,
/// applying the exact carrier tie-break order (local first, shallower scope,
/// smaller original spelling, smaller owner scope, smaller effective scope).
/// Multi-carrier entries offer their representative (`orEntryRepresentative`),
/// cached per pass in @p memo.
/// @param mb Owning block with prepared canonical matching state.
/// @param index The block's OR matching index.
/// @param templateId Canonical complementary template id to match in `FactScopes`.
/// @param canonicalId Canonical complementary expression id expected on matched entries.
/// @param lookupScope Deepest scope allowed to supply the refuting fact.
/// @param arena Page-tier scratch arena for multi-carrier walks.
/// @param memo Drain-pass entry representatives, or null outside a drain pass.
/// @return Winning refuter, or a record with `owner == 0` when none matches.
/// @invariant Read-only on block facts and classes; heap-free.
/// @see selectOrImplication, evaluateConjunctionRefutations, orEntryRepresentative.
OrImplicationRefuter selectOrFactRefuter(Memory& mb, const OrImplicationMatchIndex& index,
            int32_t templateId, NameId canonicalId, NameId lookupScope,
            ScratchArena& arena, OrCarrierMemo* memo);

private:
/// @brief Evaluate and materialize on-demand conjunction refutations for one OR source at a scope.
/// @details Replaces eager conjunction-refutation compacts (`activateDirectOrRefutations`,
/// D-844 `drainRespelledOrSources`) by matching prepared member templates from
/// `LogicalEntity::conjunctionRefutations` against known facts and reflexive
/// equalities `(=[t,t])` at @p lookupScope. Newly refuted `!(andLeaf*)` heads
/// are emitted into @p output with `expansion` and `implication` history (plus
/// `equality1` when the OR is respelled at @p lookupScope), without publishing
/// compact statements into `overallHashMemory` and without retiring @p sourceKey.
/// @param mb Owning block with prepared canonical matching views.
/// @param sourceKey Active original OR and source scope.
/// @param lookupScope Candidate effective scope at or below the source scope.
/// @param output Live internal-mail output for this processing phase.
/// @param memo Drain-pass entry representatives, or null outside a drain pass.
/// @return True iff at least one newly refuted negated conjunction leaf was emitted.
/// @invariant Never retires @p sourceKey; preserves `_hypo_` isolation and locality gates.
/// @see selectOrFactRefuter, isReflexiveEqualitySpan, drainOrImplications.
bool evaluateConjunctionRefutations(Memory& mb, int64_t sourceKey,
            NameId lookupScope, ColdMail& output, OrCarrierMemo* memo = nullptr);

private:
/// @brief Seed class-scope token postings for canonical OR lookup.
/// @details The initial pass reads each serialized class once; further calls
/// are cache hits. Class additions are handled by stageOrClassMember.
/// @param mb Owning block and current equivalence classes.
/// @param index Derived matching state on the block arena.
/// @return Void.
void buildOrClassDirectory(Memory& mb, OrImplicationMatchIndex& index);

private:
/// @brief Publish a new canonical entry with its form's ordered token stream.
/// @details Tokens of the canonical form stream directly into the index
/// transaction, avoiding a temporary collection and preserving NameMap mint
/// order. The index owns all entry and reverse-token updates; this function
/// owns parsing. A spelling's own rewritten tokens are posted per view
/// (postOrViewTokens).
/// @param mb Owning block and expression interner.
/// @param index Derived matching index receiving the new entry.
/// @param key Canonical expression and effective scope.
/// @param value Settled canonical result from the existing chooser.
/// @return Void.
void publishOrCanonicalCache(Memory& mb, OrImplicationMatchIndex& index,
            int64_t key, OrCanonicalCache value);

private:
private:
/// @brief Whether at least one non-main class-bearing scope is live in phase 3.
/// @details Scans `index.nonMainClassScopes` when `index.nonMainClassScopeCount > 0`
/// so drains skip descendant view projections once all non-main class scopes are ignored.
/// @param mb Owning block and scope tree.
/// @param index Derived matching state.
/// @return True iff at least one non-main class-bearing scope is live in phase 3.
bool hasLiveNonMainClassScope(const Memory& mb, const OrImplicationMatchIndex& index) const;

private:
/// @brief Queue every user of an entry at relevant strict-descendant equality scopes.
/// @details Each user is projected by projectOrUser; queued identities are
/// stable even when view slots are later recycled.
/// @param mb Owning block and scope tree.
/// @param index Derived matching state.
/// @param cacheKey Live canonical expression and lookup scope.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return Void.
void projectOrCacheViews(Memory& mb, OrImplicationMatchIndex& index,
            int64_t cacheKey, bool mayProject = true);

private:
/// @brief Queue one view at the strict-descendant scopes whose classes reach it.
/// @details A class member reaches the view through a token of its entry's
/// canonical form or through a token its own spelling adds to that form.
/// Token and class-scope postings avoid a source-by-scope product; only
/// identities without a live view are queued.
/// @param mb Owning block and scope tree.
/// @param index Derived matching state.
/// @param viewId Live view slot.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return Void.
void projectOrUser(Memory& mb, OrImplicationMatchIndex& index, int32_t viewId, bool mayProject = true);

private:
/// @brief Bind an OR lookup view to the canonical entry of its spelling.
/// @details The entry is keyed by canonical expression and effective scope,
/// so spellings with one canonical form share it. An existing identity keeps
/// its view and entry, including a dirty entry awaiting the drain. A new view
/// posts its rewritten tokens and is projected to reachable descendants.
/// @param mb Owning block, equivalence classes and interners.
/// @param index Derived matching state.
/// @param identity Original owner, leaf role and effective scope.
/// @param originalId Fully instantiated complementary leaf or known fact.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return The live view slot for the supplied identity.
int32_t bindOrCanonicalView(Memory& mb, OrImplicationMatchIndex& index,
            OrViewIdentity identity, NameId originalId, bool mayProject = true);

private:
/// @brief Reuse or create the canonical entry of an expression at a scope.
/// @details One text-only canonicalization (canonicalOrFormIdFast) finds the
/// entry; every spelling with that canonical form at the scope shares it and
/// its token postings, scalar facts and derived OR leaf views alike.
/// @param mb Owning block, classes and interners.
/// @param index Derived matching state.
/// @param originalId Original whole expression in NameMap space.
/// @param scopeId Effective lookup scope.
/// @return Packed canonical-expression/effective-scope entry key.
int64_t ensureOrCanonicalCache(Memory& mb, OrImplicationMatchIndex& index,
            NameId originalId, NameId scopeId);

private:
/// @brief Canonical NameMap id of an expression at a scope, optionally returning its scanned token ids.
/// @details Uses a single substitution-token pass over `canonicalMemberRepresentatives`
/// before falling back to `canonicalFormAtScope`.
/// @param mb Owning block with initialized canonical classes.
/// @param originalId Minted original expression.
/// @param scopeId Effective lookup scope.
/// @param fastToks Optional caller buffer of up to 32 token ids from `originalId`.
/// @param fastTokCount Receives number of token ids stored in @p fastToks.
/// @param fastAllFound Set to true iff every substitution token of `originalId` was found in @p fastToks.
/// @return The original id when it is canonical, else the id of its canonical text.
NameId canonicalOrFormIdFast(Memory& mb, NameId originalId, NameId scopeId,
            NameId* fastToks, int32_t& fastTokCount, bool& fastAllFound);

private:
/// @brief Extract the original expression identifier from a packed statement key.
///
/// @details Reads the upper 32 bits of @p packedStatementKey without touching
/// any block store or interner.
///
/// @param packedStatementKey Packed `(originalId, scopeId)` 64-bit statement key.
/// @return Upper 32-bit original expression `NameId`.
/// @invariant Pure bit extraction; zero allocation and zero minting.
/// @see packedStatementScope, comparePackedStatementKeys.
static GL_FORCEINLINE NameId packedStatementOriginal(int64_t packedStatementKey) {
    return static_cast<NameId>(uint64_t(packedStatementKey) >> 32);
}

/// @brief Extract the validity scope identifier from a packed statement key.
///
/// @details Reads the lower 32 bits of @p packedStatementKey without touching
/// any block store or interner.
///
/// @param packedStatementKey Packed `(originalId, scopeId)` 64-bit statement key.
/// @return Lower 32-bit validity scope `NameId`.
/// @invariant Pure bit extraction; zero allocation and zero minting.
/// @see packedStatementOriginal, comparePackedStatementKeys.
static GL_FORCEINLINE NameId packedStatementScope(int64_t packedStatementKey) {
    return static_cast<NameId>(uint64_t(packedStatementKey));
}

/// @brief Compare two packed statement keys by decoded original text, then decoded scope text.
///
/// @details Skips decoding the original text when both keys share the same
/// `NameId`, matching the deterministic tie-break ordering across matching,
/// carrier selection, draining, and cache refresh (`I-84`).
///
/// @param memoryBlock        Owning resident logic block providing `nameMap`.
/// @param leftStatementKey   Left packed `(originalId, scopeId)` statement key.
/// @param rightStatementKey  Right packed `(originalId, scopeId)` statement key.
/// @return `true` iff @p leftStatementKey orders strictly before @p rightStatementKey.
/// @invariant Non-minting pure read; zero allocation.
/// @see packedStatementOriginal, packedStatementScope.
static GL_FORCEINLINE bool comparePackedStatementKeys(
    const Memory& memoryBlock, int64_t leftStatementKey, int64_t rightStatementKey) {
    const NameId leftOriginalId = packedStatementOriginal(leftStatementKey);
    const NameId rightOriginalId = packedStatementOriginal(rightStatementKey);
    if (leftOriginalId != rightOriginalId) {
        return compareSpans(memoryBlock.nameMap.decodeView(leftOriginalId),
            memoryBlock.nameMap.decodeView(rightOriginalId)) < 0;
    }
    return compareSpans(memoryBlock.nameMap.decodeView(packedStatementScope(leftStatementKey)),
        memoryBlock.nameMap.decodeView(packedStatementScope(rightStatementKey))) < 0;
}

/// @brief Copy the decoded text of @p nameId onto @p stringArena.
///
/// @details Isolates decoded `NameMap` text onto caller-owned string scratch so
/// subsequent `NameMap` mints cannot invalidate the held string (`I-3`).
///
/// @param memoryBlock Owning resident logic block providing `nameMap`.
/// @param nameId      Interned `NameId` to copy.
/// @param stringArena String-tier scratch arena owning the copied buffer.
/// @return `ScratchString` holding an owned copy of the decoded text.
/// @invariant Zero heap allocation; non-minting.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
static GL_FORCEINLINE ScratchString copyNameIdToScratch(
    const Memory& memoryBlock, NameId nameId, ScratchArena& stringArena) {
    const StrSpan decodedView = memoryBlock.nameMap.decodeView(nameId);
    return ScratchString::copyFrom(stringArena, decodedView.ptr, decodedView.len);
}

/// @brief Active origin-history retention cap for the current run mode.
///
/// @details Returns `compressor_max_origins_per_expr` under compressor mode and
/// `max_origin_per_expr` otherwise.
///
/// @return Positive maximum origins retained per expression key.
/// @invariant Pure read; zero allocation.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
GL_FORCEINLINE int maxOriginsCap() const {
    return parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr
        : parameters.max_origin_per_expr;
}

/// @brief Instantiate every prepared conjunction-refutation premise for one positive `and` leaf.
///
/// @details Asserts `conjunctionRefutationsPrepared`, returns immediately when
/// the entity holds no rows, binds formal signature arguments to the
/// `u_`-prefixed @p leafExpression, and for each row substitutes the member
/// expression, strips `u_`, negates it onto @p stringArena, and invokes
/// @p callback with `(rowIndex, premiseClean)`.
///
/// @tparam Callback          Callable accepting `(int32_t rowIndex, StrSpan premiseClean)`.
/// @param conjunctionEntity  Compiled `EntityCategory::And` definition owning `conjunctionRefutations`.
/// @param leafExpression     Positive `and`-category leaf expression span.
/// @param stringArena        String-tier scratch arena receiving substituted spans.
/// @param callback           Synchronous callback invoked per instantiated refutation premise.
/// @return Nothing.
/// @invariant Zero heap allocation; allocates only inside @p stringArena.
/// @see evaluateConjunctionRefutations, prepareOrImplicationMatches, bindOrSourceViews.
template <class Callback>
static GL_FORCEINLINE void forEachAndLeafRefutation(
    const StaticLogicalEntity& conjunctionEntity, StrSpan leafExpression,
    ScratchArena& stringArena, Callback&& callback);

/// @brief Whether @p expressionText is a symmetric compiled OR compact expression.
///
/// @details Tests both `CompactExpressionSyntax::isOrCompactSpan` and that the
/// compiled entity carries a non-zero `symmetricDigitSlots[0]`.
///
/// @param expressionText Candidate OR expression text span.
/// @return `true` iff @p expressionText denotes a symmetric compiled OR compact.
/// @invariant Pure read; zero allocation and zero minting.
/// @see retireDuplicateOrSources, prepareOrImplicationMatches.
bool isSymmetricOrExpression(StrSpan expressionText) const;

/// @brief Validate source existence, scope activity, and optional `and`-leaf flag before evaluation.
///
/// @details Executes the shared gating preamble for `selectOrImplication` and
/// `evaluateConjunctionRefutations`: checks `mb.orImplications.find(sourceKey)`,
/// optional `OrImplications::HasAndLeaf` requirement, ignored lookup scope,
/// refuted `_ordis_` branch ancestor, ancestor-scope assertion, and ignored
/// source scope. Writes the copied `OrImplicationSource` into @p sourceOut when
/// all gates pass.
///
/// @param memoryBlock    Owning resident logic block.
/// @param sourceKey      Active original OR and source scope packed key.
/// @param lookupScopeId  Candidate effective scope at or below the source scope.
/// @param requireAndLeaf When `true`, requires `OrImplications::HasAndLeaf` on the source.
/// @param sourceOut      Receives the source record copy on success.
/// @return `true` iff evaluation may proceed at @p lookupScopeId.
/// @invariant Pure read except `refutedOrBranchAtOrAbove` staging; zero heap allocation.
/// @see selectOrImplication, evaluateConjunctionRefutations.
bool canEvaluateOrSourceAt(
    Memory& memoryBlock, int64_t sourceKey, NameId lookupScopeId,
    bool requireAndLeaf, OrImplicationSource& sourceOut) const;

/// @brief Resolve the canonical `NameId` cached for an OR source at @p lookupScopeId.
///
/// @details Looks up leaf view zero of @p sourceKey at @p lookupScopeId, binds
/// the source views lazily on a miss, asserts the view and settled cache entry
/// are valid, and returns the entry's canonical `NameId`.
///
/// @param memoryBlock   Owning resident logic block.
/// @param matchIndex    Block OR-implication matching index.
/// @param sourceKey     Active original OR and source scope packed key.
/// @param lookupScopeId Effective scope at or below the source scope.
/// @return Settled canonical `NameId` of @p sourceKey at @p lookupScopeId.
/// @invariant Zero heap allocation; loud assertion if view binding or cache lookup fails.
/// @see selectOrImplication, evaluateConjunctionRefutations, bindOrSourceViews.
NameId resolveOrSourceCanonicalId(
    Memory& memoryBlock, OrImplicationMatchIndex& matchIndex,
    int64_t sourceKey, NameId lookupScopeId);

/// @brief Collect all live fact-carrier owners posted on one OR canonical entry.
///
/// @details Iterates `OrPostingKind::CacheUsers` for @p entryKey, asserts every
/// user slot is live, appends each fact user's owner key to @p carriersOut, and
/// asserts that the collected count equals @p expectedCarrierCount (positive).
///
/// @param matchIndex           Block OR-implication matching index.
/// @param entryKey             Canonical cache entry key with fact postings.
/// @param expectedCarrierCount Expected positive fact-carrier count stored on the entry.
/// @param carriersOut          Output vector receiving collected fact owner keys.
/// @return Nothing.
/// @invariant Read-only on @p matchIndex; zero heap allocation.
/// @see orEntryRepresentative, selectOrFactRefuter.
static void collectEntryFactCarriers(
    const OrImplicationMatchIndex& matchIndex, int64_t entryKey,
    int32_t expectedCarrierCount, PagedVector<int64_t>& carriersOut);

/// @brief Copy every source literal leaf text onto @p stringArena and record borrowed spans.
///
/// @details Iterates `0..sourceRecord.leafCount - 1`, copies each leaf literal
/// from `memoryBlock.nameMap` into @p leafCopiesOut on @p stringArena, and
/// populates @p leafSpansOut pointing at those owned scratch copies so later
/// `NameMap` mints cannot dangle them (`I-3`).
///
/// @param memoryBlock   Owning resident logic block holding `orImplications` and `nameMap`.
/// @param sourceRecord  Source record supplying `leafStart` and `leafCount`.
/// @param stringArena   String-tier scratch arena owning the copied leaf strings.
/// @param leafCopiesOut Caller buffer holding at least `sourceRecord.leafCount` `ScratchString` slots.
/// @param leafSpansOut  Caller buffer holding at least `sourceRecord.leafCount` `StrSpan` slots.
/// @return Nothing.
/// @invariant Non-minting, zero heap allocation.
/// @see prepareOrImplicationMatches, evaluateConjunctionRefutations, bindOrSourceViews.
static void copySourceLeafSpansToScratch(
    const Memory& memoryBlock, const OrImplicationSource& sourceRecord,
    ScratchArena& stringArena, ScratchString* leafCopiesOut, StrSpan* leafSpansOut);

/// @brief Populate sorted non-negative OR source levels and optional canonical watch bridge.
///
/// @details Inserts all non-negative levels from @p sourceRecord into
/// @p levelsOut (capacity `256`), and when @p canonicalSourceId differs from
/// @p sourceOriginalId invokes `WatchProcessor::canonicalWatchFormAt` at
/// @p lookupScopeId to populate @p sourceBridgeOut and extend @p levelsOut.
///
/// @param memoryBlock         Owning resident logic block.
/// @param sourceRecord        OR source record supplying stored level indices.
/// @param sourceOriginalId    Original un-rewritten OR `NameId`.
/// @param canonicalSourceId   Canonical OR `NameId` at @p lookupScopeId.
/// @param lookupScopeId       Effective scope at or below the source scope.
/// @param stringArena         String-tier scratch arena receiving bridge text.
/// @param sourceBridgeOut     Receives watch-bridge details when rewritten.
/// @param levelsOut           Caller-owned ascending level buffer (capacity `256`).
/// @param levelCountOut       Reset to `0` and populated with collected levels.
/// @param assertBridgeChanged When `true`, asserts `sourceBridgeOut.changed`.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts bridge canonical text matches @p canonicalSourceId.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
void collectOrSourceLevelsAndBridge(
    Memory& memoryBlock, const OrImplicationSource& sourceRecord,
    NameId sourceOriginalId, NameId canonicalSourceId, NameId lookupScopeId,
    ScratchArena& stringArena, WatchBridge& sourceBridgeOut,
    int* levelsOut, int32_t& levelCountOut, bool assertBridgeChanged);

/// @brief Rewrite a refuter fact's watch twin if needed and optionally merge its levels.
///
/// @details Loads the level run for @p refuterChoice.owner, invokes
/// `canonicalWatchFormAt` and `writeWatchTwinCanonical` whenever
/// `refuterChoice.canonical` differs from the owner's original `NameId`, and
/// inserts all non-negative levels into @p levelsOut when @p contributeLevels
/// is `true`.
///
/// @param memoryBlock      Owning resident logic block.
/// @param refuterChoice    Selected fact refuter entry.
/// @param contributeLevels When `true`, merges non-negative fact levels into @p levelsOut.
/// @param stringArena      String-tier scratch arena for watch-bridge rewriting.
/// @param levelsOut        Caller-owned ascending level buffer (capacity `256`).
/// @param levelCountOut    Current level count updated in place when @p contributeLevels is `true`.
/// @return `true` iff the fact required canonical watch-bridge rewriting.
/// @invariant Zero heap allocation; asserts non-zero level row and matching canonical lookup.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
bool mergeFactRefuterLevelsAndRewriteTwin(
    Memory& memoryBlock, const OrImplicationRefuter& refuterChoice,
    bool contributeLevels, ScratchArena& stringArena,
    int* levelsOut, int32_t& levelCountOut);

/// @brief Ship origin history for a known expression at @p targetScopeId with zoom-in if inherited.
///
/// @details Walks upward from @p targetScopeId until `intKnownStatements`
/// contains @p expressionId, copies that owning scope's origin rows to mail-out,
/// and when the owning scope is a strict ancestor records a `OriginTag::zoomIn`
/// row at @p targetScopeId (if absent) and copies it to mail-out as well.
///
/// @param memoryBlock      Owning resident logic block.
/// @param expressionId     Known expression `NameId`.
/// @param targetScopeId    Scope where the expression must be history-visible.
/// @param stringArena      String-tier scratch arena for owned text copies.
/// @param originHistoryCap Active maximum origins retention cap.
/// @return Nothing.
/// @invariant Non-minting on `nameMap`; zero heap allocation.
/// @see materializeOrImplication, evaluateConjunctionRefutations.
void copyKnownOriginVisibleAtScope(
    Memory& memoryBlock, NameId expressionId, NameId targetScopeId,
    ScratchArena& stringArena, int originHistoryCap);

/// @brief Copy original OR source history to mail-out and emit an `equality1` bridge when rewritten.
///
/// @details Always copies origin rows for `(originalSourceText, originalSourceValidity)`
/// to mail-out. When @p canonicalSourceId differs from @p sourceOriginalId,
/// inserts an `OriginTag::equality1` row referencing the original source plus
/// every justifier in @p sourceBridge (if absent) and copies the rewritten
/// source's origin rows to mail-out.
///
/// @param memoryBlock             Owning resident logic block.
/// @param originalSourceText      Original un-rewritten OR text span.
/// @param originalSourceValidity  Original OR scope text span.
/// @param sourceOriginalId        Original OR `NameId`.
/// @param canonicalSourceId       Canonical OR `NameId` at the proof scope.
/// @param canonicalSourceText     Canonical OR text span.
/// @param canonicalSourceValidity Canonical OR proof-scope text span.
/// @param sourceBridge            Equality justifiers from `collectOrSourceLevelsAndBridge`.
/// @param originHistoryCap        Active maximum origins retention cap.
/// @return Nothing.
/// @invariant Zero heap allocation; preserves existing origin rows (`I-216`).
/// @see materializeOrImplication, evaluateConjunctionRefutations, collectOrSourceLevelsAndBridge.
void emitOrSourceEqualityOrigin(
    Memory& memoryBlock, StrSpan originalSourceText, StrSpan originalSourceValidity,
    NameId sourceOriginalId, NameId canonicalSourceId,
    StrSpan canonicalSourceText, StrSpan canonicalSourceValidity,
    const WatchBridge& sourceBridge, int originHistoryCap);

/// @brief Canonical NameMap id of an expression at a scope for OR lookup.
/// @details A text-only call of the shared chooser with the OR equality and
/// inequality opt-in: no justifiers, locality or levels are built. The text
/// equals the form canonicalWatchFormAt produces with evidence.
/// @param mb Owning block with initialized canonical classes.
/// @param originalId Minted original expression.
/// @param scopeId Effective lookup scope.
/// @return The original id when it is canonical, else the id of its canonical text.
NameId canonicalOrFormId(Memory& mb, NameId originalId, NameId scopeId);

private:
/// @brief Whether the equalities rewriting a spelling into its entry's form are local.
/// @details Computed when a firing considers the spelling, from the current
/// classes, with the lookup canonicalization of canonicalWatchFormAt. The
/// rewritten text must be the entry's canonical form.
/// @param mb Owning block with initialized canonical classes.
/// @param originalId A spelling that differs from the canonical form.
/// @param scopeId The entry's effective scope.
/// @param canonicalId The entry's canonical form.
/// @return True when an applied equality is this block's own.
/// @invariant Every spelling of an entry rewrites to the entry's canonical form.
bool rewriteLocalAt(Memory& mb, NameId originalId, NameId scopeId, NameId canonicalId);

private:
/// @brief Post the substitution tokens a view's spelling adds to its canonical form.
/// @details Both texts are copied before token ids are minted. A canonical
/// spelling adds no token. These tokens let a class change on a rewritten
/// member dirty the entry or project only this view.
/// @param mb Owning block and NameMap.
/// @param index Derived matching state.
/// @param viewId Live view slot of the spelling.
/// @param originalId The view's original expression.
/// @param canonicalId Canonical form of the view's entry.
/// @return Void.
void postOrViewTokens(Memory& mb, OrImplicationMatchIndex& index,
            int32_t viewId, NameId originalId, NameId canonicalId);

private:
/// @brief Derive ordered complementary views from one canonical whole OR.
/// @details Canonicalizing the parent rewrites all argument occurrences,
/// including equality leaves; refuter views use the same equality opt-in.
/// The compiled registry supplies the existing ordered flattening operation.
/// When `HasAndLeaf` is set and `!parameters.ban_disintegration`, this also
/// binds one `OrViewIdentity::conjRefutation` watch view per prepared
/// conjunction-refutation member template on the same canonical entry
/// (D-1166).
/// @param mb Owning block and admitted source store.
/// @param index Derived matching state.
/// @param sourceKey Active original OR and source validity.
/// @param scopeId Effective lookup scope at or below the source scope.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return True when the source's leaf views were bound anew at @p scopeId.
bool bindOrSourceViews(Memory& mb, OrImplicationMatchIndex& index,
            int64_t sourceKey, NameId scopeId, bool mayProject = true);

private:
/// @brief Stage the canonical work affected by one class member.
/// @details A class at or above an entry dirties that entry once. A class below
/// an entry projects all its users when the member is a token of the canonical
/// form, and only the users whose spelling adds the member otherwise; sibling
/// scopes never combine.
/// @param mb Owning block and validity tree.
/// @param index Derived matching state with its class directory built.
/// @param memberId Merged class member in NameMap space.
/// @param scopeId Validity of the merged class.
/// @param invalidate Whether to invalidate visible caches in addition to new scope projections.
/// @return Void.
void stageOrClassMember(Memory& mb, OrImplicationMatchIndex& index,
            NameId memberId, NameId scopeId, bool invalidate = true);

private:
/// @brief Settle dirty entries and affected descendant views before matching.
/// @details A dirty entry canonicalizes its own canonical text once. An
/// unchanged form settles in place; a moved form moves every user to the
/// entry of the new form, merging with a live one, and its sources rebind
/// their leaves. Decoded ordering makes canonical-name creation independent
/// of posting order. No stored known fact or premise registry is changed.
/// @param mb Owning block, equivalence classes and interners.
/// @param index Derived matching state and its deduplicated pending work.
/// @param mayProject Cached `hasLiveNonMainClassScope(mb, index)` flag.
/// @return Number of dirty entries sent through the shared canonical chooser.
int32_t refreshOrCanonicalViews(Memory& mb,
            OrImplicationMatchIndex& index, bool mayProject = true);
private:

LogicBlockIdentity& blockIdentity;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
HashRuleClassifier& hashRuleClassifier;
const ProverParameters& parameters;
CaseLedger& caseLedger;
CaseProcessor& caseProcessor;
DisintegrationProcessor& disintegrationProcessor;
ProofHistory& proofHistory;
WatchProcessor& watchProcessor;
};
}
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/case_processor.hpp"
#include "../logical_block/disintegration_processor.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/watch_processor.hpp"
namespace gl {
/// @brief Instantiate every prepared conjunction-refutation premise for one positive `and` leaf.
///
/// @details Asserts `conjunctionRefutationsPrepared`, returns immediately when
/// the entity holds no rows, binds formal signature arguments to the
/// `u_`-prefixed @p leafExpression, and for each row substitutes the member
/// expression, strips `u_`, negates it onto @p stringArena, and invokes
/// @p callback with `(rowIndex, premiseClean)`.
///
/// @tparam Callback          Callable accepting `(int32_t rowIndex, StrSpan premiseClean)`.
/// @param conjunctionEntity  Compiled `EntityCategory::And` definition owning `conjunctionRefutations`.
/// @param leafExpression     Positive `and`-category leaf expression span.
/// @param stringArena        String-tier scratch arena receiving substituted spans.
/// @param callback           Synchronous callback invoked per instantiated refutation premise.
/// @return Nothing.
/// @invariant Zero heap allocation; allocates only inside @p stringArena.
/// @see evaluateConjunctionRefutations, prepareOrImplicationMatches, bindOrSourceViews.
template <class Callback>
GL_FORCEINLINE void OrImplicationProcessor::forEachAndLeafRefutation(
    const StaticLogicalEntity& conjunctionEntity, StrSpan leafExpression,
    ScratchArena& stringArena, Callback&& callback) {
    assert(conjunctionEntity.conjunctionRefutationsPrepared
        && "forEachAndLeafRefutation: conjunction refutations not prepared");
    if (conjunctionEntity.conjunctionRefutations.empty()) return;
    const ScratchString prefixedLeaf =
        gl::DefinitionExpansion::prefixArgumentsWithUScratch(stringArena, leafExpression);
    StrReplacement signatureMapping[ExecutionParameters::MAX_ARITY];
    const int32_t signatureArity = DisintegrationProcessor::bindSignatureArgs(
        conjunctionEntity.signature, StrSpan(prefixedLeaf), signatureMapping);
    for (int32_t rowIndex = 0; rowIndex < conjunctionEntity.conjunctionRefutations.size(); ++rowIndex) {
        const ScratchString memberPrefixed = replaceKeysScratch(
            stringArena, conjunctionEntity.conjunctionRefutations[rowIndex].first,
            signatureMapping, signatureArity);
        const ScratchString memberClean =
            gl::DefinitionExpansion::removeUPrefixScratch(stringArena, StrSpan(memberPrefixed));
        const StrSpan premiseClean =
            gl::DefinitionExpansion::negateScratch(stringArena, StrSpan(memberClean));
        callback(rowIndex, premiseClean);
    }
}
}
