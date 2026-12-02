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
#include "../inference/implication_multiplier.hpp"
#include "../inference/binding_partitions.hpp"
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
#include "../logical_block/hypo_scope_parse.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/collected_record.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/rejection_record.hpp"
#include "../logical_block/rejection_store.hpp"
#include "../logical_block/scanned_token_runs.hpp"
#include "../logical_block/equivalence_span_pair.hpp"
#include "../logical_block/equivalence_rewrite.hpp"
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
#include "../logical_block/phase13_timing_slot.hpp"
#include "../logical_block/watch_ledger.hpp"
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
namespace tests { struct HashRuleInstallerFixture; }
/// @brief Hash Rule Installer operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class HashRuleInstaller {
friend struct tests::HashRuleInstallerFixture;
public:
/// @brief Bind inputs for hash rule installer.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionMarkers Borrowed AdmissionMarkerBuilder interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param implicationMultiplier Borrowed ImplicationMultiplier interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param unaryMemory Borrowed UnaryRuleMemory interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
HashRuleInstaller(AdmissionMarkerBuilder& admissionMarkers, HashRuleClassifier& hashRuleClassifier, ImplicationMultiplier& implicationMultiplier, const ProverParameters& parameters, UnaryRuleMemory& unaryMemory, AdmissionMemory& admissionMemory);

public:
// ==== Rule-index staging (D-333) ==============
        //
        // A direct install door writes one record into a dense CSR pool per
        // call — O(pool tail) each. The install path calls the staging twins
        // below instead; the flush rewrites each touched map ONCE
        // (HashMap::assignAllRunsGenerated) with every key's run merged. The
        // removal path keeps the direct doors and flushes first.























        /// @brief Split an expanded implication text into the spans
        ///        `addToHashMemory` takes — the premise chain, the head and the
        ///        sorted-unique remaining-arg run — the one decomposition the
        ///        install door and the removal share.
        ///
        /// @details
        /// `extractKeyValueKeyScratch` copies the key half onto @p kvArena (the
        /// remaining-arg slices point into that copy, so the caller frames
        /// @p kvArena with a `ScratchScope` that outlives every use of
        /// @p remKeyRun); `extractRemainingArgs` yields the args, inserted
        /// sorted-unique; `disintegrateImplicationSpans` slices the chain
        /// elements and the head straight out of @p impStr (caller-stable).
        /// Zero heap.
        ///
        /// @param impStr     The expanded implication text (stable for the call).
        /// @param kvArena    The string-tier scratch arena for the key copy.
        /// @param chainRun   Out: the premise spans (`MAX_ADMISSION_KEY_ELEMENTS` cap).
        /// @param chainRunN  Out: their number.
        /// @param headSpan   Out: the head span.
        /// @param remKeyRun  Out: the sorted-unique remaining-arg spans
        ///                   (`MAX_ADMISSION_REM_ARGS` cap).
        /// @param remKeyRunN Out: their number.
        /// @see `addToHashMemory`, `removeRuleFromHashMemory`,
        ///      `addExprToMemoryBlock` (the install door).
void decomposeImplicationForInstall(StrSpan impStr, ScratchArena& kvArena,
                                            StrSpan* chainRun, int32_t& chainRunN,
                                            StrSpan& headSpan,
                                            StrSpan* remKeyRun, int32_t& remKeyRunN);

public:
/// @brief Remove one installed rule's ownership from every index of
        ///        one rule pool of the block and from its copies' join
        ///        records — the removal entry point.
        ///
        /// @details
        /// Decomposes the expanded implication exactly as the install door did
        /// and re-runs `addToHashMemory` under `RuleIndexOp::Remove` for the
        /// pool: every chain (the pool of all rules only) and premise pattern
        /// (not in the mailed pool) the install
        /// visited loses this rule's owner (first visit only, through the
        /// caller-owned @p visited set, reset here). The enumeration first
        /// releases the rule's ownership of each copy in the copy's join
        /// records (`JoinRuleStore::releaseCopyOwner`): a copy another rule
        /// still owns keeps its entries and join records; a copy left
        /// rule-less loses this owner everywhere and its join records leave
        /// the pool (`JoinRuleStore::kill`) — the install's own
        /// multiplication decides the copies, so several texts release
        /// several copies and a multiplication that emitted no copy (the
        /// trivial-head skip) releases nothing, exactly as it installed
        /// nothing; the caller finishes the apply with `finishRuleRemovals`,
        /// which erases the owner-less entries. The visited set MUST live on
        /// an arena other than the enumeration's per-slot gen-scratch arena
        /// (the enumeration frames that arena with mark/pop and would free
        /// its pages). Single-threaded seam only.
        ///
        /// The replay passes the install's own route arguments, because the
        /// admission-key passes depend on them (the ordis2 demand variants
        /// need fewer premises for an implication than for an integration
        /// rule): @p installedAs `implication` replays the install door
        /// (`addExprToMemoryBlock`: the configured admission depth,
        /// secondary number and minimum operator count), `integration`
        /// replays the integration installs
        /// (`CompactRuleProcessor::installIntegrationCompact`: all zero).
        ///
        /// @param mb          The LB.
        /// @param pool        The pool the rule was installed into (one
        ///                    `JoinRuleStore` pool bit).
        /// @param impStr      The expanded implication text (the LMV's original).
        /// @param impValidity The install scope name.
        /// @param visited     The per-removal visited-entry set (reset here).
        /// @param onlyIfPresent Probe first: a transient pool (the new local
        ///                    or the mailed pool) may have been reset since
        ///                    the install; absent means nothing to remove.
        /// @param installedAs The install route: `implication` (the door) or
        ///                    `integration`; asserted to be one of the two.
        /// @param goalNearMiss The rule was installed as a root goal's flat
        ///                    integration rule: the replay also removes its
        ///                    near-miss demand variants
        ///                    (D-574); only
        ///                    with @p installedAs `integration` (asserted).
        /// @param multiply    False when the rule was installed without its
        ///                    multiplied copies (a strong-step copy,
        ///                    D-628): the replay removes
        ///                    the rule as given.
        /// @return `true` when the removal ran; `false` when @p onlyIfPresent
        ///         found the rule absent from the pool.
        /// @see `addToHashMemory`, `RuleIndexOp`, `finishRuleRemovals`.
bool removeRuleFromHashMemory(Memory& mb, int32_t pool,
                                      StrSpan impStr, StrSpan impValidity,
                                      ColdHashSet<BytesKeyStore>& visited,
                                      bool onlyIfPresent = false,
                                      RuleJustification installedAs = RuleJustification::implication,
                                      bool goalNearMiss = false,
                                      bool multiply = true);

public:
/// @brief Finish an apply's rule removals: erase the owner-less index
        ///        entries of the block's overall memory and of its local and
        ///        new local premise patterns.
        ///
        /// @details
        /// Per index, in that order, the staged installs materialize first
        /// (`flushRuleIndexStagingFor`), then the owner-less sweep runs when
        /// a removal flagged the index (`eraseOwnerlessEntries`,
        /// `eraseOwnerlessPremisePatterns`). The mailed pool keeps no index.
        ///
        /// @param mb      The LB.
        /// @param gArena  Per-slot gen-scratch arena.
        /// @return Nothing.
        /// @see `removeRuleFromHashMemory`, `eraseOwnerlessEntries`.
static void finishRuleRemovals(Memory& mb, ScratchArena& gArena);

public:
/// @brief Install one implication: one join rule record per multiplied
    /// copy in the pools it enters, plus the copy's index entries.
    ///
    /// @details
    /// Path 1 of the hash-engine rule installation: head-implication LMV inserts.
    /// Each call corresponds to one head-implication that the prover wants to
    /// register with the hash engine for later firing.
    ///
    /// The body unfolds in three logical phases:
    ///
    /// 1. **multiplyImplication.** The producer implication is expanded via
    ///    `multiplyImplication(originalImplication)` into one or more copies that
    ///    differ in how their bound variables and remaining-args are partitioned.
    ///    Copy 0 reuses the caller-supplied `key`/`value`; copies 1..N synthesize
    ///    their own from `multiplyImplication`'s output. Provenance for the
    ///    multiplied copies is recorded in `mb.exprOriginMap` (and the mail-out
    ///    mirror) under the `"multiplied from"` tag, capped per `max_origin_per_expr`
    ///    (`compressor_max_origins_per_expr` in compressor mode).
    /// 2. **Per-copy ordering.** For each copy, the first sorted ordering of
    ///    its premises (`sortedPremiseOrdering`) is encoded; its variable
    ///    numbering (`joinAtomsFromEncoded`) renames the head into its value
    ///    variant.
    /// 3. **Join record + admission.** Append the copy's join rule record
    ///    (`appendJoinRule`) carrying the value, levels, justification,
    ///    originalImplication, remainingArgs and validityName. Set `productOfDisintegration` per
    ///    [D-32](../../docs/agentic_swdd/40_decisions.md#d-32) when the producing
    ///    implication has at least one `u_`-prefixed premise arg (this gates
    ///    later OR-disintegration on the head-firing path). When
    ///    `performAdmissionMapUpdate == true`, also call into the admission
    ///    side via `updateAdmissionMap3` so the `(expression, scope)` pair
    ///    is registered in the overall memory's admission map.
    ///
    /// @param key                     Pre-built normalization key (string form;
    ///                                NameId mirror is computed inside).
    /// @param value                   Head expression text (what the rule produces).
    /// @param remainingArgs           Argument names not consumed by the key
    ///                                that must travel with the head.
    /// @param mb                      Owning `Memory` (used for `exprOriginMap`,
    ///                                `mailOut`, `ruleInterner`).
    /// @param pools                   The pools of the block's join rule store
    ///                                the rule enters (`JoinRuleStore` pool
    ///                                bits; one bit for a removal). Every pool
    ///                                receives the records of the same build,
    ///                                in ascending bit order: the pool of all
    ///                                rules (the overall memory's chains,
    ///                                premise patterns and admission triggers),
    ///                                the local and the new local pool (their
    ///                                premise-pattern indexes), the mailed pool
    ///                                (join records only).
    /// @param levels                  Ascending-unique level run — LB levels at
    ///                                which the rule is admissible.
    /// @param levelCount              The level count (`>= 0`).
    /// @param originalImplication     Full producer implication text, kept for
    ///                                provenance and for `multiplyImplication`.
    /// @param maxAdmissionDepth       Standard depth budget passed to the
    ///                                admission map.
    /// @param maxSecondaryNumber      Standard secondary-iteration budget.
    /// @param admissionFlags          Flag byte of the admission entries the
    ///                                install files (0, 1 or 3):
    ///                                `kAdmissionRecursionFlag` for a
    ///                                recursion-owned producer, with
    ///                                `kAdmissionInductionHypothesisFlag` for
    ///                                the step block's induction hypothesis
    ///                                (D-519).
    /// @param minNumOperatorsKey      Minimum-operator threshold used by some
    ///                                downstream filters; carried through.
    /// @param justification           Proof tag string emitted on hit
    ///                                (e.g. `"hash"`, `"head"`, `"equality1"`).
    /// @param performAdmissionMapUpdate If true, call `updateAdmissionMap3`
    ///                                in lockstep with the LMV install.
    /// @param originalImplicationClean De-renamed form used as the antecedent
    ///                                in `"multiplied from"` origin records.
    /// @param validityName            Scope at which the rule fires. `"main"`
    ///                                or a `_boundary_`-bearing form minted via
    ///                                `NameMap::encodePush` per
    ///                                [I-2](../../docs/agentic_swdd/30_invariants.md#i-2).
    /// @param op                      `Install`, the `Remove` policy, or a
    ///                                store `Arrival` (D-663):
    ///                                the copies' history rows, rule-interner
    ///                                mints, premise encodes, unary memory,
    ///                                admission triggers and demands run, no
    ///                                index entry is written.
    /// @param goalNearMiss            The rule is a root goal's flat
    ///                                integration rule: its admission build
    ///                                adds the near-miss demand variants
    ///                                (D-574);
    ///                                a removal replays the same value.
    /// @param weakHypothesisInstall   The rule is a weak step block's induction
    ///                                hypothesis: its admission build may file
    ///                                the two-marker start of a chain that
    ///                                cannot start eating
    ///                                (`AdmissionMemory::updateAdmissionMap`,
    ///                                D-586).
    /// @param multiply                False installs (or removes) the rule as
    ///                                given, without its multiplied copies: a
    ///                                strong-step copy of a demand-built rule
    ///                                fixes one variable to the induction
    ///                                variable and nothing else
    ///                                (D-628).
    ///
    /// @pre  `mb.lbMemory.manager` is resident — the join rule store and the
    ///       owner maps install onto it.
    /// @post The block's join rule store holds the new records. Origin
    ///       entries are added under the `"multiplied from"` tag for each
    ///       non-zero copy.
    /// @invariant [I-2](../../docs/agentic_swdd/30_invariants.md#i-2) — non-`"main"`
    ///            validityName must be minted via `NameMap::encodePush`.
    /// @invariant [I-3](../../docs/agentic_swdd/30_invariants.md#i-3) — when this function
    ///            calls `nm.decode()` / reads `idToSub[]`, the result is
    ///            copied before any nested mint (re-entrance through
    ///            `multiplyImplication` may grow the underlying vectors).
    /// @invariant [I-25](../../docs/agentic_swdd/30_invariants.md#i-25) — cross-scope
    ///            deposits keep `validityName` end-to-end via
    ///            `ExpressionWithValidity` pairs.
    /// @see `HashRuleEvaluator::fireRuleRecord` — consumer of the LMVs installed
    ///      here (through the join's rule records).
    /// @see `inference/hash_rule_installer.hpp::updateAdmissionMap3` — admission-side counterpart.
    /// @see `multiplyImplication` (`inference/hash_rule_installer.cpp`) — generator of the per-copy
    ///      key/value pairs.
void addToHashMemory(const StrSpan* keyRun, int32_t keyN,
            StrSpan valueSpan,
            const StrSpan* remRun, int32_t remN,
            Memory& mb,
            int32_t pools,
            const int* levels, int32_t levelCount,
            StrSpan originalImplicationSpan,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            int minNumOperatorsKey,
            StrSpan justificationSpan,
            bool performAdmissionMapUpdate,
            StrSpan originalImplicationCleanSpan,
            StrSpan validityNameSpan = StrSpan("main", 4),
            const RuleIndexOp& op = RuleIndexOp{},
            bool goalNearMiss = false,
            bool weakHypothesisInstall = false,
            bool multiply = true);

/// @brief Install a goal-driven marked-head implication: its present
///        premises imply the operator premise with `marker` in the output
///        slot (D-574).
///
/// @details
/// The goal-driven rule search (`IntegrationProcessor::forEachGoalDemandVariant`)
/// hands one qualifying operator premise of a rule whose head it bound to a
/// goal's missing expression: @p key holds the rule's premises that do not
/// name the operator premise's output, then the operator premise last. The
/// implication is installed as one admission-marker variant family
/// (`AdmissionMarkerBuilder::installAdmissionMarkerVariants`: every element
/// but the last is the key, @p markedArg the marked argument) into the
/// three pools of the integration route — all rules, local and new local,
/// so the new rule meets every visible statement once — with justification
/// `goalDemand`, which the marker branch of the firing site exempts from
/// the purity gate. A firing instantiates the head into the ordinary algebra
/// demand of the output (`drainAdmissionKeysAlgebra`), which wakes an
/// existence parked under the same key.
///
/// The install is a staging window of its own; inside an enclosing window
/// that window's closer flushes it.
///
/// @param mb        The owning LB (single-threaded seam).
/// @param key       The present premises, then the operator premise
///                  (`u_` form); spans stable across the call.
/// @param keyN      Their count; at least two, at most
///                  `MAX_ADMISSION_KEY_ELEMENTS + 1`.
/// @param markedArg The operator premise's output argument: once in the
///                  operator premise and in no present premise (asserted).
/// @param identity  The implication's identity text; with @p validity the
///                  owner of every index entry and LMV of the install.
/// @param validity  The install scope, an existing scope name.
/// @param stagePatterns Whether the present premises also become premise
///                  patterns of the install's owner, as an ordinary
///                  install stages them (I-300): a catch gate rule's
///                  facts must reach the request window although no
///                  other rule reads them
///                  (D-880). Off for the
///                  goal-driven demand variants.
/// @return Nothing.
/// @invariant Writes no originals chain; mints only through the marker
///            door; 0% heap.
/// @see AdmissionMarkerBuilder::installAdmissionMarkerVariants,
///      IntegrationProcessor::serveGoalNearMiss.
void installGoalDemandVariant(Memory& mb, const StrSpan* key, int32_t keyN,
            StrSpan markedArg, StrSpan identity, StrSpan validity, bool stagePatterns = false);

private:
/// @brief Collect the `u_`-prefixed "remaining" argument names of an
///        expression, with the `u_` prefix stripped, as zero-copy slices.
///
/// @details Scans every `[...]` argument block NOT immediately preceded by `>`
///          (a `>[...]` block is the forbidden zone for `u_` and is only
///          asserted clean). Each comma-separated, trimmed token beginning with
///          `u_` yields one output slice `token[2:]` — a `StrSpan` into the
///          caller's `str` bytes, so the slices live exactly as long as `str`.
///          Duplicates are emitted in scan order; the caller dedups (typically
///          by inserting into a `std::set<std::string>`), which is why this
///          routine owns no container and is 0% heap. The lexical scan is the
///          byte-exact twin of the former `std::sregex_iterator` over
///          `\[([^\]]*)\]` (see `extract_remaining_args_matches_regex_oracle`),
///          and the forbidden-zone / additional-`u_` invariants are asserted
///          exactly as before.
///
/// @param str Expression to scan (borrowed; slices point into it).
/// @param out Caller-provided array receiving the `u_`-stripped slices.
/// @param cap Capacity of `out`; overflow asserts (Rule 19 tripwire).
/// @return Number of slices written to `out[0..return)` (duplicates possible).
///
/// @invariant No token inside a `>[...]` block starts with `u_`; a `u_` token
///            contains no further `u_` substring — both asserted.
/// @see The caller `addExprToMemoryBlock` builds the deduped `std::set` for
///      `addToHashMemory`.
int32_t extractRemainingArgs(StrSpan str, StrSpan* out, int32_t cap);
private:

AdmissionMarkerBuilder& admissionMarkers;
HashRuleClassifier& hashRuleClassifier;
ImplicationMultiplier& implicationMultiplier;
const ProverParameters& parameters;
UnaryRuleMemory& unaryMemory;
AdmissionMemory& admissionMemory;
};
}
#include "../logical_block/admission_memory.hpp"
namespace gl {

// ==== Rule-index staging (D-333) ==============
        //
        // A direct install door writes one record into a dense CSR pool per
        // call — O(pool tail) each. The install path calls the staging twins
        // below instead; the flush rewrites each touched map ONCE
        // (HashMap::assignAllRunsGenerated) with every key's run merged. The
        // removal path keeps the direct doors and flushes first.























        /// @brief Split an expanded implication text into the spans
        ///        `addToHashMemory` takes — the premise chain, the head and the
        ///        sorted-unique remaining-arg run — the one decomposition the
        ///        install door and the removal share.
        ///
        /// @details
        /// `extractKeyValueKeyScratch` copies the key half onto @p kvArena (the
        /// remaining-arg slices point into that copy, so the caller frames
        /// @p kvArena with a `ScratchScope` that outlives every use of
        /// @p remKeyRun); `extractRemainingArgs` yields the args, inserted
        /// sorted-unique; `disintegrateImplicationSpans` slices the chain
        /// elements and the head straight out of @p impStr (caller-stable).
        /// Zero heap.
        ///
        /// @param impStr     The expanded implication text (stable for the call).
        /// @param kvArena    The string-tier scratch arena for the key copy.
        /// @param chainRun   Out: the premise spans (`MAX_ADMISSION_KEY_ELEMENTS` cap).
        /// @param chainRunN  Out: their number.
        /// @param headSpan   Out: the head span.
        /// @param remKeyRun  Out: the sorted-unique remaining-arg spans
        ///                   (`MAX_ADMISSION_REM_ARGS` cap).
        /// @param remKeyRunN Out: their number.
        /// @see `addToHashMemory`, `removeRuleFromHashMemory`,
        ///      `addExprToMemoryBlock` (the install door).
inline void HashRuleInstaller::decomposeImplicationForInstall(StrSpan impStr, ScratchArena& kvArena,
                                            StrSpan* chainRun, int32_t& chainRunN,
                                            StrSpan& headSpan,
                                            StrSpan* remKeyRun, int32_t& remKeyRunN) {
            const ScratchString kyS = ce::extractKeyValueKeyScratch(impStr, kvArena);
            StrSpan remainingArgsSpans[ExecutionParameters::MAX_KEY_SLOTS];
            const int32_t remainingArgsN = extractRemainingArgs(
                StrSpan(kyS), remainingArgsSpans, ExecutionParameters::MAX_KEY_SLOTS);
            remKeyRunN = 0;
            for (int32_t i = 0; i < remainingArgsN; ++i) {
                const StrSpan v = remainingArgsSpans[i];
                int32_t lo = 0, hi = remKeyRunN; bool dup = false;
                while (lo < hi) {
                    const int32_t mid = (lo + hi) / 2;
                    const int c = compareSpans(remKeyRun[mid], v);
                    if (c == 0) { dup = true; break; }
                    if (c < 0) lo = mid + 1; else hi = mid;
                }
                if (dup) continue;
                assert(remKeyRunN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                    && "decomposeImplicationForInstall: rem run exceeds cap");
                for (int32_t z = remKeyRunN; z > lo; --z) remKeyRun[z] = remKeyRun[z - 1];
                remKeyRun[lo] = v; ++remKeyRunN;
            }
            chainRunN = 0;
            ce::disintegrateImplicationSpans(impStr, headSpan,
                [chainRun, &chainRunN](StrSpan keySpan, const StrSpan*, int32_t) {
                    assert(chainRunN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "decomposeImplicationForInstall: chain run exceeds cap");
                    chainRun[chainRunN++] = keySpan;
                });
        }

/// @brief Remove one installed rule's ownership from every index of
        ///        one rule pool of the block and from its copies' join
        ///        records — the removal entry point.
        ///
        /// @details
        /// Decomposes the expanded implication exactly as the install door did
        /// and re-runs `addToHashMemory` under `RuleIndexOp::Remove` for the
        /// pool: every chain (the pool of all rules only) and premise pattern
        /// (not in the mailed pool) the install
        /// visited loses this rule's owner (first visit only, through the
        /// caller-owned @p visited set, reset here). The enumeration first
        /// releases the rule's ownership of each copy in the copy's join
        /// records (`JoinRuleStore::releaseCopyOwner`): a copy another rule
        /// still owns keeps its entries and join records; a copy left
        /// rule-less loses this owner everywhere and its join records leave
        /// the pool (`JoinRuleStore::kill`) — the install's own
        /// multiplication decides the copies, so several texts release
        /// several copies and a multiplication that emitted no copy (the
        /// trivial-head skip) releases nothing, exactly as it installed
        /// nothing; the caller finishes the apply with `finishRuleRemovals`,
        /// which erases the owner-less entries. The visited set MUST live on
        /// an arena other than the enumeration's per-slot gen-scratch arena
        /// (the enumeration frames that arena with mark/pop and would free
        /// its pages). Single-threaded seam only.
        ///
        /// The replay passes the install's own route arguments, because the
        /// admission-key passes depend on them (the ordis2 demand variants
        /// need fewer premises for an implication than for an integration
        /// rule): @p installedAs `implication` replays the install door
        /// (`addExprToMemoryBlock`: the configured admission depth,
        /// secondary number and minimum operator count), `integration`
        /// replays the integration installs
        /// (`CompactRuleProcessor::installIntegrationCompact`: all zero).
        ///
        /// @param mb          The LB.
        /// @param pool        The pool the rule was installed into (one
        ///                    `JoinRuleStore` pool bit).
        /// @param impStr      The expanded implication text (the LMV's original).
        /// @param impValidity The install scope name.
        /// @param visited     The per-removal visited-entry set (reset here).
        /// @param onlyIfPresent Probe first: a transient pool (the new local
        ///                    or the mailed pool) may have been reset since
        ///                    the install; absent means nothing to remove.
        /// @param installedAs The install route: `implication` (the door) or
        ///                    `integration`; asserted to be one of the two.
        /// @param goalNearMiss The rule was installed as a root goal's flat
        ///                    integration rule: the replay also removes its
        ///                    near-miss demand variants
        ///                    (D-574); only
        ///                    with @p installedAs `integration` (asserted).
        /// @return `true` when the removal ran; `false` when @p onlyIfPresent
        ///         found the rule absent from the pool.
        /// @see `addToHashMemory`, `RuleIndexOp`, `finishRuleRemovals`.
inline bool HashRuleInstaller::removeRuleFromHashMemory(Memory& mb, int32_t pool,
                                      StrSpan impStr, StrSpan impValidity,
                                      ColdHashSet<BytesKeyStore>& visited,
                                      bool onlyIfPresent,
                                      RuleJustification installedAs,
                                      bool goalNearMiss,
                                      bool multiply) {
            assert((pool == JoinRuleStore::kPoolAll || pool == JoinRuleStore::kPoolLocal
                    || pool == JoinRuleStore::kPoolNewLocal || pool == JoinRuleStore::kPoolMailed)
                && "removeRuleFromHashMemory: a removal leaves one pool");
            assert((installedAs == RuleJustification::implication
                    || installedAs == RuleJustification::integration)
                && "removeRuleFromHashMemory: a rule is installed by the door or by integration");
            assert((!goalNearMiss || installedAs == RuleJustification::integration)
                && "removeRuleFromHashMemory: only an integration rule carries near-miss variants");
            // A removal reads and rewrites the index runs directly: every
            // staged install of the pool's index materializes first. The
            // mailed pool keeps no index.
            if (pool == JoinRuleStore::kPoolAll)
                gl::HashRuleIndex::flushRuleIndexStagingFor(mb.overallHashMemory);
            else if (pool != JoinRuleStore::kPoolMailed)
                gl::HashRuleIndex::flushRuleIndexStagingFor(mb.lbMemory.premisePatternsOfPool(pool));
            const unsigned kvSlot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : scratchArenas().slotCount() - 1;
            ScratchArena& kvArena = scratchArenas().forSlot(kvSlot);
            ScratchScope kvScope(kvArena);
            StrSpan chainRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t chainRunN = 0;
            StrSpan headSpan;
            StrSpan remKeyRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t remKeyRunN = 0;
            decomposeImplicationForInstall(impStr, kvArena, chainRun, chainRunN,
                                           headSpan, remKeyRun, remKeyRunN);
            if (onlyIfPresent) {
                // A transient pool (the new local or the mailed pool) is
                // emptied per burst: the rule is there only if installed
                // since the last reset — then it owns its FIRST
                // multiplication copy in the pool's records of the copy
                // (`JoinRuleStore::copyRuleOwners`). The
                // install's own multiplication decides the copies (a rewritten
                // text, or no copy at all: nothing installed, nothing to
                // remove); the rule's own ownership, not the copy's presence,
                // decides — another rule may own the same copy here.
                const int32_t ruleId = mb.ruleInterner.lookup(impStr);
                const NameId vid = mb.nameMap.lookup(impValidity);
                if (ruleId == 0 || vid == 0) return false;
                const unsigned cSlot = (gl::WorkerContext::coreId() >= 0)
                    ? static_cast<unsigned>(gl::WorkerContext::coreId())
                    : genScratchArenas().slotCount() - 1;
                ScratchArena& cArena = genScratchArenas().forSlot(cSlot);
                const ArenaOffset cMark = cArena.cursor();
                int32_t copyId = 0;
                if (!multiply) {
                    // Installed as given: the rule is its own first copy.
                    copyId = ruleId;
                } else {
                    DirtyState cDirty = DirtyState::Clean;
                    PagedVector<CopyRef> copies(&cArena, &cDirty);
                    implicationMultiplier.multiplyImplication(impStr, kvArena, copies);
                    if (copies.size() > 0) {
                        const StrSpan first(reinterpret_cast<const char*>(
                            kvArena.resolve(copies[0].off)), copies[0].len);
                        copyId = mb.ruleInterner.lookup(first);
                    }
                }
                cArena.popTo(cMark);
                if (copyId == 0) return false;
                const RuleOwner copyOwner = packRuleOwner(copyId, vid);
                const RuleOwner ruleOwner = packRuleOwner(ruleId, vid);
                RuleOwner owners[JoinRuleStore::kMaxCopyRuleOwners];
                const int32_t ownerCount = mb.joinRules.copyRuleOwners(copyOwner, pool,
                    owners, JoinRuleStore::kMaxCopyRuleOwners);
                bool present = false;
                for (int32_t j = 0; j < ownerCount && !present; ++j) present = owners[j] == ruleOwner;
                if (!present) return false;
            }
            visited.resetToFresh();
            RuleIndexOp op;
            op.kind = RuleIndexOp::Kind::Remove;
            op.visited = &visited;
            const bool integration = installedAs == RuleJustification::integration;
            this->addToHashMemory(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
                mb, pool, nullptr, 0, impStr,
                integration ? 0 : parameters.maxIterationNumberVariable,
                integration ? 0 : parameters.standardMaxSecondaryNumber, false,
                integration ? 0 : parameters.minNumOperatorsKey,
                integration ? StrSpan("integration", 11) : StrSpan("implication", 11), false,
                impStr, impValidity, op, goalNearMiss, false, multiply);
            return true;
        }

/// @brief Finish an apply's rule removals: erase the owner-less index
        ///        entries of the block's overall memory and of its local and
        ///        new local premise patterns.
        ///
        /// @details
        /// Per index, in that order, the staged installs materialize first
        /// (`flushRuleIndexStagingFor`), then the owner-less sweep runs when
        /// a removal flagged the index (`eraseOwnerlessEntries`,
        /// `eraseOwnerlessPremisePatterns`). The mailed pool keeps no index.
        ///
        /// @param mb      The LB.
        /// @param gArena  Per-slot gen-scratch arena.
        /// @return Nothing.
        /// @see `removeRuleFromHashMemory`, `eraseOwnerlessEntries`.
inline void HashRuleInstaller::finishRuleRemovals(Memory& mb, ScratchArena& gArena) {
            // The compaction reads and rewrites the runs: every staged install
            // of an index (the apply's canonical expansions) materializes
            // first, so a key an install re-owned survives the sweep exactly as
            // it does on the sequential path.
            gl::HashRuleIndex::flushRuleIndexStagingFor(mb.overallHashMemory);
            gl::HashRuleIndex::eraseOwnerlessEntries(mb.overallHashMemory, gArena);
            const int32_t pools[2] = { JoinRuleStore::kPoolLocal, JoinRuleStore::kPoolNewLocal };
            for (const int32_t pool : pools) {
                PremisePatternMap& patterns = mb.lbMemory.premisePatternsOfPool(pool);
                gl::HashRuleIndex::flushRuleIndexStagingFor(patterns);
                gl::HashRuleIndex::eraseOwnerlessPremisePatterns(patterns,
                    mb.lbMemory.premisePatternsOwnerlessPending(pool), gArena);
            }
        }
}
