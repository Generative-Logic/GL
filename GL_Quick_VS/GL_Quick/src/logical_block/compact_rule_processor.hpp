/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/pending_int_group_queue.hpp"
#include "../compiler/compact_expression_syntax.hpp"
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
#include "../logical_block/theorem_store.hpp"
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
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
class BracketOpeningProcessor;
class DisintegrationProcessor;
class HashRuleInstaller;
class RejectedSourceReplay;
class StatementMemory;
namespace tests { struct CompactRuleProcessorFixture; }

/// @brief Compact Rule Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class CompactRuleProcessor {
friend struct tests::CompactRuleProcessorFixture;
friend class StatementMemory;
public:
/// @brief Bind inputs for compact rule processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay (the demand-built rule decision); must outlive this component.
/// @param bracketOpening Borrowed BracketOpeningProcessor (the bracket-lemma decision); must outlive this component.
/// @return None; construction binds the supplied references.
CompactRuleProcessor(Canonicalizer& canonicalizer, const ProverParameters& parameters, DisintegrationProcessor& disintegrationProcessor, HashRuleInstaller& hashRuleInstaller, StatementMemory& statementMemory, IntegrationInstructionBuilder& integrationBuilder, RejectedSourceReplay& rejectedSourceReplay, BracketOpeningProcessor& bracketOpening);

public:
/// @brief Install one filled integration compact at a scope: expand it,
        ///        install its rule through the integration route and record
        ///        the compact as the rule's carrier
        ///        (D-503).
        ///
        /// @details
        /// The compact is an entry of an entity's integration set whose owner
        /// tokens were filled with the instance's `u_`-prefixed arguments. It
        /// is expanded first (`IntegrationInstructionBuilder::
        /// expandIntegrationCompactScratch`, fresh witness names) and the
        /// expansion is returned through @p premises / @p head in every case.
        /// A compact already expanded at @p validity (its carrier entry
        /// exists) installs nothing. Otherwise,
        /// with history tracked, the compact (`u_`-stripped) takes the row
        /// @p tag citing @p deps and both forms of its rule take an
        /// `expansion` row citing the compact, each also on the mail-out;
        /// the rule is installed into the pool of all rules, the local and
        /// the new local pool with justification `integration`, and the
        /// carrier index
        /// records `(compact, validity) → (rule, validity)` with install kind
        /// `Integration`. The compact itself is never a statement and never
        /// mailed. A new rule records @p goal as the goal it serves
        /// (`LbMemory::integrationRuleGoals`,
        /// D-777). Single-threaded seam only.
        ///
        /// @param mb         The LB.
        /// @param compact    The filled compact in `u_`-prefixed form.
        /// @param validity   The install scope (span stable across the call).
        /// @param goal       The original integration goal of the instruction
        ///                   that installs the compact (non-empty, asserted);
        ///                   span stable across the call.
        /// @param tag        The compact's history tag.
        /// @param deps       The compact's history citations.
        /// @param depN       Their number.
        /// @param arena      String-tier scratch arena receiving the expansion.
        /// @param premises   Out: the expanded premises (`u_` form).
        /// @param premiseCap Capacity of @p premises.
        /// @param premiseN   Out: their number.
        /// @param head       Out: the expanded head (`u_` form).
        /// @param kind       `Integration` (default) or `IntegrationFlat`, a
        ///                   root goal's flat variant whose install adds the
        ///                   near-miss demand variants and whose carrier
        ///                   record keeps the kind for its removal and its
        ///                   canonical re-installation
        ///                   (D-574).
        /// @return `true` when the rule was installed, `false` when the compact
        ///         was already expanded at @p validity.
        /// @invariant 0% heap.
        /// @see expandIntegrationCompactScratch, appendCompactExpansion,
        ///      removeCompactExpansion, expandCanonicalIntegrationCompact.
bool installIntegrationCompact(Memory& mb, StrSpan compact, StrSpan validity, StrSpan goal,
                                       OriginTag tag, const OriginDep* deps, int32_t depN,
                                       ScratchArena& arena, StrSpan* premises, int32_t premiseCap,
                                       int32_t& premiseN, StrSpan& head,
                                       RuleInstallKind kind = RuleInstallKind::Integration);

public:
/// @brief Tier-2 inner twin of @ref installIntegrationCompact that runs within the caller's active `LogicalBlockWorkQueue`.
        /// @details Expands @p compact into @p premises and @p head and delegates to `installExpandedIntegrationCompact` (`addToHashMemoryNoAdmissionUpdate`) without creating a top-level work queue.
        /// @param mb        The LB.
        /// @param compact   The filled compact in `u_`-prefixed form.
        /// @param validity  The install scope.
        /// @param goal      Original integration goal of the installing instruction.
        /// @param tag       Compact's history tag.
        /// @param deps      Compact's history citations.
        /// @param depN      Length of @p deps.
        /// @param arena     String-tier scratch arena.
        /// @param premises  Output array receiving expanded premises (`u_` form).
        /// @param premiseCap Capacity of @p premises.
        /// @param premiseN  Output number of expanded premises written.
        /// @param head      Output expanded head (`u_` form).
        /// @param kind      `Integration` or `IntegrationFlat`.
        /// @return `true` when the rule was installed, `false` when already expanded at @p validity.
        /// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
        /// @see installIntegrationCompact, installExpandedIntegrationCompact, StatementMemory::drainWorkQueue.
bool installIntegrationCompactNoDrain(Memory& mb, StrSpan compact, StrSpan validity, StrSpan goal,
                                       OriginTag tag, const OriginDep* deps, int32_t depN,
                                       ScratchArena& arena, StrSpan* premises, int32_t premiseCap,
                                       int32_t& premiseN, StrSpan& head,
                                       RuleInstallKind kind = RuleInstallKind::Integration);

public:
/// @brief The install half of `installIntegrationCompact`: install an
        ///        integration compact already expanded into @p premises /
        ///        @p head (D-503).
        ///
        /// @details
        /// For a caller whose history citation depends on the expansion (a
        /// disjunct rule cites its expanded head). A compact already expanded
        /// at @p validity installs nothing; otherwise the history rows, the
        /// three integration installs
        /// and the carrier record follow, exactly as `installIntegrationCompact`
        /// documents.
        ///
        /// @param mb        The LB.
        /// @param compact   The filled compact in `u_`-prefixed form.
        /// @param validity  The install scope (span stable across the call).
        /// @param goal      The original integration goal of the installing
        ///                  instruction, as for `installIntegrationCompact`.
        /// @param tag       The compact's history tag.
        /// @param deps      The compact's history citations.
        /// @param depN      Their number.
        /// @param arena     String-tier scratch arena.
        /// @param premises  The expanded premises (`u_` form).
        /// @param premiseN  Their number.
        /// @param head      The expanded head (`u_` form).
        /// @param kind      `Integration` (default) or `IntegrationFlat`
        ///                  (asserted one of the two), as for
        ///                  `installIntegrationCompact`.
        /// @return `true` when the rule was installed, `false` when the compact
        ///         was already expanded at @p validity.
        /// @invariant 0% heap.
        /// @see installIntegrationCompact.
bool installExpandedIntegrationCompact(Memory& mb, StrSpan compact, StrSpan validity, StrSpan goal,
                                               OriginTag tag, const OriginDep* deps, int32_t depN,
                                               ScratchArena& arena, const StrSpan* premises, int32_t premiseN,
                                               StrSpan head,
                                               RuleInstallKind kind = RuleInstallKind::Integration);

public:
/// @brief What one carrier's records hold.
        ///
        /// @details `statement`: an expansion installed through the door (install
        /// kind `Local`, `LocalNoDemand`, `External` or a strong-step copy);
        /// `integration`: an integration rule (kind `Integration` or
        /// `IntegrationFlat`, at most one per carrier); `integrationFlat`: that
        /// rule is a root goal's flat variant; `localNoDemand`: a statement
        /// record of kind `LocalNoDemand`, so a re-form of the carrier installs
        /// its rules with a negated head without admission demand
        /// (D-1111). The same compact text at
        /// one scope can carry both a statement and an integration record.
struct CarrierKinds {
    bool statement = false;
    bool integration = false;
    bool integrationFlat = false;
    bool localNoDemand = false;
};

public:
/// @brief Pending strict-ancestor statement-role compact rule projection into a descendant scope.
///
/// @details Records a statement-role carrier compact expression identifier at its
///          strict-ancestor scope together with the descendant scope whose complete
///          equivalence class displaces a witness or weak member named by that compact.
struct AncestorCompactProjection {
    NameId origId = 0;
    NameId carrierScopeId = 0;
    NameId targetScopeId = 0;
};

public:
/// @brief The record kinds of the carrier `(text, validity)`.
        ///
        /// @details
        /// An absent carrier (an unminted name, no index entry) holds nothing.
        /// An integration carrier holds exactly one integration-kind record,
        /// `Integration` or `IntegrationFlat` (asserted): the compact is
        /// expanded as an integration rule once per scope; `integrationFlat`
        /// reports a root goal's flat variant
        /// (D-574). Reads only: non-minting lookups, record peeks on the per-slot
        /// gen-scratch arena (rewound).
        ///
        /// @param mb         The LB.
        /// @param carrierKey The carrier's packed `(originalId, validityId)` key.
        /// @return The kinds; all `false` for an absent carrier.
        /// @see installIntegrationCompact, applyEquivalenceClassToCompactImplications,
        ///      expandCanonicalCompact.
static CarrierKinds carrierKinds(Memory& mb, int64_t carrierKey);

/// @brief The original integration goal the rule of an integration carrier
        ///        serves (D-777).
        ///
        /// @details
        /// The carrier's one integration record names its rule text and scope
        /// (`lbStateInterner` ids); the rule owner is `packRuleOwner` of the
        /// text's `ruleInterner` id and the scope's NameMap id, and its entry
        /// in `LbMemory::integrationRuleGoals` holds the goal. Every
        /// integration rule records the goal of the instruction that installed
        /// it, so the entry is asserted present. Reads only: non-minting
        /// lookups, record peeks on the per-slot gen-scratch arena (rewound).
        ///
        /// @param mb         The LB.
        /// @param carrierKey The packed key of an integration carrier (one
        ///                   whose `carrierKinds` reports `integration`,
        ///                   asserted).
        /// @return The goal's `valueInterner` id, never 0.
        /// @see carrierKinds, installExpandedIntegrationCompact,
        ///      applyEquivalenceClassToCompactImplications.
static int32_t integrationCarrierGoal(Memory& mb, int64_t carrierKey);

/// @brief `carrierKinds` of the carrier named by text and scope.
        ///
        /// @param mb       The LB.
        /// @param text     The compact text (`u_`-stripped).
        /// @param validity Its scope.
        /// @return The kinds; all `false` when either name is unminted.
        /// @see carrierKinds(Memory&, int64_t).
static CarrierKinds carrierKinds(Memory& mb, StrSpan text, StrSpan validity);

private:
/// @brief The `equality1` citations of a canonical compact K*: the
        ///        carrier K at its scope, then every fired pair as
        ///        `(=[from,to])` cited where its own origin row lives.
        ///
        /// @details
        /// The class scope first, else the nearest ancestor holding the
        /// equality's row (asserted found) — the citation walk of the
        /// `applyEquivalenceClass` commit. The equality texts and copied
        /// scope names ride @p strArena.
        ///
        /// @param mb       The LB.
        /// @param carrier  The non-canonical compact K.
        /// @param validity Its scope.
        /// @param pairs    The fired pairs.
        /// @param pairN    Their number (at most `MAX_ARITY`).
        /// @param strArena String-tier scratch arena.
        /// @param deps     Out: at least `1 + MAX_ARITY` entries.
        /// @return The number of citations written.
        /// @see expandCanonicalCompact, expandCanonicalIntegrationCompact.
int32_t canonicalEqualityDeps(Memory& mb, StrSpan carrier, StrSpan validity,
                                      const CompactCanonPair* pairs, int32_t pairN,
                                      ScratchArena& strArena, OriginDep* deps);

private:
/// @brief Re-form an integration rule after a class merge: install the
        ///        canonical form K* of its carrier K
        ///        (D-503).
        ///
        /// @details
        /// The integration twin of `expandCanonicalCompact`, with no statement
        /// registration. Nothing happens when K* is already expanded at @p
        /// validity. Otherwise K* (`u_`-prefixed) goes through
        /// `installIntegrationCompact` with the history row `K* ← equality1 ← K + (=[from,to])…`
        /// (`canonicalEqualityDeps`); its rule takes `expansion ← K*`.
        ///
        /// @param mb       The LB.
        /// @param kstar    The canonical form (`u_`-stripped, caller-stable).
        /// @param carrier  The non-canonical compact K.
        /// @param validity The scope.
        /// @param pairs    The fired pairs.
        /// @param pairN    Their number.
        /// @param kind     K's install kind, `Integration` or `IntegrationFlat`:
        ///                 K* is installed with the same kind
        ///                 (D-574).
        /// @param goal     The goal K's rule served: K*'s rule serves it too
        ///                 (D-777); caller-stable.
        /// @see installCanonicalCompacts, installIntegrationCompact.
void expandCanonicalIntegrationCompact(Memory& mb, StrSpan kstar, StrSpan carrier,
                                               StrSpan validity,
                                               const CompactCanonPair* pairs, int32_t pairN,
                                               RuleInstallKind kind, StrSpan goal);

private:
/// @brief Record in the carrier index that @p carrier (a statement at
        ///        @p validity) was expanded into the implication @p implText
        ///        installed at @p implScope — the install door's write.
        ///
        /// @details
        /// Key = the carrier's packed `(originalId, validityId)` statement
        /// key; the record holds the `lbStateInterner` ids of the expanded
        /// text and its scope (the pair `expandedImplications` holds) and the
        /// install kind. A new carrier opens an empty run; the record is
        /// appended through the raw run door (nine bytes, no codec heap). A
        /// repeated record (the same text, scope and kind) for one carrier is
        /// not appended again; the same text and scope with another kind adds
        /// a second record. Single-threaded seam only.
        ///
        /// @param mb        The LB.
        /// @param carrier   The carrier statement text.
        /// @param validity  Its scope.
        /// @param implText  The expanded implication text.
        /// @param implScope The expanded implication's scope.
        /// @param kind      Which rule pools the install reached.
        /// @see `CompactExpansionRec`, `removeCompactExpansion`.
static void appendCompactExpansion(Memory& mb, StrSpan carrier, StrSpan validity,
                                           StrSpan implText, StrSpan implScope,
                                           RuleInstallKind kind);

private:
/// @brief Remove every rule a carrier was expanded into — from every
        ///        pool that still holds it — and stage the carrier's index
        ///        entry for erasure.
        ///
        /// @details
        /// Walks the carrier's records: the persistent pools by install
        /// kind (all rules always, local for a local derivation — both
        /// asserted present), the transient pair (new local, mailed) only
        /// when the per-burst reset has not yet emptied them of the rule
        /// (`onlyIfPresent`); each
        /// `(text, scope)` pair leaves `expandedImplications` (the dump's
        /// source). An `Integration` record's rule leaves through the
        /// integration route instead — all rules and local, the new local
        /// pool if still present, justification `integration`; it has no
        /// `expandedImplications` pair
        /// (D-503). The carrier key is minted into @p removedCarriers;
        /// `finishCompactRemovals` erases the entries and finishes every
        /// rule index. The decoded text spans alias `lbStateInterner` cold
        /// bytes, which nothing on this path mints. Single-threaded seam only.
        ///
        /// @param mb              The LB.
        /// @param carrierKey      The carrier's packed statement key (asserted present).
        /// @param visited         The per-removal visited-entry set (caller-owned arena).
        /// @param removedCarriers The apply's staged carrier-key erasure set.
        /// @see `appendCompactExpansion`, `removeRuleFromHashMemory`,
        ///      `finishCompactRemovals`.
void removeCompactExpansion(Memory& mb, int64_t carrierKey,
                                    ColdHashSet<BytesKeyStore>& visited,
                                    ColdHashSet<PodKeyStore<int64_t>>& removedCarriers);

public:
/// @brief Finish an apply's compact removals: erase the removed
        ///        carriers' index entries in one pass and finish every
        ///        rule index (owner-less erasure).
        ///
        /// @param mb              The LB.
        /// @param removedCarriers The apply's staged carrier keys.
        /// @param gArena          Per-slot gen-scratch arena.
        /// @see `removeCompactExpansion`, `finishRuleRemovals`.
static void finishCompactRemovals(Memory& mb,
                                          const ColdHashSet<PodKeyStore<int64_t>>& removedCarriers,
                                          ScratchArena& gArena);

public:
/// @brief The canonical form of a compact at a scope — every argument
        ///        replaced by the canonical representative of the class that
        ///        holds it in the maintained complete view at @p validity.
        ///
        /// @details
        /// The maintained canonical bucket includes the target's own classes
        /// and every visible ancestor class, with overlaps already consolidated.
        /// `chooseCanonicalId` selects at the target scope: normal > `int_` >
        /// `it_`, lex-min in the tier, weak target-scope members skipped (a
        /// class with no strong member maps
        /// nothing). The rewrite is `replaceKeysScratch` over the fired
        /// pairs (token-boundary, order-free); the pairs are returned for
        /// the `equality1` citation, and every fired pair's admission levels
        /// (D-280, `forEachLevel(packEqPairKey(from, to))`) are unioned into
        /// @p levelRun. Reads only: non-minting NameMap lookups, class-blob
        /// peeks, the weak-variable set. Zero heap; the peeks and the rewritten
        /// text ride the two scratch arenas the caller frames.
        ///
        /// @param mb        The LB.
        /// @param text      The compact text.
        /// @param validity  Its scope.
        /// @param strArena  String-tier scratch for the rewritten text.
        /// @param gArena    Gen-scratch for the class-blob peeks.
        /// @param kstarOut  Out: the rewritten text (only when `true` is returned).
        /// @param pairs     Out: the fired pairs (`MAX_ARITY` cap).
        /// @param pairN     Out: their number.
        /// @param levelRun  In/out: ascending-unique level run the pairs' levels join.
        /// @param levelN    In/out: its length.
        /// @param levelCap  Its capacity.
        /// @return `true` when the text changed (the compact is not canonical).
        /// @see `chooseCanonicalId`, `installExpandedImplication`,
        ///      `applyEquivalenceClassToCompactImplications`.
bool canonicalizeCompact(Memory& mb, StrSpan text, StrSpan validity,
                                 ScratchArena& strArena, ScratchArena& gArena,
                                 ScratchString& kstarOut,
                                 CompactCanonPair* pairs, int32_t& pairN,
                                 int* levelRun, int32_t& levelN, int32_t levelCap);

private:
/// @brief Whether a compact's rules are installed here — the carrier
        ///        index has an entry for `(text, validity)`.
        ///
        /// @param mb       The LB.
        /// @param text     The compact text.
        /// @param validity Its scope.
        /// @return `true` when the carrier has recorded expansions at this LB.
static bool compactExpandedHere(const Memory& mb, StrSpan text, StrSpan validity);

public:
/// @brief Expand the canonical form K* of a non-canonical compact K
        ///        into hash memory and register it — the "only canonical
        ///        enters hash memory" step both sites share.
        ///
        /// @details
        /// Nothing happens when K* is already expanded here or known at a
        /// strict ancestor (its rules are visible from there). Otherwise K*
        /// is disintegrated (`disintegrateExpr2`, the compact's own
        /// expansion — `trackExpansionHistory` records `rule ← expansion ←
        /// K*`); non-canonical sub-compacts are pushed onto the iterative work
        /// stack, every canonical implication is installed through
        /// `installExpandedImplicationDirect`, and K* is registered as a statement at @p
        /// validity with the `equality1` history row `K* ← K + (=[from,to])…`
        /// (each equality cited at the scope where its own origin row lives
        /// — the class scope or the nearest ancestor holding it) and the
        /// level run @p levelRun (the deposit's levels ∪ the fired pairs'
        /// levels, D-280); a K* already known at this scope keeps its row and
        /// gains the history row only. Zero heap; the disintegration products
        /// ride the per-slot gen-scratch arena.
        ///
        /// @param mb        The LB.
        /// @param kstar     The canonical form (caller-stable text).
        /// @param carrier   The non-canonical compact K it came from.
        /// @param validity  The scope (K's, K*'s and the rules').
        /// @param pairs     The fired pairs.
        /// @param pairN     Their number.
        /// @param levelRun        The level run for K* and its rules.
        /// @param levelN          Its length.
        /// @param status          The deposit status (decides local / external).
        /// @param iteration       The deposit iteration.
        /// @param negatedHeadsAskNothing Whether the rules with a negated head
        ///                        are installed without admission demand: the
        ///                        door's decision for a derived negated deposit,
        ///                        or a carrier record of kind `LocalNoDemand`
        ///                        (D-1111).
        /// @param carrierValidity Optional scope of @p carrier when projected from
        ///                        a strict ancestor; defaults to @p validity.
        /// @return Void.
        /// @see `canonicalizeCompact`, `installExpandedImplication`.
void expandCanonicalCompact(Memory& mb, StrSpan kstar, StrSpan carrier,
                                    StrSpan validity,
                                    const CompactCanonPair* pairs, int32_t pairN,
                                    const int* levelRun, int32_t levelN,
                                    int status, int iteration,
                                    bool negatedHeadsAskNothing,
                                    StrSpan carrierValidity = StrSpan{});

        /// @brief Tier-2 inner twin of @ref expandCanonicalCompact that promotes finished int scopes while sharing the active `LogicalBlockWorkQueue`.
        /// @details Calls `expandCanonicalCompactNoPromote` and drains finished int-scope groups via `StatementMemory::drainPendingIntScopeGroups` without allocating a top-level work queue.
        /// @param mb              The LB.
        /// @param kstar           The canonical form (caller-stable text).
        /// @param carrier         The non-canonical compact K it came from.
        /// @param validity        The scope (K's, K*'s and the rules').
        /// @param pairs           The fired pairs.
        /// @param pairN           Their number.
        /// @param levelRun        The level run for K* and its rules.
        /// @param levelN          Its length.
        /// @param status          The deposit status (decides local / external).
        /// @param iteration       The deposit iteration.
        /// @param negatedHeadsAskNothing Whether the rules with a negated head
        ///                        are installed without admission demand
        ///                        (D-1111).
        /// @param carrierValidity Optional scope of @p carrier when projected from a strict ancestor.
        /// @return Void.
        /// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
        /// @see expandCanonicalCompact, expandCanonicalCompactNoPromote, StatementMemory::drainWorkQueue.
void expandCanonicalCompactNoDrain(Memory& mb, StrSpan kstar, StrSpan carrier,
                                    StrSpan validity,
                                    const CompactCanonPair* pairs, int32_t pairN,
                                    const int* levelRun, int32_t levelN,
                                    int status, int iteration,
                                    bool negatedHeadsAskNothing,
                                    StrSpan carrierValidity = StrSpan{});

        /// @brief Non-promoting worker for canonical compact expansion deferring finished int-scope groups into @p pendingGroups.
        /// @details Executes the full iterative `ExpandFrame` expansion and registration loop of `expandCanonicalCompact`, routing both compact-product and canonical-carrier deposits through `StatementMemory::addStatementNoPromote` so `StatementMemory::promoteIntScopeNoRecurse` can invoke it without closing Component A's recursion cycle.
        /// @param mb              The LB.
        /// @param kstar           The canonical form (caller-stable text).
        /// @param carrier         The non-canonical compact K it came from.
        /// @param validity        The scope (K's, K*'s and the rules').
        /// @param pairs           The fired pairs.
        /// @param pairN           Their number.
        /// @param levelRun        The level run for K* and its rules.
        /// @param levelN          Its length.
        /// @param status          The deposit status (decides local / external).
        /// @param iteration       The deposit iteration.
        /// @param negatedHeadsAskNothing Whether the rules with a negated head
        ///                        are installed without admission demand; every
        ///                        frame, a nested non-canonical sub-compact's
        ///                        included, carries it to
        ///                        `installExpandedImplicationDirect`
        ///                        (D-1111).
        /// @param pendingGroups   FIFO queue receiving any finished integration-scope goal groups.
        /// @param carrierValidity Optional scope of @p carrier when projected from a strict ancestor.
        /// @return Void.
        /// @invariant Zero heap allocation; never calls `promoteIntScope*` or `drainPendingIntScopeGroups`.
        /// @see expandCanonicalCompact, StatementMemory::addStatementNoPromote, StatementMemory::drainPendingIntScopeGroups.
void expandCanonicalCompactNoPromote(Memory& mb, StrSpan kstar, StrSpan carrier,
                                    StrSpan validity,
                                    const CompactCanonPair* pairs, int32_t pairN,
                                    const int* levelRun, int32_t levelN,
                                    int status, int iteration,
                                    bool negatedHeadsAskNothing,
                                    PendingIntGroupQueue& pendingGroups,
                                    StrSpan carrierValidity = StrSpan{});

public:
/// @brief The class-side reconcile of the canonical gate — the
        ///        `applyEquiClasses` hook over the registered compact
        ///        implications: a compact that a class made non-canonical
        ///        loses its rules and its canonical form is expanded; a
        ///        registered canonical compact without rules is expanded.
        ///
        /// @details
        /// Mirrors the rejected-map hooks' walk (D-307): the per-apply
        /// snapshot @p buckets is built at the first use from the compact
        /// rows of `intEncodedStatements` (`isCompactImplicationSpan`, keys in
        /// @p compactKeys) with `(validity, argument) → keys` postings decoded
        /// through the NameMap; the candidates are the compacts at the class
        /// validity OR a strict descendant of it (a class is visible below its
        /// scope) that name a non-canonical member. Per candidate: a carrier
        /// already removed in this apply is skipped; one whose text is
        /// unchanged under the class and whose rules are installed is done;
        /// otherwise the full canonical form under every visible class
        /// (`canonicalizeCompact`) decides — changed: its rules leave
        /// (`removeCompactExpansion`, staged) and its logical carrier key queues
        /// for replacement — an integration carrier in
        /// @p pendingIntegrationCompacts (D-503),
        /// any other in @p pendingCompacts. Unchanged but unexpanded carriers queue as well.
        /// The caller finishes all obsolete removals with `finishCompactRemovals`
        /// before `installCanonicalCompacts` exposes replacements. One batched
        /// compaction covers the complete consumer pass.
        /// The decoded candidate text is copied to the string arena before the
        /// reconcile mints the NameMap (I-3). Gated on `!skip_eq_classes` by
        /// the caller.
        ///
        /// @tparam ClassT `EquivalenceClass` or `EquivalenceClassView`.
        /// @param clss            The class (delta or registry).
        /// @param memoryBlock     The LB.
        /// @param validityName    The class scope.
        /// @param buckets         The per-apply compact index (built here on first use).
        /// @param compactKeys     The per-apply snapshot of compact statement keys.
        /// @param visited         The per-removal visited-entry set.
        /// @param removedCarriers The apply's staged carrier keys.
        /// @param pendingCompacts Logical carrier keys to install after obsolete removals finish.
        /// @param pendingNoDemandCompacts The keys of @p pendingCompacts whose
        ///        removed records held a `LocalNoDemand` record
        ///        (`CarrierKinds::localNoDemand`), read before the removal:
        ///        their re-form installs the rules with a negated head
        ///        without admission demand
        ///        (D-1111).
        /// @param pendingIntegrationCompacts Integration carrier keys, each with
        ///        `packInt32Pair(goal, kind)`: the `valueInterner` id of the
        ///        goal the carrier's rule served (`integrationCarrierGoal`)
        ///        and its install kind (`Integration` or `IntegrationFlat`),
        ///        installed after obsolete removals finish.
        /// @param selected Optional complete-class dependency selection.
        /// @return The number of hits (removals + expansions).
        /// @see `installExpandedImplication` (the door-side gate),
        ///      `canonicalizeCompact`, `removeCompactExpansion`,
        ///      `expandCanonicalCompact`, `finishCompactRemovals`.
template <class ClassT>
        int32_t applyEquivalenceClassToCompactImplications(
                const ClassT& clss, Memory& memoryBlock, StrSpan validityName,
                RejectedValidityBuckets& buckets,
                PagedVector<int64_t>& compactKeys,
                ColdHashSet<BytesKeyStore>& visited,
                ColdHashSet<PodKeyStore<int64_t>>& removedCarriers,
                TypedColdSet<int64_t>& pendingCompacts,
                TypedColdSet<int64_t>& pendingNoDemandCompacts,
                TypedColdMap<int64_t, int64_t>& pendingIntegrationCompacts,
            const TypedColdSet<int64_t>* selected = nullptr);

public:
/// @brief Install canonical compact replacements after obsolete rules leave.
        /// @details Logical carrier keys are sorted by decoded expression and scope.
        /// Each replacement uses the current complete class view, original carrier
        /// levels and equality evidence. No vector compaction occurs during installs.
        /// Integration carriers follow in the same order, each re-formed by
        /// `expandCanonicalIntegrationCompact` with its recorded install kind.
        /// @param mb Owning block with completed rule removals.
        /// @param pending Coalesced original carrier keys, emptied on completion.
        /// @param pendingNoDemand The keys of @p pending whose re-form installs
        ///        the rules with a negated head without admission demand (their
        ///        removed records held `LocalNoDemand`); emptied on completion
        ///        (D-1111).
        /// @param pendingIntegration Integration carrier keys with
        ///        `packInt32Pair(goal, kind)`, the goal their rule served and
        ///        their install kind; emptied on completion.
        /// @return Nothing.
        /// @invariant All rule indexes have finished owner-less erasure before entry.
inline void installCanonicalCompacts(Memory& mb,TypedColdSet<int64_t>& pending,
                                     TypedColdSet<int64_t>& pendingNoDemand,
                                     TypedColdMap<int64_t, int64_t>& pendingIntegration);

public:
/// @brief Queue strict-ancestor statement-role compact carriers touched by a
///        descendant class that displaces a witness or weak member.
///
/// @details Walks the members of @p clss at descendant scope @p targetScopeId that
///          differ from the target canonical representative and are either witness-tier
///          (`!= NameKind::Normal`) or weak at @p targetScopeId. For every strict
///          ancestor scope of @p targetScopeId, looks up dependent compact carriers in
///          @p compactsIndex and queues statement-role carriers into
///          @p pendingAncestorCompacts so @ref installAncestorCanonicalCompacts can
///          install their canonicalized descendant rules.
///
/// @tparam ClassT `EquivalenceClass` or `EquivalenceClassView`.
/// @param clss                    Complete equivalence class at @p targetScopeId.
/// @param memoryBlock             Owning logic block.
/// @param targetScopeId           Descendant scope identifier (`main` excluded by callers).
/// @param targetScopeName         Span naming @p targetScopeId.
/// @param compactsIndex           Synchronized compact carrier dependency index.
/// @param pendingAncestorCompacts Output vector receiving matching ancestor projections.
/// @return Nothing.
/// @invariant Reads only; never mints into `NameMap` or mutates hash memory.
/// @see `installAncestorCanonicalCompacts`, `applyEquivalenceClassToCompactImplications`.
template <class ClassT>
void collectAncestorCompactProjections(
        const ClassT& clss, Memory& memoryBlock,
        NameId targetScopeId, StrSpan targetScopeName,
        const CanonicalUseIndex& compactsIndex,
        PagedVector<AncestorCompactProjection>& pendingAncestorCompacts);

public:
/// @brief Materialize queued strict-ancestor compact rule projections at their
///        descendant target scopes.
///
/// @details Sorts, deduplicates, and installs descendant canonical compact
///          carriers for every queued ancestor projection (D-1058).
///
/// @param mb      Owning logic block with finished owner-less erasures.
/// @param pending Queued ancestor projections; cleared on return.
/// @return Count of descendant canonical compact carriers newly installed.
/// @invariant All rule indexes have finished owner-less erasure before entry.
/// @see `collectAncestorCompactProjections`, `expandCanonicalCompact`.
inline int32_t installAncestorCanonicalCompacts(
        Memory& mb, PagedVector<AncestorCompactProjection>& pending);

public:
/// @brief The stamp of a target scope's state that decides the canonical
///        text of a projection into it.
///
/// @details Reads the scope's complete class view
///          (`canonicalEquivalenceClassesMap`): its number of classes and the
///          highest `CanonicalUseIndexes::memberVersions` entry of its members
///          at the scope (a member without one counts 0), and the block's
///          number of axed variables. Reads only; class records that straddle
///          a page are copied to @p arena and released before the return
///          (D-1058).
///
/// @param mb            Resident logic block.
/// @param targetScopeId The target scope; it has a class view (asserted).
/// @param arena         Gen-scratch arena for straddling class records.
/// @return The scope's stamp.
/// @see AncestorProjectionStamp, Canonicalizer::rebuildCanonicalScope.
static inline AncestorProjectionStamp ancestorProjectionStamp(
        const Memory& mb, NameId targetScopeId, ScratchArena& arena);

public:
/// @brief Whether a memo entry of a projection still describes it, so the
///        full computation would end at the "already there" test with the
///        recorded canonical compact.
///
/// @details True exactly when the entry holds a canonical id, its stamp
///          equals @p stamp, no argument of the recorded canonical text is
///          weak at the target scope (the representatives the projection
///          used are among them, and the weak variables only grow), the
///          recorded text passes the iteration and secondary limits at the
///          target scope (`AdmissionPolicy::extractMaxIterationNumber`,
///          `AdmissionPolicy::countPatternOccurrences`, tested when it holds
///          `it_`, as the full computation does), and the canonical compact is
///          a statement-role carrier at the target scope or known at a strict
///          ancestor of it. Reads only; nothing is minted
///          (D-1058).
///
/// @param mb            Resident logic block.
/// @param memo          The triple's entry.
/// @param stamp         The target scope's current stamp.
/// @param targetScopeId The target scope.
/// @return True when the triple can be skipped.
/// @see installAncestorCanonicalCompacts, ancestorProjectionStamp.
inline bool ancestorProjectionHolds(Memory& mb, const AncestorProjectionMemo& memo,
        const AncestorProjectionStamp& stamp, NameId targetScopeId) const;

public:
/// @brief Install one expanded implication into the rule pools its
        ///        status selects, record it in the two indexes — after the
        ///        canonical gate: a rule whose carrier is a non-canonical
        ///        compact is NOT installed; its canonical form is expanded
        ///        instead (once).
        ///
        /// @details
        /// The install door's per-implication body. Gate first: a compact
        /// carrier (`isCompactImplicationSpan`) is canonicalized at the
        /// rule's scope (`canonicalizeCompact`); when it changes, the rule
        /// of the non-canonical K is skipped and `expandCanonicalCompact`
        /// installs K*'s rules (if hash memory lacks them) — "only the
        /// canonical form of a compact enters hash memory". Otherwise the
        /// rule is installed as before: into the pool of all rules always,
        /// the mailed pool for an external-mail carrier (status 3), else the
        /// local and the new local pool (D-176); the D-274
        /// `expansion` row for a status-3 recovery; the `expandedImplications`
        /// pair (the dump's source) and the carrier index record. A
        /// demand-built rule (`deferDemandBuiltRule`) gets its history and
        /// its `expandedImplications` pair but stays out of hash memory; a
        /// strong step block installs its strong-step copies instead
        /// (`RejectedSourceReplay::strongStepCopies`), each as written
        /// (no multiplied copies), with its own pair and a `StrongCopyLocal`
        /// / `StrongCopyExternal` record under the original's carrier
        /// (D-628). A bracket lemma (`BracketOpeningProcessor::
        /// recordBracketLemma`) is installed as an ordinary rule only in a
        /// block of a direct proof (`BracketOpeningProcessor::
        /// directProofChain`) and is never a store arrival; every other
        /// block, the theorem store's included, holds it (its history and its
        /// pair) without installing it (D-881, D-778).
        /// Skipped
        /// entirely under `skip_eq_classes` (the incubator batches, no
        /// classes) — the gate, not the install.
        /// A mailed closed theorem the block's stream store holds
        /// in shared mode is a store arrival: `addToHashMemory` runs
        /// under `RuleIndexOp::Kind::Arrival` (per-block effects, no index
        /// write) and the carrier record is `StoreArrival`; its segment must
        /// lie in the block's arrival window (D-663).
        /// A rule with a negated head that the door installs while it
        /// disintegrates a derived negated deposit
        /// (`depositIsDerivedNegation`) files no admission demand, and its
        /// carrier record is `LocalNoDemand`; the canonical form expanded in
        /// its place carries the same decision
        /// (D-1111).
        ///
        /// @param mb                 The LB.
        /// @param impStr             The expanded implication text (channel span, stable).
        /// @param impValidity        Its scope.
        /// @param carrier            The statement whose disintegration produced it.
        /// @param status             The deposit status.
        /// @param iteration          The deposit iteration.
        /// @param involvedLevels     The deposit's level run.
        /// @param involvedLevelCount Its length.
        /// @param doorExpr           The deposited expression; an inherited OR's rules cite their compact carrier instead.
        /// @param doorValidity       Its scope.
        /// @see `addExprToMemoryBlock`, `expandCanonicalCompact`, `appendCompactExpansion`.
void installExpandedImplication(Memory& mb, StrSpan impStr, StrSpan impValidity,
                                        StrSpan carrier, int status, int iteration,
                                        const int* involvedLevels, int32_t involvedLevelCount,
                                        StrSpan doorExpr, StrSpan doorValidity);

/// @brief Whether the head of an implication rule text is negated.
///
/// @details
/// The head is what `ce::disintegrateImplicationSpans` leaves after peeling
/// every `(>[bound]premise` layer: for `(>[1](a[1])(>[](b[1])!(c[1])))` it is
/// `!(c[1])`. The head is negated when it starts with `!`. The rule decides
/// whether an install from a derived negated deposit files an admission
/// demand (D-1111). Reads only; zero heap,
/// every span aliases @p rule.
///
/// @param rule An implication rule text (it starts with `(>[`, asserted).
/// @return `true` when the head starts with `!`.
/// @invariant Pure; allocates and mints nothing.
/// @see depositIsDerivedNegation, installExpandedImplicationDirect,
///      HashRuleInstaller::decomposeImplicationForInstall.
static bool implicationHeadIsNegated(StrSpan rule);

/// @brief Whether a door deposit is a derived negated statement: the rules
///        with a negated head installed from its disintegration file no
///        admission demand.
///
/// @details
/// A derived deposit has a status other than 0 and other than 3. Status 0
/// is a given of the block: a conjecture premise, the assumption of a
/// contradiction block or scope, the case of a forced cohort
/// (D-527). Status 3 is a mailed arrival, whose rules are external and
/// whose record kind holds no such property. Every other deposit counts as
/// derived, the case of an ordinary OR cohort included: it rides internal
/// mail with status 1. Status 2, a goal, leaves the door before it
/// disintegrates. The deposit is negated when its text starts with `!`.
/// The construction an admission demand starts for a rule with a negated
/// head names a new object and derives the negated head for it; with a
/// given it can refute the given, which is a proof route, and with a
/// derived statement it only widens the block
/// (D-1111).
///
/// @param status   The deposit status.
/// @param doorExpr The deposited expression (not empty, asserted).
/// @return `true` for a negated deposit with status other than 0 and 3.
/// @invariant Pure; allocates and mints nothing.
/// @see implicationHeadIsNegated, installExpandedImplicationNoDrain.
static bool depositIsDerivedNegation(int status, StrSpan doorExpr);

/// @brief Tier-2 inner twin of @ref installExpandedImplication sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Runs the canonical gate (`canonicalizeCompact` + `expandCanonicalCompactNoDrain`) and falls through to `installExpandedImplicationDirect` without creating a top-level work queue.
/// The door's decision for a derived negated deposit (`depositIsDerivedNegation`)
/// is made here and handed to both (D-1111).
/// @param mb                 The LB.
/// @param impStr             The expanded implication text (channel span, stable).
/// @param impValidity        Its scope.
/// @param carrier            The statement whose disintegration produced it.
/// @param status             The deposit status.
/// @param iteration          The deposit iteration.
/// @param involvedLevels     The deposit's level run.
/// @param involvedLevelCount Its length.
/// @param doorExpr           The deposited expression.
/// @param doorValidity       Its scope.
/// @return Nothing.
/// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see installExpandedImplication, expandCanonicalCompactNoDrain, StatementMemory::drainWorkQueue.
void installExpandedImplicationNoDrain(Memory& mb, StrSpan impStr, StrSpan impValidity,
                                        StrSpan carrier, int status, int iteration,
                                        const int* involvedLevels, int32_t involvedLevelCount,
                                        StrSpan doorExpr, StrSpan doorValidity);

/// @brief Whether a block carries zero batch anchor arguments (`anchorContext` check).
/// @param mb Resident logic block.
/// @return True when `ScopeSyntax::anchorArgumentSpans` returns zero for `batchAnchorName()`.
bool hasNoAnchorArgs(const Memory& mb) const;

/// @brief Install one precompiled closed-theorem rule from `ArrivalCatalog` without
///        re-running rule disintegration, multiplication, or normalization.
/// @param mb            Target resident logic block.
/// @param cat           Stream's `ArrivalCatalog`.
/// @param plan          Precompiled arrival plan for the closed compact carrier.
/// @param preRule       Precompiled rule descriptor within `plan`.
/// @param compact       Closed compact carrier text `(implication<N>[])`.
/// @param compactOrigId Pre-encoded `mb.nameMap` id of `compact`.
/// @param withdrawn     True when compression has currently withdrawn `compact`.
/// @return Nothing.
void installPrecompiledStoreRule(Memory& mb, const ArrivalCatalog& cat,
                                         const CompactArrivalPlan& plan, const PreRule& preRule,
                                         StrSpan compact, NameId compactOrigId, bool withdrawn);
private:
/// @brief Record one `(textId, scopeId)` pair in `mb.expandedImplications`, respecting deferred erases.
static bool holdExpandedImplicationPair(Memory& mb, int32_t textId, int32_t scopeId);

/// @brief Append one `CompactExpansionRec` using pre-encoded `lbStateInterner` / carrier keys.
static void appendCompactExpansionByIds(Memory& mb, int64_t carrierKey,
                                        int32_t textId, int32_t scopeId, RuleInstallKind kind);

/// @brief Install a post-canonicalization implication rule without entering the canonicalization gate.
/// @details Handles deferred demand-built rules, OR-headed gated rules, bracket lemmas, theorem-store
/// arrivals, direct rule installation, origin rows, and compact expansion index updates.
/// @param mb                 The LB.
/// @param impStr             The expanded implication text (channel span, stable).
/// @param impValidity        Its scope.
/// @param carrier            The statement whose disintegration produced it.
/// @param status             The deposit status.
/// @param iteration          The deposit iteration.
/// @param involvedLevels     The deposit's level run.
/// @param involvedLevelCount Its length.
/// @param doorExpr           The deposited expression; an inherited OR's rules cite their compact carrier instead.
/// @param doorValidity       Its scope.
/// @param negatedHeadsAskNothing Whether a rule with a negated head is installed
///                           without admission demand and recorded `LocalNoDemand`
///                           (D-1111).
/// @return Void.
/// @invariant Non-recursive; never invokes `expandCanonicalCompact`.
/// @see installExpandedImplication, expandCanonicalCompact.
void installExpandedImplicationDirect(Memory& mb, StrSpan impStr, StrSpan impValidity,
                                      StrSpan carrier, int status, int iteration,
                                      const int* involvedLevels, int32_t involvedLevelCount,
                                      StrSpan doorExpr, StrSpan doorValidity,
                                      bool negatedHeadsAskNothing);

/// @brief Decompose and install one implication rule into its target rule pools.
void installRuleDirect(Memory& mb, StrSpan rule, int status,
                       const int* involvedLevels, int32_t involvedLevelCount,
                       StrSpan impValidity, bool arrival, bool isWithdrawnArrival,
                       bool fileDemand);

/// @brief Decode one `CompactExpansionRec` from `mb.compactExpansions` using transient general scratch.
///
/// @details Peeks the raw record bytes at `(runId, recordIndex)`, asserts that the byte length
///          equals `Codec<CompactExpansionRec>::kBytes`, copies `implTextId`, `scopeId`, and `kind`,
///          and rewinds @p generalArena to its entry cursor before returning.
///
/// @param mb           Resident logic block owning `compactExpansions`.
/// @param runId        Existing run identifier in `mb.compactExpansions`.
/// @param recordIndex  Zero-based record index inside @p runId.
/// @param generalArena General-tier scratch arena used for straddling-page peeks (rewound).
/// @return Decoded `CompactExpansionRec` value.
/// @invariant Asserts exact record byte length; leaves @p generalArena cursor unchanged; zero heap.
static GL_FORCEINLINE CompactExpansionRec readCompactExpansionRecord(const Memory& mb,
        int32_t runId, int32_t recordIndex, ScratchArena& generalArena);

/// @brief Load a statement's admission level run while normalizing the non-derived sentinel `-1`.
///
/// @details Looks up @p statementKey in `mb.intStatementLevelsMap`; when present, decodes its
///          integer run into @p levelBuffer and maps a singleton `{-1}` run to length zero.
///
/// @param mb            Resident logic block owning `intStatementLevelsMap`.
/// @param statementKey  Packed statement key whose level run is loaded.
/// @param levelBuffer   Destination integer buffer (non-null, asserted).
/// @param levelCapacity Capacity of @p levelBuffer in integers (positive, asserted).
/// @return Number of valid level entries written to @p levelBuffer.
/// @invariant Asserts valid buffer and positive capacity; allocates and mints nothing.
static GL_FORCEINLINE int32_t loadStatementLevelRun(const Memory& mb,
        int64_t statementKey, int* levelBuffer, int32_t levelCapacity);

/// @brief Return whether a compact carrier text contains at least one argument between `[` and `]`.
///
/// @details Returns `false` for closed zero-argument carriers ending with `"[])"`, and `true`
///          for every other carrier span.
///
/// @param carrierSpan Compact carrier text span.
/// @return True when @p carrierSpan does not end with `"[])"`.
/// @invariant Pure; allocates and mints nothing.
static GL_FORCEINLINE bool carrierHasArguments(StrSpan carrierSpan);

/// @brief Return the active origin-history entry cap per expression for the current parameters.
///
/// @details Selects `compressor_max_origins_per_expr` under compressor mode, otherwise
///          `max_origin_per_expr`.
///
/// @return Active per-expression origin history cap.
/// @invariant Pure; allocates and mints nothing.
GL_FORCEINLINE int originHistoryCapacity() const;

/// @brief Copy a decoded `NameMap` entry onto @p stringArena before interner mutation.
///
/// @details Resolves @p nameId via `nameMap.decodeView` and copies the bytes into a scratch
///          string owned by @p stringArena so the span stays valid across subsequent mints.
///
/// @param nameMap     Block name map holding @p nameId.
/// @param nameId      Minted name identifier to decode and copy.
/// @param stringArena String-tier scratch arena receiving the copied text.
/// @return Owned `ScratchString` copy on @p stringArena.
/// @invariant Zero heap; mints nothing.
static GL_FORCEINLINE ScratchString copyNameToScratch(const NameMap& nameMap,
        NameId nameId, ScratchArena& stringArena);

/// @brief Assert that no owner-less rule index erasures remain pending on @p mb.
///
/// @details Validates `overallHashMemory`, `localPremisePatternsOwnerlessPending`, and
///          `localDeltaPremisePatternsOwnerlessPending` before canonical compact installation.
///
/// @param mb Resident logic block checked.
/// @return Nothing.
/// @invariant Asserts all three owner-less pending flags are false; release-safe `(void)mb`.
static GL_FORCEINLINE void assertNoOwnerlessRuleRemovalsPending(const Memory& mb);

/// @brief Check whether a canonical compact passes iteration and secondary-variable limits at @p targetScopeId.
///
/// @details Skips limit checks when @p canonicalSpan does not contain `"it_"`. Otherwise checks
///          `AdmissionPolicy::extractMaxIterationNumber` (allowing `-1`) and
///          `AdmissionPolicy::countPatternOccurrences` at @p targetScopeId.
///
/// @param mb            Resident logic block providing unknown/pattern counts.
/// @param canonicalSpan Canonical compact text span.
/// @param targetScopeId Minted target validity scope identifier.
/// @return True when @p canonicalSpan satisfies both limits or carries no `"it_"` token.
/// @invariant Pure read; allocates and mints nothing.
GL_FORCEINLINE bool canonicalCompactWithinLimits(const Memory& mb,
        StrSpan canonicalSpan, NameId targetScopeId) const;

/// @brief Check whether @p canonicalId is already installed or ancestor-known as a statement compact at @p targetScopeId.
///
/// @details Returns `false` when @p canonicalId is zero; otherwise checks whether
///          `carrierKinds` reports `statement` at @p targetScopeId or
///          `StatementKnowledge::ancestorKnown` holds strictly above @p targetScopeId.
///
/// @param mb            Resident logic block inspected.
/// @param canonicalId   Candidate canonical compact `NameId` (`0` returns `false`).
/// @param targetScopeId Target validity scope identifier.
/// @return True when @p canonicalId already exists at or strictly above @p targetScopeId.
/// @invariant Read-only; allocates and mints nothing.
static GL_FORCEINLINE bool statementCanonicalPresentAtScope(Memory& mb,
        NameId canonicalId, NameId targetScopeId);

/// @brief Drain pending canonical or integration carriers in decoded `(expression, scope)` order.
///
/// @details Asserts no owner-less rule removals are pending, builds deterministic ordinal order
///          via `ChunkSortedOrdinals` on worker general scratch, skips Phase-3-ignored scopes,
///          copies carrier and scope spans onto per-row string scratch frames, runs
///          `canonicalizeCompact`, dispatches directly to `expandCanonicalCompact` or
///          `expandCanonicalIntegrationCompact`, and resets @p pendingKeys on completion.
///
/// @tparam IsIntegration True when draining integration carriers (`TypedColdMap<int64_t, int64_t>`);
///                       false when draining regular carriers (`TypedColdSet<int64_t>`).
/// @tparam KeyContainer  Container holding packed `StatementKey` carriers.
/// @param mb              Resident logic block with finished owner-less erasures.
/// @param pendingKeys     Pending carrier container drained and reset when non-empty.
/// @param pendingNoDemand Optional no-demand carrier set (non-null iff `!IsIntegration`).
/// @return Nothing.
/// @invariant Asserts no owner-less erasures pending and exact @p pendingNoDemand contract; zero heap.
template <bool IsIntegration, typename KeyContainer>
GL_FORCEINLINE void drainPendingCanonicalCarriers(Memory& mb,
        KeyContainer& pendingKeys, const TypedColdSet<int64_t>* pendingNoDemand);

/// @brief Register levels and replay deferred events when a demand-built rule is newly held.
///
/// @details Invokes `recordEqualityIntroductionLevels`, `recordNegatedContrapositiveLevels`,
///          `stageExistingDeferredOrEvents`, and `requestReflexiveInstance` on
///          `rejectedSourceReplay` in exact required order.
///
/// @param mb                 Resident logic block holding the newly recorded rule.
/// @param ruleText           Expanded implication rule text span.
/// @param scopeText          Validity scope text span.
/// @param involvedLevels     Rule level array (may be null when @p involvedLevelCount is zero).
/// @param involvedLevelCount Number of levels in @p involvedLevels.
/// @return Nothing.
/// @invariant Zero heap; preserves exact callback order.
GL_FORCEINLINE void recordNewlyHeldDemandBuiltRule(Memory& mb, StrSpan ruleText,
        StrSpan scopeText, const int* involvedLevels, int32_t involvedLevelCount);

/// @brief Record one strong-step or gated compact copy in `expandedImplications` and `compactExpansions`.
///
/// @details Encodes @p copyText into `mb.lbStateInterner`, marks `(copyStateId, scopeStateId)`
///          via `holdExpandedImplicationPair` (`INSTALL_INDEX_PAIR`), and appends the carrier
///          index record under `INSTALL_INDEX_COMPACT`.
///
/// @param mb           Resident logic block updated.
/// @param carrierKey   Packed `(carrierOrigId, carrierScopeId)` statement key.
/// @param copyText     Rule copy text span.
/// @param scopeStateId Pre-encoded `mb.lbStateInterner` identifier of the rule scope.
/// @param installKind  Install kind recorded in `compactExpansions`.
/// @return Nothing.
/// @invariant Preserves exact `INSTALL_INDEX_PAIR` then `INSTALL_INDEX_COMPACT` runtime scopes; zero heap.
static GL_FORCEINLINE void holdAndRecordCompactCopy(Memory& mb, int64_t carrierKey,
        StrSpan copyText, int32_t scopeStateId, RuleInstallKind installKind);

/// @brief Record an origin-history line both in `mb.exprOriginMap` and on the mail-out queue.
///
/// @details Calls `addOriginEncoded` and `mb.addMailOutOrigin` with identical arguments and
///          per-expression origin capacity.
///
/// @param mb              Resident logic block updated.
/// @param expression      Derived expression text span.
/// @param validity        Expression validity scope span.
/// @param tag             Origin-history derivation tag.
/// @param dependencies    Citation array (may be null when @p dependencyCount is zero).
/// @param dependencyCount Number of entries in @p dependencies.
/// @param originCapacity  Maximum origins permitted per expression.
/// @return Nothing.
/// @invariant Callers gate invocation on `parameters.trackHistory`; zero heap.
static GL_FORCEINLINE void recordOriginAndMailOut(Memory& mb, StrSpan expression,
        StrSpan validity, OriginTag tag, const OriginDep* dependencies,
        int32_t dependencyCount, int originCapacity);

Canonicalizer& canonicalizer;
const ProverParameters& parameters;
DisintegrationProcessor& disintegrationProcessor;
HashRuleInstaller& hashRuleInstaller;
StatementMemory& statementMemory;
IntegrationInstructionBuilder& integrationBuilder;
RejectedSourceReplay& rejectedSourceReplay;
BracketOpeningProcessor& bracketOpening;
};
}
#include "../logical_block/bracket_opening_processor.hpp"
#include "../logical_block/disintegration_processor.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/rejected_source_replay.hpp"
namespace gl {

/// @brief Decode one `CompactExpansionRec` from `mb.compactExpansions` using transient general scratch.
///
/// @details Peeks the raw record bytes at `(runId, recordIndex)`, asserts that the byte length
///          equals `Codec<CompactExpansionRec>::kBytes`, copies `implTextId`, `scopeId`, and `kind`,
///          and rewinds @p generalArena to its entry cursor before returning.
///
/// @param mb           Resident logic block owning `compactExpansions`.
/// @param runId        Existing run identifier in `mb.compactExpansions`.
/// @param recordIndex  Zero-based record index inside @p runId.
/// @param generalArena General-tier scratch arena used for straddling-page peeks (rewound).
/// @return Decoded `CompactExpansionRec` value.
/// @invariant Asserts exact record byte length; leaves @p generalArena cursor unchanged; zero heap.
GL_FORCEINLINE CompactExpansionRec CompactRuleProcessor::readCompactExpansionRecord(const Memory& mb,
        int32_t runId, int32_t recordIndex, ScratchArena& generalArena) {
    const ArenaOffset arenaMark = generalArena.cursor();
    int32_t recordLength = 0;
    const char* recordBytes = mb.compactExpansions.peekRecordBytes(runId, recordIndex, recordLength, generalArena);
    assert(recordLength == Codec<CompactExpansionRec>::kBytes
        && "CompactRuleProcessor::readCompactExpansionRecord: compact expansion record has unexpected byte length");
    CompactExpansionRec record;
    std::memcpy(&record.implTextId, recordBytes, 4);
    std::memcpy(&record.scopeId, recordBytes + 4, 4);
    record.kind = static_cast<RuleInstallKind>(static_cast<uint8_t>(recordBytes[8]));
    generalArena.popTo(arenaMark);
    return record;
}

/// @brief Load a statement's admission level run while normalizing the non-derived sentinel `-1`.
///
/// @details Looks up @p statementKey in `mb.intStatementLevelsMap`; when present, decodes its
///          integer run into @p levelBuffer and maps a singleton `{-1}` run to length zero.
///
/// @param mb            Resident logic block owning `intStatementLevelsMap`.
/// @param statementKey  Packed statement key whose level run is loaded.
/// @param levelBuffer   Destination integer buffer (non-null, asserted).
/// @param levelCapacity Capacity of @p levelBuffer in integers (positive, asserted).
/// @return Number of valid level entries written to @p levelBuffer.
/// @invariant Asserts valid buffer and positive capacity; allocates and mints nothing.
GL_FORCEINLINE int32_t CompactRuleProcessor::loadStatementLevelRun(const Memory& mb,
        int64_t statementKey, int* levelBuffer, int32_t levelCapacity) {
    assert(levelBuffer != nullptr && levelCapacity > 0
        && "CompactRuleProcessor::loadStatementLevelRun: level buffer must be valid");
    const int32_t levelEntryId = mb.intStatementLevelsMap.lookup(statementKey);
    if (levelEntryId == 0) return 0;
    const int32_t levelCount = coldIntRunAt(mb.intStatementLevelsMap, levelEntryId, levelBuffer, levelCapacity);
    return (levelCount == 1 && levelBuffer[0] == -1) ? 0 : levelCount;
}

/// @brief Return whether a compact carrier text contains at least one argument between `[` and `]`.
///
/// @details Returns `false` for closed zero-argument carriers ending with `"[])"`, and `true`
///          for every other carrier span.
///
/// @param carrierSpan Compact carrier text span.
/// @return True when @p carrierSpan does not end with `"[])"`.
/// @invariant Pure; allocates and mints nothing.
GL_FORCEINLINE bool CompactRuleProcessor::carrierHasArguments(StrSpan carrierSpan) {
    return !(carrierSpan.len >= 3
        && carrierSpan.ptr[carrierSpan.len - 3] == '['
        && carrierSpan.ptr[carrierSpan.len - 2] == ']'
        && carrierSpan.ptr[carrierSpan.len - 1] == ')');
}

/// @brief Return the active origin-history entry cap per expression for the current parameters.
///
/// @details Selects `compressor_max_origins_per_expr` under compressor mode, otherwise
///          `max_origin_per_expr`.
///
/// @return Active per-expression origin history cap.
/// @invariant Pure; allocates and mints nothing.
GL_FORCEINLINE int CompactRuleProcessor::originHistoryCapacity() const {
    return parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr
        : parameters.max_origin_per_expr;
}

/// @brief Copy a decoded `NameMap` entry onto @p stringArena before interner mutation.
///
/// @details Resolves @p nameId via `nameMap.decodeView` and copies the bytes into a scratch
///          string owned by @p stringArena so the span stays valid across subsequent mints.
///
/// @param nameMap     Block name map holding @p nameId.
/// @param nameId      Minted name identifier to decode and copy.
/// @param stringArena String-tier scratch arena receiving the copied text.
/// @return Owned `ScratchString` copy on @p stringArena.
/// @invariant Zero heap; mints nothing.
GL_FORCEINLINE ScratchString CompactRuleProcessor::copyNameToScratch(const NameMap& nameMap,
        NameId nameId, ScratchArena& stringArena) {
    const StrSpan decodedView = nameMap.decodeView(nameId);
    return ScratchString::copyFrom(stringArena, decodedView.ptr, decodedView.len);
}

/// @brief Assert that no owner-less rule index erasures remain pending on @p mb.
///
/// @details Validates `overallHashMemory`, `localPremisePatternsOwnerlessPending`, and
///          `localDeltaPremisePatternsOwnerlessPending` before canonical compact installation.
///
/// @param mb Resident logic block checked.
/// @return Nothing.
/// @invariant Asserts all three owner-less pending flags are false; release-safe `(void)mb`.
GL_FORCEINLINE void CompactRuleProcessor::assertNoOwnerlessRuleRemovalsPending(const Memory& mb) {
    assert(!mb.overallHashMemory.ownerlessPending
        && !mb.lbMemory.localPremisePatternsOwnerlessPending
        && !mb.lbMemory.localDeltaPremisePatternsOwnerlessPending);
    (void)mb;
}

/// @brief Check whether a canonical compact passes iteration and secondary-variable limits at @p targetScopeId.
///
/// @details Skips limit checks when @p canonicalSpan does not contain `"it_"`. Otherwise checks
///          `AdmissionPolicy::extractMaxIterationNumber` (allowing `-1`) and
///          `AdmissionPolicy::countPatternOccurrences` at @p targetScopeId.
///
/// @param mb            Resident logic block providing unknown/pattern counts.
/// @param canonicalSpan Canonical compact text span.
/// @param targetScopeId Minted target validity scope identifier.
/// @return True when @p canonicalSpan satisfies both limits or carries no `"it_"` token.
/// @invariant Pure read; allocates and mints nothing.
GL_FORCEINLINE bool CompactRuleProcessor::canonicalCompactWithinLimits(const Memory& mb,
        StrSpan canonicalSpan, NameId targetScopeId) const {
    if (!containsSpan(canonicalSpan, StrSpan("it_", 3))) return true;
    const int maximumIteration = AdmissionPolicy::extractMaxIterationNumber(canonicalSpan);
    if (maximumIteration != -1 && maximumIteration > parameters.maxIterationNumberVariable) return false;
    return AdmissionPolicy::countPatternOccurrences(canonicalSpan, mb, targetScopeId)
        <= parameters.maxNumberSecondaryVariables;
}

/// @brief Check whether @p canonicalId is already installed or ancestor-known as a statement compact at @p targetScopeId.
///
/// @details Returns `false` when @p canonicalId is zero; otherwise checks whether
///          `carrierKinds` reports `statement` at @p targetScopeId or
///          `StatementKnowledge::ancestorKnown` holds strictly above @p targetScopeId.
///
/// @param mb            Resident logic block inspected.
/// @param canonicalId   Candidate canonical compact `NameId` (`0` returns `false`).
/// @param targetScopeId Target validity scope identifier.
/// @return True when @p canonicalId already exists at or strictly above @p targetScopeId.
/// @invariant Read-only; allocates and mints nothing.
GL_FORCEINLINE bool CompactRuleProcessor::statementCanonicalPresentAtScope(Memory& mb,
        NameId canonicalId, NameId targetScopeId) {
    if (canonicalId == 0) return false;
    return carrierKinds(mb, packStatementKey(canonicalId, targetScopeId)).statement
        || gl::StatementKnowledge::ancestorKnown(mb, canonicalId, targetScopeId, /*includeSelf=*/false);
}

/// @brief Drain pending canonical or integration carriers in decoded `(expression, scope)` order.
///
/// @details Asserts no owner-less rule removals are pending, builds deterministic ordinal order
///          via `ChunkSortedOrdinals` on worker general scratch, skips Phase-3-ignored scopes,
///          copies carrier and scope spans onto per-row string scratch frames, runs
///          `canonicalizeCompact`, dispatches directly to `expandCanonicalCompact` or
///          `expandCanonicalIntegrationCompact`, and resets @p pendingKeys on completion.
///
/// @tparam IsIntegration True when draining integration carriers (`TypedColdMap<int64_t, int64_t>`);
///                       false when draining regular carriers (`TypedColdSet<int64_t>`).
/// @tparam KeyContainer  Container holding packed `StatementKey` carriers.
/// @param mb              Resident logic block with finished owner-less erasures.
/// @param pendingKeys     Pending carrier container drained and reset when non-empty.
/// @param pendingNoDemand Optional no-demand carrier set (non-null iff `!IsIntegration`).
/// @return Nothing.
/// @invariant Asserts no owner-less erasures pending and exact @p pendingNoDemand contract; zero heap.
template <bool IsIntegration, typename KeyContainer>
GL_FORCEINLINE void CompactRuleProcessor::drainPendingCanonicalCarriers(Memory& mb,
        KeyContainer& pendingKeys, const TypedColdSet<int64_t>* pendingNoDemand) {
    assertNoOwnerlessRuleRemovalsPending(mb);
    if constexpr (!IsIntegration) {
        assert(pendingNoDemand != nullptr
            && "CompactRuleProcessor::drainPendingCanonicalCarriers: regular drain requires pendingNoDemand");
    } else {
        assert(pendingNoDemand == nullptr
            && "CompactRuleProcessor::drainPendingCanonicalCarriers: integration drain forbids pendingNoDemand");
        (void)pendingNoDemand;
    }
    if (pendingKeys.empty()) return;
    ScratchArena& generalArena = workerGenScratch();
    ScratchArena& stringArena = workerStringScratch();
    ScratchScope generalFrame(generalArena), textFrame(stringArena);
    const auto compareCarriers = [&](int32_t leftIndex, int32_t rightIndex) {
        const StatementKey leftKey = Codec<StatementKey>::decode(pendingKeys.keyAt(leftIndex + 1));
        const StatementKey rightKey = Codec<StatementKey>::decode(pendingKeys.keyAt(rightIndex + 1));
        const int expressionOrder = compareSpans(mb.nameMap.decodeView(leftKey.orig),
            mb.nameMap.decodeView(rightKey.orig));
        return expressionOrder != 0
            ? expressionOrder < 0
            : compareSpans(mb.nameMap.decodeView(leftKey.validity),
                mb.nameMap.decodeView(rightKey.validity)) < 0;
    };
    const int32_t pendingCount = pendingKeys.count();
    ChunkSortedOrdinals<decltype(compareCarriers)> sortedOrder(generalArena, pendingCount, 0, compareCarriers);
    for (int32_t iterationIndex = 0; iterationIndex < pendingCount; ++iterationIndex) {
        ScratchScope rowFrame(stringArena);
        const int32_t entryId = sortedOrder.next() + 1;
        const int64_t packedKey = pendingKeys.keyAt(entryId);
        const StatementKey statementKey = Codec<StatementKey>::decode(packedKey);
        if (mb.phase3IgnoresScope(statementKey.validity)) continue;
        const ScratchString carrierCopy = copyNameToScratch(mb.nameMap, statementKey.orig, stringArena);
        const ScratchString scopeCopy = copyNameToScratch(mb.nameMap, statementKey.validity, stringArena);
        int levels[256];
        int32_t levelCount = 0;
        if constexpr (!IsIntegration) {
            levelCount = loadStatementLevelRun(mb, packedKey, levels, 256);
        }
        CompactCanonPair pairs[ExecutionParameters::MAX_ARITY];
        int32_t pairCount = 0;
        ScratchString canonical;
        const bool changed = canonicalizeCompact(mb, StrSpan(carrierCopy), StrSpan(scopeCopy),
            stringArena, generalArena, canonical, pairs, pairCount, levels, levelCount, 256);
        if constexpr (!IsIntegration) {
            RT_SCOPE_HERE("HOOK_EXPAND_CANONICAL");
            const bool negatedHeadsAskNothing = pendingNoDemand->contains(packedKey);
            expandCanonicalCompact(mb, changed ? StrSpan(canonical) : StrSpan(carrierCopy),
                StrSpan(carrierCopy), StrSpan(scopeCopy), pairs, pairCount, levels, levelCount,
                1, -1, negatedHeadsAskNothing);
        } else {
            assert(changed && "installCanonicalCompacts: an integration carrier queued while canonical");
            (void)changed;
            RT_SCOPE_HERE("HOOK_EXPAND_CANONICAL_INTEGRATION");
            const uint64_t reform = static_cast<uint64_t>(pendingKeys.valueAt(entryId));
            const RuleInstallKind kind = static_cast<RuleInstallKind>(static_cast<uint32_t>(reform));
            assert(isIntegrationInstallKind(kind)
                && "installCanonicalCompacts: an integration carrier queued with another kind");
            const int32_t goalId = static_cast<int32_t>(reform >> 32);
            assert(goalId != 0 && "installCanonicalCompacts: an integration carrier queued without its goal");
            // Owned copy: the install mints the value interner (I-3).
            const StrSpan goalView = mb.valueInterner.decodeView(goalId);
            const ScratchString goalCopy = ScratchString::copyFrom(stringArena, goalView.ptr, goalView.len);
            expandCanonicalIntegrationCompact(mb, StrSpan(canonical), StrSpan(carrierCopy),
                StrSpan(scopeCopy), pairs, pairCount, kind, StrSpan(goalCopy));
        }
    }
    pendingKeys.resetToFresh();
}

/// @brief Register levels and replay deferred events when a demand-built rule is newly held.
///
/// @details Invokes `recordEqualityIntroductionLevels`, `recordNegatedContrapositiveLevels`,
///          `stageExistingDeferredOrEvents`, and `requestReflexiveInstance` on
///          `rejectedSourceReplay` in exact required order.
///
/// @param mb                 Resident logic block holding the newly recorded rule.
/// @param ruleText           Expanded implication rule text span.
/// @param scopeText          Validity scope text span.
/// @param involvedLevels     Rule level array (may be null when @p involvedLevelCount is zero).
/// @param involvedLevelCount Number of levels in @p involvedLevels.
/// @return Nothing.
/// @invariant Zero heap; preserves exact callback order.
GL_FORCEINLINE void CompactRuleProcessor::recordNewlyHeldDemandBuiltRule(Memory& mb,
        StrSpan ruleText, StrSpan scopeText, const int* involvedLevels, int32_t involvedLevelCount) {
    rejectedSourceReplay.recordEqualityIntroductionLevels(mb, ruleText, scopeText,
        involvedLevels, involvedLevelCount);
    rejectedSourceReplay.recordNegatedContrapositiveLevels(mb, ruleText, scopeText,
        involvedLevels, involvedLevelCount);
    rejectedSourceReplay.stageExistingDeferredOrEvents(mb, ruleText, scopeText);
    rejectedSourceReplay.requestReflexiveInstance(mb, ruleText, scopeText);
}

/// @brief Record one strong-step or gated compact copy in `expandedImplications` and `compactExpansions`.
///
/// @details Encodes @p copyText into `mb.lbStateInterner`, marks `(copyStateId, scopeStateId)`
///          via `holdExpandedImplicationPair` (`INSTALL_INDEX_PAIR`), and appends the carrier
///          index record under `INSTALL_INDEX_COMPACT`.
///
/// @param mb           Resident logic block updated.
/// @param carrierKey   Packed `(carrierOrigId, carrierScopeId)` statement key.
/// @param copyText     Rule copy text span.
/// @param scopeStateId Pre-encoded `mb.lbStateInterner` identifier of the rule scope.
/// @param installKind  Install kind recorded in `compactExpansions`.
/// @return Nothing.
/// @invariant Preserves exact `INSTALL_INDEX_PAIR` then `INSTALL_INDEX_COMPACT` runtime scopes; zero heap.
GL_FORCEINLINE void CompactRuleProcessor::holdAndRecordCompactCopy(Memory& mb, int64_t carrierKey,
        StrSpan copyText, int32_t scopeStateId, RuleInstallKind installKind) {
    const int32_t copyStateId = mb.lbStateInterner.encode(copyText);
    holdExpandedImplicationPair(mb, copyStateId, scopeStateId);
    RT_SCOPE_HERE("INSTALL_INDEX_COMPACT");
    appendCompactExpansionByIds(mb, carrierKey, copyStateId, scopeStateId, installKind);
}

/// @brief Record an origin-history line both in `mb.exprOriginMap` and on the mail-out queue.
///
/// @details Calls `addOriginEncoded` and `mb.addMailOutOrigin` with identical arguments and
///          per-expression origin capacity.
///
/// @param mb              Resident logic block updated.
/// @param expression      Derived expression text span.
/// @param validity        Expression validity scope span.
/// @param tag             Origin-history derivation tag.
/// @param dependencies    Citation array (may be null when @p dependencyCount is zero).
/// @param dependencyCount Number of entries in @p dependencies.
/// @param originCapacity  Maximum origins permitted per expression.
/// @return Nothing.
/// @invariant Callers gate invocation on `parameters.trackHistory`; zero heap.
GL_FORCEINLINE void CompactRuleProcessor::recordOriginAndMailOut(Memory& mb, StrSpan expression,
        StrSpan validity, OriginTag tag, const OriginDep* dependencies,
        int32_t dependencyCount, int originCapacity) {
    addOriginEncoded(mb.exprOriginMap, mb.originInterner, expression, validity,
        tag, dependencies, dependencyCount, originCapacity);
    mb.addMailOutOrigin(expression, validity, tag, dependencies, dependencyCount, originCapacity);
}

/// @brief Record in the carrier index that @p carrier (a statement at
        ///        @p validity) was expanded into the implication @p implText
        ///        installed at @p implScope — the install door's write.
        ///
        /// @details
        /// Key = the carrier's packed `(originalId, validityId)` statement
        /// key; the record holds the `lbStateInterner` ids of the expanded
        /// text and its scope (the pair `expandedImplications` holds) and the
        /// install kind. A new carrier opens an empty run; the record is
        /// appended through the raw run door (nine bytes, no codec heap). A
        /// repeated record (the same text, scope and kind) for one carrier is
        /// not appended again; the same text and scope with another kind adds
        /// a second record. Single-threaded seam only.
        ///
        /// @param mb        The LB.
        /// @param carrier   The carrier statement text.
        /// @param validity  Its scope.
        /// @param implText  The expanded implication text.
        /// @param implScope The expanded implication's scope.
        /// @param kind      Which rule pools the install reached.
        /// @see `CompactExpansionRec`, `removeCompactExpansion`.
inline void CompactRuleProcessor::appendCompactExpansionByIds(Memory& mb, int64_t key,
                                           int32_t textId, int32_t scopeId,
                                           RuleInstallKind kind) {
            char blob[Codec<CompactExpansionRec>::kBytes];
            std::memcpy(blob, &textId, 4);
            std::memcpy(blob + 4, &scopeId, 4);
            blob[8] = static_cast<char>(kind);
            int32_t id = mb.compactExpansions.lookup(key);
            if (id == 0) {
                id = mb.compactExpansions.inner().assignRun(key, nullptr, nullptr, 0);
            } else {
                ScratchArena& generalArena = workerGenScratch();
                const ArenaOffset mark = generalArena.cursor();
                bool present = false;
                for (int32_t j = 0; j < mb.compactExpansions.runLen(id) && !present; ++j) {
                    int32_t bl = 0;
                    const char* bp = mb.compactExpansions.peekRecordBytes(id, j, bl, generalArena);
                    present = (bl == Codec<CompactExpansionRec>::kBytes
                               && std::memcmp(bp, blob, Codec<CompactExpansionRec>::kBytes) == 0);
                }
                generalArena.popTo(mark);
                if (present) return;
            }
            mb.compactExpansions.inner().appendBlobToRun(id, blob,
                Codec<CompactExpansionRec>::kBytes);
            const int64_t ruleKey = packInt32Pair(textId, scopeId);
            const int32_t cid = mb.expansionCarrierCount.lookup(ruleKey);
            if (cid == 0) mb.expansionCarrierCount.insert(ruleKey, 1);
            else mb.expansionCarrierCount.setValueAt(cid, *mb.expansionCarrierCount.find(ruleKey) + 1);
        }

inline void CompactRuleProcessor::appendCompactExpansion(Memory& mb, StrSpan carrier, StrSpan validity,
                                           StrSpan implText, StrSpan implScope,
                                           RuleInstallKind kind) {
            const int64_t key = packStatementKey(mb.nameMap.encode(carrier),
                                                 mb.nameMap.encode(validity));
            const int32_t textId = mb.lbStateInterner.encode(implText);
            const int32_t scopeId = mb.lbStateInterner.encode(implScope);
            appendCompactExpansionByIds(mb, key, textId, scopeId, kind);
        }

/// @brief Remove every rule a carrier was expanded into — from every
        ///        pool that still holds it — and stage the carrier's index
        ///        entry for erasure.
        ///
        /// @details
        /// Walks the carrier's records: the persistent pools by install
        /// kind (all rules always, local for a local derivation — both
        /// asserted present), the transient pair (new local, mailed) only
        /// when the per-burst reset has not yet emptied them of the rule
        /// (`onlyIfPresent`); each
        /// `(text, scope)` pair leaves `expandedImplications` (the dump's
        /// source). An `Integration` record's rule leaves through the
        /// integration route instead — all rules and local, the new local
        /// pool if still present, justification `integration`; it has no
        /// `expandedImplications` pair
        /// (D-503). The carrier key is minted into @p removedCarriers;
        /// `finishCompactRemovals` erases the entries and finishes every
        /// rule index. The decoded text spans alias `lbStateInterner` cold
        /// bytes, which nothing on this path mints. Single-threaded seam only.
        ///
        /// @param mb              The LB.
        /// @param carrierKey      The carrier's packed statement key (asserted present).
        /// @param visited         The per-removal visited-entry set (caller-owned arena).
        /// @param removedCarriers The apply's staged carrier-key erasure set.
        /// @see `appendCompactExpansion`, `removeRuleFromHashMemory`,
        ///      `finishCompactRemovals`.
inline void CompactRuleProcessor::removeCompactExpansion(Memory& mb, int64_t carrierKey,
                                    ColdHashSet<BytesKeyStore>& visited,
                                    ColdHashSet<PodKeyStore<int64_t>>& removedCarriers) {
            const int32_t id = mb.compactExpansions.lookup(carrierKey);
            assert(id != 0 && "removeCompactExpansion: the carrier has no expansion");
            ScratchArena& generalArena = workerGenScratch();
            const int32_t recordCount = mb.compactExpansions.runLen(id);
            for (int32_t recordIndex = 0; recordIndex < recordCount; ++recordIndex) {
                const CompactExpansionRec rec = readCompactExpansionRecord(mb, id, recordIndex, generalArena);
                // A closed compact has no argument a class can change, so a
                // store arrival's carrier never leaves (D-663).
                assert(rec.kind != RuleInstallKind::StoreArrival
                    && "removeCompactExpansion: a store arrival's carrier is never removed");
                // The rule leaves only with its last carrier.
                const int64_t ruleKey = packInt32Pair(rec.implTextId, rec.scopeId);
                const int32_t cid = mb.expansionCarrierCount.lookup(ruleKey);
                assert(cid != 0 && *mb.expansionCarrierCount.find(ruleKey) > 0
                    && "removeCompactExpansion: a recorded expansion without a carrier count");
                const int32_t left = *mb.expansionCarrierCount.find(ruleKey) - 1;
                mb.expansionCarrierCount.setValueAt(cid, left);
                if (left > 0) continue;
                const StrSpan text = mb.lbStateInterner.decodeView(rec.implTextId);
                const StrSpan scope = mb.lbStateInterner.decodeView(rec.scopeId);
                if (isIntegrationInstallKind(rec.kind)) {
                    RT_SCOPE_HERE("RCE_REMOVE_INTEGRATION_RULE");
                    // The rule's goal leaves with the rule
                    // (D-777).
                    const bool goalErased = mb.lbMemory.integrationRuleGoals.erase(
                        packRuleOwner(mb.ruleInterner.lookup(text), mb.nameMap.lookup(scope)));
                    assert(goalErased && "removeCompactExpansion: an integration rule without its goal");
                    (void)goalErased;
                    // The integration route, replayed exactly as installed:
                    // a flat root rule takes its near-miss variants along.
                    const bool flat = rec.kind == RuleInstallKind::IntegrationFlat;
                    hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolAll, text, scope,
                        visited, /*onlyIfPresent=*/false, RuleJustification::integration, flat);
                    hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolLocal, text, scope,
                        visited, /*onlyIfPresent=*/false, RuleJustification::integration, flat);
                    hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolNewLocal, text,
                        scope, visited, /*onlyIfPresent=*/true, RuleJustification::integration, flat);
                    continue;
                }
                {
                    RT_SCOPE_HERE("RCE_REMOVE_RULES");
                    const RuleJustification route = RuleJustification::implication;
                    hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolAll, text, scope,
                                             visited, false, route, false);
                    if (installKindIsLocal(rec.kind)) {
                        hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolLocal, text,
                                                 scope, visited, false, route, false);
                        hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolNewLocal, text,
                                                 scope, visited, /*onlyIfPresent=*/true, route, false);
                    } else {
                        hashRuleInstaller.removeRuleFromHashMemory(mb, JoinRuleStore::kPoolMailed, text,
                                                 scope, visited, /*onlyIfPresent=*/true, route, false);
                    }
                }
                {
                    RT_SCOPE_HERE("RCE_EXPANDED_ERASE");
                    // Deferred inside an apply: one eraseIf at
                    // finishCompactRemovals instead of a full column slide plus
                    // index rebuild per rule. A pair an install revived meanwhile
                    // is erased for real here, so the final pass (which keeps
                    // revived pairs) leaves the column as the immediate sequence
                    // would.
                    DeferredExpandedErase* const deferred = mb.deferredExpandedErase;
                    if (deferred == nullptr || deferred->revived.lookup(ruleKey) != 0) {
                        mb.expandedImplications.erase(LbStatePairKey{ rec.implTextId, rec.scopeId });
                    } else {
                        deferred->pending.mint(ruleKey);
                    }
                }
            }
            removedCarriers.mint(carrierKey);
        }

/// @brief Finish an apply's compact removals: erase the removed
        ///        carriers' index entries in one pass and finish every
        ///        rule index (owner-less erasure).
        ///
        /// @param mb              The LB.
        /// @param removedCarriers The apply's staged carrier keys.
        /// @param gArena          Per-slot gen-scratch arena.
        /// @see `removeCompactExpansion`, `finishRuleRemovals`.
inline void CompactRuleProcessor::finishCompactRemovals(Memory& mb,
                                          const ColdHashSet<PodKeyStore<int64_t>>& removedCarriers,
                                          ScratchArena& gArena) {
            if (removedCarriers.count() > 0) {
                mb.compactExpansions.eraseBlobIf([&](int64_t k) {
                    return removedCarriers.lookup(k) != 0;
                });
            }
            // The apply's deferred expanded-pair erases: one compaction pass
            // over the column, keeping the pairs an install revived.
            if (DeferredExpandedErase* const deferred = mb.deferredExpandedErase;
                deferred != nullptr && deferred->pending.count() > 0) {
                RT_SCOPE_HERE("FINISH_EXPANDED_ERASE");
                const ColdHashSet<PodKeyStore<int64_t>>& pending = deferred->pending;
                const ColdHashSet<PodKeyStore<int64_t>>& revived = deferred->revived;
                mb.expandedImplications.eraseIf([&](const LbStatePairKey& k) {
                    const int64_t packed = packInt32Pair(k.high, k.low);
                    return pending.lookup(packed) != 0 && revived.lookup(packed) == 0;
                });
                deferred->pending.resetToFresh();
                deferred->revived.resetToFresh();
            }
            gl::HashRuleInstaller::finishRuleRemovals(mb, gArena);
        }

/// @brief The record kinds of the carrier `(text, validity)`.
        ///
        /// @details
        /// An absent carrier (an unminted name, no index entry) holds nothing.
        /// An integration carrier holds exactly one integration-kind record,
        /// `Integration` or `IntegrationFlat` (asserted): the compact is
        /// expanded as an integration rule once per scope; `integrationFlat`
        /// reports a root goal's flat variant
        /// (D-574). `localNoDemand` reports a statement record of kind
        /// `LocalNoDemand` (D-1111). Reads
        /// only: non-minting lookups, record peeks on the per-slot
        /// gen-scratch arena (rewound).
        ///
        /// @param mb         The LB.
        /// @param carrierKey The carrier's packed `(originalId, validityId)` key.
        /// @return The kinds; all `false` for an absent carrier.
        /// @see installIntegrationCompact, applyEquivalenceClassToCompactImplications,
        ///      expandCanonicalCompact.
inline CompactRuleProcessor::CarrierKinds CompactRuleProcessor::carrierKinds(Memory& mb, int64_t carrierKey) {
            CarrierKinds kinds;
            const int32_t id = mb.compactExpansions.lookup(carrierKey);
            if (id == 0) return kinds;
            ScratchArena& generalArena = workerGenScratch();
            const int32_t recordCount = mb.compactExpansions.runLen(id);
            for (int32_t recordIndex = 0; recordIndex < recordCount; ++recordIndex) {
                const CompactExpansionRec record = readCompactExpansionRecord(mb, id, recordIndex, generalArena);
                const RuleInstallKind kind = record.kind;
                if (!isIntegrationInstallKind(kind)) {
                    kinds.statement = true;
                    if (kind == RuleInstallKind::LocalNoDemand) kinds.localNoDemand = true;
                    continue;
                }
                assert(!kinds.integration && "carrierKinds: an integration carrier holds one integration record");
                kinds.integration = true;
                kinds.integrationFlat = kind == RuleInstallKind::IntegrationFlat;
            }
            return kinds;
        }

/// @brief `carrierKinds` of the carrier named by text and scope.
        ///
        /// @param mb       The LB.
        /// @param text     The compact text (`u_`-stripped).
        /// @param validity Its scope.
        /// @return The kinds; all `false` when either name is unminted.
        /// @see carrierKinds(Memory&, int64_t).
inline CompactRuleProcessor::CarrierKinds CompactRuleProcessor::carrierKinds(Memory& mb, StrSpan text, StrSpan validity) {
            const NameId oid = mb.nameMap.lookup(text);
            const NameId vid = mb.nameMap.lookup(validity);
            if (oid == 0 || vid == 0) return CarrierKinds{};
            return carrierKinds(mb, packStatementKey(oid, vid));
        }

/// @brief The original integration goal the rule of an integration carrier
        ///        serves (D-777).
        ///
        /// @details
        /// The carrier's one integration record names its rule text and scope
        /// (`lbStateInterner` ids); the rule owner is `packRuleOwner` of the
        /// text's `ruleInterner` id and the scope's NameMap id, and its entry
        /// in `LbMemory::integrationRuleGoals` holds the goal. Every
        /// integration rule records the goal of the instruction that installed
        /// it, so the entry is asserted present. Reads only: non-minting
        /// lookups, record peeks on the per-slot gen-scratch arena (rewound).
        ///
        /// @param mb         The LB.
        /// @param carrierKey The packed key of an integration carrier (one
        ///                   whose `carrierKinds` reports `integration`,
        ///                   asserted).
        /// @return The goal's `valueInterner` id, never 0.
        /// @see carrierKinds, installExpandedIntegrationCompact,
        ///      applyEquivalenceClassToCompactImplications.
inline int32_t CompactRuleProcessor::integrationCarrierGoal(Memory& mb, int64_t carrierKey) {
            const int32_t id = mb.compactExpansions.lookup(carrierKey);
            assert(id != 0 && "integrationCarrierGoal: the carrier has no expansion");
            ScratchArena& generalArena = workerGenScratch();
            const int32_t recordCount = mb.compactExpansions.runLen(id);
            for (int32_t recordIndex = 0; recordIndex < recordCount; ++recordIndex) {
                const CompactExpansionRec record = readCompactExpansionRecord(mb, id, recordIndex, generalArena);
                if (!isIntegrationInstallKind(record.kind)) continue;
                const int32_t ruleId = mb.ruleInterner.lookup(mb.lbStateInterner.decodeView(record.implTextId));
                const NameId vid = mb.nameMap.lookup(mb.lbStateInterner.decodeView(record.scopeId));
                assert(ruleId != 0 && vid != 0 && "integrationCarrierGoal: an installed rule has minted names");
                const int32_t* goal = mb.lbMemory.integrationRuleGoals.find(packRuleOwner(ruleId, vid));
                assert(goal != nullptr && *goal != 0
                    && "integrationCarrierGoal: an integration rule without its goal");
                return *goal;
            }
            assert(false && "integrationCarrierGoal: the carrier holds no integration record");
            return 0;
        }

/// @brief Install one filled integration compact at a scope: expand it,
        ///        install its rule through the integration route and record
        ///        the compact as the rule's carrier
        ///        (D-503).
        ///
        /// @details
        /// The compact is an entry of an entity's integration set whose owner
        /// tokens were filled with the instance's `u_`-prefixed arguments. It
        /// is expanded first (`IntegrationInstructionBuilder::
        /// expandIntegrationCompactScratch`, fresh witness names) and the
        /// expansion is returned through @p premises / @p head in every case.
        /// A compact already expanded at @p validity (its carrier entry
        /// exists) installs nothing. Otherwise,
        /// with history tracked, the compact (`u_`-stripped) takes the row
        /// @p tag citing @p deps and both forms of its rule take an
        /// `expansion` row citing the compact, each also on the mail-out;
        /// the rule is installed into the pool of all rules, the local and
        /// the new local pool with justification `integration`, and the
        /// carrier index
        /// records `(compact, validity) → (rule, validity)` with install kind
        /// `Integration`. The compact itself is never a statement and never
        /// mailed. A new rule records @p goal as the goal it serves
        /// (`LbMemory::integrationRuleGoals`,
        /// D-777). Single-threaded seam only.
        ///
        /// @param mb         The LB.
        /// @param compact    The filled compact in `u_`-prefixed form.
        /// @param validity   The install scope (span stable across the call).
        /// @param goal       The original integration goal of the instruction
        ///                   that installs the compact (non-empty, asserted);
        ///                   span stable across the call.
        /// @param tag        The compact's history tag.
        /// @param deps       The compact's history citations.
        /// @param depN       Their number.
        /// @param arena      String-tier scratch arena receiving the expansion.
        /// @param premises   Out: the expanded premises (`u_` form).
        /// @param premiseCap Capacity of @p premises.
        /// @param premiseN   Out: their number.
        /// @param head       Out: the expanded head (`u_` form).
        /// @param kind       `Integration` or `IntegrationFlat`, a root goal's
        ///                   flat variant whose install adds the near-miss
        ///                   demand variants and whose carrier record keeps the
        ///                   kind for its removal and its canonical
        ///                   re-installation
        ///                   (D-574).
        /// @return `true` when the rule was installed, `false` when the compact
        ///         was already expanded at @p validity.
        /// @invariant 0% heap.
        /// @see expandIntegrationCompactScratch, appendCompactExpansion,
        ///      removeCompactExpansion, expandCanonicalIntegrationCompact.
inline bool CompactRuleProcessor::installIntegrationCompact(Memory& mb, StrSpan compact, StrSpan validity, StrSpan goal,
                                       OriginTag tag, const OriginDep* deps, int32_t depN,
                                       ScratchArena& arena, StrSpan* premises, int32_t premiseCap,
                                       int32_t& premiseN, StrSpan& head, RuleInstallKind kind) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            const bool installed = installIntegrationCompactNoDrain(mb, compact, validity, goal, tag, deps, depN,
                arena, premises, premiseCap, premiseN, head, kind);
            statementMemory.drainWorkQueue(workQueue);
            return installed;
        }

/// @brief Tier-2 inner twin of @ref installIntegrationCompact that runs within the caller's active `LogicalBlockWorkQueue`.
        /// @details Expands @p compact into @p premises and @p head and delegates to `installExpandedIntegrationCompact` (`addToHashMemoryNoAdmissionUpdate`) without creating a top-level work queue.
        /// @param mb        The LB.
        /// @param compact   The filled compact in `u_`-prefixed form.
        /// @param validity  The install scope.
        /// @param goal      Original integration goal of the installing instruction.
        /// @param tag       Compact's history tag.
        /// @param deps      Compact's history citations.
        /// @param depN      Length of @p deps.
        /// @param arena     String-tier scratch arena.
        /// @param premises  Output array receiving expanded premises (`u_` form).
        /// @param premiseCap Capacity of @p premises.
        /// @param premiseN  Output number of expanded premises written.
        /// @param head      Output expanded head (`u_` form).
        /// @param kind      `Integration` or `IntegrationFlat`.
        /// @return `true` when the rule was installed, `false` when already expanded at @p validity.
        /// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
        /// @see installIntegrationCompact, installExpandedIntegrationCompact, StatementMemory::drainWorkQueue.
inline bool CompactRuleProcessor::installIntegrationCompactNoDrain(Memory& mb, StrSpan compact, StrSpan validity, StrSpan goal,
                                       OriginTag tag, const OriginDep* deps, int32_t depN,
                                       ScratchArena& arena, StrSpan* premises, int32_t premiseCap,
                                       int32_t& premiseN, StrSpan& head, RuleInstallKind kind) {
            premiseN = integrationBuilder.expandIntegrationCompactScratch(arena, compact, mb,
                premises, premiseCap, head);
            return installExpandedIntegrationCompact(mb, compact, validity, goal, tag, deps, depN, arena,
                premises, premiseN, head, kind);
        }

/// @brief The install half of `installIntegrationCompact`: install an
        ///        integration compact already expanded into @p premises /
        ///        @p head (D-503).
        ///
        /// @details
        /// For a caller whose history citation depends on the expansion (a
        /// disjunct rule cites its expanded head). A compact already expanded
        /// at @p validity installs nothing; otherwise the history rows, the
        /// three integration installs
        /// and the carrier record follow, exactly as `installIntegrationCompact`
        /// documents.
        ///
        /// @param mb        The LB.
        /// @param compact   The filled compact in `u_`-prefixed form.
        /// @param validity  The install scope (span stable across the call).
        /// @param goal      The original integration goal of the installing
        ///                  instruction, as for `installIntegrationCompact`.
        /// @param tag       The compact's history tag.
        /// @param deps      The compact's history citations.
        /// @param depN      Their number.
        /// @param arena     String-tier scratch arena.
        /// @param premises  The expanded premises (`u_` form).
        /// @param premiseN  Their number.
        /// @param head      The expanded head (`u_` form).
        /// @param kind      `Integration` or `IntegrationFlat` (asserted one of
        ///                  the two), as for `installIntegrationCompact`.
        /// @return `true` when the rule was installed, `false` when the compact
        ///         was already expanded at @p validity.
        /// @invariant 0% heap.
        /// @see installIntegrationCompact.
inline bool CompactRuleProcessor::installExpandedIntegrationCompact(Memory& mb, StrSpan compact, StrSpan validity, StrSpan goal,
                                       OriginTag tag, const OriginDep* deps, int32_t depN,
                                       ScratchArena& arena, const StrSpan* premises, int32_t premiseN,
                                       StrSpan head, RuleInstallKind kind) {
            assert(isIntegrationInstallKind(kind)
                && "installExpandedIntegrationCompact: an integration compact installs as an integration kind");
            assert(goal.len > 0
                && "installExpandedIntegrationCompact: every integration rule serves an original goal");
            const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(arena, compact);
            if (carrierKinds(mb, StrSpan(clean), validity).integration) return false;
            ScratchString historyS;
            ScratchString hashS;
            integrationBuilder.buildIntegrationInstructionScratch(arena, premises, premiseN, head, historyS, hashS);
            if (parameters.trackHistory) {
                const int originCap = originHistoryCapacity();
                recordOriginAndMailOut(mb, StrSpan(clean), validity, tag, deps, depN, originCap);
                const OriginDep ruleDeps[1] = { { StrSpan(clean), validity } };
                recordOriginAndMailOut(mb, StrSpan(historyS), validity, OriginTag::expansion, ruleDeps, 1, originCap);
                recordOriginAndMailOut(mb, StrSpan(hashS), validity, OriginTag::expansion, ruleDeps, 1, originCap);
            }
            StrSpan unchangeables[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            const int32_t unchangeableN = integrationBuilder.collectUnchangeables(head, premises, premiseN,
                unchangeables, ExecutionParameters::MAX_ADMISSION_REM_ARGS);
            // One build for the three local pools
            // (D-653).
            hashRuleInstaller.addToHashMemoryNoAdmissionUpdate(premises, premiseN,
                head,
                unchangeables, unchangeableN,
                mb,
                JoinRuleStore::kPoolAll | JoinRuleStore::kPoolLocal | JoinRuleStore::kPoolNewLocal,
                nullptr, 0,
                StrSpan(hashS),
                0,
                StrSpan("integration", 11),
                StrSpan(historyS),
                validity, RuleIndexOp{},
                kind == RuleInstallKind::IntegrationFlat);
            appendCompactExpansion(mb, StrSpan(clean), validity, StrSpan(hashS), validity, kind);
            // The rule serves the original goal of the instruction that
            // installed it; a rule two carriers expand to keeps its first
            // installer's goal (D-777).
            const NameId installVid = mb.nameMap.lookup(validity);
            assert(installVid != 0 && "installExpandedIntegrationCompact: the install scope is a minted name");
            const RuleOwner ruleOwner = packRuleOwner(mb.ruleInterner.encode(StrSpan(hashS)), installVid);
            if (!mb.lbMemory.integrationRuleGoals.contains(ruleOwner))
                mb.lbMemory.integrationRuleGoals.insert(ruleOwner, mb.valueInterner.encode(goal));
            return true;
        }

/// @brief The `equality1` citations of a canonical compact K*: the
        ///        carrier K at its scope, then every fired pair as
        ///        `(=[from,to])` cited where its own origin row lives.
        ///
        /// @details
        /// The class scope first, else the nearest ancestor holding the
        /// equality's row (asserted found) — the citation walk of the
        /// `applyEquivalenceClass` commit. The equality texts and copied
        /// scope names ride @p strArena.
        ///
        /// @param mb       The LB.
        /// @param carrier  The non-canonical compact K.
        /// @param validity Its scope.
        /// @param pairs    The fired pairs.
        /// @param pairN    Their number (at most `MAX_ARITY`).
        /// @param strArena String-tier scratch arena.
        /// @param deps     Out: at least `1 + MAX_ARITY` entries.
        /// @return The number of citations written.
        /// @see expandCanonicalCompact, expandCanonicalIntegrationCompact.
inline int32_t CompactRuleProcessor::canonicalEqualityDeps(Memory& mb, StrSpan carrier, StrSpan validity,
                                      const CompactCanonPair* pairs, int32_t pairN,
                                      ScratchArena& strArena, OriginDep* deps) {
            assert(pairN <= ExecutionParameters::MAX_ARITY);
            int32_t depN = 0;
            deps[depN++] = OriginDep{ carrier, validity };
            for (int32_t p = 0; p < pairN; ++p) {
                const StrSpan from = mb.nameMap.decodeView(pairs[p].fromId);
                const StrSpan to = mb.nameMap.decodeView(pairs[p].toId);
                const int32_t eqLen = 3 + from.len + 1 + to.len + 2;
                char* eq = strArena.allocBytes(eqLen);
                int32_t at = 0;
                std::memcpy(eq + at, "(=[", 3); at += 3;
                std::memcpy(eq + at, from.ptr, static_cast<std::size_t>(from.len)); at += from.len;
                eq[at++] = ',';
                std::memcpy(eq + at, to.ptr, static_cast<std::size_t>(to.len)); at += to.len;
                eq[at++] = ']'; eq[at++] = ')';
                const StrSpan equality(eq, eqLen);
                const ScratchString classScope = copyNameToScratch(mb.nameMap, pairs[p].classVid, strArena);
                const auto originRowAt = [&](StrSpan scope) {
                    int64_t pk = 0;
                    if (!lookupOriginKey(mb.originInterner, equality, scope, pk)) return false;
                    const int32_t oid = mb.exprOriginMap.lookup(pk);
                    return oid != 0 && mb.exprOriginMap.runLen(oid) > 0;
                };
                StrSpan citeScope = StrSpan(classScope);
                bool citeFound = originRowAt(citeScope);
                if (!citeFound) {
                    StrSpan classAncestors[ExecutionParameters::MAX_SCOPE_DEPTH];
                    const int32_t classAncestorCount = mb.nameMap.strictAncestorSpans(
                        StrSpan(classScope), classAncestors,
                        ExecutionParameters::MAX_SCOPE_DEPTH);
                    for (int32_t ai = classAncestorCount - 1; ai >= 0 && !citeFound; --ai) {
                        if (originRowAt(classAncestors[ai])) {
                            citeFound = true;
                            const ScratchString c = ScratchString::copyFrom(
                                strArena, classAncestors[ai].ptr, classAncestors[ai].len);
                            citeScope = StrSpan(c);
                        }
                    }
                }
                assert(citeFound
                    && "canonicalEqualityDeps: justifying equality has no origin row at the class scope or any of its ancestors");
                deps[depN++] = OriginDep{ equality, citeScope };
            }
            return depN;
        }

/// @brief Re-form an integration rule after a class merge: install the
        ///        canonical form K* of its carrier K
        ///        (D-503).
        ///
        /// @details
        /// The integration twin of `expandCanonicalCompact`, with no statement
        /// registration. Nothing happens when K* is already expanded at @p
        /// validity. Otherwise K* (`u_`-prefixed) goes through
        /// `installIntegrationCompact` with the history row `K* ← equality1 ← K + (=[from,to])…`
        /// (`canonicalEqualityDeps`); its rule takes `expansion ← K*`.
        ///
        /// @param mb       The LB.
        /// @param kstar    The canonical form (`u_`-stripped, caller-stable).
        /// @param carrier  The non-canonical compact K.
        /// @param validity The scope.
        /// @param pairs    The fired pairs.
        /// @param pairN    Their number.
        /// @param kind     K's install kind, `Integration` or `IntegrationFlat`:
        ///                 K* is installed with the same kind
        ///                 (D-574).
        /// @param goal     The goal K's rule served: K*'s rule serves it too
        ///                 (D-777); caller-stable.
        /// @see installCanonicalCompacts, installIntegrationCompact.
inline void CompactRuleProcessor::expandCanonicalIntegrationCompact(Memory& mb, StrSpan kstar, StrSpan carrier,
                                               StrSpan validity,
                                               const CompactCanonPair* pairs, int32_t pairN,
                                               RuleInstallKind kind, StrSpan goal) {
            if (carrierKinds(mb, kstar, validity).integration) return;
            ScratchArena& strArena = workerStringScratch();
            ScratchScope strScope(strArena);
            OriginDep deps[1 + ExecutionParameters::MAX_ARITY];
            // The dependencies cite the history rows of the fired pairs; a
            // block proving without history has none and writes no row.
            const int32_t depN = parameters.trackHistory
                ? canonicalEqualityDeps(mb, carrier, validity, pairs, pairN, strArena, deps) : 0;
            const ScratchString kstarU = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strArena, kstar);
            StrSpan premises[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t premiseN = 0;
            StrSpan head;
            const bool installed = installIntegrationCompact(mb, StrSpan(kstarU), validity, goal, OriginTag::equality1,
                deps, depN, strArena, premises, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head,
                kind);
            assert(installed && "expandCanonicalIntegrationCompact: K* is not expanded here, yet nothing was installed");
            (void)installed;
        }





/// @brief The canonical form of a compact at a scope — every argument
        ///        replaced by the canonical representative of the class that
        ///        holds it in the maintained complete view at @p validity.
        ///
        /// @details
        /// The maintained canonical bucket includes the target's own classes
        /// and every visible ancestor class, with overlaps already consolidated.
        /// `chooseCanonicalId` selects at the target scope: normal > `int_` >
        /// `it_`, lex-min in the tier, weak target-scope members skipped (a
        /// class with no strong member maps
        /// nothing). The rewrite is `replaceKeysScratch` over the fired
        /// pairs (token-boundary, order-free); the pairs are returned for
        /// the `equality1` citation, and every fired pair's admission levels
        /// (D-280, `forEachLevel(packEqPairKey(from, to))`) are unioned into
        /// @p levelRun. Reads only: non-minting NameMap lookups, class-blob
        /// peeks, the weak-variable set. Zero heap; the peeks and the rewritten
        /// text ride the two scratch arenas the caller frames.
        ///
        /// @param mb        The LB.
        /// @param text      The compact text.
        /// @param validity  Its scope.
        /// @param strArena  String-tier scratch for the rewritten text.
        /// @param gArena    Gen-scratch for the class-blob peeks.
        /// @param kstarOut  Out: the rewritten text (only when `true` is returned).
        /// @param pairs     Out: the fired pairs (`MAX_ARITY` cap).
        /// @param pairN     Out: their number.
        /// @param levelRun  In/out: ascending-unique level run the pairs' levels join.
        /// @param levelN    In/out: its length.
        /// @param levelCap  Its capacity.
        /// @return `true` when the text changed (the compact is not canonical).
        /// @see `chooseCanonicalId`, `installExpandedImplication`,
        ///      `applyEquivalenceClassToCompactImplications`.
inline bool CompactRuleProcessor::canonicalizeCompact(Memory& mb, StrSpan text, StrSpan validity,
                                 ScratchArena& strArena, ScratchArena& gArena,
                                 ScratchString& kstarOut,
                                 CompactCanonPair* pairs, int32_t& pairN,
                                 int* levelRun, int32_t& levelN, int32_t levelCap) {
            pairN = 0;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
            if (argN == 0) return false;
            const NameId validityIdentifier = mb.nameMap.lookup(validity);
            if (validityIdentifier == 0) return false;
            const int32_t classBucket = mb.canonicalEquivalenceClassesMap.lookup(validityIdentifier);
            if (classBucket == 0) return false;
            const int32_t classCount = mb.canonicalEquivalenceClassesMap.runLen(classBucket);
            if (classCount == 0) return false;
            const ArenaOffset mark = gArena.cursor();
            StrReplacement subst[ExecutionParameters::MAX_ARITY];
            int32_t substN = 0;
            for (int32_t a = 0; a < argN; ++a) {
                const NameId id = mb.nameMap.lookup(args[a]);
                if (id == 0) continue;                       // not a name: never a member
                bool seen = false;
                for (int32_t p = 0; p < pairN && !seen; ++p) seen = (pairs[p].fromId == id);
                if (seen) continue;                          // a repeated argument
                // The complete target-scope class holding the argument.
                const char* bestClassBytes = nullptr;
                int32_t bestClassLength = 0;
                for (int32_t classIndex = 0; classIndex < classCount; ++classIndex) {
                    int32_t recordLength = 0;
                    const char* recordBytes = mb.canonicalEquivalenceClassesMap.peekRecordBytes(
                        classBucket, classIndex, recordLength, gArena);
                    const EquivalenceClassView candidateClass{ recordBytes, recordLength };
                    if (!classHasMember(candidateClass, id)) continue;
                    bestClassBytes = recordBytes;
                    bestClassLength = recordLength;
                    break;                                   // one class per scope holds it
                }
                if (bestClassBytes == nullptr) continue;
                const EquivalenceClassView cls{ bestClassBytes, bestClassLength };
                const NameId canon = canonicalizer.chooseCanonicalId(cls, mb, validity);
                if (canon == 0 || canon == id) continue;
                assert(pairN < ExecutionParameters::MAX_ARITY
                    && "canonicalizeCompact: fired pairs exceed MAX_ARITY");
                pairs[pairN] = CompactCanonPair{ id, canon, validityIdentifier };
                ++pairN;
                subst[substN].key = args[a];
                subst[substN].value = mb.nameMap.decodeView(canon);
                ++substN;
                cls.forEachLevel(packEqPairKey(id, canon), [&](int lv) {
                    levelN = insertLevelSorted(levelRun, levelN, lv, levelCap);
                });
            }
            if (pairN == 0) {
                gArena.popTo(mark);
                return false;
            }
            kstarOut = replaceKeysScratch(strArena, text, subst, substN);
            gArena.popTo(mark);
            assert(!equalSpans(StrSpan(kstarOut), text)
                && "canonicalizeCompact: fired pairs left the text unchanged");
            return true;
        }

/// @brief Whether a compact's rules are installed here — the carrier
        ///        index has an entry for `(text, validity)`.
        ///
        /// @param mb       The LB.
        /// @param text     The compact text.
        /// @param validity Its scope.
        /// @return `true` when the carrier has recorded expansions at this LB.
inline bool CompactRuleProcessor::compactExpandedHere(const Memory& mb, StrSpan text, StrSpan validity) {
            const NameId oid = mb.nameMap.lookup(text);
            const NameId vid = mb.nameMap.lookup(validity);
            if (oid == 0 || vid == 0) return false;
            return mb.compactExpansions.lookup(packStatementKey(oid, vid)) != 0;
        }

/// @brief Non-promoting worker for canonical compact expansion deferring finished int-scope groups into @p pendingGroups.
/// @details Executes the full iterative `ExpandFrame` expansion and registration loop of `expandCanonicalCompact`, routing both compact-product and canonical-carrier deposits through `StatementMemory::addStatementNoPromote` so `StatementMemory::promoteIntScopeNoRecurse` can invoke it without closing Component A's recursion cycle.
/// @param mb              The LB.
/// @param kstar           The canonical form (caller-stable text).
/// @param carrier         The non-canonical compact K it came from.
/// @param validity        The scope (K's, K*'s and the rules').
/// @param pairs           The fired pairs.
/// @param pairN           Their number.
/// @param levelRun        The level run for K* and its rules.
/// @param levelN          Its length.
/// @param status          The deposit status (decides local / external).
/// @param iteration       The deposit iteration.
/// @param negatedHeadsAskNothing Whether the rules with a negated head are
///                        installed without admission demand; every frame,
///                        a nested non-canonical sub-compact's included,
///                        carries it (D-1111).
/// @param pendingGroups   FIFO queue receiving any finished integration-scope goal groups.
/// @param carrierValidity Optional scope of @p carrier when projected from a strict ancestor.
/// @return Void.
/// @invariant Zero heap allocation; never calls `promoteIntScope*` or `drainPendingIntScopeGroups`.
/// @see expandCanonicalCompact, StatementMemory::addStatementNoPromote, StatementMemory::drainPendingIntScopeGroups.
inline void CompactRuleProcessor::expandCanonicalCompactNoPromote(Memory& mb, StrSpan kstar, StrSpan carrier,
                                    StrSpan validity,
                                    const CompactCanonPair* pairs, int32_t pairN,
                                    const int* levelRun, int32_t levelN,
                                    int status, int iteration,
                                    bool negatedHeadsAskNothing,
                                    PendingIntGroupQueue& pendingGroups,
                                    StrSpan carrierValidity) {
            ScratchArena& strArena = workerStringScratch();
            ScratchArena& gArena = workerGenScratch();

            struct ImpItem {
                StrSpan impStr;
                StrSpan impValidity;
                StrSpan impCarrier;
            };
            struct ExpandFrame {
                StrSpan kstar;
                StrSpan carrier;
                StrSpan validity;
                CompactCanonPair pairs[ExecutionParameters::MAX_ARITY]{};
                int32_t pairN = 0;
                int levelRun[256]{};
                int32_t levelN = 0;
                int status = 0;
                int iteration = 0;
                bool negatedHeadsAskNothing = false;
                StrSpan carrierValidity;

                LbArena::Mark strMark{};
                LbArena::Mark gMark{};
                bool hasMarks = false;
                bool local = false;
                OriginDep deps[1 + ExecutionParameters::MAX_ARITY]{};
                int32_t depN = 0;
                std::optional<DisintProducts> out;
                DirtyState impDirty = DirtyState::Clean;
                std::optional<PagedVector<ImpItem>> impItems;
                int32_t impIdx = 0;
                LbArena::Mark itemStrMark{};
                bool hasItemStrMark = false;
            };
            static_assert(alignof(ExpandFrame) <= 16, "ExpandFrame alignment exceeds LbArena::alloc cap");

            constexpr int32_t kMaxExpandDepth = 64;
            ExpandFrame* frames[kMaxExpandDepth]{};
            LbArena::Mark frameGenMarks[kMaxExpandDepth]{};
            int32_t sp = -1;

            struct ExpandStackGuard {
                ExpandFrame** frames;
                LbArena::Mark* frameGenMarks;
                int32_t& sp;
                ScratchArena& strArena;
                ScratchArena& gArena;
                /// @brief Release, destroy, and pop the top canonical-expansion stack frame.
                ///
                /// @details Rewinds any active per-item string mark, clears temporary item and
                ///          output vectors, rewinds frame arena marks, invokes `~ExpandFrame`,
                ///          restores `frameGenMarks[sp]`, and decrements `sp`.
                ///
                /// @return Nothing.
                /// @invariant Asserts `sp >= 0`; zero heap allocations.
                GL_FORCEINLINE void popTop() {
                    assert(sp >= 0);
                    ExpandFrame* currentFrame = frames[sp];
                    if (currentFrame->hasItemStrMark) {
                        strArena.rewind(currentFrame->itemStrMark);
                        currentFrame->hasItemStrMark = false;
                    }
                    currentFrame->impItems.reset();
                    currentFrame->out.reset();
                    if (currentFrame->hasMarks) {
                        strArena.rewind(currentFrame->strMark);
                        gArena.rewind(currentFrame->gMark);
                        currentFrame->hasMarks = false;
                    }
                    currentFrame->~ExpandFrame();
                    gArena.rewind(frameGenMarks[sp]);
                    --sp;
                }
                ~ExpandStackGuard() {
                    while (sp >= 0) popTop();
                }
            } guard{ frames, frameGenMarks, sp, strArena, gArena };

            const auto tryPushExpandFrame = [&](StrSpan fKstar, StrSpan fCarrier, StrSpan fValidity,
                                                const CompactCanonPair* fPairs, int32_t fPairN,
                                                const int* fLevelRun, int32_t fLevelN,
                                                int fStatus, int fIteration, bool fNegatedHeadsAskNothing,
                                                StrSpan fCarrierValidity) -> bool {
                if (carrierKinds(mb, fKstar, fValidity).statement) return false;
                const NameId kstarId = mb.nameMap.encode(fKstar);
                const NameId vid = mb.nameMap.encode(fValidity);
                if (mb.phase3IgnoresScope(vid)) return false;
                if (gl::StatementKnowledge::ancestorKnown(mb, kstarId, vid, /*includeSelf=*/false)) return false;

                assert(sp + 1 < kMaxExpandDepth
                    && "expandCanonicalCompact: canonical expansion nesting exceeds cap");
                assert(fPairN <= ExecutionParameters::MAX_ARITY);
                assert(fLevelN <= 256);

                const int32_t nextIdx = sp + 1;
                frameGenMarks[nextIdx] = gArena.mark();
                void* raw = gArena.resolve(gArena.alloc(
                    static_cast<int32_t>(sizeof(ExpandFrame)), static_cast<int32_t>(alignof(ExpandFrame))));
                ExpandFrame* nf = new (raw) ExpandFrame();
                nf->kstar = fKstar;
                nf->carrier = fCarrier;
                nf->validity = fValidity;
                for (int32_t p = 0; p < fPairN; ++p) nf->pairs[p] = fPairs[p];
                nf->pairN = fPairN;
                for (int32_t l = 0; l < fLevelN; ++l) nf->levelRun[l] = fLevelRun[l];
                nf->levelN = fLevelN;
                nf->status = fStatus;
                nf->iteration = fIteration;
                nf->negatedHeadsAskNothing = fNegatedHeadsAskNothing;
                nf->carrierValidity = fCarrierValidity;
                nf->strMark = strArena.mark();
                nf->gMark = gArena.mark();
                nf->hasMarks = true;
                nf->local = (fStatus == 0 || fStatus == 1 || fStatus == 5);
                frames[nextIdx] = nf;
                sp = nextIdx;

                {
                    RT_SCOPE_HERE("CANON_EXPAND_DEPS");
                    const StrSpan citeCarrierValidity = fCarrierValidity.empty() ? fValidity : fCarrierValidity;
                    if (parameters.trackHistory) {
                        nf->depN = canonicalEqualityDeps(mb, fCarrier, citeCarrierValidity,
                            nf->pairs, nf->pairN, strArena, nf->deps);
                    }
                }

                nf->out.emplace(&gArena);
                bool full = false;
                {
                    RT_SCOPE_HERE("CANON_EXPAND_DISINT");
                    full = disintegrationProcessor.disintegrateExpr2NoDrain(nf->kstar, mb, nf->iteration, nf->status == 0,
                        nf->validity, *nf->out, /*trackHistoryLocal=*/true,
                        /*allowOrDisintegration=*/false, nf->levelRun, nf->levelN,
                        /*allowOrProbe=*/false);
                }
                assert(full && "expandCanonicalCompact: a compact did not fully disintegrate");
                assert(nf->out->hypothesisDemands.count() == 0
                    && "expandCanonicalCompact: a compact's disintegration opened an induction scope");

                nf->out->statements.forEachSorted([&](StrSpan product, StrSpan scope) {
                    if (equalSpans(product, nf->kstar) && equalSpans(scope, nf->validity)) return;
                    assert(gl::CompactExpressionSyntax::isCompactImplicationSpan(product)
                        && equalSpans(scope, nf->validity));
                    DirtyState productDirty = DirtyState::Clean;
                    PagedVector<IntEncodedExpr> added(&gArena, &productDirty);
                    statementMemory.addStatementNoPromote(product, mb, nf->local, nf->levelRun, nf->levelN,
                        TransientOrigin{}, scope, added, pendingGroups);
                });

                nf->impItems.emplace(&gArena, &nf->impDirty);
                nf->out->implications.forEachSortedWithSource(
                    [&](StrSpan impStr, StrSpan impValidity, StrSpan impCarrier) {
                        nf->impItems->push_back(ImpItem{ impStr, impValidity, impCarrier });
                    });
                return true;
            };

            tryPushExpandFrame(kstar, carrier, validity, pairs, pairN, levelRun, levelN,
                status, iteration, negatedHeadsAskNothing, carrierValidity);

            while (sp >= 0) {
                ExpandFrame& f = *frames[sp];
                if (f.hasItemStrMark) {
                    strArena.rewind(f.itemStrMark);
                    f.hasItemStrMark = false;
                }
                bool descended = false;
                while (f.impIdx < f.impItems->size()) {
                    const ImpItem item = (*f.impItems)[f.impIdx++];
                    assert(item.impCarrier.len > 0
                        && "installExpandedImplication: an implication without its carrier statement");
                    if (!parameters.skip_eq_classes && carrierHasArguments(item.impCarrier)
                        && gl::CompactExpressionSyntax::isCompactImplicationSpan(item.impCarrier)) {
                        RT_SCOPE_HERE("INSTALL_CANON_GATE");
                        f.itemStrMark = strArena.mark();
                        f.hasItemStrMark = true;
                        ScratchString childKstar;
                        CompactCanonPair childPairs[ExecutionParameters::MAX_ARITY];
                        int32_t childPairN = 0;
                        int childLevelRun[256];
                        int32_t childLevelN = 0;
                        for (int32_t li = 0; li < f.levelN; ++li)
                            childLevelN = insertLevelSorted(childLevelRun, childLevelN, f.levelRun[li], 256);
                        if (canonicalizeCompact(mb, item.impCarrier, item.impValidity, strArena, gArena,
                                                childKstar, childPairs, childPairN, childLevelRun, childLevelN, 256)) {
                            if (tryPushExpandFrame(StrSpan(childKstar), item.impCarrier, item.impValidity,
                                    childPairs, childPairN, childLevelRun, childLevelN,
                                    f.status, f.iteration, f.negatedHeadsAskNothing, StrSpan())) {
                                descended = true;
                                break;
                            }
                            strArena.rewind(f.itemStrMark);
                            f.hasItemStrMark = false;
                            continue;
                        }
                        strArena.rewind(f.itemStrMark);
                        f.hasItemStrMark = false;
                    }
                    RT_SCOPE_HERE("CANON_EXPAND_INSTALLS");
                    this->installExpandedImplicationDirect(mb, item.impStr, item.impValidity, item.impCarrier,
                        f.status, f.iteration, f.levelRun, f.levelN, f.kstar, f.validity,
                        f.negatedHeadsAskNothing);
                }
                if (descended) continue;

                if (f.pairN == 0) {
                    assert(f.carrierValidity.empty() || equalSpans(f.carrierValidity, f.validity));
                    assert(equalSpans(f.kstar, f.carrier)
                        && "expandCanonicalCompact: no fired pair but a rewritten text");
                    guard.popTop();
                    continue;
                }
                RT_SCOPE_HERE("CANON_EXPAND_REGISTER");
                if (lookupStatementFlags(mb.intKnownStatements, mb.nameMap, f.kstar, f.validity) == nullptr) {
                    const TransientOrigin origin{ true, OriginTag::equality1, f.deps, f.depN };
                    DirtyState nsDirty = DirtyState::Clean;
                    PagedVector<IntEncodedExpr> newStatements(&gArena, &nsDirty);
                    statementMemory.addStatementNoPromote(f.kstar, mb, f.local, f.levelRun, f.levelN, origin, f.validity,
                                       newStatements, pendingGroups);
                } else if (parameters.trackHistory) {
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner, f.kstar, f.validity,
                        OriginTag::equality1, f.deps, f.depN, originHistoryCapacity());
                }
                guard.popTop();
            }
        }

/// @brief Expand the canonical form K* of a non-canonical compact K
        ///        into hash memory and register it — the "only canonical
        ///        enters hash memory" step both sites share.
        ///
        /// @details
        /// Nothing happens when K* is already expanded here or known at a
        /// strict ancestor (its rules are visible from there). Otherwise K*
        /// is disintegrated (`disintegrateExpr2`, the compact's own
        /// expansion — `trackExpansionHistory` records `rule ← expansion ←
        /// K*`); non-canonical sub-compacts are pushed onto the iterative work
        /// stack, every canonical implication is installed through
        /// `installExpandedImplicationDirect`, and K* is registered as a statement at @p
        /// validity with the `equality1` history row `K* ← K + (=[from,to])…`
        /// (each equality cited at the scope where its own origin row lives
        /// — the class scope or the nearest ancestor holding it) and the
        /// level run @p levelRun (the deposit's levels ∪ the fired pairs'
        /// levels, D-280); a K* already known at this scope keeps its row and
        /// gains the history row only. Zero heap; the disintegration products
        /// ride the per-slot gen-scratch arena.
        ///
        /// @param mb        The LB.
        /// @param kstar     The canonical form (caller-stable text).
        /// @param carrier   The non-canonical compact K it came from.
        /// @param validity  The scope (K's, K*'s and the rules').
        /// @param pairs     The fired pairs.
        /// @param pairN     Their number.
        /// @param levelRun        The level run for K* and its rules.
        /// @param levelN          Its length.
        /// @param status          The deposit status (decides local / external).
        /// @param iteration       The deposit iteration.
        /// @param negatedHeadsAskNothing Whether the rules with a negated head
        ///                        are installed without admission demand: the
        ///                        door's decision for a derived negated deposit,
        ///                        or a carrier record of kind `LocalNoDemand`
        ///                        (D-1111).
        /// @param carrierValidity Optional scope of @p carrier when projected from
        ///                        a strict ancestor; defaults to @p validity.
        /// @return Void.
        /// @see `canonicalizeCompact`, `installExpandedImplication`.
inline void CompactRuleProcessor::expandCanonicalCompact(Memory& mb, StrSpan kstar, StrSpan carrier,
                                    StrSpan validity,
                                    const CompactCanonPair* pairs, int32_t pairN,
                                    const int* levelRun, int32_t levelN,
                                    int status, int iteration,
                                    bool negatedHeadsAskNothing,
                                    StrSpan carrierValidity) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            expandCanonicalCompactNoDrain(mb, kstar, carrier, validity, pairs, pairN, levelRun, levelN,
                status, iteration, negatedHeadsAskNothing, carrierValidity);
            statementMemory.drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref expandCanonicalCompact that promotes finished int scopes while sharing the active `LogicalBlockWorkQueue`.
        /// @details Calls `expandCanonicalCompactNoPromote` and drains finished int-scope groups via `StatementMemory::drainPendingIntScopeGroups` without allocating a top-level work queue.
        /// @param mb              The LB.
        /// @param kstar           The canonical form (caller-stable text).
        /// @param carrier         The non-canonical compact K it came from.
        /// @param validity        The scope (K's, K*'s and the rules').
        /// @param pairs           The fired pairs.
        /// @param pairN           Their number.
        /// @param levelRun        The level run for K* and its rules.
        /// @param levelN          Its length.
        /// @param status          The deposit status (decides local / external).
        /// @param iteration       The deposit iteration.
        /// @param negatedHeadsAskNothing Whether the rules with a negated head
        ///                        are installed without admission demand
        ///                        (D-1111).
        /// @param carrierValidity Optional scope of @p carrier when projected from a strict ancestor.
        /// @return Void.
        /// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
        /// @see expandCanonicalCompact, expandCanonicalCompactNoPromote, StatementMemory::drainWorkQueue.
inline void CompactRuleProcessor::expandCanonicalCompactNoDrain(Memory& mb, StrSpan kstar, StrSpan carrier,
                                    StrSpan validity,
                                    const CompactCanonPair* pairs, int32_t pairN,
                                    const int* levelRun, int32_t levelN,
                                    int status, int iteration,
                                    bool negatedHeadsAskNothing,
                                    StrSpan carrierValidity) {
            PendingIntGroupQueue pendingGroups;
            expandCanonicalCompactNoPromote(mb, kstar, carrier, validity, pairs, pairN, levelRun, levelN,
                status, iteration, negatedHeadsAskNothing, pendingGroups, carrierValidity);
            if (!pendingGroups.empty()) {
                ScratchArena& gArena = workerGenScratch();
                ScratchScope gScope(gArena);
                DirtyState dirty = DirtyState::Clean;
                PagedVector<IntEncodedExpr> promotedStatements(&gArena, &dirty);
                statementMemory.drainPendingIntScopeGroups(mb, pendingGroups, promotedStatements, nullptr);
            }
        }

/// @brief The class-side reconcile of the canonical gate — the
        ///        `applyEquiClasses` hook over the registered compact
        ///        implications: a compact that a class made non-canonical
        ///        loses its rules and its canonical form is expanded; a
        ///        registered canonical compact without rules is expanded.
        ///
        /// @details
        /// Mirrors the rejected-map hooks' walk (D-307): the per-apply
        /// snapshot @p buckets is built at the first use from the compact
        /// rows of `intEncodedStatements` (`isCompactImplicationSpan`, keys in
        /// @p compactKeys) with `(validity, argument) → keys` postings decoded
        /// through the NameMap; the candidates are the compacts at the class
        /// validity OR a strict descendant of it (a class is visible below its
        /// scope) that name a non-canonical member. Per candidate: a carrier
        /// already removed in this apply is skipped; one whose text is
        /// unchanged under the class and whose rules are installed is done;
        /// otherwise the full canonical form under every visible class
        /// (`canonicalizeCompact`) decides — changed: its rules leave
        /// (`removeCompactExpansion`, staged) and its logical carrier key queues
        /// for replacement — an integration carrier in
        /// @p pendingIntegrationCompacts (D-503),
        /// any other in @p pendingCompacts. Unchanged but unexpanded carriers queue as well.
        /// The caller finishes all obsolete removals with `finishCompactRemovals`
        /// before `installCanonicalCompacts` exposes replacements. One batched
        /// compaction covers the complete consumer pass.
        /// The decoded candidate text is copied to the string arena before the
        /// reconcile mints the NameMap (I-3). Gated on `!skip_eq_classes` by
        /// the caller.
        ///
        /// @tparam ClassT `EquivalenceClass` or `EquivalenceClassView`.
        /// @param clss            The class (delta or registry).
        /// @param memoryBlock     The LB.
        /// @param validityName    The class scope.
        /// @param buckets         The per-apply compact index (built here on first use).
        /// @param compactKeys     The per-apply snapshot of compact statement keys.
        /// @param visited         The per-removal visited-entry set.
        /// @param removedCarriers The apply's staged carrier keys.
        /// @param pendingCompacts Logical carrier keys to install after obsolete removals finish.
        /// @param pendingNoDemandCompacts The keys of @p pendingCompacts whose
        ///        records held a `LocalNoDemand` record, read before the
        ///        removal (D-1111).
        /// @param pendingIntegrationCompacts Integration carrier keys, each with
        ///        `packInt32Pair(goal, kind)`: the `valueInterner` id of the
        ///        goal the carrier's rule served (`integrationCarrierGoal`)
        ///        and its install kind (`Integration` or `IntegrationFlat`),
        ///        installed after obsolete removals finish.
        /// @param selected Optional complete-class dependency selection.
        /// @return The number of hits (removals + expansions).
        /// @see `installExpandedImplication` (the door-side gate),
        ///      `canonicalizeCompact`, `removeCompactExpansion`,
        ///      `expandCanonicalCompact`, `finishCompactRemovals`.
template <class ClassT>
inline int32_t CompactRuleProcessor::applyEquivalenceClassToCompactImplications(
                const ClassT& clss, Memory& memoryBlock, StrSpan validityName,
                RejectedValidityBuckets& buckets,
                PagedVector<int64_t>& compactKeys,
                ColdHashSet<BytesKeyStore>& visited,
                ColdHashSet<PodKeyStore<int64_t>>& removedCarriers,
                TypedColdSet<int64_t>& pendingCompacts,
                TypedColdSet<int64_t>& pendingNoDemandCompacts,
                TypedColdMap<int64_t, int64_t>& pendingIntegrationCompacts,
            const TypedColdSet<int64_t>* selected) {
            if (selected == nullptr && memoryBlock.intEncodedStatements.empty()) return 0;
            const NameId canonId = canonicalizer.chooseCanonicalId(clss, memoryBlock, validityName);
            if (canonId == 0) return 0;
            ScratchArena& gArena = workerGenScratch();
            ScratchArena& strArena = workerStringScratch();
            DirtyState dirty = DirtyState::Clean;

            if (selected == nullptr && !buckets.built()) {
                const int32_t statementCount = static_cast<int32_t>(memoryBlock.intEncodedStatements.size());
                for (int32_t statementIndex = 0; statementIndex < statementCount; ++statementIndex) {
                    const IntEncodedExpr& row = memoryBlock.intEncodedStatements[statementIndex];
                    if (!gl::CompactExpressionSyntax::isCompactImplicationSpan(memoryBlock.nameMap.decodeView(row.originalId)))
                        continue;
                    compactKeys.push_back(packStatementKey(row.originalId, row.validityId));
                }
                buckets.ensureBuiltFrom(compactKeys.size(),
                    [&](int32_t id) { return compactKeys[id - 1]; },
                    [&](NameId orig) { return memoryBlock.nameMap.decodeView(orig); },
                    memoryBlock.nameMap);
            }
            if (selected == nullptr && buckets.countAtBuild() == 0) return 0;

            // The class substitution (every non-canonical member -> the canonical).
            const StrSpan canonSpan = memoryBlock.nameMap.decodeView(canonId);
            const int32_t memberN = clss.memberCount();
            const ArenaOffset mark = gArena.cursor();
            StrReplacement* subPairs = reinterpret_cast<StrReplacement*>(gArena.resolve(
                gArena.alloc((memberN > 0 ? memberN : 1) * static_cast<int32_t>(sizeof(StrReplacement)),
                             static_cast<int32_t>(alignof(StrReplacement)))));
            int32_t subCount = 0;
            for (int32_t mi = 0; mi < memberN; ++mi) {
                const NameId mid = clss.memberId(mi);
                if (mid == canonId) continue;
                subPairs[subCount].key = memoryBlock.nameMap.decodeView(mid);
                subPairs[subCount].value = canonSpan;
                ++subCount;
            }
            if (subCount == 0) { gArena.popTo(mark); return 0; }
            const NameId classVid = memoryBlock.nameMap.lookup(validityName);
            assert(classVid != 0 && "compact hook: a class validity is always a minted name");

            // Candidates belong to this exact target scope and name a member
            // displaced by its complete class representative.
            TypedColdSet<int64_t> candidateKeys(&gArena, &dirty);
            if (selected != nullptr) {
                for (int32_t i = 1; i <= selected->count(); ++i) candidateKeys.mint(selected->keyAt(i));
            } else {
                for (int32_t mi = 0; mi < memberN; ++mi) {
                    const NameId member = clss.memberId(mi);
                    for (int32_t j = buckets.postBegin(classVid, member), end = buckets.postEnd(classVid, member); j < end; ++j)
                        candidateKeys.mint(buckets.pkAt(buckets.postAt(j)));
                }
            }
            const auto less = [&](int32_t a, int32_t b) {
                return compareSpans(memoryBlock.nameMap.decodeView(Codec<StatementKey>::decode(candidateKeys.keyAt(a + 1)).orig),
                    memoryBlock.nameMap.decodeView(Codec<StatementKey>::decode(candidateKeys.keyAt(b + 1)).orig)) < 0;
            };
            ChunkSortedOrdinals<decltype(less)> order(gArena, candidateKeys.count(), 0, less);
            int32_t hits = 0;
            for (int32_t c = 0; c < candidateKeys.count(); ++c) {
                const int64_t pk = candidateKeys.keyAt(order.next() + 1);
                if (removedCarriers.lookup(pk) != 0) continue;   // removed earlier this apply
                const StatementKey sk = Codec<StatementKey>::decode(pk);
                ScratchScope candScope(strArena);
                // Owned copies: the reconcile below mints the NameMap (I-3).
                const ScratchString text = copyNameToScratch(memoryBlock.nameMap, sk.orig, strArena);
                const ScratchString vspan = copyNameToScratch(memoryBlock.nameMap, sk.validity, strArena);
                assert(gl::CompactExpressionSyntax::isCompactImplicationSpan(StrSpan(text))
                    && "compact hook: the snapshot holds a non-compact row");
                const bool changedUnderClass = !equalSpans(
                    StrSpan(replaceKeysScratch(strArena, StrSpan(text), subPairs, subCount)),
                    StrSpan(text));
                // Two roles per carrier text: a statement compact (expanded
                // through the door) and an integration compact (its rule
                // installed by integration, never a statement). A carrier
                // without an integration record is a statement compact, as
                // is one whose text is also a statement here.
                const CarrierKinds kinds = carrierKinds(memoryBlock, pk);
                const bool expandedHere = kinds.statement || kinds.integration;
                const bool statementCompact = !kinds.integration || kinds.statement
                    || lookupStatementFlags(memoryBlock.intKnownStatements, memoryBlock.nameMap,
                                            StrSpan(text), StrSpan(vspan)) != nullptr;
                if (!changedUnderClass && (!statementCompact || kinds.statement)) continue;   // canonical here, installed

                // The statement's own levels, then the fired pairs' levels.
                int levelRun[256];
                int32_t levelN = loadStatementLevelRun(memoryBlock, pk, levelRun, 256);
                ScratchString kstar;
                CompactCanonPair pairs[ExecutionParameters::MAX_ARITY];
                int32_t pairN = 0;
                bool changed = false;
                {
                    RT_SCOPE_HERE("HOOK_CANONICALIZE");
                    changed = canonicalizeCompact(memoryBlock, StrSpan(text), StrSpan(vspan),
                        strArena, gArena, kstar, pairs, pairN, levelRun, levelN, 256);
                }
                if (changed) {
                    // K* serves the goal K's rule served; it is read before
                    // the removal erases it (D-777).
                    const int32_t carrierGoal = kinds.integration ? integrationCarrierGoal(memoryBlock, pk) : 0;
                    if (expandedHere) {
                        RT_SCOPE_HERE("HOOK_REMOVE_EXPANSION");
                        removeCompactExpansion(memoryBlock, pk, visited, removedCarriers);
                        ++hits;
                    }
                    if (kinds.integration) {
                        // K* keeps K's install kind (a flat root rule stays
                        // flat) and K's goal.
                        pendingIntegrationCompacts.upsert(pk, packInt32Pair(carrierGoal,
                            static_cast<int32_t>(kinds.integrationFlat
                                ? RuleInstallKind::IntegrationFlat : RuleInstallKind::Integration)));
                    }
                    if (statementCompact) {
                        pendingCompacts.mint(pk);
                        // The re-form repeats the install's decision: the
                        // records are erased before the re-form reads them
                        // (D-1111).
                        if (kinds.localNoDemand) pendingNoDemandCompacts.mint(pk);
                    }
                    ++hits;
                } else if (statementCompact && !kinds.statement) {
                    pendingCompacts.mint(pk);
                    ++hits;
                }
            }
            gArena.popTo(mark);
            return hits;
        }

/// @brief Install canonical compact replacements after obsolete rules leave.
        /// @details Logical carrier keys are sorted by decoded expression and scope.
        /// Each replacement uses the current complete class view, original carrier
        /// levels and equality evidence. No vector compaction occurs during installs.
        /// Integration carriers follow in the same order, each re-formed by
        /// `expandCanonicalIntegrationCompact` with its recorded install kind.
        /// @param mb Owning block with completed rule removals.
        /// @param pending Coalesced original carrier keys, emptied on completion.
        /// @param pendingNoDemand The keys of @p pending whose re-form installs
        ///        the rules with a negated head without admission demand;
        ///        emptied on completion
        ///        (D-1111).
        /// @param pendingIntegration Integration carrier keys with
        ///        `packInt32Pair(goal, kind)`, the goal their rule served and
        ///        their install kind; emptied on completion.
        /// @return Nothing.
        /// @invariant All rule indexes have finished owner-less erasure before entry.
inline void CompactRuleProcessor::installCanonicalCompacts(Memory& mb,TypedColdSet<int64_t>& pending,
                                     TypedColdSet<int64_t>& pendingNoDemand,
                                     TypedColdMap<int64_t, int64_t>& pendingIntegration) {
            for (int32_t i = 1; i <= pendingNoDemand.count(); ++i)
                assert(pending.contains(pendingNoDemand.keyAt(i))
                    && "installCanonicalCompacts: a no-demand carrier is one of the pending carriers");
            if (!pending.empty()) {
                drainPendingCanonicalCarriers<false>(mb, pending, &pendingNoDemand);
                pendingNoDemand.resetToFresh();
            }
            if (!pendingIntegration.empty()) {
                drainPendingCanonicalCarriers<true>(mb, pendingIntegration, nullptr);
            }
        }

/// @brief Queue strict-ancestor statement-role compact carriers touched by a
///        descendant class that displaces a witness or weak member.
///
/// @details Walks the members of @p clss at descendant scope @p targetScopeId that
///          differ from the target canonical representative and are either witness-tier
///          (`!= NameKind::Normal`) or weak at @p targetScopeId. For every strict
///          ancestor scope of @p targetScopeId, looks up dependent compact carriers in
///          @p compactsIndex and queues statement-role carriers into
///          @p pendingAncestorCompacts so @ref installAncestorCanonicalCompacts can
///          install their canonicalized descendant rules.
///
/// @tparam ClassT `EquivalenceClass` or `EquivalenceClassView`.
/// @param clss                    Complete equivalence class at @p targetScopeId.
/// @param memoryBlock             Owning logic block.
/// @param targetScopeId           Descendant scope identifier (`main` excluded by callers).
/// @param targetScopeName         Span naming @p targetScopeId.
/// @param compactsIndex           Synchronized compact carrier dependency index.
/// @param pendingAncestorCompacts Output vector receiving matching ancestor projections.
/// @return Nothing.
/// @invariant Reads only; never mints into `NameMap` or mutates hash memory.
/// @see `installAncestorCanonicalCompacts`, `applyEquivalenceClassToCompactImplications`.
template <class ClassT>
inline void CompactRuleProcessor::collectAncestorCompactProjections(
        const ClassT& clss, Memory& memoryBlock,
        NameId targetScopeId, StrSpan targetScopeName,
        const CanonicalUseIndex& compactsIndex,
        PagedVector<AncestorCompactProjection>& pendingAncestorCompacts) {
    assert(targetScopeId != 0 && "collectAncestorCompactProjections: targetScopeId must be valid");
    const int32_t ancN = memoryBlock.nameMap.ancLen(targetScopeId);
    if (ancN <= 1 || memoryBlock.phase3IgnoresScope(targetScopeId)) return;
    const NameId canonId = canonicalizer.chooseCanonicalId(clss, memoryBlock, targetScopeName);
    if (canonId == 0) return;
    for (int32_t mi = 0; mi < clss.memberCount(); ++mi) {
        const NameId member = clss.memberId(mi);
        if (member == canonId) continue;
        const bool blocked = memoryBlock.eqClassNameCaches.kindOf(member, memoryBlock.nameMap) != NameKind::Normal
            || memoryBlock.intWeakVariables.contains(packStatementKey(member, targetScopeId));
        if (!blocked) continue;
        const StrSpan memberSpan = memoryBlock.nameMap.decodeView(member);
        for (int32_t ai = 0; ai < ancN - 1; ++ai) {
            const NameId ancId = memoryBlock.nameMap.ancAt(targetScopeId, ai);
            compactsIndex.forEach(ancId, memberSpan, [&](int64_t pk) {
                if (!carrierKinds(memoryBlock, pk).statement) return;
                const StatementKey sk = Codec<StatementKey>::decode(pk);
                assert(sk.validity == ancId);
                pendingAncestorCompacts.push_back(AncestorCompactProjection{ sk.orig, ancId, targetScopeId });
            });
        }
    }
}

/// @brief The stamp of a target scope's state that decides the canonical
///        text of a projection into it.
///
/// @details Reads the scope's complete class view
///          (`canonicalEquivalenceClassesMap`): its number of classes and the
///          highest `CanonicalUseIndexes::memberVersions` entry of its members
///          at the scope (a member without one counts 0), and the block's
///          number of axed variables. Reads only; class records that straddle
///          a page are copied to @p arena and released before the return
///          (D-1058).
///
/// @param mb            Resident logic block.
/// @param targetScopeId The target scope; it has a class view (asserted).
/// @param arena         Gen-scratch arena for straddling class records.
/// @return The scope's stamp.
/// @see AncestorProjectionStamp, Canonicalizer::rebuildCanonicalScope.
inline AncestorProjectionStamp CompactRuleProcessor::ancestorProjectionStamp(
        const Memory& mb, NameId targetScopeId, ScratchArena& arena) {
    AncestorProjectionStamp stamp;
    stamp.axedCount = mb.intAxedVariables.count();
    const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(targetScopeId);
    assert(bucket != 0 && "ancestorProjectionStamp: a target scope of a projection has a class view");
    stamp.classCount = mb.canonicalEquivalenceClassesMap.runLen(bucket);
    const auto& versions = mb.lbMemory.canonicalUses.memberVersions;
    for (int32_t c = 0; c < stamp.classCount; ++c) {
        const ArenaOffset mark = arena.cursor();
        int32_t length = 0;
        const char* bytes = mb.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, c, length, arena);
        const EquivalenceClassView cls{ bytes, length };
        for (int32_t m = 0; m < cls.memberCount(); ++m) {
            const int32_t* version = versions.find(packStatementKey(cls.memberId(m), targetScopeId));
            if (version != nullptr && *version > stamp.classVersion) stamp.classVersion = *version;
        }
        arena.popTo(mark);
    }
    return stamp;
}

/// @brief Whether a memo entry of a projection still describes it, so the
///        full computation would end at the "already there" test with the
///        recorded canonical compact.
///
/// @details True exactly when the entry holds a canonical id, its stamp
///          equals @p stamp, no argument of the recorded canonical text is
///          weak at the target scope (the representatives the projection
///          used are among them, and the weak variables only grow), the
///          recorded text passes the iteration and secondary limits at the
///          target scope (`AdmissionPolicy::extractMaxIterationNumber`,
///          `AdmissionPolicy::countPatternOccurrences`, tested when it holds
///          `it_`, as the full computation does), and the canonical compact is
///          a statement-role carrier at the target scope or known at a strict
///          ancestor of it. Reads only; nothing is minted
///          (D-1058).
///
/// @param mb            Resident logic block.
/// @param memo          The triple's entry.
/// @param stamp         The target scope's current stamp.
/// @param targetScopeId The target scope.
/// @return True when the triple can be skipped.
/// @see installAncestorCanonicalCompacts, ancestorProjectionStamp.
inline bool CompactRuleProcessor::ancestorProjectionHolds(Memory& mb, const AncestorProjectionMemo& memo,
        const AncestorProjectionStamp& stamp, NameId targetScopeId) const {
    if (memo.canonicalId == 0 || !(memo.stamp == stamp)) return false;
    const StrSpan canonical = mb.nameMap.decodeView(memo.canonicalId);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(canonical, args, ExecutionParameters::MAX_ARITY);
    for (int32_t a = 0; a < argN; ++a) {
        const NameId id = mb.nameMap.lookup(args[a]);
        if (id != 0 && mb.intWeakVariables.contains(packStatementKey(id, targetScopeId))) return false;
    }
    if (!canonicalCompactWithinLimits(mb, canonical, targetScopeId)) return false;
    return statementCanonicalPresentAtScope(mb, memo.canonicalId, targetScopeId);
}

/// @brief Materialize queued strict-ancestor compact rule projections at their
///        descendant target scopes.
///
/// @details Sorts, deduplicates, and installs descendant canonical compact
///          carriers for every queued ancestor projection (D-1058).
///
/// @param mb      Owning logic block with finished owner-less erasures.
/// @param pending Queued ancestor projections; cleared on return.
/// @return Count of descendant canonical compact carriers newly installed.
/// @invariant All rule indexes have finished owner-less erasure before entry.
/// @see `collectAncestorCompactProjections`, `expandCanonicalCompact`.
inline int32_t CompactRuleProcessor::installAncestorCanonicalCompacts(
        Memory& mb, PagedVector<AncestorCompactProjection>& pending) {
    if (pending.empty()) return 0;
    assertNoOwnerlessRuleRemovalsPending(mb);
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), textFrame(strings);
    const auto less = [&](int32_t a, int32_t b) {
        const AncestorCompactProjection& x = pending[a];
        const AncestorCompactProjection& y = pending[b];
        int c = compareSpans(mb.nameMap.decodeView(x.origId), mb.nameMap.decodeView(y.origId));
        if (c != 0) return c < 0;
        c = compareSpans(mb.nameMap.decodeView(x.carrierScopeId), mb.nameMap.decodeView(y.carrierScopeId));
        if (c != 0) return c < 0;
        return compareSpans(mb.nameMap.decodeView(x.targetScopeId), mb.nameMap.decodeView(y.targetScopeId)) < 0;
    };
    ChunkSortedOrdinals<decltype(less)> order(arena, pending.size(), 0, less);
    TypedColdMap<AncestorProjectionKey, AncestorProjectionMemo>& done = mb.lbMemory.canonicalUses.ancestorProjections;
    // The stamps of the target scopes this call has read, valid until the
    // next expansion (an expansion can change any scope's classes).
    DirtyState stampDirty = DirtyState::Clean;
    TypedColdMap<int32_t, AncestorProjectionStamp> stamps(&arena, &stampDirty);
    const auto record = [&](const AncestorProjectionKey& key, NameId canonicalId,
                            const AncestorProjectionStamp& stamp) {
        done.upsert(key, AncestorProjectionMemo{ canonicalId, stamp });
    };
    const auto drop = [&](const AncestorProjectionKey& key) {
        const AncestorProjectionMemo* entry = done.find(key);
        if (entry == nullptr || entry->canonicalId == 0) return;
        done.upsert(key, AncestorProjectionMemo{});
    };
    int32_t installed = 0;
    AncestorCompactProjection prevItem{};
    for (int32_t i = 0; i < pending.size(); ++i) {
        const AncestorCompactProjection item = pending[order.next()];
        if (item.origId == prevItem.origId
            && item.carrierScopeId == prevItem.carrierScopeId
            && item.targetScopeId == prevItem.targetScopeId) {
            continue;
        }
        prevItem = item;
        if (mb.phase3IgnoresScope(item.targetScopeId)) continue;
        const int64_t carrierPk = packStatementKey(item.origId, item.carrierScopeId);
        const CarrierKinds carrierRecords = carrierKinds(mb, carrierPk);
        if (!carrierRecords.statement) continue;
        const AncestorProjectionKey key{ carrierPk, item.targetScopeId, 0 };
        AncestorProjectionStamp stamp;
        {
            RT_SCOPE_HERE("ANCESTOR_PROJECTION_STAMP");
            const AncestorProjectionStamp* known = stamps.find(item.targetScopeId);
            if (known != nullptr) {
                stamp = *known;
            } else {
                stamp = ancestorProjectionStamp(mb, item.targetScopeId, arena);
                stamps.insert(item.targetScopeId, stamp);
            }
        }
        NameId doneCanonicalId = 0;
        {
            RT_SCOPE_HERE("ANCESTOR_PROJECTION_HIT_TEST");
            const AncestorProjectionMemo* entry = done.find(key);
            if (entry != nullptr && ancestorProjectionHolds(mb, *entry, stamp, item.targetScopeId))
                doneCanonicalId = entry->canonicalId;
        }
        if (doneCanonicalId != 0) {
            continue;
        }
        ScratchScope rowFrame(strings);
        const ScratchString carrier = copyNameToScratch(mb.nameMap, item.origId, strings);
        const ScratchString carrierScope = copyNameToScratch(mb.nameMap, item.carrierScopeId, strings);
        const ScratchString targetScope = copyNameToScratch(mb.nameMap, item.targetScopeId, strings);
        int levels[256];
        int32_t levelCount = loadStatementLevelRun(mb, carrierPk, levels, 256);
        CompactCanonPair pairs[ExecutionParameters::MAX_ARITY];
        int32_t pairCount = 0;
        ScratchString canonical;
        const bool changed = canonicalizeCompact(mb, StrSpan(carrier), StrSpan(targetScope), strings, arena,
            canonical, pairs, pairCount, levels, levelCount, 256);
        if (!changed) {
            drop(key);
            continue;
        }
        bool hasAxed = false;
        for (int32_t p = 0; p < pairCount && !hasAxed; ++p)
            hasAxed = mb.intAxedVariables.contains(pairs[p].toId);
        if (hasAxed) {
            drop(key);
            continue;
        }
        if (!canonicalCompactWithinLimits(mb, StrSpan(canonical), item.targetScopeId)) {
            drop(key);
            continue;
        }
        const NameId existingCanonId = mb.nameMap.lookup(StrSpan(canonical));
        if (statementCanonicalPresentAtScope(mb, existingCanonId, item.targetScopeId)) {
            record(key, existingCanonId, stamp);
            continue;
        }
        // The projection repeats the ancestor install's decision
        // (D-1111).
        expandCanonicalCompact(mb, StrSpan(canonical), StrSpan(carrier), StrSpan(targetScope),
            pairs, pairCount, levels, levelCount, /*status=*/1, /*iteration=*/-1,
            carrierRecords.localNoDemand, StrSpan(carrierScope));
        stamps.resetToFresh();
        const NameId installedCanonId = mb.nameMap.lookup(StrSpan(canonical));
        if (installedCanonId != 0
            && carrierKinds(mb, packStatementKey(installedCanonId, item.targetScopeId)).statement) {
            ++installed;
            record(key, installedCanonId, stamp);
        } else {
            drop(key);
        }
    }
    pending.clear();
    return installed;
}

/// @brief Check whether the active block has zero batch anchor arguments.
/// @details Scans anchor argument tokens in @p mb against `rejectedSourceReplay.batchAnchorName()`.
/// @param mb Resident logic block.
/// @return True iff @p mb carries zero anchor arguments.
inline bool CompactRuleProcessor::hasNoAnchorArgs(const Memory& mb) const {
            StrSpan anchorBuf[ExecutionParameters::MAX_ARITY];
            return ScopeSyntax::anchorArgumentSpans(mb, rejectedSourceReplay.batchAnchorName(),
                anchorBuf, ExecutionParameters::MAX_ARITY) == 0;
        }

/// @brief Ensure `(pairTextId, pairScopeId)` is present in `mb.expandedImplications` and handle deferred erases.
/// @details Unmarks any pending deferred erase for this pair before checking/minting into `expandedImplications`.
/// @param mb          Resident logic block.
/// @param pairTextId  Interned implication text id in `mb.lbStateInterner`.
/// @param pairScopeId Interned scope id in `mb.lbStateInterner`.
/// @return True iff the pair was newly inserted into `mb.expandedImplications`.
inline bool CompactRuleProcessor::holdExpandedImplicationPair(Memory& mb, int32_t pairTextId, int32_t pairScopeId) {
            RT_SCOPE_HERE("INSTALL_INDEX_PAIR");
            const LbStatePairKey pairKey{ pairTextId, pairScopeId };
            DeferredExpandedErase* const deferred = mb.deferredExpandedErase;
            if (deferred != nullptr) {
                const int64_t packed = packInt32Pair(pairTextId, pairScopeId);
                if (deferred->pending.lookup(packed) != 0) {
                    mb.expandedImplications.erase(pairKey);
                    deferred->revived.mint(packed);
                }
            }
            const bool newlyHeld = mb.expandedImplications.lookup(pairKey) == 0;
            mb.expandedImplications.mint(pairKey);
            return newlyHeld;
        }

/// @brief Decompose and install a single implication rule directly through `HashRuleInstaller::addToHashMemory`.
/// @details Routes `arrival` / `isWithdrawnArrival` through `RuleIndexOp::Kind::Arrival` or installs locally/mailed.
/// @param mb                  Resident logic block.
/// @param rule                Implication text span.
/// @param status              Deposit status (`3` for mailed arrival, otherwise local/new-local).
/// @param involvedLevels      Sorted rule level run.
/// @param involvedLevelCount  Number of levels in @p involvedLevels.
/// @param impValidity         Target validity scope span.
/// @param arrival             True for store arrival bookkeeping without writing join index entries.
/// @param isWithdrawnArrival  True when installing registration-only records for a withdrawn arrival.
/// @param fileDemand          Whether the install files its premise-completion demand
///                            (`performAdmissionMapUpdate`); `false` only for a rule with a
///                            negated head from a derived negated deposit
///                            (D-1111).
/// @return Nothing.
inline void CompactRuleProcessor::installRuleDirect(Memory& mb, StrSpan rule, int status,
                                       const int* involvedLevels, int32_t involvedLevelCount,
                                       StrSpan impValidity, bool arrival, bool isWithdrawnArrival,
                                       bool fileDemand) {
            ScratchArena& kvArena = workerStringScratch();
            ScratchScope kvScope(kvArena);
            StrSpan remKeyRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t remKeyRunN = 0;
            StrSpan chainRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t chainRunN = 0;
            StrSpan headSpan;
            {
                RT_SCOPE_HERE("INSTALL_DECOMPOSE");
                hashRuleInstaller.decomposeImplicationForInstall(rule, kvArena,
                    chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN);
            }
            {
                RT_SCOPE_HERE("INSTALL_HASHMEM");
                RuleIndexOp policy;
                if (arrival) {
                    policy.kind = RuleIndexOp::Kind::Arrival;
                    policy.registrationOnly = isWithdrawnArrival;
                }
                hashRuleInstaller.addToHashMemoryNoDrain(chainRun, chainRunN, headSpan, remKeyRun, remKeyRunN,
                    mb,
                    JoinRuleStore::kPoolAll | ((status == 3)
                        ? JoinRuleStore::kPoolMailed
                        : (JoinRuleStore::kPoolLocal | JoinRuleStore::kPoolNewLocal)),
                    involvedLevels, involvedLevelCount, rule,
                    parameters.maxIterationNumberVariable, parameters.standardMaxSecondaryNumber, false,
                    parameters.minNumOperatorsKey, StrSpan("implication", 11), fileDemand, rule, impValidity,
                    policy, false, false);
            }
        }

/// @brief Install one expanded implication into the rule pools its
        ///        status selects, record it in the two indexes — after the
        ///        canonical gate: a rule whose carrier is a non-canonical
        ///        compact is NOT installed; its canonical form is expanded
        ///        instead (once).
        ///
        /// @details
        /// The install door's per-implication body. Gate first: a compact
        /// carrier (`isCompactImplicationSpan`) is canonicalized at the
        /// rule's scope (`canonicalizeCompact`); when it changes, the rule
        /// of the non-canonical K is skipped and `expandCanonicalCompact`
        /// installs K*'s rules (if hash memory lacks them) — "only the
        /// canonical form of a compact enters hash memory". Otherwise the
        /// rule is installed as before: into the pool of all rules always,
        /// the mailed pool for an external-mail carrier (status 3), else the
        /// local and the new local pool (D-176); the D-274
        /// `expansion` row for a status-3 recovery; the `expandedImplications`
        /// pair (the dump's source) and the carrier index record. A
        /// demand-built rule (`deferDemandBuiltRule`) gets its history and
        /// its `expandedImplications` pair but stays out of hash memory; a
        /// strong step block installs its strong-step copies instead
        /// (`RejectedSourceReplay::strongStepCopies`), each as written
        /// (no multiplied copies), with its own pair and a `StrongCopyLocal`
        /// / `StrongCopyExternal` record under the original's carrier
        /// (D-628). A bracket lemma (`BracketOpeningProcessor::
        /// recordBracketLemma`) is installed as an ordinary rule only in a
        /// block of a direct proof (`BracketOpeningProcessor::
        /// directProofChain`) and is never a store arrival; every other
        /// block, the theorem store's included, holds it (its history and its
        /// pair) without installing it (D-881, D-778).
        /// Skipped
        /// entirely under `skip_eq_classes` (the incubator batches, no
        /// classes) — the gate, not the install.
        /// A mailed closed theorem the block's stream store holds
        /// in shared mode is a store arrival: `addToHashMemory` runs
        /// under `RuleIndexOp::Kind::Arrival` (per-block effects, no index
        /// write) and the carrier record is `StoreArrival`; its segment must
        /// lie in the block's arrival window (D-663).
        ///
        /// @param mb                 The LB.
        /// @param impStr             The expanded implication text (channel span, stable).
        /// @param impValidity        Its scope.
        /// @param carrier            The statement whose disintegration produced it.
        /// @param status             The deposit status.
        /// @param iteration          The deposit iteration.
        /// @param involvedLevels     The deposit's level run.
        /// @param involvedLevelCount Its length.
        /// @param doorExpr           The deposited expression; an inherited OR's rules cite their compact carrier instead.
        /// @param doorValidity       Its scope.
        /// @see `addExprToMemoryBlock`, `expandCanonicalCompact`, `appendCompactExpansion`.
inline void CompactRuleProcessor::installExpandedImplication(Memory& mb, StrSpan impStr, StrSpan impValidity,
                                        StrSpan carrier, int status, int iteration,
                                        const int* involvedLevels, int32_t involvedLevelCount,
                                        StrSpan doorExpr, StrSpan doorValidity) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            installExpandedImplicationNoDrain(mb, impStr, impValidity, carrier, status, iteration,
                involvedLevels, involvedLevelCount, doorExpr, doorValidity);
            statementMemory.drainWorkQueue(workQueue);
        }

/// @brief Whether the head of an implication rule text is negated.
///
/// @details
/// The head is what `ce::disintegrateImplicationSpans` leaves after peeling
/// every `(>[bound]premise` layer: for `(>[1](a[1])(>[](b[1])!(c[1])))` it is
/// `!(c[1])`. The head is negated when it starts with `!`. The rule decides
/// whether an install from a derived negated deposit files an admission
/// demand (D-1111). Reads only; zero heap,
/// every span aliases @p rule.
///
/// @param rule An implication rule text (it starts with `(>[`, asserted).
/// @return `true` when the head starts with `!`.
/// @invariant Pure; allocates and mints nothing.
/// @see depositIsDerivedNegation, installExpandedImplicationDirect,
///      HashRuleInstaller::decomposeImplicationForInstall.
inline bool CompactRuleProcessor::implicationHeadIsNegated(StrSpan rule) {
            assert(rule.len > 3 && rule.ptr[0] == '(' && rule.ptr[1] == '>' && rule.ptr[2] == '['
                && "implicationHeadIsNegated: an implication rule text");
            StrSpan head;
            ce::disintegrateImplicationSpans(rule, head, [](StrSpan, const StrSpan*, int32_t) {});
            assert(head.len > 0 && "implicationHeadIsNegated: a rule has a head");
            return head.ptr[0] == '!';
        }

/// @brief Whether a door deposit is a derived negated statement: the rules
///        with a negated head installed from its disintegration file no
///        admission demand.
///
/// @details
/// A derived deposit has a status other than 0 and other than 3. Status 0
/// is a given of the block: a conjecture premise, the assumption of a
/// contradiction block or scope, the case of a forced cohort
/// (D-527). Status 3 is a mailed arrival, whose rules are external and
/// whose record kind holds no such property. Every other deposit counts as
/// derived, the case of an ordinary OR cohort included: it rides internal
/// mail with status 1. Status 2, a goal, leaves the door before it
/// disintegrates. The deposit is negated when its text starts with `!`.
/// The construction an admission demand starts for a rule with a negated
/// head names a new object and derives the negated head for it; with a
/// given it can refute the given, which is a proof route, and with a
/// derived statement it only widens the block
/// (D-1111).
///
/// @param status   The deposit status.
/// @param doorExpr The deposited expression (not empty, asserted).
/// @return `true` for a negated deposit with status other than 0 and 3.
/// @invariant Pure; allocates and mints nothing.
/// @see implicationHeadIsNegated, installExpandedImplicationNoDrain.
inline bool CompactRuleProcessor::depositIsDerivedNegation(int status, StrSpan doorExpr) {
            assert(doorExpr.len > 0 && "depositIsDerivedNegation: a door deposit has a text");
            return status != 0 && status != 3 && doorExpr.ptr[0] == '!';
        }

/// @brief Tier-2 inner twin of @ref installExpandedImplication sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Runs the canonical gate (`canonicalizeCompact` + `expandCanonicalCompactNoDrain`) and falls through to `installExpandedImplicationDirect` without creating a top-level work queue.
/// The door's decision for a derived negated deposit (`depositIsDerivedNegation`)
/// is made here and handed to both (D-1111).
/// @param mb                 The LB.
/// @param impStr             The expanded implication text (channel span, stable).
/// @param impValidity        Its scope.
/// @param carrier            The statement whose disintegration produced it.
/// @param status             The deposit status.
/// @param iteration          The deposit iteration.
/// @param involvedLevels     The deposit's level run.
/// @param involvedLevelCount Its length.
/// @param doorExpr           The deposited expression.
/// @param doorValidity       Its scope.
/// @return Nothing.
/// @invariant 0% heap; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see installExpandedImplication, expandCanonicalCompactNoDrain, StatementMemory::drainWorkQueue.
inline void CompactRuleProcessor::installExpandedImplicationNoDrain(Memory& mb, StrSpan impStr, StrSpan impValidity,
                                        StrSpan carrier, int status, int iteration,
                                        const int* involvedLevels, int32_t involvedLevelCount,
                                        StrSpan doorExpr, StrSpan doorValidity) {
            assert(carrier.len > 0
                && "installExpandedImplication: an implication without its carrier statement");
            // A derived negated deposit's rules with a negated head ask for
            // nothing, here and in the canonical form expanded in their place
            // (D-1111).
            const bool derivedNegation = depositIsDerivedNegation(status, doorExpr);
            if (!parameters.skip_eq_classes && carrierHasArguments(carrier) && gl::CompactExpressionSyntax::isCompactImplicationSpan(carrier)) {
                RT_SCOPE_HERE("INSTALL_CANON_GATE");
                ScratchArena& strArena = workerStringScratch();
                ScratchScope strScope(strArena);
                ScratchArena& gArena = workerGenScratch();
                ScratchString kstar;
                CompactCanonPair pairs[ExecutionParameters::MAX_ARITY];
                int32_t pairN = 0;
                int levelRun[256];
                int32_t levelN = 0;
                for (int32_t i = 0; i < involvedLevelCount; ++i)
                    levelN = insertLevelSorted(levelRun, levelN, involvedLevels[i], 256);
                if (canonicalizeCompact(mb, carrier, impValidity, strArena, gArena,
                                        kstar, pairs, pairN, levelRun, levelN, 256)) {
                    {
                    RT_SCOPE_HERE("INSTALL_CANON_EXPAND");
                    expandCanonicalCompactNoDrain(mb, StrSpan(kstar), carrier, impValidity,
                                                  pairs, pairN, levelRun, levelN,
                                                  status, iteration, derivedNegation);
                    }
                    return;
                }
            }
            installExpandedImplicationDirect(mb, impStr, impValidity, carrier, status, iteration,
                involvedLevels, involvedLevelCount, doorExpr, doorValidity, derivedNegation);
        }

/// @brief Install a post-canonicalization implication rule without entering the canonicalization gate.
/// @details Handles deferred demand-built rules, OR-headed gated rules, bracket lemmas, theorem-store
/// arrivals, direct rule installation, origin rows, and compact expansion index updates.
/// @param mb                 The LB.
/// @param impStr             The expanded implication text (channel span, stable).
/// @param impValidity        Its scope.
/// @param carrier            The statement whose disintegration produced it.
/// @param status             The deposit status.
/// @param iteration          The deposit iteration.
/// @param involvedLevels     The deposit's level run.
/// @param involvedLevelCount Its length.
/// @param doorExpr           The deposited expression; an inherited OR's rules cite their compact carrier instead.
/// @param doorValidity       Its scope.
/// @param negatedHeadsAskNothing Whether a rule with a negated head is installed
///                           without admission demand and recorded `LocalNoDemand`
///                           (D-1111).
/// @return Void.
/// @invariant Non-recursive; never invokes `expandCanonicalCompact`.
/// @see installExpandedImplication, expandCanonicalCompact.
inline void CompactRuleProcessor::installExpandedImplicationDirect(Memory& mb, StrSpan impStr, StrSpan impValidity,
                                        StrSpan carrier, int status, int iteration,
                                        const int* involvedLevels, int32_t involvedLevelCount,
                                        StrSpan doorExpr, StrSpan doorValidity,
                                        bool negatedHeadsAskNothing) {
            (void)iteration;
            assert(carrier.len > 0
                && "installExpandedImplicationDirect: an implication without its carrier statement");
            // A rule with a negated head from a derived negated deposit (or
            // a re-form of its carrier) files no premise-completion demand
            // (D-1111).
            // The decision is local: a mailed arrival (status 3) is never
            // derived here.
            const bool askNothing = negatedHeadsAskNothing && implicationHeadIsNegated(impStr);
            assert((!askNothing || status != 3)
                && "installExpandedImplicationDirect: a rule installed without demand is a local rule");

            // A demand-built rule (an operator totality, a typed OR head, a
            // defined-witness existence or an equality introduction) is not
            // installed: the block records that it holds the rule, and an
            // instance is built when a demand for it appears
            // (RejectedSourceReplay::buildDemandedInstances,
            // drainDeferredOrEvents; D-596, D-597, D-660,
            // D-815). Its history row
            // and its installed-rule index entry are written as for any rule.
            // A strong step block installs an operator totality's strong-step
            // copies in its place: the rule with one result variable fixed to
            // the induction variable, each installed as written, without
            // multiplied copies (D-628).
            const bool demandBuilt = rejectedSourceReplay.deferDemandBuiltRule(mb, impStr, carrier);
            // D-728: an
            // eager OR-headed theorem rule with a fact premise is recorded but
            // never written into hash memory; its gated copies, one per
            // disjunct with the disjunct's complement as an extra premise,
            // are installed in its place, each as an ordinary rule of the
            // block (never a store arrival: the store holds the original).
            const bool orHeadGated = !demandBuilt && rejectedSourceReplay.gatesOrHeadedRule(impStr);
            // A bracket lemma is an ordinary rule of the blocks of a direct
            // proof: a premise block or a goal block whose whole chain was
            // created for a conjecture's direct proof. An induction block, a
            // contradiction block, every block below one, the theorem store and
            // every other block hold it without installing it, and it is never
            // a store arrival: a reader of the store would hold it outside a
            // direct proof (D-881, D-778).
            const bool bracketLemma = !demandBuilt && !orHeadGated
                && bracketOpening.recordBracketLemma(impStr) >= 0;
            const bool bracketOutside = bracketLemma && !BracketOpeningProcessor::directProofChain(mb);
            char gatedCopies[kGatedOrDisjunctCap][kDemandBuiltRuleTextCap];
            int32_t gatedCopyLengths[kGatedOrDisjunctCap];
            const int32_t gatedCopyN = orHeadGated
                ? rejectedSourceReplay.gatedOrCopies(mb, impStr, carrier, gatedCopies, gatedCopyLengths,
                      kGatedOrDisjunctCap)
                : 0;
            char strongCopies[kDemandBuiltBoundCap][kDemandBuiltRuleTextCap];
            int32_t strongCopyLengths[kDemandBuiltBoundCap];
            const int32_t strongCopyN = (demandBuilt && mb.strongStepBlock)
                ? rejectedSourceReplay.strongStepCopies(mb, impStr, strongCopies, strongCopyLengths,
                      kDemandBuiltBoundCap)
                : 0;
            // A closed theorem the block's stream store holds arrives without
            // index writes: the store holds its rules once, and the block's
            // readers union the store (D-663). Mode 2
            // (shadow) installs it fully, the readers asserting agreement.
            // Auxiliary helpers attached to an owner after the store installed
            // it are absent from the store's expansion of that owner and must
            // install locally in the reader block.
            const bool isAuxiliaryOfDoor = !equalSpans(carrier, doorExpr);
            const bool storeHoldsDoor = mb.theoremStore != nullptr
                && gl::CompactExpressionSyntax::isCompactImplicationSpan(doorExpr)
                && mb.theoremStore->holds(*mb.theoremStoreStream, doorExpr);
            const StrSpan storeCompact = (storeHoldsDoor && isAuxiliaryOfDoor) ? doorExpr : carrier;
            const bool storeHoldsRule = mb.theoremStore != nullptr
                && (isAuxiliaryOfDoor
                    ? (storeHoldsDoor
                        && mb.theoremStore->hasExpansionFor(*mb.theoremStoreStream, doorExpr, impStr))
                    : (gl::CompactExpressionSyntax::isCompactImplicationSpan(carrier)
                        && mb.theoremStore->holds(*mb.theoremStoreStream, carrier)));
            const bool storeArrival = theoremStoreMode() == 1 && status == 3
                && !demandBuilt && !bracketLemma && storeHoldsRule;
            if (storeArrival) {
                assert(equalSpans(impValidity, StrSpan("main", 4))
                    && "installExpandedImplication: a store arrival installs at main");
                const int32_t segment = mb.theoremStore->segmentOf(*mb.theoremStoreStream, storeCompact);
                assert(segment > mb.theoremStoreCursorBefore && segment <= mb.theoremStoreCursor
                    && "installExpandedImplication: a store theorem arrived outside the block's window");
                (void)segment;
            }
            StoreArrivalCapture* arrivalCap = mb.theoremStoreBlock ? TheoremStore::activeArrivalCapture() : nullptr;
            if (arrivalCap != nullptr) {
                arrivalCap->beginRule(impStr, impValidity, carrier, demandBuilt, orHeadGated, bracketLemma);
                for (int32_t k = 0; k < gatedCopyN; ++k)
                    arrivalCap->addGatedCopy(StrSpan(gatedCopies[k], gatedCopyLengths[k]));
            }
            const bool withdrawnArrival = storeArrival
                && mb.theoremStore->isWithdrawn(*mb.theoremStoreStream, storeCompact);
            // A rule with a negated head is no demand-built rule and no
            // OR-headed rule, so it has no strong-step or gated copies (their
            // record kinds hold no demand-free property).
            assert((!askNothing || (strongCopyN == 0 && gatedCopyN == 0 && !storeArrival))
                && "installExpandedImplicationDirect: a rule installed without demand has no copies");
            if (!demandBuilt && !orHeadGated && !bracketOutside)
                installRuleDirect(mb, impStr, status, involvedLevels, involvedLevelCount,
                    impValidity, storeArrival, withdrawnArrival, /*fileDemand=*/!askNothing);
            for (int32_t k = 0; k < strongCopyN; ++k)
                installRuleDirect(mb, StrSpan(strongCopies[k], strongCopyLengths[k]),
                    status, involvedLevels, involvedLevelCount, impValidity, false, false,
                    /*fileDemand=*/true);
            for (int32_t k = 0; k < gatedCopyN; ++k)
                installRuleDirect(mb, StrSpan(gatedCopies[k], gatedCopyLengths[k]),
                    status, involvedLevels, involvedLevelCount, impValidity, false, false,
                    /*fileDemand=*/true);
            if (arrivalCap != nullptr) arrivalCap->endRule();

            // Rule-16 origin maintenance at the mailed-carrier install
            // (D-274): a rule recovered from an external-mail carrier
            // (status 3) is installed and fireable at THIS LB, so this LB's
            // map must hold a history row for it; local installs keep their
            // disintegration-path history writes.
            if (status == 3 && parameters.trackHistory) {
                RT_SCOPE_HERE("INSTALL_ORIGIN_ROW");
                // D-750: a circulated theorem's
                // rule is grounded as its publication recorded it, as if this
                // block had read the publication's mail. The carrier's own row
                // (`compilation`, citing the rule) travels with statement mail;
                // without this row the rule's only line here would be the
                // expansion below, a cycle no chapter walk can settle.
                if (mb.theoremStore != nullptr
                    && equalSpans(carrier, doorExpr)
                    && gl::CompactExpressionSyntax::isCompactImplicationSpan(carrier)
                    && mb.theoremStore->holds(*mb.theoremStoreStream, carrier)) {
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner, impStr, impValidity,
                        mb.theoremStore->publicationTag(*mb.theoremStoreStream, carrier), nullptr, 0,
                        originHistoryCapacity());
                }
                // Attached implication products expand their own compact,
                // including those reached through an inherited source family.
                // Preserve that intermediate statement in the proof chain.
                const bool compactProduct = gl::CompactExpressionSyntax::isOrCompactSpan(doorExpr)
                    || gl::CompactExpressionSyntax::isCompactImplicationSpan(carrier);
                const OriginDep carrierDep[1] = {
                    { compactProduct ? carrier : doorExpr,
                      compactProduct ? impValidity : doorValidity } };
                addOriginEncoded(mb.exprOriginMap, mb.originInterner, impStr, impValidity,
                    OriginTag::expansion, carrierDep, 1, originHistoryCapacity());
            }

            // The dump's index of installed implications (Rule 14 section
            // source) and the carrier index the canonicalization removes
            // rules through.
            const int32_t impStateId = mb.lbStateInterner.encode(impStr);
            const int32_t scopeStateId = mb.lbStateInterner.encode(impValidity);
            const bool newlyHeld = holdExpandedImplicationPair(mb, impStateId, scopeStateId);
            // A demand-built rule newly held here. An equality introduction
            // records the levels it is installed with, the rule levels of its
            // builds (D-815); the events
            // that arrived before the rule (facts that refuted a disjunct,
            // known negations, goals, variable-copy requests) become events
            // now (D-597). In a join batch an equality introduction then
            // requests its reflexive instance at its scope
            // (D-920).
            if (demandBuilt && newlyHeld) {
                recordNewlyHeldDemandBuiltRule(mb, impStr, impValidity, involvedLevels, involvedLevelCount);
            }
            // The carrier index removes installed rules from hash memory; a
            // demand-built rule has none. A strong-step copy is recorded under
            // the original's carrier: it leaves hash memory with the carrier.
            // A bracket lemma a block holds without installing it has none.
            const bool installMainRule = !demandBuilt && !orHeadGated && !bracketOutside;
            if (installMainRule || strongCopyN > 0 || gatedCopyN > 0) {
                const StrSpan expansionKey = mb.theoremStoreBlock ? doorExpr : carrier;
                const int64_t carrierKey = packStatementKey(mb.nameMap.encode(expansionKey),
                    mb.nameMap.encode(impValidity));
                if (installMainRule) {
                    RT_SCOPE_HERE("INSTALL_INDEX_COMPACT");
                    // A rule installed without demand keeps that property in its
                    // record, for a re-form of its carrier.
                    appendCompactExpansionByIds(mb, carrierKey, impStateId, scopeStateId,
                        storeArrival ? RuleInstallKind::StoreArrival
                            : (status == 3 ? RuleInstallKind::External
                                : (askNothing ? RuleInstallKind::LocalNoDemand : RuleInstallKind::Local)));
                }
                for (int32_t k = 0; k < strongCopyN; ++k) {
                    holdAndRecordCompactCopy(mb, carrierKey, StrSpan(strongCopies[k], strongCopyLengths[k]),
                        scopeStateId, status == 3 ? RuleInstallKind::StrongCopyExternal : RuleInstallKind::StrongCopyLocal);
                }
                for (int32_t k = 0; k < gatedCopyN; ++k) {
                    holdAndRecordCompactCopy(mb, carrierKey, StrSpan(gatedCopies[k], gatedCopyLengths[k]),
                        scopeStateId, status == 3 ? RuleInstallKind::External : RuleInstallKind::Local);
                }
            }
        }

/// @brief Replay one precompiled expanded implication rule for a shared theorem-store compact.
/// @details Handles deferred/gated/bracket rules and multiplied normal copies from @p cat / @p plan,
/// writing origin history, premise encodings, unary composition registrations, triggers, and compact index entries.
/// @param mb            Receiving reader logic block.
/// @param cat           Immutable stream `ArrivalCatalog`.
/// @param plan          Precompiled `CompactArrivalPlan` for @p compact.
/// @param preRule       Precompiled `PreRule` entry within @p plan.
/// @param compact       Closed compact carrier expression `(implication<N>[])`.
/// @param compactOrigId Interned `compact` id in `mb.nameMap`.
/// @param withdrawn     True iff @p compact has been withdrawn by compression.
/// @return Nothing.
inline void CompactRuleProcessor::installPrecompiledStoreRule(Memory& mb, const ArrivalCatalog& cat,
                                         const CompactArrivalPlan& plan, const PreRule& preRule,
                                         StrSpan compact, NameId compactOrigId, bool withdrawn) {
            const StrSpan ruleText = cat.text(preRule.ruleTextId);
            const StrSpan mainSpan("main", 4);
            const auto writeOriginRows = [&]() {
                if (!parameters.trackHistory) return;
                RT_SCOPE_HERE("INSTALL_ORIGIN_ROW");
                assert(plan.pubTagCode != 0
                    && "installPrecompiledStoreRule: held compact without publication tag");
                const OriginTag pubTag = static_cast<OriginTag>(plan.pubTagCode - 1);
                const int originCap = originHistoryCapacity();
                addOriginEncoded(mb.exprOriginMap, mb.originInterner, ruleText, mainSpan,
                    pubTag, nullptr, 0, originCap);
                const OriginDep carrierDep[1] = { { compact, mainSpan } };
                addOriginEncoded(mb.exprOriginMap, mb.originInterner, ruleText, mainSpan,
                    OriginTag::expansion, carrierDep, 1, originCap);
            };
            if (preRule.demandBuilt || preRule.orHeadGated || preRule.bracketLemma) {
                char strongCopies[kDemandBuiltBoundCap][kDemandBuiltRuleTextCap];
                int32_t strongCopyLengths[kDemandBuiltBoundCap];
                const int32_t strongCopyN = (preRule.demandBuilt && mb.strongStepBlock)
                    ? rejectedSourceReplay.strongStepCopies(mb, ruleText, strongCopies,
                          strongCopyLengths, kDemandBuiltBoundCap)
                    : 0;
                const bool bracketOutside = preRule.bracketLemma && !BracketOpeningProcessor::directProofChain(mb);
                if (!preRule.demandBuilt && !preRule.orHeadGated && !bracketOutside)
                    installRuleDirect(mb, ruleText, 3, nullptr, 0, mainSpan, false, false,
                        /*fileDemand=*/true);
                for (int32_t k = 0; k < strongCopyN; ++k)
                    installRuleDirect(mb, StrSpan(strongCopies[k], strongCopyLengths[k]),
                        3, nullptr, 0, mainSpan, false, false, /*fileDemand=*/true);
                for (int32_t k = 0; k < preRule.gatedCopyCount; ++k)
                    installRuleDirect(mb, cat.text(cat.gatedCopyIds[preRule.gatedCopyBegin + k]),
                        3, nullptr, 0, mainSpan, false, false, /*fileDemand=*/true);
                writeOriginRows();
                const int32_t ruleStateId = mb.lbStateInterner.encode(ruleText);
                const int32_t scopeId = mb.lbStateInterner.encode(mainSpan);
                const bool newlyHeld = holdExpandedImplicationPair(mb, ruleStateId, scopeId);
                if (preRule.demandBuilt && newlyHeld) {
                    recordNewlyHeldDemandBuiltRule(mb, ruleText, mainSpan, nullptr, 0);
                }
                const int64_t carrierKey = packStatementKey(compactOrigId, NameMap::MAIN_ID);
                if (!preRule.demandBuilt && !preRule.orHeadGated && !bracketOutside) {
                    RT_SCOPE_HERE("INSTALL_INDEX_COMPACT");
                    appendCompactExpansionByIds(mb, carrierKey, ruleStateId, scopeId, RuleInstallKind::External);
                }
                for (int32_t k = 0; k < strongCopyN; ++k) {
                    holdAndRecordCompactCopy(mb, carrierKey, StrSpan(strongCopies[k], strongCopyLengths[k]),
                        scopeId, RuleInstallKind::StrongCopyExternal);
                }
                for (int32_t k = 0; k < preRule.gatedCopyCount; ++k) {
                    holdAndRecordCompactCopy(mb, carrierKey, cat.text(cat.gatedCopyIds[preRule.gatedCopyBegin + k]),
                        scopeId, RuleInstallKind::External);
                }
                return;
            }

            (void)mb.ruleInterner.encode(ruleText);
            for (int32_t ci = 0; ci < preRule.coreCount; ++ci)
                (void)mb.nameMap.encode(cat.text(cat.premiseCoreIds[preRule.coreBegin + ci]));
            const int originCap = originHistoryCapacity();
            for (int32_t c = 0; c < preRule.copyCount; ++c) {
                const PreCopy& cp = cat.copies[preRule.copyBegin + c];
                const StrSpan copyText = cat.text(cp.copyTextId);
                if (c > 0 && parameters.trackHistory) {
                    const OriginDep mulDeps[1] = { { ruleText, mainSpan } };
                    recordOriginAndMailOut(mb, copyText, mainSpan, OriginTag::multipliedFrom, mulDeps, 1, originCap);
                }
                if (cp.copyTextId != preRule.ruleTextId) (void)mb.ruleInterner.encode(copyText);
                if (withdrawn) continue;
                StrSpan premSpans[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                assert(cp.premCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
                for (int32_t p = 0; p < cp.premCount; ++p)
                    premSpans[p] = cat.text(cat.premiseAtomIds[cp.premBegin + p]);
                if (c == 0) {
                    for (int32_t p = 0; p < cp.premCount; ++p)
                        assert(!DemandBuiltRuleRegistry::instance().citesHead(premSpans[p])
                            && "installPrecompiledStoreRule: a rule cites a demand-built rule's head as a premise");
                }
                if (cp.premCount == 1) {
                    hashRuleInstaller.unary().rememberUnaryImplicationPrecomputed(
                        mb, cat.text(cp.normPremId), cp.premCount, cat.text(cp.normHeadId),
                        cat.text(cp.headSigCoreId), cp.headSigArityNeg,
                        cat.text(cp.premSigCoreId),
                        copyText, ruleText, mainSpan, nullptr, 0,
                        /*local=*/false, /*sharedArrival=*/true);
                }
                if (mb.overallHashMemory.triggersForAdmissionSetIntegration.count() > 0) {
                    StrSpan implRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
                    for (int32_t p = 0; p < cp.premCount; ++p) implRun[p] = premSpans[p];
                    implRun[cp.premCount] = cat.text(cp.headId);
                    hashRuleInstaller.applyAdmissionTriggersForChain(mb, implRun, cp.premCount + 1);
                }
                if (cp.hasAdmissionDemand != 0) {
                    hashRuleInstaller.admission().updateAdmissionMapNoDrain(mb,
                        premSpans, cp.premCount, nullptr, 0,
                        parameters.maxIterationNumberVariable,
                        parameters.standardMaxSecondaryNumber,
                        0, mainSpan, false, false);
                }
            }
            writeOriginRows();
            const int32_t textId = mb.lbStateInterner.encode(ruleText);
            const int32_t scopeId = mb.lbStateInterner.encode(mainSpan);
            holdExpandedImplicationPair(mb, textId, scopeId);
            {
                RT_SCOPE_HERE("INSTALL_INDEX_COMPACT");
                appendCompactExpansionByIds(mb, packStatementKey(compactOrigId, NameMap::MAIN_ID),
                    textId, scopeId, RuleInstallKind::StoreArrival);
            }
        }
}

namespace gl {
/// @brief Bind inputs for compact rule processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay (the demand-built rule decision); must outlive this component.
/// @param bracketOpening Borrowed BracketOpeningProcessor (the bracket-lemma decision); must outlive this component.
/// @return None; construction binds the supplied references.
inline CompactRuleProcessor::CompactRuleProcessor(Canonicalizer& canonicalizer, const ProverParameters& parameters, DisintegrationProcessor& disintegrationProcessor, HashRuleInstaller& hashRuleInstaller, StatementMemory& statementMemory, IntegrationInstructionBuilder& integrationBuilder, RejectedSourceReplay& rejectedSourceReplay, BracketOpeningProcessor& bracketOpening) : canonicalizer(canonicalizer), parameters(parameters), disintegrationProcessor(disintegrationProcessor), hashRuleInstaller(hashRuleInstaller), statementMemory(statementMemory), integrationBuilder(integrationBuilder), rejectedSourceReplay(rejectedSourceReplay), bracketOpening(bracketOpening) {}
} // namespace gl
