/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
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
#include "../proof/ordered_block_tasks.hpp"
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
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
class BlockMailProcessor;
class InductionUsefulness;
class OrTheoremBuilder;
class TheoremPublisher;
class TheoremStore;
namespace tests { struct ProofGridBuilderFixture; }
/// @brief Proof Grid Builder operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class ProofGridBuilder {
friend struct tests::ProofGridBuilderFixture;
public:
/// @brief Bind the proof grid builder operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param anchorInfo Borrowed ce::AnchorInfo interface or state; must outlive this component.
/// @param anchorScopeQueries Borrowed AnchorScopeQueries interface or state; must outlive this component.
/// @param blockIdentity Borrowed LogicBlockIdentity interface or state; must outlive this component.
/// @param body Borrowed Memory interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param implicationSubproofs Borrowed ImplicationSubproofs interface or state (the step-head reductio
///        of a step block's setup); must outlive this component.
/// @param inductionUsefulness Borrowed InductionUsefulness interface or state; must outlive this component.
/// @param integrationProcessor Borrowed IntegrationProcessor interface or state; must outlive this component.
/// @param lbStore Borrowed LbStore interface or state; must outlive this component.
/// @param mailLog Borrowed MailLog interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param permanentBodies Borrowed std::vector interface or state; must outlive this component.
/// @param scopeTypes Borrowed ScopeTypeResolver interface or state; must outlive this component.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param theoremPublisher Borrowed TheoremPublisher interface or state; must outlive this component.
/// @param theoremStore The theorem store `destroyGrid` releases with the grid; must outlive this component.
/// @return None; construction binds the supplied references.
ProofGridBuilder(AdmissionMemory& admissionMemory, const ce::AnchorInfo& anchorInfo, AnchorScopeQueries& anchorScopeQueries, LogicBlockIdentity& blockIdentity, Memory& body, const CompiledDefinitionRegistry& definitions, HashRuleInstaller& hashRuleInstaller, ImplicationSubproofs& implicationSubproofs, InductionUsefulness& inductionUsefulness, IntegrationProcessor& integrationProcessor, LbStore& lbStore, MailLog& mailLog, const ProverParameters& parameters, std::vector<Memory*>& permanentBodies, ScopeTypeResolver& scopeTypes, SimpleMapStore& simpleMapStore, StatementMemory& statementMemory, TheoremPublisher& theoremPublisher, TheoremStore& theoremStore);

public:
// … no other prove() overloads …
/// @brief The arguments a weak induction hypothesis on @p digit keeps fixed.
///
/// @details
/// A value that changes with the induction variable is never fixed
/// (D-1012). The varying arguments start
/// as @p digit and @p freeDigits; over the operator premises of the chain
/// (their configured inputs, combinable free `(1)` parameters via
/// `ScopeTypeResolver::isFreeNumericParamSlot`, and outputs; the head takes no part)
/// a premise with a varying driving slot makes its outputs vary, to a fixpoint. The fixed
/// arguments are the conjecture's digit arguments that do not vary, closed
/// forward: an operator premise whose driving slots are all fixed fixes
/// its configured outputs, except an output that varies. A conflict is a
/// premise whose driving slots are all fixed (in the fixed set or arguments
/// of the anchor, D-1145) and whose output
/// varies: it would fix a value that changes, so its non-anchor driving slots
/// change too. The first conflict in chain order makes its driving slots that
/// are not arguments of the anchor vary, and the computation repeats until no
/// conflict is left. A premise whose driving slots are only partly fixed
/// changes nothing.
///
/// Everything not fixed is universal in the hypothesis; that is sound,
/// because the step block proves its goal for arbitrary values of every
/// non-anchor argument it leaves universal. A twin partner of @p digit is
/// passed in @p freeDigits, so the hypothesis is universal in it (D-587).
///
/// @param theorem    The canonical compiled conjecture.
/// @param digit      The induction variable.
/// @param freeDigits Digit arguments the hypothesis leaves universal.
/// @return The fixed arguments, ascending.
/// @invariant Reads the compiled configuration only; writes nothing.
/// @invariant No returned argument is @p digit, a member of @p freeDigits or
///            an argument that varies with them.
/// @see createAuxyImplication, twinInductionPartners.
std::set<std::string>
            findImmutableArgs(const std::string& theorem,
                const std::string& digit,
                const std::set<std::string>& freeDigits = std::set<std::string>());

/// @brief The partner of each induction variable of a conjecture with twin
///        premises (D-587).
///
/// @details
/// Two non-anchor premises are twins when they are the only two premises of
/// one predicate and polarity, no other predicate repeats, and the conjecture
/// is symmetric in them: exchanging the two premises gives the same lemma
/// after normalization (`canonicalConjecture`: first-occurrence numbering,
/// every variable bound at its first premise). An equality head, positive or
/// negated, reads unordered, so the exchanged lemma may also match with the
/// head's two arguments swapped.
///
/// A digit variable k of the first twin has the partner l when the second
/// twin holds l at the same argument slot, l is a digit variable, l differs
/// from k, k does not occur in the second twin and l does not occur in the
/// first. Exchanging the twins maps an induction on l onto the induction on
/// k, so the grid builds triads on k only and its weak hypothesis leaves l
/// universal. FTA2's full I5 `primeFactorSeq(k,P,n) ∧ primeFactorSeq(l,Q,n)
/// → P = Q` gives k ↦ l; the equal-length form, with k in both premises,
/// gives nothing.
///
/// @param compiled A conjecture after
///                 `StructuralCompiler::compileConjecture`
///                 (every premise and the head a simple, possibly negated,
///                 atom; every argument bound).
/// @param digits   The conjecture's digit arguments (`findDigitArgs`).
/// @param digitN   Number of @p digits.
/// @return Map from each first-twin induction variable to its partner; empty
///         when the conjecture has no twin premises or the twins hold no
///         partner pair.
/// @invariant Pure: reads the compiled configuration only, writes nothing.
///            Twins of one predicate have one arity (asserted).
/// @see addTheoremToMemory, findImmutableArgs, canonicalConjecture.
std::map<std::string, std::string> twinInductionPartners(const std::string& compiled,
            const StrSpan* digits, int32_t digitN) const;

public:
/// @brief The canonical spelling of a compiled conjecture: its variables
///        renumbered in first-occurrence order and each bound at its first
///        premise (D-493).
///
/// @details
/// A compiled implication compact stores its chain in this form —
/// first-occurrence numbering over the compiled premises and the head
/// (`CompilationNormalizer::makeNormalizedEncodedKey`) — and expands to it
/// with full binding (`ImplicationBuilder::reconstructImplicationFullBind`).
/// A supplied conjecture may number its bound variables in another order, or
/// leave a numbering gap where a bound variable disappeared into a compiled
/// existence; the theorem it proves would then be registered under a spelling
/// its compact never expands to, and a chapter citing the compact could not
/// reach the theorem's `theorem` history row. Generated conjectures are
/// canonical already, so for them the call is the identity.
///
/// @param compiled A conjecture after
///                 `StructuralCompiler::compileConjecture`:
///                 every premise and the head a simple, possibly negated,
///                 atom; every argument a bound variable.
/// @return The canonical spelling.
/// @invariant The result is alpha-equivalent to @p compiled: the same premise
///            and head shapes under a bijective renaming. Every chain element
///            is simple and every argument is bound (asserted).
/// @see prepareBatch — the caller; addTheoremToMemory.
std::string canonicalConjecture(const std::string& compiled) const;

/// @brief Number the variables of an MPL text in first-occurrence order.
///
/// @details
/// Every list item of the text, between a `[` or `,` and the next `,` or
/// `]` (the arguments of an atom and the variables of a binder list), that
/// is a number is a variable. The first one met becomes `1`, the next new one
/// `2`, and so on; every occurrence of one variable gets the same number.
/// Other list items and every other byte stay as they are. Two texts that
/// differ only in the numbers of their variables, gaps in the numbering
/// included, get the same result.
///
/// @param text An MPL text in numbered form.
/// @return The text with its variables renumbered.
/// @invariant The renumbering is a bijection on the text's variables, so two
///            texts with the same result differ by a renaming only. Every list
///            of the text is closed (asserted).
/// @see dropKnownTheorems — the caller.
static std::string numberVariablesInOrder(const std::string& text);

/// @brief Remove from a batch's compiled conjectures each one that restates a
///        theorem the batch loaded as proved.
///
/// @details
/// The batch applies the theorems it loaded as proved as rules, so it would
/// prove such a conjecture again through the theorem itself: the conclusion's
/// only derivation cites the chapter's own theorem, which a chapter never
/// cites (D-715), and the theorem would be listed twice. So the conjecture
/// opens no goal block (D-809).
///
/// A conjecture is compared in the form a theorem file stores: its canonical
/// spelling (`canonicalConjecture`) expanded to base form
/// (`DefinitionExpansion::expandToBaseForm`), as a batch writes its proved
/// theorems. A loaded theorem is read as stored. Both are renumbered in
/// first-occurrence order (`numberVariablesInOrder`), so the match holds up to
/// a renaming of the variables. Nothing is compiled or minted. The kept
/// conjectures keep their order.
///
/// @param compiledConjectures The batch's conjectures after
///        `StructuralCompiler::compileConjecture`; the restating ones are
///        removed.
/// @param provedTheorems The theorems the batch loaded as proved, as read from
///        the theorem file.
/// @return Each removed conjecture with the proved theorem it restates, in the
///         conjectures' order.
/// @invariant Writes nothing but @p compiledConjectures; mints no registry
///            entry.
/// @see canonicalConjecture, numberVariablesInOrder,
///      Prover::analyzeExpressions — the caller.
std::vector<std::pair<std::string, std::string>> dropKnownTheorems(
        std::vector<std::string>& compiledConjectures,
        const std::vector<std::string>& provedTheorems) const;

/// @brief Test whether a predicate name is an anonymous compiler-generated
///        structural entity (`and`, `or`, `existence`, or `implication` followed
///        by one or more ASCII digits).
///
/// @details
/// Named predicates that merely share a prefix (for example `andGate`,
/// `orGate`, or `order`) return `false` because at least one character after
/// the prefix is not an ASCII digit. Used by `computeDefinitionDepth` so
/// structural wrappers created by compilation do not inflate definition depth.
///
/// @param name Predicate name span to classify.
/// @return `true` iff @p name equals `and`, `or`, `existence`, or `implication`
///         followed solely by one or more ASCII digits.
/// @invariant Pure; allocates nothing and mutates no state.
/// @see computeDefinitionDepth, computeConjectureStratum.
static bool isAnonymousStructuralEntity(StrSpan name);

/// @brief Compute the named definition-dependency depth of a predicate.
///
/// @details
/// Recursively walks `LogicalEntity::elements` inside @p definitions with
/// memoization in @p memo and an active-call cycle guard. Primitives, atomic
/// entities (`category == "atomic"`), and entities with empty `elements` return
/// `0`. Anonymous structural entities
/// (`isAnonymousStructuralEntity`) return the maximum depth of their body atoms
/// (`+0`). Named defined predicates with non-empty `elements` return one plus
/// the maximum depth of their body atoms (`+1`). Results that hit an active
/// cycle return `0` on the back-edge and are not stored in @p memo so cyclic
/// ancestors cannot poison unrelated entries.
///
/// @param predName    Predicate name span to measure.
/// @param definitions Compiled definition registry (read-only).
/// @param memo        Caller-owned depth cache shared across conjectures.
/// @return Definition-dependency depth, strictly below `UINT16_MAX`.
/// @invariant Read-only over @p definitions; asserts no depth overflow below
///            `UINT16_MAX - 1`.
/// @see isAnonymousStructuralEntity, computeConjectureStratum.
static uint16_t computeDefinitionDepth(
        StrSpan predName,
        const CompiledDefinitionRegistry& definitions,
        std::unordered_map<std::string, uint16_t>& memo);

/// @brief Compute the activation stratum of a compiled conjecture.
///
/// @details
/// Disintegrates @p conjecture into its premise chain and head, skips any
/// premise matching @p anchorName, and returns the maximum
/// `computeDefinitionDepth` across all remaining premises and the head.
/// Because a conjecture's premise chain contains its parent blocks' premises,
/// every premise-chain child has a stratum greater than or equal to its
/// parent.
///
/// @param conjecture  Compiled canonical conjecture string.
/// @param definitions Compiled definition registry (read-only).
/// @param memo        Caller-owned depth cache passed to `computeDefinitionDepth`.
/// @param anchorName  Optional batch anchor predicate name to skip (depth `0`).
/// @return Maximum definition depth across non-anchor premises and head.
/// @invariant Read-only over @p definitions.
/// @see computeDefinitionDepth, prepareBatch.
static uint16_t computeConjectureStratum(
        const std::string& conjecture,
        const CompiledDefinitionRegistry& definitions,
        std::unordered_map<std::string, uint16_t>& memo,
        StrSpan anchorName = StrSpan());

/// @brief Minimum remaining proof bursts required per coalesced activation
///        wave before definition-depth stratification parks any block.
static constexpr int kMinBurstsPerStratum = 16;

/// @brief Minimum active non-root, non-anchor block count required before
///        definition-depth stratification activates.
static constexpr std::size_t kMinStratifiedBlocks = 256;

/// @brief Minimum inverse Herfindahl-Hirschman effective stratum count
///        (`totalBlocks^2 / sum(waveCount^2)`) across coalesced waves required
///        before definition-depth stratification activates.
static constexpr std::size_t kMinEffectiveStrata = 6;

/// @brief Minimum active block count targeted per coalesced activation wave so
///        undersized strata merge with an adjacent wave instead of starving
///        parallel workers.
static constexpr std::size_t kMinStratumBlocks = 16;

/// @brief Structural suitability thresholds for definition-depth
///        stratification.
///
/// @details
/// Production callers use `productionStratificationPolicy()`
/// (`kMinStratifiedBlocks`, `kMinEffectiveStrata`, `kMinStratumBlocks`), the
/// default argument of the functions below; unit tests may supply explicit
/// thresholds to exercise small synthetic grids. The members have no default
/// initializers: a default argument inside the enclosing class may not use
/// them (GCC and Clang reject it).
struct StratificationPolicy {
    std::size_t minStratifiedBlocks;
    std::size_t minEffectiveStrata;
    std::size_t minStratumBlocks;
};

/// @brief The thresholds of production batches.
///
/// @return `kMinStratifiedBlocks`, `kMinEffectiveStrata` and
///         `kMinStratumBlocks`.
/// @see StratificationPolicy, selectStratificationLevels, prepareBatch.
static constexpr StratificationPolicy productionStratificationPolicy() {
    return { kMinStratifiedBlocks, kMinEffectiveStrata, kMinStratumBlocks };
}

/// @brief Classification produced by `selectStratificationLevels`.
enum class StratificationDecision : uint8_t {
    Trivial,
    Selected,
    SkippedSmallGrid,
    SkippedLowBalance,
    SkippedBudget
};

/// @brief Diagnostic summary returned by `selectStratificationLevels`.
struct StratificationSummary {
    StratificationDecision decision = StratificationDecision::Trivial;
    std::size_t totalBlocks = 0;
    std::size_t rawStrata = 0;
    std::size_t coalescedWaves = 0;
    uint64_t sumSquaredWaveSizes = 0;
    int64_t requiredBursts = 0;
};

/// @brief Coalesce undersized strata and decide whether a batch's definition-
///        depth distribution is suitable for stratified block activation.
///
/// @details
/// Groups @p blockStrata by ascending stratum value. When fewer than two raw
/// strata exist, clears @p stratumLevelsOut and returns
/// `StratificationDecision::Trivial`. Otherwise walks the ascending raw strata,
/// accumulating consecutive counts until a wave holds at least
/// `policy.minStratumBlocks` blocks and emitting its highest stratum as the
/// wave upper bound; any trailing remainder below `policy.minStratumBlocks` is
/// absorbed into the previous wave (updating its upper bound to the maximum
/// stratum so every parked block wakes by the final wave) or emitted as a sole
/// wave when no earlier wave exists.
///
/// Stratification is accepted (`StratificationDecision::Selected`) iff
/// `totalBlocks >= policy.minStratifiedBlocks`, at least two coalesced waves
/// exist, the exact integer effective stratum count satisfies
/// `(totalBlocks^2) / sum(waveCount^2) >= policy.minEffectiveStrata`, and
/// `availableProofBursts >= coalescedWaves * kMinBurstsPerStratum`. On any skip
/// decision, @p stratumLevelsOut is left empty so the batch runs unstratified
/// and leaves rolling mail-history eligibility (`I-161`) unaffected.
///
/// @param blockStrata          Activation strata of active non-root,
///                             non-anchor, non-successorCase logical blocks.
/// @param availableProofBursts Nonnegative Phase-2 proof burst budget.
/// @param stratumLevelsOut     Cleared on entry; populated with sorted unique
///                             coalesced wave upper bounds iff selected.
/// @param policy               Structural suitability and coalescing
///                             thresholds (defaults to production values).
/// @return Summary recording the decision, raw/coalesced counts, wave-size
///         sum of squares, and burst requirement.
/// @invariant Pure and deterministic: performs no I/O and mutates no grid
///            state. Asserts `availableProofBursts >= 0`,
///            `policy.minEffectiveStrata >= 2`, `policy.minStratumBlocks >= 1`,
///            and `blockStrata.size() <= UINT32_MAX`. When returning
///            `Selected`, `stratumLevelsOut.size() >= 2` and
///            `stratumLevelsOut.back()` equals the maximum stratum in
///            @p blockStrata.
/// @see prepareBatch, parkHigherStrata, Prover::maybeAdvanceStratum.
static StratificationSummary selectStratificationLevels(
    const std::vector<uint16_t>& blockStrata,
    int availableProofBursts,
    std::vector<uint16_t>& stratumLevelsOut,
    const StratificationPolicy& policy = productionStratificationPolicy());

/// @brief Park active non-root, non-anchor blocks strictly above the lowest
///        stratum in @p stratumLevels.
///
/// @details
/// For every live, active block in `permanentBodies` other than the root
/// sentinel and the batch anchor, asserts `activationStratum != UINT16_MAX`
/// and, when `activationStratum > stratumLevels[0]`, sets `isActive = false`,
/// `pendingStratumActivation = true`, and records `stratumActivationBurst =
/// proofBurstNumber` so `Prover::maybeAdvanceStratum` converts the field to
/// the exact count of bursts spent parked on wake. Logs `[STRATUM] init` to
/// `diagnosticsLog()` and `std::cout`.
///
/// @param stratumLevels    Sorted unique activation wave upper bounds (must
///                         contain at least two entries).
/// @param proofBurstNumber Batch proof-burst counter at the moment of parking
///                         (`0` at grid build, or `preIterations` after
///                         warm-up); must be nonnegative.
/// @return Number of blocks newly parked.
/// @invariant Runs single-threaded before Phase 2; never touches zero blocks
///            or already-inactive blocks.
/// @see prepareBatch, Prover::maybeAdvanceStratum.
std::size_t parkHigherStrata(const std::vector<uint16_t>& stratumLevels, int proofBurstNumber);

/// @brief Register compiled conjectures and prepare their logical-block grid.
/// @details Preserves mirror generation, registration, anchor preprocessing and startup mail order. The conjecture vector and raw-to-compiled map remain caller-owned at their original lifetimes. The conjectures arrive compiled (`StructuralCompiler::compileConjecture`, called by `Prover::analyzeExpressions`): every premise and head a simple, possibly negated, atom; `canonicalConjecture` asserts it. When @p enableStratification is true outside compressor and incubator modes, assigns each non-root, non-anchor block the minimum definition-depth stratum of the conjectures sharing it and invokes `selectStratificationLevels` with @p stratificationPolicy to coalesce undersized strata and check grid size, effective-strata balance, and burst budget; when selected, records the coalesced wave upper bounds in @p stratumLevelsOut and forces `rollingMailHistoryEnabled = false` so full mail history is preserved, and otherwise logs `[STRATUM] skipped` (for non-trivial multi-stratum grids) and leaves @p stratumLevelsOut empty. Parks higher-stratum blocks immediately when @p parkImmediately is true; otherwise leaves all blocks active so warm-up bursts run before `parkHigherStrata`.
/// @param filteredConjectures Surviving conjectures, compiled, extended with distinct mirrors.
/// @param rawToCompiled Caller-owned mapping from a compiled conjecture to its canonical spelling where the two differ.
/// @param orTheoremBuilder Mirror construction operation.
/// @param globalDependencies Existing global dependency store.
/// @param blockMailProcessor Ancestor-routing operation.
/// @param dormantLogicBlocksAtGridBuild Dormant-block observation count.
/// @param rollingMailHistoryEnabled Existing retention-policy result.
/// @param stratumLevelsOut Sorted unique coalesced activation wave upper bounds across active non-root, non-anchor blocks (empty when stratification does not apply, is disabled, or is skipped by `selectStratificationLevels`).
/// @param availableProofBursts Nonnegative Phase-2 proof burst budget for this batch; defaults to `INT_MAX` for callers without a stage limit.
/// @param enableStratification When `false`, skips definition-depth parking (used by callers running intermittent compression and conjecture filtering over the whole batch). Defaults to `true`.
/// @param parkImmediately When `true`, parks higher-stratum blocks inside `buildGrid()`; when `false`, records `stratumLevelsOut` and disables rolling mail retirement so the caller can park after warm-up via `parkHigherStrata`. Defaults to `true`.
/// @param stratificationPolicy Structural suitability and coalescing thresholds forwarded to `selectStratificationLevels`. Defaults to production values.
/// @return No value.
void prepareBatch(std::vector<std::string>& filteredConjectures, std::unordered_map<std::string, std::string>& rawToCompiled, OrTheoremBuilder& orTheoremBuilder, Dependencies& globalDependencies, BlockMailProcessor& blockMailProcessor, int& dormantLogicBlocksAtGridBuild, bool& rollingMailHistoryEnabled, std::vector<uint16_t>& stratumLevelsOut, int availableProofBursts = INT_MAX, bool enableStratification = true, bool parkImmediately = true, const StratificationPolicy& stratificationPolicy = productionStratificationPolicy());

private:

std::vector<std::string> extractSubstringsForAuxy(const std::string& expr2);

private:

std::tuple<
            std::string,
            std::vector<std::string>,
            std::string,
            std::set<std::string>,
            std::string,
            std::string
        >
            createAuxyImplication(const std::string& expr,
                const std::string& arg,
                const std::string& recArg,
                const std::set<std::string>& digitArgs,
                const std::string& anchorName);

/// @brief Build the strong-induction hypothesis of a conjecture for one
///        induction variable.
///
/// @details
/// The weak hypothesis (`createAuxyImplication`) is the conjecture at the
/// step block's fixed predecessor `rec`, with every other digit argument
/// fixed. The strong hypothesis is the conjecture at every smaller value:
/// a fresh universal variable `m` replaces the induction variable `n`
/// everywhere, and two leading premises bound it, written with atomic
/// expressions only — `(in3[m,x,n,+])` (some `x` with `m+x=n`) and
/// `!(=[m,n])` — so `m<n` (D-500).
/// Only `n` and the anchor arguments are fixed (`u_` prefix); every other
/// variable, digit arguments included, is universal, because the step uses
/// the hypothesis with changed arguments (G3 applies it at `(b,r)` for the
/// goal `(a,b)`). `n` occurs only in the two bounding premises.
///
/// The fresh names `m` and `x` are the two decimal names after the largest
/// decimal argument of the conjecture, so they collide with no conjecture
/// variable. The anchor is dropped from the chain, as in the weak builder;
/// the remaining-arguments key is formed by the same rule.
///
/// The product form is the strong step's multiplication catcher
/// (D-566): its bound premise is
/// `(in3[x,m,n,*])` (some `x` with `x·m=n`, `m` the second factor), the rest
/// unchanged. In a step block `n` is a successor, so `x·m=n` forces `x≥1`,
/// hence `m≤n`, and with `m≠n` again `m<n`.
///
/// @param expr       The conjecture (an implication whose first premise is the
///                   anchor).
/// @param arg        The induction variable `n` (a digit argument of @p expr).
/// @param anchorName The batch anchor's name, for example `AnchorFTA`.
/// @param product    Build the multiplication catcher instead of the sum form.
/// @return The tuple (hypothesis implication, its premise chain, its head,
///         the remaining-arguments key, the anchor's zero name, the anchor's
///         successor name) — the same shape as `createAuxyImplication`.
/// @invariant The hypothesis names `n` only in its first two premises; its
///            fixed names are exactly `n` and the anchor arguments.
/// @see createAuxyImplication, AnchorScopeQueries::findPlusArgNameFromAnchor,
///      addTheoremToMemory.
std::tuple<
            std::string,
            std::vector<std::string>,
            std::string,
            std::set<std::string>,
            std::string,
            std::string
        >
            createStrongAuxyImplication(const std::string& expr,
                const std::string& arg,
                const std::string& anchorName,
                bool product = false);

public:
/// @brief The lemma digits a strong step block's induction demand refuses
///        (D-502).
///
/// @details
/// A digit is a number at a slot whose configured definition set is `(1)`,
/// an element of N: the conjecture's own element variables and the anchor's
/// constants. The demand serves only the lemma's input values and combinable
/// free numeric parameter slots: a digit is allowed when it fills a configured
/// input slot (`CoreExpressionConfig::inputIndices`) or a combinable free `(1)`
/// parameter slot (`ScopeTypeResolver::isFreeNumericParamSlot`) of a
/// non-anchor premise or of the head; every other digit is refused. `rec` is
/// never a lemma digit and is refused by `hasOnlyInductionDigits` itself; sets
/// and operators are no digits and pass. A premise or head without a
/// configuration contributes nothing. For G3 (`coprime(a,b) -> bez1(a,b)`) the
/// inputs are a and b, and zero (a non-combinable parameter of `coprime`), one
/// (a non-combinable parameter of `bez1`) and two (in the anchor only) are
/// refused.
///
/// @param premises The conjecture's premise chain, the anchor premise
///                 included (compiled form).
/// @param head     The conjecture's head.
/// @param out      Receives the refused digits, ascending.
/// @param cap      Capacity of @p out (asserted, never truncated).
/// @return Number of refused digits written.
/// @invariant Reads configurations only; mints nothing.
/// @see hasOnlyInductionDigits, addTheoremToMemory,
///      AdmissionMemory::isAdmittedIntegrationDouble.
int32_t inductionParameterDigits(const std::vector<std::string>& premises,
            const std::string& head, int32_t* out, int32_t cap) const;

/// @brief Whether a lemma admits a strong triad on one of its induction
///        variables (D-594).
///
/// @details
/// The strong hypothesis states the lemma at every smaller value m with
/// every other variable universal; it serves the step only where what the
/// premises demand of the induction variable carries over to m. Every
/// non-anchor premise that contains @p variable must therefore have one of
/// three shapes:
/// - a property: every other argument is an argument of the anchor premise;
/// - a relation: exactly one other non-anchor argument, itself one of
///   @p inductionVariables;
/// - a set operator: every other non-anchor argument sits at a slot the
///   element's configuration lists as uniquely definable
///   (`CoreExpressionConfig::uniquelyDefinableIndices`) and types as a set
///   of numbers (definition set `P(1)`), as the divisor set of a number.
///
/// In addition no element of the lemma, premises and head, may be an
/// operator whose configured output slot is typed other than `P(1)`.
/// Premises that do not contain @p variable are free; an element without a
/// configuration is neither an operator nor a set operator.
///
/// @param premises               The conjecture's premise chain, the anchor
///                               premise included (compiled form).
/// @param head                   The conjecture's head.
/// @param variable               The induction variable of the strong triad.
/// @param inductionVariables     Every induction variable of the lemma
///                               (`ScopeTypes::findDigitArgs`).
/// @param inductionVariableCount Number of @p inductionVariables.
/// @return True iff the strong triad on @p variable may be built.
/// @invariant Reads configurations only; mints nothing; no heap.
/// @see addTheoremToMemory, inductionParameterDigits,
///      ScopeTypes::findDigitArgs.
bool strongInductionEligible(const std::vector<std::string>& premises,
            const std::string& head, StrSpan variable,
            const StrSpan* inductionVariables, int32_t inductionVariableCount) const;

/// @brief One predecessor-transfer lookup pattern.
/// @details Holds the required current and predecessor facts and the target.
/// A second pattern can reuse a value of an identical known application.
struct WeakTransferCheck {
    std::vector<std::string> extraPremises;
    std::vector<std::string> currentCalculations;
    std::vector<std::string> reusedPremises;
    std::string reusedTarget;
    bool reusesPredecessorRelation = false;
    std::string target;
    std::string guard;
};

/// @brief Form the predecessor-transfer requests for one weak-induction digit.
///
/// @details Follow uniquely determined operator outputs from the digit and
/// select positive named compound properties of those values or the digit.
/// Each property keeps the independently given parameters of its original
/// premise. Its transfer starts with a fresh predecessor and reconstructs
/// the prerequisite calculations, in binding order.
///
/// @param premises The compiled premise chain, starting at the batch anchor.
/// @param variable The otherwise eligible weak-induction digit.
/// @return The distinct transfer requests in original guard order.
/// @invariant Each request has a single fresh name per predecessor value.
/// @see recordTheoremSeeding, strongInductionEligible.
std::vector<WeakTransferCheck> weakTransferChecks(
    const std::vector<std::string>& premises, StrSpan variable) const;

/// @brief Check whether an ordinary row supplies the transfer.
///
/// @details Match complete atoms in any premise order with one consistent
/// injective renaming. Unused surrounding context is optional.
///
/// @param current The waiting conjecture's premises, starting with the anchor.
/// @param transfer The property pattern and supporting calculations.
/// @param premises The existing candidate's premises, starting with the anchor.
/// @param head The existing candidate's conclusion.
/// @return Whether the candidate supplies the requested transfer.
/// @invariant Reads only compiled atoms and the supplied transfer pattern.
/// @see weakTransferChecks, planWeakTransfers.
static bool matchesWeakTransfer(const std::vector<std::string>& current, const WeakTransferCheck& transfer,
    const std::vector<std::string>& premises, StrSpan head);

/// @brief Whether a lemma's premises stay the same when two of its strong
///        candidates are exchanged (D-595).
///
/// @details
/// The qualification of a lemma with two strong candidates (the induction
/// variables `strongInductionEligible` admits): their strong triads are
/// built only when the premises cannot tell the two apart, as coprime(a, b)
/// cannot; a shot that exchanges them, as Euclid's step sets (a, b) to
/// (b, a mod b), then lands in the premises again. Every non-anchor premise
/// is renamed by exchanging @p first and @p second, and the renamed
/// premises must be the original ones again, counted with multiplicity.
/// A renamed premise matches an original when both agree in negation, core
/// and every argument, except that a relation its configuration flags
/// symmetric (`CoreExpressionConfig::symmetric`) matches with its two
/// inputs in either order. The head is not read. Premises are flat
/// elements, as `strongInductionEligible` reads them.
///
/// @param premises The conjecture's premise chain, the anchor premise
///                 included (compiled form).
/// @param first    One strong candidate.
/// @param second   The other strong candidate, distinct from @p first.
/// @return True iff the premises are symmetric in @p first and @p second.
/// @invariant Reads configurations only; mints nothing; no heap.
/// @see strongInductionEligible, addTheoremToMemory.
bool strongPremiseSymmetric(const std::vector<std::string>& premises,
            StrSpan first, StrSpan second) const;

public:

/// @brief Register one conjecture in the grid and seed its blocks at once.
///
/// @details
/// `recordTheoremSeeding` followed by `runRecordedSeeding(0)`: the blocks are
/// created and their seed work runs on the calling thread, in the order it is
/// recorded, before the call returns. For callers that register a single
/// conjecture; `prepareBatch` records every conjecture of the batch first and
/// seeds them together on the worker slots.
///
/// @param expr            The conjecture (compiled, canonical).
/// @param memory          The block the premise chain starts below (the root).
/// @param iteration       Iteration stamped on the seeded statements.
/// @param proved          Must be false: registration accepts conjectures only.
/// @param dependencyTable The batch's dependency table.
/// @return Nothing.
/// @see recordTheoremSeeding, runRecordedSeeding.
void addTheoremToMemory(const std::string& expr,
            Memory& memory,
            int iteration,
            bool proved,
            Dependencies& dependencyTable);

/// @brief Register and seed a complete ordinary conjecture pool on this thread.
///
/// @details Shares the production checker-role prepass. All rows retain their
/// ordinary seed work and proof routes permitted by that role.
///
/// @param conjectures The compiled, canonical ordinary rows.
/// @param memory The block below which their premise chains begin.
/// @param iteration The seed iteration.
/// @param dependencyTable The batch's dependency records.
/// @return Nothing.
/// @invariant All rows of this call participate in the checker lookup.
/// @see addTheoremToMemory, prepareBatch.
void addTheoremsToMemory(const std::vector<std::string>& conjectures, Memory& memory, int iteration,
    Dependencies& dependencyTable);


/// @brief Record one ordinary conjecture's seed tasks on its own.
///
/// @details A one-row pool has the same checker-role lookup as a batch.
///
/// @param expr The compiled canonical conjecture.
/// @param memory The block below which its premise chain begins.
/// @param iteration The seed iteration.
/// @param proved Must be false for conjecture registration.
/// @param dependencyTable The batch's dependency records.
/// @return Nothing.
/// @invariant Records tasks without running them.
/// @see addTheoremsToMemory, runRecordedSeeding.
void recordTheoremSeeding(const std::string& expr, Memory& memory, int iteration, bool proved,
    Dependencies& dependencyTable);

private:
struct WeakTransferRowPlan {
    bool checker = false;
    std::map<std::string, std::vector<WeakTransferGuard>> digits;
};

/// @brief Plan existing checker roles and their matched weak guards.
///
/// @details Index positive property heads and gather matching ordinary rows
/// before either induction kind is registered.
///
/// @param conjectures Canonically compiled ordinary batch rows.
/// @param dependencies Receives batch-local checker identities.
/// @return One row plan per conjecture, in input order.
/// @invariant Registers no proof work.
/// @see matchesWeakTransfer, recordTheoremSeeding.
std::vector<WeakTransferRowPlan> planWeakTransfers(const std::vector<std::string>& conjectures,
    Dependencies& dependencies);

/// @brief Create a conjecture's blocks and record their seed work.
///
/// @details
/// Walks the conjecture's premise chain, creating each missing premise block,
/// the induction triads, the contradiction blocks and the batch-wide records
/// (dependency table, recursion counters, typed-equality entities,
/// diagnostics) at once. Every write into a block after its creation — the
/// seeds, history lines, rule installs, admission filings and flags — is
/// appended to `seedTasks` as a task bound to that block, in the order it is
/// written; a goal seed's task also names the block that owns the goal's
/// numeral (`AdmissionMemory::goalAdmissionBlock`), whose admission map the
/// goal writes. The goal step adds a row to `directTheorems`. Nothing is seeded
/// until `runRecordedSeeding` (D-650). The induction triads run on the
/// conjecture's digit arguments (`ScopeTypeResolver::findDigitArgs`), except a
/// twin partner and a variable at a slot its interface marks as never inducted
/// on (`ScopeTypeResolver::occursAtNoInductionSlot`,
/// D-795), which gets no triad, weak
/// or strong, and a `[induction slot]` line in the run diagnostics log.
///
/// @param expr               The conjecture (compiled, canonical).
/// @param memory             The block the premise chain starts below (the root).
/// @param iteration          Iteration stamped on the seeded statements.
/// @param proved             Must be false: registration accepts conjectures only.
/// @param dependencyTable    The batch's dependency table.
/// @param transferPlan       Checker role and weak guard matches in this pool.
/// @param conjectureStratum  Definition-depth stratum minimized onto every non-root,
///                           non-anchor block created or visited for @p expr.
/// @return Nothing.
/// @invariant Writes no block other than by creating it or minimizing `activationStratum`; reads no seeded state.
/// @see runRecordedSeeding, addTheoremToMemory, prepareBatch, computeConjectureStratum.
void recordTheoremSeeding(const std::string& expr,
            Memory& memory,
            int iteration,
            bool proved,
            Dependencies& dependencyTable, const WeakTransferRowPlan& transferPlan,
            uint16_t conjectureStratum = 0);

public:
/// @brief Whether a premise block has at least one direct-proof child block
///        (another conjecture extends its premise chain).
///
/// @details
/// Queries `simpleMapStore.anyChild` for a child whose `directProofBlock` flag
/// is set. The query reads only the frozen routing edges and shell flag after
/// all conjectures of the batch have been registered, so it is thread-safe,
/// non-recursive, allocates nothing, and never accesses deloadable per-block
/// arenas. Used during recorded seeding to keep head-only fixed-constant copy
/// axioms off shared premise blocks (D-1204).
///
/// @param block The premise block to inspect (asserted non-null).
/// @return True iff at least one child edge reaches a `directProofBlock`.
/// @invariant Pure read over `simpleMapStore` and child `Memory::directProofBlock`.
/// @see recordTheoremSeeding, runRecordedSeeding.
bool premiseBlockIsShared(const Memory* block) const;

/// @brief Run the recorded seed work, then publish the directly proved
///        conjectures.
///
/// @details
/// First caches `Memory::sharedPremiseBlock` single-threaded for every
/// `directProofBlock` in `permanentBodies` via `premiseBlockIsShared`, before
/// any seed tasks run. With @p workerSlots 0 the tasks run on the calling thread in recorded
/// order. Otherwise `runBlockTasksInOrder` runs them on worker slots
/// `0 .. workerSlots-1`, every block's tasks in recorded order, and releases
/// the slot's scratch after each task (every staging window closed inside the
/// task). A goal admission whose climb leaves its task's blocks (a sub-goal
/// registered inside a seed) is deferred during the sweep and replayed after
/// it by `AdmissionMemory::drainGridBuildAncestorAdmissions`, in the drain's
/// fixed order. Then each `directTheorems` row whose goal block already knew
/// the head is published to the global theorem list, in registration order.
/// Both lists are empty afterwards.
///
/// @param workerSlots Number of worker slots, or 0 for the calling thread.
/// @return Nothing.
/// @invariant Every block's own writes happen in the order
///            `recordTheoremSeeding` recorded them; deferred ancestor
///            admissions land after the sweep; the global theorem list grows
///            in registration order.
/// @see recordTheoremSeeding, runBlockTasksInOrder,
///      TheoremPublisher::appendGlobalTheorem.
void runRecordedSeeding(unsigned workerSlots);

/// @brief Free bytes of the RAM limit below which the grid build moves a
///        finished block to the SSD.
///
/// @details
/// The steward's reserve (`steward::kReserveBlocks` main-pool blocks), the
/// level at which it starts to evict during a burst. A unit test sets another
/// value with `setBuildEvictionReserveForTest`.
///
/// @return The reserve in bytes, at least 0.
/// @see evictBuiltBlock, MemorySteward.
int64_t buildEvictionReserveBytes() const;

/// @brief Set the reserve of `buildEvictionReserveBytes` (test seam).
/// @param bytes The reserve in bytes; negative restores the default.
/// @return Nothing.
void setBuildEvictionReserveForTest(int64_t bytes) { buildEvictionReserveOverride_ = bytes; }

/// @brief Blocks the grid build moved to the SSD since the builder was made.
/// @return The count, at least 0.
int64_t builtBlocksEvicted() const { return builtBlocksEvicted_.load(std::memory_order_relaxed); }

/// @brief Move a block the grid build has finished writing to the SSD when
///        the run's RAM is short.
///
/// @details
/// No steward exists before `prove()`, so without this the grid build holds
/// every block in RAM and a grid larger than the RAM limit stops with
/// "RAM exhausted" before the first burst. The block's containers are written
/// as a raw image and its pool blocks returned; its claim word becomes
/// `Dumped`, the state in which the burst loop and the seams after it already
/// find evicted blocks. Nothing is moved while the RAM budget has more free
/// bytes than `buildEvictionReserveBytes`, when the run forbids SSD deload, or
/// for a block that is not active (its reload door is the export's).
///
/// @param block A resident block no later build step writes without loading
///              it first (`loadBuiltBlock`).
/// @return True when the block was moved to the SSD.
/// @invariant On true: the block is not resident and its claim is `Dumped`.
/// @see bindSeedEviction, loadBuiltBlock, MemorySteward::evictOneForReload.
bool evictBuiltBlock(Memory& block);

/// @brief Let the seeding sweep evict each childless block after its last
///        seed task.
///
/// @details
/// Wraps the recorded seed tasks: the task that is the last one naming a
/// block offers that block to `evictBuiltBlock` when its work is done. A
/// block with a child stays in RAM: the seeds of the blocks below it read it,
/// and the deferred ancestor admissions are written to it after the sweep.
/// The root stays too. Without SSD deload the tasks are left as recorded.
///
/// @return Nothing.
/// @invariant Every task's recorded work runs exactly as before; only what
///            happens after the last task of a childless block is added.
/// @see runRecordedSeeding, evictBuiltBlock.
void bindSeedEviction();

/// @brief Bring a block the grid build evicted back for one build step.
///
/// @details
/// The steward-free seam door of the grid build (compare
/// `TheoremPublisher::conjectureOpen`). A resident block is left alone. A cold
/// block is reloaded: fully for a step that writes it, without its derived
/// indexes for a pure read.
///
/// @param block    The block the step is about to touch.
/// @param forWrite Whether the step writes the block.
/// @return True when the block was cold; the caller then ends the step with
///         `unloadBuiltBlock`.
/// @invariant The block is resident on return; a cold block's claim is
///            `Dumped` (the build evicted it).
/// @see unloadBuiltBlock, evictBuiltBlock.
bool loadBuiltBlock(Memory& block, bool forWrite);

/// @brief Return a block `loadBuiltBlock` reloaded to the SSD.
///
/// @details
/// After a step that wrote the block its image is written again; after a pure
/// read the image on disk is still exact and the blocks are only released.
/// The claim word stays `Dumped`.
///
/// @param block   The block `loadBuiltBlock` reported cold.
/// @param written Whether the step wrote the block.
/// @return Nothing.
/// @invariant The block is not resident on return.
/// @see loadBuiltBlock.
void unloadBuiltBlock(Memory& block, bool written);

public:
/// @brief Whether a head-switched mirror is the SAME statement as
///        its source up to a renaming of bound variables — the
///        normalize-recognize-skip test of the mirror pre-emit.
///
/// @details
/// A conjecture of the totality shape — symmetric binder prefix,
/// identically-guarded element binders — head-switches into an
/// alpha-variant of itself (rename 9↔10 and the two `(in[·,1])`
/// binder blocks exchange); scheduling that mirror as its own
/// conjecture grid proves the identical statement twice. The test:
///
/// 1. Disintegrate both strings into (chain, head); equal chain
///    lengths required.
/// 2. Derive the candidate variable bijection π from the
///    token-aligned pairing of the two heads: the delimiter
///    skeletons must match byte-for-byte, and every differing token
///    pair must be two BOUND variables, accumulated into a
///    consistent bijection (identity pairs of bound variables are
///    recorded too; unconstrained bound variables complete as
///    identity).
/// 3. Verify π globally: the π-image of the source's chain links
///    (premise plus bound-var list, token-boundary substitution)
///    must equal the mirror's links as a MULTISET. Multiset — not
///    sequence — because the renaming legitimately exchanges
///    identically-shaped binder blocks; both strings are
///    well-formed theorems, so each side's own binder order is
///    scope-legal and multiset equality under π is statement
///    equality.
///
/// A structural mismatch anywhere (head skeletons differ, a
/// non-bound token differs, π inconsistent, chain multisets differ)
/// returns false — the mirror is a genuinely different statement
/// (the Peano or0 parents) and stays scheduled.
///
/// @param original The source conjecture (compiled form).
/// @param mirror   Its `headSwitchOne` output (compiled form).
/// @return True iff the mirror is an alpha-variant of the source.
/// @invariant Pure — no analyzer state is read beyond
///            `coreExpressionMap` (the disintegration walk) and no
///            state is written.
/// @see headSwitchOne — the mirror producer; the pre-emit block in
///      `analyzeExpressions` — the sole production caller.
bool mirrorIsAlphaVariant(const std::string& original,
                                  const std::string& mirror) const;

private:

void prefillIntegrationMapsRecursive(Memory* mb);

public:
//#pragma optimize("", off)

/// @brief Grid-wide axed-anchor pre-pass: walk the LB tree once; outside
///        recursion subtrees every LB under the batch anchor mints its
///        axed x-names into `intAxedVariables` AND registers its
///        x-substituted anchor expression as a `{-1}`-tier statement with
///        an `anchor handling` history line; recursion subtrees take one
///        of two containment modes (set-only, or the anchor-numeral
///        mode, which holds the copied anchor like a block outside
///        recursion).
///
/// @details
/// For each LB whose ancestor chain reaches the batch anchor LB, the pass
/// collects two trace sets: `ownTraceVariables` (every argument cited by the
/// chain's `exprKey`s plus hypothetical assumption arguments from the LB's own
/// queued goals `intToBeProved` via `collectGoalAssumptionArgs`) and
/// `doorTraceVariables` (every argument in `ownTraceVariables` plus
/// hypothetical assumption arguments from ancestor LBs' queued goals).
/// `ownTraceVariables` determines which `(1)`-typed slots are x-copied in this
/// LB's own copied-anchor statement (preventing both ancestor-goal leakage and
/// unnecessary copies on `atomic` or `existence` goals), while
/// `doorTraceVariables` mints `intAxedVariables` (slot value `6` becomes `x6`)
/// so every descendant's armed door stays a superset of every ancestor's
/// copied anchor (D-272, D-788, D-1106).
/// The x-copy is the anchor-premise completion for rules whose element
/// arguments collide with anchor slot values (the element-vs-anchor-slot
/// collision, I-36 family); the minted axed set makes the containment checks —
/// the `addExprToMemoryBlock` prologue, the `addStatement` door, and the
/// orbit-commit refusal — drop every DERIVED x-citing deposit, so the copies
/// never breed x-facts. The statement write is direct — deliberately bypassing
/// those doors.
///
/// Recursion subtrees (D-272,
/// I-188): a block-#1 root whose goal (the
/// theorem head, queued verbatim at creation) cites a `(1)`-typed anchor
/// slot value as a combinable argument (`goalCitesSlotValueAsArgument`)
/// puts its whole subtree in the ANCHOR-NUMERAL mode: every LB mints its
/// axed names and registers its own copied anchor, as outside recursion,
/// so the armed doors refuse every derived x-citing deposit, the mailed
/// ancestor form included, and the x-names stay in the copied anchor
/// (D-788). Every other recursion subtree — block-#2
/// `_induction_` side-chains always included — is SET-ONLY: axed names
/// minted, no statement, the mailed ancestor form refused at the armed
/// door (a descendant's trace-accumulated axed set is a superset of its
/// ancestors'), keeping those induction sub-blocks entirely x-free.
///
/// @param mb Subtree root to process; the sole production caller passes
///           the grid root once per grid build (from `buildGrid`).
/// @param axedMode Threaded subtree mode: 0 outside recursion subtrees,
///                 1 set-only containment, 2 anchor-numeral mode
///                 (see the mode comment in the body); callers pass 0.
/// @invariant Registration is level-tier `{-1}` (definitional, not
///            derived) and dedup-guarded by the `intKnownStatements`
///            lookup, so re-walks never double-register.
/// @see `addExprToMemoryBlock` — the axed-containment door; SwDD
///      `20_core_concepts/06_anchors_and_scopes.md`.
void prehandleAnchor(Memory* mb, int axedMode = 0);

/// @brief Map each `(1)`-typed slot value of a batch-anchor expression that a
///        trace cites to its x-copy name.
///
/// @details
/// The anchor's slots are typed by `anchorInfo.definitionSets`; a slot typed
/// `(1)` (an element of the base domain, such as `i0` or `i1`) is copied
/// when its value in @p anchorExprKey is one of @p traceVariables and is not
/// already an x-name: value `6` maps to `x6`. Every `(1)`-typed slot value is
/// also collected into @p slotValues, the input of the anchor-numeral test.
/// The copies let a rule bind an element argument to an anchor slot value
/// (the element-versus-anchor-slot collision, I-36 family).
///
/// @param anchorExprKey The batch anchor expression as a theorem states it,
///        with `anchorInfo.arity` arguments.
/// @param traceVariables Every argument the trace cites: the exprKeys between
///        an LB and its anchor LB.
/// @param slotValues Receives every `(1)`-typed slot value; cleared first.
/// @return Original slot value to x-copy name, for the cited slots only.
/// @invariant Every `(1)`-typed slot index lies inside the anchor's argument
///            list (asserted).
/// @see prehandleAnchor.
std::map<std::string, std::string> axedAnchorReplacements(
    const std::string& anchorExprKey, const std::set<std::string>& traceVariables,
    std::set<std::string>& slotValues) const;

/// @brief Mint an LB's axed names and, when asked, register its axed anchor
///        statement with an `anchor handling` history line.
///
/// @details
/// Each x-copy in @p replacementMap is minted into `intAxedVariables`, which
/// arms the containment doors against derived x-citing deposits. With
/// @p withStatement and a non-empty map, the anchor expression with every
/// copied value replaced is registered on the LB as a `{-1}`-tier
/// (non-derived) statement at `main`, written directly past the doors, and,
/// with history on, its `anchor handling` origin cites @p anchorExprKey on
/// the same LB, so `buildStack` resolves any firing that cites the axed
/// anchor. A statement already known is not registered again.
///
/// @param mb The LB to write; only its own interners and statement stores.
/// @param anchorExprKey The original anchor expression.
/// @param replacementMap Original slot value to x-copy name
///        (`axedAnchorReplacements`).
/// @param withStatement Whether to register the statement and history line
///        (modes 0 and 2 of `prehandleAnchor`) or only to mint the names (set-only
///        containment).
/// @return Nothing.
/// @invariant Writes only @p mb; registration is dedup-guarded by the
///            `intKnownStatements` lookup.
/// @see prehandleAnchor.
void registerAxedAnchor(Memory& mb, const std::string& anchorExprKey,
    const std::map<std::string, std::string>& replacementMap, bool withStatement);

/// @brief Give a check block of the conjecture filter the anchor handling a
///        conjecture's goal block receives in the main prover.
///
/// @details
/// In the main prover a conjecture's goal block lies under the anchor LB
/// below the chain of its premise LBs, and `prehandleAnchor` x-copies the
/// `(1)`-typed anchor slots whose values those premises cite. A check block
/// holds its facts at `main` in one root block, so the same trace is the
/// arguments of every fact after the anchor: the anchor definition's atoms
/// and the conjecture's premises. The copied anchor, registered as a
/// non-derived statement with an `anchor handling` history line, frees the
/// slot values for the rules' lemma variables, so a rule binds a variable
/// to the value `1` (the element-versus-anchor-slot collision, I-36
/// family). A compressor node holds no copy, because a later batch must
/// redo every step a compressor node takes (D-718); dropping a conjecture
/// is no such step (D-757). The goal does not count; unlike `prehandleAnchor`
/// in the main prover (which also traces hypothetical assumptions from queued
/// goals via `collectGoalAssumptionArgs`), check blocks trace facts only.
///
/// @param block The check block, seeded with its facts and goal; a root
///        block.
/// @param facts The block's facts in chain order, the batch anchor first.
/// @return Nothing.
/// @invariant Compression is active and @p block is a root (asserted);
///            @p facts starts with the batch anchor (asserted); writes only
///            @p block, so it runs on a worker slot during the filter's
///            parallel setup.
/// @see prehandleAnchor, axedAnchorReplacements, registerAxedAnchor,
///      filterRedundantConjectures.
void handleCheckBlockAnchor(Memory& block, const std::vector<std::string>& facts);

/// @brief Whether a goal cites a `(1)`-typed anchor slot value as a
///        combinable argument: the trigger of the anchor-numeral
///        exception.
///
/// @details
/// The goal is expanded to base form (`DefinitionExpansion::expandToBaseForm`
/// unfolds every compiled `and` / `or` / `implication` / `existence` name),
/// so every remaining atom `(name[args])` names a configured expression.
/// An argument equal to a slot value counts only when its position is
/// combinable in that expression's `definition_sets`, the flag the
/// conjecturer generalises over. A fixed definition parameter (the flag
/// off, as `nontrivialFactor`'s lower bound `i2` or `prime`'s `i1` and
/// `i2`) belongs to the definition and is no value the theorem is about,
/// so it never triggers the exception (D-548).
/// Quantifier lists `(>[...]` are no atoms and are skipped.
///
/// @param goal The goal text as queued (compiled or base form).
/// @param slotValues The batch anchor's `(1)`-typed slot values.
/// @return True when some atom cites a slot value at a combinable position.
/// @invariant Every atom of the base form names a configured expression
///            whose `definition_sets` covers each argument position
///            (asserted).
/// @see prehandleAnchor (the caller); I-188.
bool goalCitesSlotValueAsArgument(const std::string& goal,
    const std::set<std::string>& slotValues) const;

/// @brief Collect anchor-bound argument names appearing inside hypothetical
///        assumptions opened when proving @p goal, iteratively without
///        leaking local bound variables.
///
/// @details
/// Uses an iterative worklist over positive simple atoms (`compiledEntity`):
/// - `"atomic"` and `"existence"` goals open no hypothetical sub-premises and
///   contribute nothing.
/// - `"and"` pushes each positive simple conjunct onto the worklist with
///   substituted parameters.
/// - `"implication"` inserts substituted formal-parameter arguments of all
///   premises (`elements[0 .. size - 2]`) into @p out and pushes a positive
///   simple conclusion (`elements.back()`) onto the worklist.
/// - `"or"` inserts substituted formal-parameter arguments of every disjunct
///   into @p out (hypothetical premises assumed negated under OR-integration).
/// Local bound variables absent from the enclosing `LogicalEntity` signature
/// map to empty strings so they never alias outer anchor slot indices.
///
/// @param goal Queued goal text from `intToBeProved`.
/// @param out Set receiving every collected outer-bound assumption argument
///            (cumulative; caller clears if a fresh set is desired).
/// @return Nothing.
/// @invariant @p goal is non-empty, every reached positive simple entity
///            resolves in `definitions.compiledEntity`, `"and"` /
///            `"implication"` elements are non-empty simple expressions,
///            expansion is acyclic (asserts per-path depth at most `128`,
///            with `(name, actualArgs)` state deduplication), and signature
///            arities match actual argument counts (all asserted).
/// @see prehandleAnchor, goalCitesSlotValueAsArgument.
void collectGoalAssumptionArgs(const std::string& goal,
    std::set<std::string>& out) const;

public:
/// @brief Tear down the LB grid at batch end — delete every child Memory and
///        reset the root's grid links. See the declaration for the full
///        contract.
///
/// @details
/// The four `HashMemory` instances per LB are arena-backed (every cold map
/// on the cold `lbMemory.manager`) yet declared before that arena, so their
/// `~PagedVector` would otherwise `freePage` on a dead arena. Empty each LB's
/// cold maps while the arena is alive — children before `delete`, the root in
/// place — then drop the grid links. A deload-released LB is already empty, so
/// the release is residency-gated.
void destroyGrid();
private:

AdmissionMemory& admissionMemory;
const ce::AnchorInfo& anchorInfo;
AnchorScopeQueries& anchorScopeQueries;
LogicBlockIdentity& blockIdentity;
Memory& body;
const CompiledDefinitionRegistry& definitions;
HashRuleInstaller& hashRuleInstaller;
ImplicationSubproofs& implicationSubproofs;
InductionUsefulness& inductionUsefulness;
IntegrationProcessor& integrationProcessor;
LbStore& lbStore;
MailLog& mailLog;
const ProverParameters& parameters;
std::vector<Memory*>& permanentBodies;
ScopeTypeResolver& scopeTypes;
SimpleMapStore& simpleMapStore;
StatementMemory& statementMemory;
TheoremPublisher& theoremPublisher;
TheoremStore& theoremStore;
// The grid build's seed work, recorded by `addTheoremToMemory` in the order
// it used to run and run by `prepareBatch` on worker threads, every block's
// tasks in that order (D-650).
std::vector<BlockTask> seedTasks;
// One row per registered conjecture, in registration order: the theorem its
// goal step publishes directly when the goal block already knows the head.
// The goal step's task fills the row; `prepareBatch` publishes the filled rows
// in this order after the seeding.
struct DirectTheorem {
    std::string theorem;
    const Memory* producer = nullptr;
    bool known = false;
};
std::vector<DirectTheorem> directTheorems;
Dependencies* transferDependencies = nullptr;
// The test value of `buildEvictionReserveBytes`, or negative for the default.
int64_t buildEvictionReserveOverride_ = -1;
// Blocks `evictBuiltBlock` moved to the SSD (seed workers count at once).
std::atomic<int64_t> builtBlocksEvicted_{ 0 };
};
}
#include "../proof/theorem_publisher.hpp"
#include "../proof/induction_usefulness.hpp"
namespace gl {
}
