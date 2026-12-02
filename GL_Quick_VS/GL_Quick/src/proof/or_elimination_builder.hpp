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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
class TheoremPublisher;
namespace tests { struct OrEliminationBuilderFixture; }

/// @brief What the last license probe of the or-elimination seam read.
///
/// @details
/// Owned by the `Prover` beside the seam's other ledgers; read and written
/// only on the single-threaded phase-4 barrier seam. A probe loop reads the
/// row texts of `globalTheoremList` and, through `compiledEntity` and
/// `flattenRegistryOrLeaves`, the or entities of the compiled-definition
/// registry. The record keeps the row texts present at the start of the
/// last executed probe loop and the registry's entry count at that point.
/// While no pair is filed, no row text outside `rows` appears and the
/// entry count is unchanged, a new probe loop would find no license for
/// any parked pair, so `constructOrEliminationInRun` skips it
/// (D-685).
///
/// Fields: `probed` is false until the first probe loop of the batch;
/// `rows` holds the row texts at the start of the last probe loop;
/// `registryEntries` holds `CompiledDefinitionRegistry::entries().size()`
/// at that point.
///
/// @invariant The registry only gains entries while a batch proves (its
///            erasures belong to compilation and loading), so an unchanged
///            entry count means an unchanged registry for the probe.
struct OrEliminationProbeRecord {
    bool probed = false;
    std::unordered_set<std::string> rows;
    std::size_t registryEntries = 0;
};

/// @brief One licensing candidate of the or-elimination probe: a row of
/// `globalTheoremList` whose head is an or entity with exactly two leaves.
///
/// @details
/// Fields: `row` is the row text (the citation of a license);
/// `premises` is its premise chain, root first; `leaf0` and `leaf1` are
/// the entity's registry leaves instantiated with the head's arguments,
/// in `flattenRegistryOrLeaves` order.
struct OrEliminationCandidate {
    std::string row;
    std::vector<std::string> premises;
    std::string leaf0;
    std::string leaf1;
};

/// @brief The candidates of one probe loop, bucketed by the shape of
/// their two leaves.
///
/// @details
/// Fields: `candidates` in list order; `buckets` maps
/// `orEliminationPairKey(leaf0, leaf1)` to candidate positions in list
/// order; `indexedRows` is the number of leading `globalTheoremList` rows
/// already examined. Built at the first probe of a loop and extended
/// before each probe by the rows appended since, so every probe sees the
/// rows a full scan of the list would see.
struct OrEliminationCandidateIndex {
    std::vector<OrEliminationCandidate> candidates;
    std::unordered_map<std::string, std::vector<std::size_t>> buckets;
    std::size_t indexedRows = 0;
};

/// @brief Or Elimination Builder operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class OrEliminationBuilder {
friend struct tests::OrEliminationBuilderFixture;
public:
/// @brief Bind the or elimination builder operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param fullTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param orElimBuiltByPair Borrowed std::vector interface or state; must outlive this component.
/// @param orElimCitedOrByMerged Borrowed std::vector interface or state; must outlive this component.
/// @param orElimGuardIndex Borrowed std::vector interface or state; must outlive this component.
/// @param orElimInRunScannedRows Borrowed std::vector interface or state; must outlive this component.
/// @param orElimPendingPairs Borrowed std::vector interface or state; must outlive this component.
/// @param orElimProbeRecord Borrowed record of the last license probe; must outlive this component.
/// @param orRuleCompiler Borrowed OrRuleCompiler interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param theoremListMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param theoremPublisher Borrowed TheoremPublisher interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
OrEliminationBuilder(const CompiledDefinitionRegistry& definitions, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& fullTheoremList, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList, std::map<std::pair<std::string, std::string>, std::string>& orElimBuiltByPair, std::map<std::string, std::string>& orElimCitedOrByMerged, std::map<std::string, std::vector<std::pair<std::string, std::string>>>& orElimGuardIndex, std::unordered_set<std::string>& orElimInRunScannedRows, std::vector<std::array<std::string, 4>>& orElimPendingPairs, OrEliminationProbeRecord& orElimProbeRecord, OrRuleCompiler& orRuleCompiler, const ProverParameters& parameters, ProofHistory& proofHistory, std::mutex& theoremListMutex, TheoremPublisher& theoremPublisher);

private:
/// @brief Token-aligned variable unification of two compiled
/// expressions — the or-elimination license probe's comparator.
///
/// @details
/// Walks @p a and @p b as alternating delimiter runs and token runs
/// (`[A-Za-z0-9_]+`). Delimiter runs must match byte-for-byte —
/// this makes polarity literal (a `!` present on one side only
/// fails the walk, I-175). Token pairs: a numeric token with value
/// >= 9 is a bound non-anchor variable and binds through the
/// @p forward / @p reverse maps (a consistent bijection across the
/// whole call sequence — both maps are caller-owned and shared
/// across the two disjunct alignments and the side-premise images);
/// every other token — operator names, `u_` tokens, anchor-slot
/// numerals 1..8 — must be byte-equal (anchor slots are pinned by
/// the shared `Anchor<...>[1..8]` authoring convention).
///
/// Both verdicts are contractual: `true` = the bijection extends,
/// `false` = the expressions do not align (a defined mismatch the
/// caller skips, not a failure state).
///
/// @param a       First expression (or-theorem side).
/// @param b       Second expression (variant-guard side).
/// @param forward Accumulated a→b variable bindings (extended).
/// @param reverse Accumulated b→a variable bindings (extended).
/// @return True iff the walk completes with a consistent bijection.
/// @see `findOrEliminationLicense` — sole caller.
static bool alignOrEliminationExprs(const std::string& a,
                                            const std::string& b,
                                            std::map<std::string, std::string>& forward,
                                            std::map<std::string, std::string>& reverse);

private:
/// @brief The bucket key of a pair of expressions: both with their
/// bound variables masked, as an unordered pair.
///
/// @details
/// Masking walks the expression as `alignOrEliminationExprs` does —
/// delimiter characters and token runs (`[A-Za-z0-9_]+`) — and replaces
/// every token that comparator binds (all digits, value 9 or more) by
/// `#`; delimiters and every other token (operator names, `u_` tokens,
/// anchor slots 1 to 8) stay as they are. The two masks are joined in
/// byte order with the separator `\x1f`.
///
/// `alignOrEliminationExprs(a, b)` succeeds only when the delimiters and
/// unbound tokens of `a` and `b` agree position by position and bound
/// tokens face bound tokens, so aligned expressions have equal masks. A
/// candidate whose leaves align with two guards in either order therefore
/// has the guards' key: the key is a necessary condition of a license,
/// never a sufficient one (`(=[9,9])` and `(=[9,10])` share a key).
///
/// @param left  First expression.
/// @param right Second expression.
/// @return The masks of @p left and @p right in byte order, joined by `\x1f`.
/// @see `findOrEliminationLicense` — probes only the bucket of this key.
/// @see `alignOrEliminationExprs` — the comparator whose tokenization
///      and bound-variable rule the mask copies.
static std::string orEliminationPairKey(const std::string& left,
                                        const std::string& right);

/// @brief Extend a probe loop's candidate index by the rows appended to
/// `globalTheoremList` since its last extension.
///
/// @details
/// Reads the rows at positions `index.indexedRows` onwards under the
/// theorem-list mutex and advances `index.indexedRows` to the list size.
/// Each such row is disintegrated once; it is a candidate iff its head's
/// core resolves through `compiledEntity` to an or-category entity with
/// exactly two registry leaves (`flattenRegistryOrLeaves`) and the
/// signature and the head have equally many arguments. A candidate keeps
/// its row text, its premises and its two leaves instantiated with the
/// head's arguments, and joins the bucket of
/// `orEliminationPairKey(leaf0, leaf1)`; candidates and bucket entries
/// follow list order.
///
/// Within one probe loop rows are only appended (the vacuous retraction
/// runs earlier in the barrier), so the positions already indexed are
/// exactly the rows already examined.
///
/// @param index The probe loop's candidate index (extended in place).
/// @return Nothing.
/// @invariant `globalTheoremList` never shrinks below `index.indexedRows`
///            during one probe loop (asserted).
/// @see `findOrEliminationLicense` — the consumer.
void indexOrEliminationCandidates(OrEliminationCandidateIndex& index) const;

/// @brief Find a proved or theorem licensing the merge of two
/// guard premises; empty string = the defined no-license verdict.
///
/// @details
/// Probes the candidates in the bucket of
/// `orEliminationPairKey(guardA, guardB)` in list order (deterministic —
/// the first licensing row wins the citation). A candidate outside that
/// bucket cannot align with the guards, so the first licensing row of the
/// bucket is the first licensing row of the whole list. A candidate
/// licenses the pair iff its two instantiated leaves align with
/// (@p guardA, @p guardB) in either order under ONE variable bijection
/// (`alignOrEliminationExprs`), and every premise of the or-theorem row
/// is covered. Its image under the bijection is byte-present in
/// @p commonChain; or it is a typing `(in[v,X])` the common chain implies
/// through the compiled definitions (`premisesTypeVariable`); or it is a
/// typing known at `main` of a variant's goal block when the variant
/// registered (`TheoremPublisher::typingKnownAtGoalBlock`), which the merged
/// theorem then states as a premise in the dropped guard's place
/// (@p addedTypings). A variable that only occurs in a premise that types
/// nothing (`=`, a negation) is not typed by that occurrence: `(1)` is the
/// universe, of which `N` is a subset (D-684).
///
/// The empty return is a contractual verdict, not a failure
/// sentinel (the `headSwitchOne` precedent): a licenseless pair
/// parks and is re-probed when the probe runs again.
///
/// @param guardA       First guard premise (variant A's innermost).
/// @param guardB       Second guard premise (variant B's innermost).
/// @param commonChain  The variants' shared premise chain
///                     (root-first, guard excluded).
/// @param index        The probe loop's candidate index, extended to the
///                     current end of `globalTheoremList`.
/// @param variantA     Variant A's theorem row (its goal-block record is read).
/// @param variantB     Variant B's theorem row (its goal-block record is read).
/// @param addedTypings Receives, for the licensing row, the typings the
///                     merged theorem states in the guard's place, in
///                     or-theorem premise order; cleared first.
/// @return The licensing or-theorem row, or "" if none exists yet.
/// @see `constructOrEliminationInRun` — sole caller.
/// @see `indexOrEliminationCandidates` — builds @p index.
/// @see `alignOrEliminationExprs` — the comparator.
/// @see `premisesTypeVariable` — the implied typing.
std::string findOrEliminationLicense(const std::string& guardA,
                                     const std::string& guardB,
                                     const std::vector<std::string>& commonChain,
                                     const OrEliminationCandidateIndex& index,
                                     const std::string& variantA,
                                     const std::string& variantB,
                                     std::vector<std::string>& addedTypings);

public:
/// @brief Whether a premise chain implies that a variable is a member
/// of a set, through the compiled definitions.
///
/// @details
/// A premise implies `variable ∈ set` when it is that typing itself
/// (`(in[variable,set])`); when it is an `in2` / `in3` premise of an
/// operator holding the variable in a slot the anchor's structure types
/// into the set (a slot rule `in3[1,2,3,f] ⇒ in[k,X]` or
/// `in2[1,2,f] ⇒ in[k,X]` among the implications the anchor premise
/// unfolds to, through its `and` definitions, as `NaturalNumbers` holds
/// `fXYZ` and `fXY`); when it is an `and` or existence definition one of
/// whose elements implies it (an existence's witness is fresh); or when it
/// is an or definition every element of which implies it. A negation, an
/// equality, an atomic relation and an implication imply no membership:
/// `(1)` is the universe and `N` a subset of it. Element-local digits of
/// a definition are fresh names, never the caller's variables. The unfold
/// depth is bounded by `kTypingUnfoldDepth`.
///
/// @param premises    Premise atoms, the anchor premise among them.
/// @param variable    The variable to type, in the premises' naming.
/// @param set         The set, in the premises' naming (e.g. `1` for N).
/// @param definitions The compiled definitions of the batch.
/// @return True iff some premise implies `(in[variable,set])`.
/// @invariant Pure: reads the registry only.
/// @see `findOrEliminationLicense` — the consumer.
static bool premisesTypeVariable(const std::vector<std::string>& premises,
                                 const std::string& variable,
                                 const std::string& set,
                                 const CompiledDefinitionRegistry& definitions);

/// @brief Unfold depth bound of `premisesTypeVariable`: anchor to
/// `NaturalNumbers` to `fXYZ` to its slot rule is three levels.
static constexpr int kTypingUnfoldDepth = 4;

private:

/// @brief Whether the last license probe is still current: a new probe
/// loop would find no license for any parked pair.
///
/// @details
/// True iff a probe loop has run (`orElimProbeRecord.probed`), the
/// compiled-definition registry has the entry count it had at the start
/// of that loop, and every row text now in `globalTheoremList` was in
/// the list at the start of that loop (`orElimProbeRecord.rows`).
///
/// The caller also requires that no pair was filed since; then every
/// parked pair was probed in that loop and found no license. A license is
/// a row satisfying a predicate of the row text, the registry's or
/// entities and the pair alone, so with no new row text and an unchanged
/// registry no row satisfies it now: a row that left the list (vacuous
/// retraction) only removes a candidate, and the order of the rows does
/// not matter when none licenses. The registry only gains entries while
/// a batch proves, and an entry's category, signature and elements never
/// change after its insertion, so an unchanged count is an unchanged
/// registry for the probe. Both verdicts are contractual.
///
/// @return True iff the last probe is current.
/// @invariant The registry's entry count never falls below the recorded
///            one (asserted).
/// @see `constructOrEliminationInRun` — sole caller.
/// @see `OrEliminationProbeRecord` — the record it compares with.
bool orEliminationProbeIsCurrent() const;

public:
/// @brief In-run pre-split merge (or elimination): derive the
/// unguarded theorem from a proved guard-variant pair under a
/// proved or theorem.
///
/// @details
/// Runs on the phase-4 barrier of every `proveKernel` iteration,
/// single-threaded, immediately after `constructOrTheoremsInRun`
/// (so an or theorem minted this iteration can license a merge in
/// the same window) and before the deferred-compaction drain (so
/// the merged theorem's broadcast rides this iteration's drain).
///
/// Scan: `globalTheoremList` rows not yet in
/// `orElimInRunScannedRows` are disintegrated once; a row whose
/// innermost premise is binder-free files into `orElimGuardIndex`
/// under its common-part key. Two rows under one key with
/// different guards form a candidate pair, parked on
/// `orElimPendingPairs`.
///
/// Skip: when no pair was filed by this invocation's scan and
/// `orEliminationProbeIsCurrent` holds, the probe loop below is skipped
/// — it would find no license and change nothing
/// (D-685).
///
/// Merge: the loop records what it reads in `orElimProbeRecord`, then,
/// for each pending pair, `findOrEliminationLicense` looks
/// for a proved or theorem whose two disjuncts align with the two
/// guards under one variable bijection (literal polarity, I-175)
/// and whose side premises are covered by the common chain; it probes
/// only the candidates indexed under the guards' bucket key, the index
/// extended before each probe by the rows appended since. On a
/// license: the merged theorem is rebuilt canonically via
/// `reconstructImplicationFullBind(commonChain, head)` and lands as
/// a DERIVED row — `appendGlobalTheorem(merged, "or elimination",
/// variantA, variantB)`, one `fullTheoremList` mirror, the or
/// citation into `orElimCitedOrByMerged`, and the standard
/// deferred-compaction broadcast for implication-shaped results,
/// documented with the `("theorem", [])` origin at `main` through
/// `mergeTheoremOriginMailIntoRoot`. The merged theorem is never a
/// pool conjecture and no LB proof state is touched; the variants
/// stay first-class proved rows (never subsumed). In compressor mode
/// the seam is a defined no-op, exactly like the or seam.
///
/// @return Nothing.
/// @invariant Single-threaded seam — phase-4 barrier only. The
///            merge mints nothing into the operator registries; its
///            only writes are the theorem list, the seam ledgers,
///            the compaction queue, and the theorem-origin
///            documentation in the root's mailOut. The registry's
///            entry count is the same at the end of a probe loop as at
///            its start (asserted).
/// @see `findOrEliminationLicense` — the license probe.
/// @see `orEliminationProbeIsCurrent` — the skip predicate.
/// @see `constructOrTheoremsInRun` — the sibling seam this one
///      mirrors (and must follow in the window).
void constructOrEliminationInRun();
private:

const CompiledDefinitionRegistry& definitions;
std::vector< std::tuple<std::string, std::string, std::string, std::string >>& fullTheoremList;
std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList;
std::map<std::pair<std::string, std::string>, std::string>& orElimBuiltByPair;
std::map<std::string, std::string>& orElimCitedOrByMerged;
std::map<std::string, std::vector<std::pair<std::string, std::string>>>& orElimGuardIndex;
std::unordered_set<std::string>& orElimInRunScannedRows;
std::vector<std::array<std::string, 4>>& orElimPendingPairs;
OrEliminationProbeRecord& orElimProbeRecord;
OrRuleCompiler& orRuleCompiler;
const ProverParameters& parameters;
ProofHistory& proofHistory;
std::mutex& theoremListMutex;
TheoremPublisher& theoremPublisher;
};
}
#include "../proof/theorem_publisher.hpp"
namespace gl {
}
