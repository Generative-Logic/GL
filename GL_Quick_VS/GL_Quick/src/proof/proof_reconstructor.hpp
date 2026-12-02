/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "theorem_usage_graph.hpp"
#include "../proof/theorem_publisher.hpp"
#include "../proof/proof_grid_builder.hpp"
#include "../proof/or_theorem_builder.hpp"
#include "../proof/or_elimination_builder.hpp"
#include "../proof/counterexample_filter.hpp"
#include "../inference/encoded_expression_normalizer.hpp"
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
#include "../proof/variable_copy_detector.hpp"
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
namespace tests { struct ProofReconstructorFixture; }
/// @brief Proof Reconstructor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class ProofReconstructor {
friend struct tests::ProofReconstructorFixture;
public:
/// @brief Bind the proof reconstructor operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param exportTheoremUsage Borrowed TheoremUsageGraph interface or state; must outlive this component.
/// @param exportCurrentChapterTheorem Borrowed std::string interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
ProofReconstructor(SimpleMapStore& simpleMapStore, TheoremUsageGraph& exportTheoremUsage, std::string& exportCurrentChapterTheorem);

public:
/// @brief Forget every chapter goal for a new export.
/// @details Clears the thread-local set of chapter goals at the export boundary.
/// @return No value.
static void clearChapterGoals();

private:
/// @brief Find the shallowest origin scope allowed by the lift barriers.
/// @details Uses the existing origin lookup. Two barriers bound the lift: an
/// OR-branch scope (`orint_` / `ordis_`), which keeps every statement inside
/// its conditional branch, and a contradiction scope, which keeps a statement
/// recorded at it or below it (its assumption and everything it derived)
/// inside the scope, so a proof by contradiction is cited as it derived its
/// contradiction. The deepest contradiction scope on the path that holds a
/// record of the statement sets that floor; a statement recorded only above
/// every contradiction scope lifts as before. The deeper of the two barriers
/// wins.
/// @param mb Logical block containing the origin records.
/// @param v Expression and initial validity.
/// @return The existing expression with its selected validity.
static ExpressionWithValidity liftToShallowestOriginAncestor(
        const Memory& mb,
        const ExpressionWithValidity& v);

private:
/// @brief Whether a recorded line cites one dependency at the dependency's
///        own scope instead of lifting it to its shallowest origin scope.
///
/// @details
/// A `zoom in`, `induction scope` or `int scope` line keeps the exact scope
/// of every dependency: the dependency is the same statement at another
/// scope, a goal deposited at an induction scope's root citing the goal at
/// the leaf (D-519) or a statement promoted from an int scope citing itself
/// at the scope (D-578), so lifting it would cite the row itself.
///
/// A scope-carrying contradiction line
/// (`GoalProcessor::dischargeContradictionScopes`) proves `P` at the parent
/// of the reductio scope `<parent>_boundary_contradiction_P` and cites first
/// the statement found at that scope, then its negation. The first citation
/// names the scope the row refutes, so it keeps that scope even when an
/// ancestor derives the same statement too (a contradictory parent): lifted,
/// the row would cite no scope, a layout `verifier.check_contradiction`
/// rejects. The second citation, and every dependency of any other line,
/// lifts (I-39); a statement recorded inside the scope keeps it through the
/// scope's lift barrier as well (D-561, D-693).
///
/// @param tag          The line's origin tag.
/// @param product      The statement the line derives, at the scope its
///                     records are read at.
/// @param dependencies The line's dependencies, in recorded order.
/// @param index        Position in @p dependencies of the dependency asked
///                     about.
/// @return True when the dependency is cited at its own scope.
/// @invariant @p index is a position in @p dependencies (asserted).
/// @see settleChapter, emitDegraded, liftToShallowestOriginAncestor.
static bool citesAtOwnScope(const std::string& tag,
        const ExpressionWithValidity& product,
        const std::vector<ExpressionWithValidity>& dependencies,
        std::size_t index);

private:
/// @brief List every scope at which an expression carries origin records,
///        from the shallowest permitted ancestor down to its own scope.
///
/// @details
/// The first entry is the scope `liftToShallowestOriginAncestor` selects:
/// the shallowest of `main` and the `_boundary_` prefixes of
/// `v.validityName` whose `(expression, scope)` key holds an origin record,
/// at or below the lift barriers; `v` itself for an exact `zoom in` record or
/// an expression without records. The deeper prefixes, ending with the full
/// validity, follow in order whenever their own key holds a record. A first
/// entry equal to `v` leaves nothing deeper.
///
/// Only the deeper-scope walk of `buildChapterStack` reads the deeper
/// entries: a statement derived at main through the very implication a
/// subproof is proving can still be cited inside that subproof through its
/// own records.
///
/// @param mb Logical block holding the origin records.
/// @param v  Expression and the scope its citing record names.
/// @return The origin-bearing scopes, shallowest first; never empty.
/// @see liftToShallowestOriginAncestor, buildChapterStack.
static std::vector<ExpressionWithValidity> originScopeAlternatives(
        const Memory& mb,
        const ExpressionWithValidity& v);

private:
/// @brief List the premise elements of the subproof opening a closing record
///        cites, read from the block's history.
///
/// @details
/// Opening an implication subproof records each premise of its template as a
/// `premise element` at the subproof's scope, with the template as its
/// dependency (`ImplicationSubproofs::openImplicationSubproof`); the
/// template's conclusion is the subproof's goal. A chapter that closes the
/// subproof (`validity name`, citing that goal at the subproof's scope)
/// states the opening even when the goal is derived without the assumption:
/// the subproof's context is defined by it, and the verifier's
/// `check_validity_name` and the Lean certificate read the template from it.
/// A scope closed and opened again under fresh names keeps every opening's
/// history at the same scope name, so only the premise elements whose
/// template concludes in the cited goal belong to the closed opening. They
/// are found by a scan of the block's origin map for keys at the goal's
/// scope, in key order (the order the opening recorded them).
///
/// @param mb         Logical block whose history holds the subproof.
/// @param closedGoal The goal the closing record cites, at the subproof's
///                   scope.
/// @return The closed opening's premise elements, in recording order; never
///         empty.
/// @invariant A closed subproof assumed at least one premise element in the
///            block that records its closing, and one template of that scope
///            concludes in the closed goal; otherwise the call asserts.
/// @see settleChapter, emitSettled.
static std::vector<ExpressionWithValidity> subproofPremiseElements(
        const Memory& mb,
        const ExpressionWithValidity& closedGoal);


private:
/// @brief One recorded history line of a statement, as the chapter walk
///        reads it.
struct WalkLine {
    /// The line's origin tag.
    std::string tag;
    /// One slot per dependency: the statements (indices into
    /// `ChapterSettle::statements`) the dependency may be cited as,
    /// preferred first — one in the shallowest-scope walk, the
    /// origin-bearing scopes shallowest first in the deeper-scope walk.
    std::vector<std::vector<int32_t>> slots;
    /// A `broadcast` or `externally provided theorem` line: it justifies
    /// the statement without a chapter row and cites nothing.
    bool rowless = false;
    /// Statements written with the line's row without being cited by it:
    /// for a `validity name` line, the premise elements of the subproof it
    /// closes, at the subproof's own scope (`subproofPremiseElements`).
    std::vector<int32_t> companions;
    /// Index of the line among the statement's recorded lines
    /// (`exprOriginMap.recordsAt`), in recording order.
    int32_t record = -1;
};

private:
/// @brief One statement a chapter walk reads in one block.
struct WalkStatement {
    /// Expression and the scope its lines are read at.
    ExpressionWithValidity key;
    /// The lines that may justify it, in recording order; `hypothesis`
    /// lines and inadmissible `theorem` lines are not among them, nor, for
    /// the walk's conclusion, the first line citing the chapter's theorem
    /// and the lines after it (D-715).
    std::vector<WalkLine> lines;
    /// An `_integration_goal` marker without records: justified, no row.
    bool marker = false;
    /// A chapter goal: never justified inside its own chapter.
    bool goal = false;
    /// The round it settled in; -1 when the history derives it in no round.
    int32_t round = -1;
    /// Index into `lines` of the line it settled with; -1 for a marker.
    int32_t chosen = -1;
};

private:
/// @brief The statements one chapter walk reads in one block, settled
///        bottom-up.
struct ChapterSettle {
    /// Statement key to index into `statements`.
    std::map<ExpressionWithValidity, int32_t> ids;
    /// In discovery order; the walk's conclusion is index 0.
    std::vector<WalkStatement> statements;
};

private:
/// Chapter goals of the walk in progress: no chapter justifies its own
/// goal, so a line citing one is never chosen.
static thread_local std::set<ExpressionWithValidity> g_chapterGoals;

public:
/// @brief Mark a chapter goal for the walk that follows.
/// @details A chapter goal is never justified inside its own chapter, so
/// no line citing it is chosen.
/// @param goal Chapter expression and validity to mark or remove.
/// @return No value.
static void enterChapterGoal(const ExpressionWithValidity& goal);
public:
/// @brief Remove the chapter goal after its walk.
/// @details The export driver removes the same marker after the top-level walk.
/// @param goal Chapter expression and validity to mark or remove.
/// @return No value.
static void leaveChapterGoal(const ExpressionWithValidity& goal);

private:
/// @brief Probe whether a `__contradiction__` twin LB holds a record for
///        the walk's conclusion before the walk switches into it.
///
/// @details
/// Read-only reload (D-158), the conclusion lifted within the twin,
/// non-minting key probe, non-empty run. A twin that primed but never
/// converged holds no record and is not entered.
///
/// @param contraLB The `__contradiction__` twin candidate.
/// @param proved   The walk's conclusion.
/// @return true if the twin holds at least one origin record for
///         `proved`, lifted within the twin; false otherwise.
/// @invariant Non-minting (I-91).
/// @see walkBlock — the only caller.
bool contradictionLbHoldsRecord(Memory& contraLB, const ExpressionWithValidity& proved);

private:
/// @brief Read every statement one chapter walk can reach in one block and
///        settle them bottom-up.
///
/// @details
/// Discovery starts at @p conclusion and reads each reached statement's
/// recorded lines in the order they were recorded: a `hypothesis` line is part of no proof and is skipped, a `theorem` line
/// is skipped when its theorem's chapter already reaches the chapter being
/// built (D-276), and a `broadcast` or `externally provided theorem` line
/// justifies without a row. Of the conclusion only the lines recorded
/// before the first line that cites the chapter's theorem are read: that
/// line and the ones after it were recorded after the proof
/// (D-715). Every other line's dependencies become
/// statements of the walk: at their own scope where `citesAtOwnScope`
/// says so (every dependency of a `zoom in`, `induction scope` or
/// `int scope` line, and the refuted scope's citation of a scope-carrying
/// contradiction line); otherwise at the shallowest origin-bearing scope
/// (I-39), or, in the deeper-scope walk, at each origin-bearing scope
/// shallowest first (`originScopeAlternatives`).
///
/// Then the statements settle in phases, and within a phase in rounds.
/// Phase k admits the first k + 1 lines of every statement. In a phase, a
/// statement not yet settled settles in the first round in which one of
/// its admitted lines has every dependency settled in an earlier round,
/// with the first such line; the `_integration_goal` markers settle in
/// round 0. In a batch that runs the join engine so does a cited
/// `(=[x,x])`, with or without records: it holds by reflexivity, where the
/// join bound both sides of an equality premise to one name or a
/// `!(=[x,x])` met its witness (D-864,
/// D-866); its recorded lines, if any, are not read.
/// A chapter goal never settles. So the chapter follows every
/// statement's first recorded derivation wherever those close, and a later
/// one only where every earlier one fails; every settled statement is
/// justified by a line citing only statements settled before it, so the
/// chosen lines form an acyclic derivation, found without search.
///
/// A reached statement without records in this block has no lines and
/// never settles, so no line citing it is chosen: a line may cite a
/// statement whose history another block holds, such as a rule the block
/// inherited from an ancestor block and composed with its own
/// (`implication composition`). The conclusion without records is
/// `walkBlock`'s to resolve; a degraded chapter that reaches a statement
/// without records asserts (`emitDegraded`).
///
/// @param mb           The block whose history is read.
/// @param conclusion   The walk's conclusion, already at the scope it is
///                     read at.
/// @param deeperScopes Whether dependencies may be cited at deeper
///                     origin-bearing scopes.
/// @param settle       Receives the statements; empty on entry.
/// @return No value.
/// @invariant A settled statement other than a marker settled with one of
///            its own recorded lines in this block.
/// @see emitSettled, emitDegraded, walkBlock.
void settleChapter(Memory& mb, const ExpressionWithValidity& conclusion,
                   bool deeperScopes, ChapterSettle& settle);

private:
/// @brief Write the chapter rows of a settled statement and of everything
///        its chosen line rests on.
///
/// @details
/// The statement's row cites, per slot of its chosen line, the first
/// statement settled before it; then each cited statement not yet
/// `covered` is written the same way. A marker or a rowless line writes
/// nothing.
///
/// @param settle  The settled walk.
/// @param id      Index of a settled statement.
/// @param stack   Receives the rows.
/// @param covered Statements already given a row in this chapter.
/// @return No value.
/// @invariant Every row cites only statements settled before its own.
/// @see settleChapter.
static void emitSettled(const ChapterSettle& settle, int32_t id,
                        std::vector<std::vector<std::string>>& stack,
                        std::set<ExpressionWithValidity>& covered);

private:
/// @brief Write the degraded chapter of a statement the history does not
///        derive.
///
/// @details
/// The statement's first recorded line is written anyway (a `broadcast` or
/// `externally provided theorem` line writes nothing), its dependencies
/// cited as the walk cites them (`citesAtOwnScope`, else lifted), and each
/// dependency not yet `covered` follows: a settled one through its
/// derivation, any other degraded in turn. The verifier flags such a
/// chapter.
///
/// The walk's conclusion is written with the first line the walk read for
/// it (`WalkStatement::lines`): its lines end at the first one citing the
/// chapter's theorem, recorded when the theorem came back as a rule
/// (D-715), and `hypothesis` lines and inadmissible `theorem` lines are no
/// lines of it. So a line from that cut on is never written, and a
/// conclusion with no line before the cut asserts.
///
/// @param mb      The block whose history is read.
/// @param settle  The walk's settle, consulted for settled statements.
/// @param key     The statement, at the scope it is read at.
/// @param stack   Receives the rows.
/// @param covered Statements already given a row in this chapter.
/// @return No value.
/// @invariant A statement without records that is not a marker asserts; so
///            does a walk's conclusion without a line before its own
///            theorem came back.
/// @see settleChapter, emitSettled, citesAtOwnScope.
void emitDegraded(Memory& mb, const ChapterSettle& settle,
                  const ExpressionWithValidity& key,
                  std::vector<std::vector<std::string>>& stack,
                  std::set<ExpressionWithValidity>& covered);

private:
/// @brief One chapter walk in one block, with the switch into the
///        conclusion's own contradiction block.
///
/// @details
/// The conclusion is read at its shallowest origin-bearing scope and the
/// block's history settled (`settleChapter`). A settled conclusion is
/// written out. Otherwise, when a `__contradiction__` twin assumed the
/// conclusion's negation (the first one on the block's ancestor chain,
/// other than the block itself) and holds a record for it, the walk runs
/// in the twin instead: the reductio of the chapter's own conclusion
/// (D-51). Only the conclusion switches; a dependency is always justified
/// in the block of its walk. Without a twin, a conclusion without records
/// asserts and one without a derivation gets the degraded chapter.
///
/// @param memoryBlock  The block whose history justifies @p proved.
/// @param proved       The walk's conclusion.
/// @param deeperScopes Whether dependencies may be cited at deeper scopes.
/// @param stack        Receives the rows; empty on entry.
/// @param covered      Receives the statements given a row.
/// @return True when the rows are an acyclic derivation of the conclusion.
/// @see buildStack, buildChapterStack.
bool walkBlock(Memory& memoryBlock, const ExpressionWithValidity& proved,
               bool deeperScopes,
               std::vector<std::vector<std::string>>& stack,
               std::set<ExpressionWithValidity>& covered);

public:
/// @brief Emit one chapter's rows for `proved` from this block's history,
///        each dependency at its shallowest origin-bearing scope.
///
/// @details
/// The shallowest-scope walk of `walkBlock`: the block's statements are
/// settled bottom-up and the conclusion written out along the chosen lines,
/// with the switch into the conclusion's own contradiction block and the
/// degraded chapter when nothing derives it.
///
/// @param memoryBlock The LB whose origin records justify `proved`.
/// @param proved      The expression / validity to justify; read at its
///                    shallowest origin-bearing scope.
/// @param stack       Receives the chapter rows.
/// @param covered     Receives the statements given a row, so each
///                    `(expression, scope)` appears once.
/// @return True when an acyclic derivation was emitted; false for the
///         degraded chapter.
/// @see walkBlock, buildChapterStack.
bool buildStack(Memory& memoryBlock,
                const ExpressionWithValidity& proved,
                std::vector<std::vector<std::string>>& stack,
                std::set<ExpressionWithValidity>& covered);

public:
/// @brief Emit one chapter's rows for `proved`: the shallowest-scope walk,
///        and a deeper-scope walk only when that one derives nothing.
///
/// @details
/// The first walk is `buildStack`: each dependency cited at its shallowest
/// origin-bearing scope (I-39). When it derives the conclusion, its rows
/// are the chapter.
///
/// Otherwise the walk is repeated with deeper scopes: a dependency may then
/// be cited at a deeper scope that holds its own records
/// (`originScopeAlternatives`). A statement that also holds at main,
/// derived there only through the implication a subproof is proving, is
/// then cited inside the subproof, where its own record derives it. Every
/// cited row is an origin record, so nothing is invented. A derivation
/// from the retry replaces the chapter; otherwise the first walk's
/// degraded rows stay.
///
/// @param memoryBlock The LB whose origin records justify `proved`.
/// @param proved      The chapter's head expression and validity.
/// @param stack       Receives the chapter rows; empty on entry.
/// @param covered     Receives the covered nodes of the emitted walk; empty
///                    on entry.
/// @return True when the emitted chapter is an acyclic derivation.
///
/// @invariant A chapter the first walk derives is identical to the
///            `buildStack` chapter.
/// @see buildStack, walkBlock, originScopeAlternatives.
bool buildChapterStack(Memory& memoryBlock,
                       const ExpressionWithValidity& proved,
                       std::vector<std::vector<std::string>>& stack,
                       std::set<ExpressionWithValidity>& covered);

public:
/// @brief Order expressions by descending proof-stack size.
/// @details Sorts index/value pairs and projects the original expressions in that order; mismatched lengths retain the existing invalid-argument failure.
/// @param expressions Expressions to order.
/// @param values Corresponding proof-stack sizes.
/// @return Expressions in descending size order.
std::vector<ExpressionWithValidity> sortByValuesDesc(const std::vector<ExpressionWithValidity>& expressions,
            const std::vector<int>& values);
private:

SimpleMapStore& simpleMapStore;
TheoremUsageGraph& exportTheoremUsage;
std::string& exportCurrentChapterTheorem;
};
}
namespace gl {
}
