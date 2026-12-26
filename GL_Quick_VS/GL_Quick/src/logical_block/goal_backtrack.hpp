/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include <algorithm>

namespace gl {
namespace tests { struct GoalBacktrackFixture; }
class Canonicalizer;
class CanonicalTemplateMatcher;
class IntegrationProcessor;
class HashRuleInstaller;
class RejectedSourceReplay;

/// @brief Goal back tracking with one-shot operator catchers and persistent
///        `u_marker` parked-witness catchers: a block with an open goal (or a
///        primed contradiction target) asks backwards for the values its proof
///        needs.
///
/// @details
/// A wanted statement is an open goal (step 0; including `__contradiction__!<goal>`
/// at `main` when `mb.primedForContradiction` is set) or an equality a served
/// operator catcher raises (step n + 1). For a wanted statement W at scope S the
/// operator search takes every visible rule whose head binds completely to W (an
/// equality in both directions); where such a rule has a positive operator
/// premise P with one uniquely definable output, every argument of P fixed or
/// named by another premise, and at least one other premise beside the anchor,
/// it installs a one-shot catcher: the demand variant "the other premises ⇒ P".
/// When that catcher fires in the join, P is completely specified; the drain
/// takes all records of the catcher together and serves P only when they agree
/// on one premise, then removes the catcher for good. Serving P at S: a known
/// statement names the value of P's output (then the equality of that value
/// and P's value is the next wanted statement), or a parked existence under
/// exactly P with `marker` at its output offers it (then a goal back tracking
/// admission of that key is filed, which no demand-built rule is offered, and
/// the first source parked there is replayed to admit the one witness), or
/// neither (then P waits with `record.value != 0`).
///
/// For step-0 positive compound goals outside contradiction scopes,
/// `searchParkedCatchers` also installs persistent multi-firing `u_marker`
/// catchers (and directly serves `premiseN == 1` matches). Their firings stay
/// live without disagreement dropping, dispatch through
/// `IntegrationProcessor::tryServeParkedIntegrationWitness`, and record
/// `record.value == 0` waiting entries when not yet served or settled. When a
/// wanted statement retires, an unspent persistent `u_marker` catcher hands off
/// ownership to the smallest remaining open step-0 positive compound wanted goal
/// at its scope before spending if none remains. Nothing is asserted: the
/// module writes no statement, no history row and no rule that concludes a
/// statement.
///
/// The records live in three cold containers of `LbMemory`
/// (`goalBacktrackWanted`, `goalBacktrackCatchers`, `goalBacktrackWaiting`),
/// every key with its scope in the low half, so a scope wipe removes them.
/// Every walk runs in decoded text order at the block's own single-threaded
/// seams: the end of phase 3 (`reviewAtPhase3End`, `seedAndSearch`) and the
/// ordis2 drain of the phase-2 finalize (`drainCatcherFirings`).
///
/// @see Prover::performElemPhase3, AdmissionMemory::drainAdmissionKeysOrdis2,
///      HashRuleInstaller::installGoalBacktrackCatcher.
class GoalBacktrack {
friend struct tests::GoalBacktrackFixture;
public:
/// @brief Bind the collaborators of goal back tracking.
///
/// @details
/// Construction stores references only; no block state is touched.
///
/// @param definitions          The compiled definitions (operators and their
///                             output slots); must outlive this component.
/// @param parameters           The batch's prover parameters; must outlive
///                             this component.
/// @param canonicalizer        The canonical class views; must outlive this
///                             component.
/// @param canonicalTemplates   The canonical argument reader and the known
///                             statement index; must outlive this component.
/// @param integrationProcessor The visible rule chains and the known-value
///                             lookup; must outlive this component.
/// @param hashRuleInstaller    The catcher install and removal doors; must
///                             outlive this component.
/// @param rejectedSourceReplay The wake of the sources parked under a filed
///                             key; must outlive this component.
/// @return None; construction binds the supplied references.
GoalBacktrack(const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters,
    Canonicalizer& canonicalizer, CanonicalTemplateMatcher& canonicalTemplates,
    IntegrationProcessor& integrationProcessor, HashRuleInstaller& hashRuleInstaller,
    RejectedSourceReplay& rejectedSourceReplay)
    : definitions(definitions), parameters(parameters), canonicalizer(canonicalizer),
      canonicalTemplates(canonicalTemplates), integrationProcessor(integrationProcessor),
      hashRuleInstaller(hashRuleInstaller), rejectedSourceReplay(rejectedSourceReplay) {}

/// @brief Whether goal back tracking runs for a block now.
///
/// @details
/// It runs for an active block with at least one open goal or
/// `mb.primedForContradiction` set, whose contradiction is not registered, in a
/// batch that disintegrates (`ban_disintegration` off) and whose markers are
/// served (`markersLost` false): a filed key admits a witness only through a
/// disintegration.
///
/// @param mb The block.
/// @return True iff the end-of-phase-3 calls run for @p mb.
/// @invariant Reads only.
/// @see reviewAtPhase3End, seedAndSearch.
bool enabled(const Memory& mb) const;

/// @brief Whether a statement can be a wanted statement: a positive flat
///        predicate application or a positive equality, not the anchor.
///
/// @details
/// A flat application is `(name[args])` with exactly one opening parenthesis
/// and one opening bracket, so a nested implication, conjunction or
/// disjunction is none.
///
/// @param text The statement text.
/// @return True iff @p text qualifies.
/// @invariant Pure; allocates nothing.
/// @see seedAndSearch.
static bool wantedShape(StrSpan text);

/// @brief Whether a premise text is the block's anchor.
///
/// @details
/// The anchor premise of a rule and the block's anchor statement start with
/// `(Anchor`; a catcher never demands it and never counts it as the other
/// premise a catcher needs.
///
/// @param text A premise text.
/// @return True iff @p text starts with `(Anchor`.
/// @invariant Pure; allocates nothing.
/// @see catcherPremiseQualifies, wantedShape.
static bool isAnchorText(StrSpan text);

/// @brief Whether a statement text is an equality.
///
/// @details
/// Its predicate, the text between the opening parenthesis and the opening
/// bracket, is `=`.
///
/// @param text A positive flat application.
/// @return True iff its predicate is `=`.
/// @invariant Pure; allocates nothing.
/// @see canonicalStatement, wantedKnown, searchWanted.
static bool isEqualityText(StrSpan text);

/// @brief A premise with @p replacement (default `marker`) at one argument slot:
///        the key K of a missing premise P or a `u_marker` catcher head.
///
/// @details
/// Builds `(name[args])` with the argument at @p slot replaced by @p replacement
/// in one exact-length fill on the string tier; every other argument is kept
/// as it is.
///
/// @param arena       The string-tier arena; the caller owns the frame.
/// @param premise     A positive flat application.
/// @param slot        The slot to mark, inside the arity (asserted).
/// @param replacement Replacement token (defaults to `"marker"`).
/// @return The marked text on @p arena.
/// @invariant Mints nothing; 0% heap.
/// @see serveMissingPremise, searchParkedCatchers.
static ScratchString markSlotScratch(ScratchArena& arena, StrSpan premise, int32_t slot,
    StrSpan replacement = StrSpan("marker", 6));

/// @brief The equality `(=[a,b])` of two values.
///
/// @details
/// One exact-length fill on the string tier, the sides in the given order.
///
/// @param arena The string-tier arena; the caller owns the frame.
/// @param a     The first side.
/// @param b     The second side.
/// @return The equality text on @p arena.
/// @invariant Mints nothing; 0% heap.
/// @see raiseEquality, wantedKnown.
static ScratchString equalityScratch(ScratchArena& arena, StrSpan a, StrSpan b);

/// @brief Whether a premise of a bound rule qualifies for a catcher.
///
/// @details
/// The premise at @p index qualifies when it is positive, not the anchor, a
/// configured operator (`operatorNames`) with exactly one output slot that
/// the configuration lists as uniquely definable; every argument of it is
/// fixed (`u_`) or named by another premise of the rule (the anchor premise
/// counts); the rule has at least one other premise that is not the anchor;
/// and no other premise of the rule is positive, has the same operator and
/// has the same argument text at every slot but the output slot.
///
/// The last condition drops rules that only say an operator's value is
/// unique. Such a rule's missing premise P names, through that other
/// premise, the very value the wanted statement already has, so serving P
/// can only give the wanted statement back. Example: the head `(=[2,3])`
/// bound to `(=[u_p,u_x])` with the premises `(in2[1,u_p,u_F])` and
/// `(in2[1,u_x,u_F])`: the catcher of the second would be "`(in2[1,u_p,u_F])`
/// gives `(in2[1,u_x,u_F])` to ask for", and the value of
/// `(in2[1,marker,u_F])` is always the `u_p` the first premise matched. Where
/// the inputs differ and the outputs agree, as in the successor's injectivity
/// rule `(in2[2,1,u_3])`, `(in2[3,1,u_3])` ⇒ `(=[2,3])`, both premises still
/// qualify.
///
/// @param bound    The rule's premises, the head bound to the wanted
///                 statement (`u_` names for its values).
/// @param premiseN The premise count.
/// @param index    The premise under test, inside the count (asserted).
/// @param outSlot  Receives the operator's output slot when it qualifies.
/// @return True iff a catcher can be installed for this premise.
/// @invariant Pure read of the definitions; allocates nothing.
/// @see searchWanted.
bool catcherPremiseQualifies(const StrSpan* bound, int32_t premiseN, int32_t index,
    int32_t& outSlot) const;

/// @brief The canonical text of a statement at a scope.
///
/// @details
/// Every argument is replaced by its representative in the complete class
/// view of the scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`);
/// an equality's two sides are put in byte order, so `(=[a,b])` and
/// `(=[b,a])` have one canonical text.
///
/// @param mb        The block.
/// @param statement A positive flat application (asserted positive).
/// @param scope     The scope (nonzero, asserted).
/// @param strArena  String-tier arena receiving the text; the caller owns the
///                  frame.
/// @return The canonical text on @p strArena.
/// @invariant Mints no interner; builds the scope's class view on first use.
/// @see wantStatement.
ScratchString canonicalStatement(Memory& mb, StrSpan statement, NameId scope, ScratchArena& strArena);

/// @brief Record a wanted statement once per scope.
///
/// @details
/// The key packs the `valueInterner` id of @p canonical (high half) and the
/// scope (low half). A statement already recorded keeps its record (its step
/// and its marks). A new record starts with no rule visited, the chain-erase
/// and the store-refill counts of the block at that time.
///
/// @param mb        The block (single-threaded seam).
/// @param canonical The statement's canonical text (`canonicalStatement`).
/// @param scope     Its scope (nonzero, asserted).
/// @param step      0 for a goal, n + 1 for an equality raised by a catcher of
///                  a step-n statement.
/// @param created   Receives whether the record is new.
/// @return The record's key.
/// @invariant Mints @p canonical into `valueInterner`; 0% heap.
/// @see searchWanted.
int64_t wantStatement(Memory& mb, StrSpan canonical, NameId scope, int32_t step, bool& created);

/// @brief Search the rules a wanted statement has not visited yet and
///        install their catchers.
///
/// @details
/// A retired statement and one whose step is not below
/// `ExecutionParameters::kGoalBacktrackMaxSteps` are not searched. The other
/// statements visit the block's own chains above their own-chain mark and the
/// received theorem-store chains above their store mark
/// (`IntegrationProcessor::forEachVisibleHeadChain`). Each chain whose head
/// has the statement's predicate and is positive is bound completely to it
/// (`bindRuleHeadToTarget`), an equality also with its sides exchanged; for
/// every premise that `catcherPremiseQualifies`, whatever the rule's premise
/// count up to the storage cap of a rule (asserted), the catcher "the other
/// premises ⇒ the premise" is installed once per identity text and scope
/// (`installCatcher`). The marks then move to the counts seen at entry. A
/// mark survives the owner-less compaction of the chain map
/// (`HashMemory::originalsErasedChains`) and a refill of the theorem store
/// (`Memory::theoremStoreRefills`) as a lower floor, so a search can visit an
/// old rule again but never misses a new one; the catcher record keeps the
/// install once.
///
/// @param mb        The block (single-threaded seam).
/// @param wantedKey The wanted statement's key (recorded, asserted).
/// @param marked    Receives whether the record's marks moved.
/// @return The number of catchers installed.
/// @invariant Writes only the record's marks, catcher records and their join
///            records; 0% heap.
/// @see catcherPremiseQualifies, installCatcher.
int32_t searchWanted(Memory& mb, int64_t wantedKey, bool& marked);

/// @brief Whether a wanted statement is known at its scope.
///
/// @details
/// An equality is known when both sides are in one class of the scope's
/// complete view, or when the equality in either order is known at the scope
/// or an ancestor; another statement when its text is known at the scope or
/// an ancestor.
///
/// @param mb        The block.
/// @param wantedKey The wanted statement's key (recorded).
/// @return True iff the statement is known.
/// @invariant Mints nothing; builds the scope's class view on first use.
/// @see retireWanted, reviewAtPhase3End.
bool wantedKnown(Memory& mb, int64_t wantedKey);

/// @brief Retire a wanted statement: its unfired catchers are removed and its
///        waiting premises dropped.
///
/// @details
/// The record stays, marked retired, so the statement is never searched
/// again under this text. For each unspent catcher owned by @p wantedKey, a
/// persistent `u_marker` parked catcher hands off ownership to the smallest
/// decoded `(text, scope)` remaining unretired step-0 positive compound wanted
/// goal at its scope (if any exists); otherwise the catcher is spent
/// (`spendCatcher`). Its own waiting premises are erased; another wanted
/// statement's waiting premise for the same premise stays. For every filed key
/// a dropped premise leaves without a filed waiting premise at its scope, the
/// goal back tracking admission is removed (`releaseAdmission`).
///
/// @param mb        The block (single-threaded seam).
/// @param wantedKey The wanted statement's key (recorded, not retired,
///                  asserted).
/// @return Nothing.
/// @invariant Reassigns shared unspent `u_marker` catchers when another open
///            step-0 compound goal shares the scope; otherwise spends the
///            statement's unspent catchers and erases its waiting premises;
///            0% heap.
/// @see spendCatcher, wantedKnown, releaseAdmission.
void retireWanted(Memory& mb, int64_t wantedKey);

/// @brief Spend a catcher: remove its rules from the join store and mark it
///        done, so it is never installed again.
///
/// @param mb        The block (single-threaded seam).
/// @param catcherKey The catcher's key (its rule owner; recorded and not
///                  spent, asserted).
/// @return Nothing.
/// @invariant Touches only the catcher's join records and its record.
/// @see HashRuleInstaller::removeGoalBacktrackCatcher.
void spendCatcher(Memory& mb, int64_t catcherKey);

/// @brief Serve the missing premise a catcher of a wanted statement gave.
///
/// @details
/// P is ground and canonical at its scope S; K is P with `marker` at its
/// output slot and v_w the value P has there.
/// 1. P is known at S or an ancestor: nothing.
/// 2. A known statement names the value v of K at S or an ancestor
///    (`IntegrationProcessor::knownValueAtOutput`): when v and v_w are in one
///    class, nothing; otherwise their equality becomes a wanted statement of
///    step @p step + 1 at S, searched at once when that step is below the
///    limit (`raiseEquality`).
/// 3. Otherwise, a source is parked under exactly K at S: the goal back
///    tracking admission of K at S is filed and the first source parked there
///    is replayed (`fileAdmission`), and P waits, filed.
/// 4. Otherwise P waits and nothing is filed.
///
/// A waiting premise belongs to one wanted statement: its record is keyed by
/// P, S and the wanted statement (`waitingKey`), so two wanted statements
/// asking for one premise wait with two records, each with its own step. A
/// waiting record that already exists, filed when it has to be, is not
/// written again.
///
/// @param mb        The block (single-threaded seam).
/// @param premise   P: canonical, ground, a positive operator application
///                  with one output slot (asserted); span stable across the
///                  call.
/// @param scope     S, the wanted statement's scope (asserted).
/// @param wantedKey The key of the wanted statement whose catcher gave P.
/// @param step      That statement's step.
/// @return True iff a waiting record was written or changed, a key filed or a
///         statement raised.
/// @invariant Writes no statement and no history row; 0% heap.
/// @see reviewAtPhase3End, drainCatcherFirings.
bool serveMissingPremise(Memory& mb, StrSpan premise, NameId scope, int64_t wantedKey, int32_t step);

/// @brief The end-of-phase-3 look of every block: retire the wanted
///        statements that became known or changed their canonical form, then
///        look at the waiting premises.
///
/// @details
/// The open wanted statements (the retired ones are left out before the
/// sort) are walked in decoded (text, scope) order; one that is known
/// (`wantedKnown`) or whose canonical form under the scope's present classes
/// is no longer its text (`wantedFormChanged`) retires (`retireWanted`); a
/// goal is seeded again under its new form at the block's next stall. The
/// waiting premises are walked in the same order: a parked-witness entry
/// (`record.value == 0`, asserted positive single-marker atom free of `pi_` and
/// `u_`) retries `IntegrationProcessor::tryServeParkedIntegrationWitness` and
/// is erased once served or settled; an operator entry (`record.value != 0`)
/// whose value a known statement now names raises the equality of the two
/// values when they are in different classes and is dropped, and a filed one
/// releases its key's goal back tracking admission (`releaseAdmission`); one
/// under whose key a source is now parked has its admission filed once; any
/// other stays. The catchers the raised equalities install close one staging
/// window (`CatcherInstallWindow`).
///
/// @param mb The block (enabled, single-threaded seam).
/// @return True iff anything changed (the caller keeps the block awake).
/// @invariant 0% heap.
/// @see seedAndSearch, Prover::performElemPhase3.
bool reviewAtPhase3End(Memory& mb);

/// @brief Seed the wanted statements from the open goals and search every
///        wanted statement over the rules it has not visited.
///
/// @details
/// Runs only when the block would go to sleep. The goals of `intToBeProved`
/// are walked in their sorted order (`sortToBeProvedKeys`); each goal of the
/// wanted shape (`wantedShape`) is recorded at step 0 in its canonical text.
/// When `mb.primedForContradiction` is set and `mb.exprKeyView()` starts with
/// `__contradiction__!`, its inner target is also recorded at `NameMap::MAIN_ID`
/// (step 0) when it matches `wantedShape`. Then every open wanted statement
/// below the step limit is searched in decoded (text, scope) order
/// (`searchWanted`), and when ordinary parked integration shapes exist,
/// `searchParkedCatchers` installs `u_marker` catchers (or serves single-premise
/// matches directly) for open step-0 compound goals. All catchers the pass
/// installs close one staging window (`CatcherInstallWindow`).
///
/// @param mb The block (enabled, single-threaded seam).
/// @return True iff a wanted statement was recorded, a catcher installed, a single-premise parked witness served directly, or a waiting record created.
/// @invariant 0% heap.
/// @see reviewAtPhase3End, Prover::performElemPhase3.
bool seedAndSearch(Memory& mb);

/// @brief Drain the burst's firings of one-shot operator catchers and
///        persistent `u_marker` parked-witness catchers.
///
/// @details
/// Reads the goal back tracking records of `Memory::admissionKeysOrdis2` in
/// their canonical order. Every record is at its catcher's install scope
/// (asserted: a firing at another scope stages no record).
/// - For one-shot operator catchers (non-`marker` canonical premises), groups
///   records by catcher owner key, serves the canonical missing premise only
///   when all records agree and the block has an open goal (or
///   `mb.primedForContradiction`), and spends the catcher (`spendCatcher`) in
///   every case.
/// - For persistent `u_marker` parked-witness catchers (positive single-`marker`
///   canonical premises), retains every distinct `(owner, text)` pair without
///   disagreement dropping, leaves the catcher live (`spent == 0`), dispatches
///   each through `IntegrationProcessor::tryServeParkedIntegrationWitness`, and
///   inserts a `record.value == 0` waiting record when not yet served or
///   settled.
/// The catchers the served operator premises install close one staging window
/// (`CatcherInstallWindow`).
///
/// @param mb The block (phase-2 finalize, single-threaded seam).
/// @return Nothing.
/// @invariant Every firing one-shot operator catcher is spent exactly once;
///            persistent `u_marker` catchers remain live until wanted
///            retirement; a live catcher's wanted statement is open (asserted);
///            0% heap.
/// @see AdmissionMemory::drainAdmissionKeysOrdis2.
void drainCatcherFirings(Memory& mb);

/// @brief Retire every open wanted statement of a block that has no open
///        goal left.
///
/// @details
/// Called at the phase-3 hook when the module does not run for the block
/// (`enabled` is false). A block whose goals are all closed (and not
/// `mb.primedForContradiction`) has nothing to back track for: each open wanted
/// statement retires (`retireWanted`), in decoded (text, scope) order, so its
/// catchers leave the join store and its filed admissions are removed. A block
/// with an open goal, `mb.primedForContradiction`, or without open wanted
/// statements is left as it is.
///
/// @param mb The block (single-threaded seam).
/// @return True iff a wanted statement retired.
/// @invariant 0% heap.
/// @see retireWanted, Prover::performElemPhase3.
bool retireWithoutGoal(Memory& mb);

/// @brief Check whether a bound rule premise has exactly one isolated variable slot
///        whose `(pred, arity, markerSlot)` shape matches a visible parked witness.
///
/// @details
/// Rejects negated atoms, anchors, non-flat atoms, positive binary `in` typing
/// premises, `u_pi_` tokens, and empty rules. When @p premiseN is `1`, all
/// non-marker slots must be `u_`-prefixed and the single bare variable slot is
/// matched directly against parked shapes. Counts argument slots holding bare
/// variables (not `u_`-prefixed) that do not appear in any other premise
/// `bound[k]` (`k != index`); accepts iff the count is exactly `1` and
/// `(arity, markerSlot, pred)` appears in @p shapesPtr (filtered to compound
/// shapes when @p compoundOnly is true). Shapes marked `isUniqDef` are accepted
/// only at Tier 2 (@p compoundOnly is true), only when @p allowUniqDef is true
/// (enforcing `D-1254`'s anchored single-open gate on the outer rule), and only
/// when every non-marker slot and every non-anchor side premise argument is
/// `u_`-prefixed.
///
/// @param bound        Bound premises of the rule (`u_` marks fixed values).
/// @param premiseN     Premise count.
/// @param index        Candidate premise index inside `[0, premiseN)` (asserted).
/// @param shapeBuf     Backing predicate character buffer for @p shapesPtr.
/// @param shapesPtr    Contiguous array of `IntegrationProcessor::ParkedIntegrationShape`.
/// @param shapeIndices Indices into @p shapesPtr visible at the goal scope.
/// @param shapeN       Number of entries in @p shapeIndices.
/// @param compoundOnly When true, accepts only `isCompound` parked shapes (Tier 2).
/// @param outSlot      Receives the isolated marker slot index when matched.
/// @param allowUniqDef When true (Tier 2 from an outer rule passing `D-1254`), permits `isUniqDef` shapes.
/// @return True iff @p bound[index] qualifies as a parked-witness catcher head.
/// @invariant Pure read; allocates nothing.
/// @see searchParkedCatchers.
static bool parkedPremiseMarkerSlot(const StrSpan* bound, int32_t premiseN, int32_t index,
    const PagedVector<char>& shapeBuf, const void* shapesPtr, const int32_t* shapeIndices,
    int32_t shapeN, bool compoundOnly, int32_t& outSlot, bool allowUniqDef = false);

/// @brief Search visible Tier-1 goal rules and 1-hop Tier-2 helper rules to install
///        `u_marker` parked-witness catchers for a step-0 positive compound goal.
///
/// @details
/// Filters @p shapesPtr to those visible at @p wantedKey's scope; returns immediately
/// when none are visible or when @p wantedKey is retired or not a positive flat
/// compound goal outside contradiction scopes. For each visible rule chain (up to
/// 21 elements for Tier 1 and inner Tier 2; up to `MAX_ADMISSION_KEY_ELEMENTS + 1`
/// for outer Tier 2) concluding the goal's predicate, binds the head to the goal.
/// Installs Tier-1 catchers directly for multi-premise rules matching
/// @ref parkedPremiseMarkerSlot, serves single-premise (`premiseN == 1`)
/// parked-witness matches directly via
/// `IntegrationProcessor::tryServeParkedIntegrationWitness` (recording a
/// `record.value == 0` waiting entry when not yet served or settled), and for
/// each positive flat compound premise retaining a bound non-anchor `u_`
/// argument scans visible helper rules concluding that premise to install
/// Tier-2 catchers against compound parked shapes only. For `isUniqDef` shapes,
/// enforces `D-1254`'s outer-rule gate: unanchored outer rules without a
/// reflexive disequality permit them, single-anchored outer rules permit them
/// only when every non-anchor sibling is signed flat, no sibling is a reflexive
/// disequality, every ground sibling holds at or above @p wantedKey's scope
/// (`IntegrationProcessor::elementKnownAtOrAbove`), exactly one non-typing open
/// premise exists and is positive, and every open binary `in[v, u_S]` typing
/// variable `v` is covered by an open argument of that sole open premise. Note
/// that head binding runs solely through `bindRuleHeadToTarget`, so anchored
/// sibling premises or typing sets referencing non-head anchor slots remain
/// conservatively unbound and are rejected rather than over-admitted. Each
/// catcher head replaces its isolated variable slot with `u_marker`, which
/// `HashRuleEvaluator` strips to `marker` at fire time.
///
/// @param mb        Owning logical block (single-threaded seam).
/// @param wantedKey Step-0 wanted statement key (recorded, asserted).
/// @param shapeBuf  Backing predicate buffer of @p shapesPtr.
/// @param shapesPtr Contiguous array of `IntegrationProcessor::ParkedIntegrationShape`.
/// @param shapeN    Entry count in @p shapesPtr.
/// @return Number of new parked-witness catchers installed, direct single-premise serves performed, and waiting records created.
/// @invariant Zero heap allocation; deduplicates via `installCatcher`.
/// @see seedAndSearch, drainCatcherFirings, IntegrationProcessor::collectOrdinaryParkedIntegrationShapes.
int32_t searchParkedCatchers(Memory& mb, int64_t wantedKey, const PagedVector<char>& shapeBuf,
    const void* shapesPtr, int32_t shapeN);

private:

/// @brief Install one catcher once per identity text and scope.
///
/// @details
/// The catcher's record is keyed by its owner key
/// (`HashRuleInstaller::goalBacktrackCatcherOwner`), which no real rule can
/// have; a catcher already recorded under the key, spent or not, is not
/// installed again. One-shot operator catchers belong to a single wanted
/// statement; persistent `u_marker` parked catchers may be handed off in
/// `retireWanted` to another open step-0 positive compound wanted goal at the
/// same scope.
///
/// @param mb        The block (single-threaded seam).
/// @param key       The other premises, then the missing premise.
/// @param keyN      Their count.
/// @param identity  The catcher's identity text.
/// @param scope     The install scope.
/// @param scopeText The install scope's text (a stable copy).
/// @param wantedKey The wanted statement it serves.
/// @return True iff the catcher was new and is installed.
/// @invariant Writes the catcher record and its join records only.
/// @see HashRuleInstaller::installGoalBacktrackCatcher.
bool installCatcher(Memory& mb, const StrSpan* key, int32_t keyN, StrSpan identity, NameId scope,
    StrSpan scopeText, int64_t wantedKey);

/// @brief Raise the equality of two values as a wanted statement.
///
/// @param mb    The block (single-threaded seam).
/// @param a     One value.
/// @param b     The other value.
/// @param scope The scope.
/// @param step  The equality's step.
/// @return True iff the equality is a new wanted statement.
/// @invariant Searches a new statement at once when @p step is below the
///            limit.
/// @see serveMissingPremise.
bool raiseEquality(Memory& mb, StrSpan a, StrSpan b, NameId scope, int32_t step);

/// @brief The first source parked under exactly a key at a scope.
///
/// @param mb        The block.
/// @param markedKey The key (P with `marker` at its output).
/// @param scopeText The scope's text.
/// @return The `valueInterner` id of the first parked source, or 0 when no
///         source is parked under the key at the scope.
/// @invariant Mints nothing.
/// @see fileAdmission.
int32_t parkedSourceUnder(Memory& mb, StrSpan markedKey, StrSpan scopeText);

/// @brief File the goal back tracking admission of a key at a scope and
///        replay the one source parked under it.
///
/// @details
/// The `admissionMap` entry is a value with the batch's depth and secondary
/// limits, no chain (so it admits the one witness and advances nothing) and
/// the flag `kAdmissionGoalBacktrackFlag`: a key with only such values is
/// never offered to a demand-built rule, at filing or later, so no rule is
/// asked to construct the value (`RejectedSourceReplay::demandOnlyGoalBacktrack`).
/// Then exactly one parked source is replayed: the first record of the run
/// parked under exactly the key at exactly the scope, the record
/// `parkedSourceUnder` reads (`RejectedSourceReplay::replayFirstParkedSource`);
/// the other records stay parked and no ancestor park is released. A grown
/// run is reported to the canonical demand index as every admission writer
/// reports it.
///
/// @param mb        The block (single-threaded seam).
/// @param markedKey The key; a source is parked under it at the scope.
/// @param scopeText The scope's text.
/// @return Nothing.
/// @invariant Mints the key into the template interner.
/// @see parkedSourceUnder, RejectedSourceReplay::replayFirstParkedSource.
void fileAdmission(Memory& mb, StrSpan markedKey, StrSpan scopeText);

/// @brief Remove the goal back tracking admission of a key at a scope once no
///        filed waiting premise needs it.
///
/// @details
/// Called after a filed waiting premise of the key was resolved (its value
/// named) or dropped (its wanted statement retired). When another waiting
/// record at @p scope is filed under a key of the same canonical form, the
/// admission stays. Otherwise the flagged values are removed
/// (`eraseGoalBacktrackAdmissionValues`; ordinary values stay, an emptied key
/// leaves) under the stored spelling of the key and under its canonical form
/// at the scope, because a class re-key may have moved the value to the
/// canonical spelling meanwhile; every touched key is reported to the
/// canonical demand index.
///
/// @param mb          The block (single-threaded seam).
/// @param markedKeyId The `valueInterner` id of the key's stored spelling.
/// @param scope       The scope (nonzero, asserted).
/// @return The number of flagged values removed.
/// @invariant Removes no value without the flag; 0% heap.
/// @see fileAdmission, retireWanted, reviewAtPhase3End.
int32_t releaseAdmission(Memory& mb, int32_t markedKeyId, NameId scope);

/// @brief The key of the waiting record of a premise for one wanted
///        statement.
///
/// @details
/// `packInt32Pair` of the `valueInterner` id of the identity text (the
/// premise, a space, the wanted statement's text; the space keeps the two
/// texts apart, as no statement text holds one) and the wanted statement's
/// scope. Decoded order of the identity texts is premise order first, then
/// wanted statement order.
///
/// @param mb        The block (mints the identity text).
/// @param premise   The premise's canonical text (any span; copied before
///                  the mint).
/// @param wantedKey The wanted statement's key (recorded).
/// @return The waiting record's key.
/// @invariant 0% heap.
/// @see serveMissingPremise.
int64_t waitingKey(Memory& mb, StrSpan premise, int64_t wantedKey);

/// @brief Whether a wanted statement's canonical form under its scope's
///        present classes differs from its stored text.
///
/// @details
/// The stored text was canonical when the statement was recorded; after a
/// class merge the statement can be known only in another spelling, so the
/// record would never retire and the goal would be seeded a second time.
///
/// @param mb        The block.
/// @param wantedKey The wanted statement's key (recorded).
/// @return True iff `canonicalStatement` of the stored text differs from it.
/// @invariant Mints nothing; builds the scope's class view on first use.
/// @see reviewAtPhase3End.
bool wantedFormChanged(Memory& mb, int64_t wantedKey);

/// @brief One rule-index staging window around a pass that installs
///        catchers.
///
/// @details
/// `HashRuleInstaller::installGoalBacktrackCatcher` opens and closes a window
/// of its own; at depth 0 every install would close it, and the close runs
/// `HashRuleIndex::closeRuleIndexStaging`, whose `refreshUsedAsPremise`
/// scans every join record of the block. A pass (`seedAndSearch`,
/// `reviewAtPhase3End`, the serving loop of `drainCatcherFirings`) holds one
/// window: inside it an install's own open and close only move the depth
/// counter, and the window's end closes once, when it is the outermost and
/// the pass installed a catcher. A pass that installed nothing staged
/// nothing (asserted) and closes nothing.
struct CatcherInstallWindow {
    /// @brief Open the window: raise the block's staging depth and note how
    ///        many catchers the block holds.
    /// @param block The block (single-threaded seam).
    explicit CatcherInstallWindow(Memory& block);
    /// @brief Close the window: lower the depth; at depth 0 close the
    ///        staging once if the pass installed a catcher.
    ~CatcherInstallWindow();
    CatcherInstallWindow(const CatcherInstallWindow&) = delete;
    CatcherInstallWindow& operator=(const CatcherInstallWindow&) = delete;
    Memory& mb;
    int32_t catchersAtOpen;
};

/// @brief The keys of one of the three record maps in decoded (text, scope)
///        order, the records a predicate keeps only.
///
/// @details
/// The kept keys are collected first, then sorted by their decoded text
/// (high half, @p texts) and their decoded scope (low half, NameMap).
///
/// @tparam Map  A `TypedColdMap<int64_t, Record>` whose key packs a text id
///              (high half) and a NameMap scope id (low half).
/// @tparam Keep A callable `bool(int32_t id)` on the map's 1-based ids.
/// @param map      The map.
/// @param texts    The interner of the high halves.
/// @param mb       The block (its NameMap).
/// @param arena    Gen-tier arena receiving the array; the caller owns the
///                 frame.
/// @param outCount Receives the kept key count.
/// @param keep     Which records to keep.
/// @return The sorted kept keys, or null when none is kept.
/// @invariant Mints nothing.
template <typename Map, typename Keep>
int64_t* sortedKeys(const Map& map, const ValueInterner& texts, const Memory& mb, ScratchArena& arena,
    int32_t& outCount, Keep&& keep) const {
    const int32_t n = map.count();
    outCount = 0;
    if (n == 0) return nullptr;
    int64_t* keys = reinterpret_cast<int64_t*>(arena.resolve(arena.alloc(
        n * static_cast<int32_t>(sizeof(int64_t)), static_cast<int32_t>(alignof(int64_t)))));
    for (int32_t i = 1; i <= n; ++i)
        if (keep(i)) keys[outCount++] = map.keyAt(i);
    if (outCount == 0) return nullptr;
    std::sort(keys, keys + outCount, [&](int64_t a, int64_t b) {
        const int c = compareSpans(texts.decodeView(static_cast<int32_t>(static_cast<uint64_t>(a) >> 32)),
            texts.decodeView(static_cast<int32_t>(static_cast<uint64_t>(b) >> 32)));
        if (c != 0) return c < 0;
        return compareSpans(mb.nameMap.decodeView(static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(a)))),
            mb.nameMap.decodeView(static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(b))))) < 0;
    });
    return keys;
}

const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
Canonicalizer& canonicalizer;
CanonicalTemplateMatcher& canonicalTemplates;
IntegrationProcessor& integrationProcessor;
HashRuleInstaller& hashRuleInstaller;
RejectedSourceReplay& rejectedSourceReplay;
};
}
