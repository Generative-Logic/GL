/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../logical_block/canonicalizer.hpp"
#include <string>
#include <vector>

namespace gl {

class AdmissionMemory;
class EquivalenceQueries;
class HashRuleInstaller;
class ImplicationSubproofs;

/// @brief The usefulness test of a weak induction step block: can its
///        hypothesis help the step at all?
///
/// @details
/// A weak step block holds the conjecture at `rec` as its induction
/// hypothesis. The grid build plants, in the scope `main_boundary_is_useful`
/// on the step block's `main`, the hypothesis premises with their fixed-name
/// prefixes removed (the hypothesis variables keep the conjecture's names: the
/// best case). The scope sees `main`'s statements and rules, so `main`'s rules
/// fire on the planted rows and their results land in the scope (I-38);
/// equality classes form and apply there as anywhere, while nothing
/// disintegrates, is admitted or becomes a goal there. Two kinds of test read
/// the scope after each standard processing (@ref settle):
///
/// - **The head kind** (D-521). When the hypothesis head is an operator
///   expression whose output the configuration marks `uniquely_definable`, and
///   the conjecture has exactly one premise with the head's operator, the head
///   can at best restate that premise. The head is planted too, its output
///   replaced by a test variable `test_level_<level>_<serial>`, and the key,
///   the conjecture premise with the open slot written `marker`, is compared
///   with it through the scope's classes (@ref caught). For row 81 the Peano
///   uniqueness of the successor joins 10 and 9 from the planted s(rec) = 10
///   and the seed s(rec) = 9. A catch within @ref kTestBursts proof bursts
///   flags the block for the barrier's switch-off.
/// - **The contradiction kind.** When the hypothesis premises have exactly one
///   instance in the block (@ref instanceDetermined), the planted rows are that
///   instance. If the scope becomes contradictory with the block while `main`
///   is not (@ref contradictory), the hypothesis can never fire. Only the
///   hypothesis goes (@ref retireDeadHypothesis): the block stays active as the
///   case block it also is. The kind is read for @ref kContradictionTestBursts
///   proof bursts.
///
/// When no kind is left open the scope is queued for wiping.
///
/// The test only prunes: a wrong verdict can lose an induction route, never
/// add a fact.
///
/// @invariant Nothing planted or derived in the scope leaves it: the scope
///            exports no mail, goal or chapter row.
/// @see ProofGridBuilder::addTheoremToMemory, LogicBlockOperations::standardProcessing,
///      ScopeLifecycle::switchOffUselessStep, ScopeSyntax::atOrBelowUsefulnessScope.
class InductionUsefulness {
public:
    /// The proof bursts the head kind stays open: the two warm-up bursts and
    /// one more, the first in which the anchors' uniqueness rules can join row
    /// 81's s(rec) values (maintainer, 2026-10-16).
    static constexpr int kTestBursts = 3;

    /// The proof bursts the contradiction kind stays open: twenty, which cover
    /// every catch seen in ENT2 (bursts 3, 8 and 16).
    static constexpr int kContradictionTestBursts = 20;

    /// The head kind's bit in `Memory::usefulnessKinds`.
    static constexpr uint8_t kHeadKind = 1;
    /// The contradiction kind's bit in `Memory::usefulnessKinds`.
    static constexpr uint8_t kContradictionKind = 2;

    /// @brief The planted content and key of one step block's usefulness test.
    ///
    /// @details Built by @ref qualify from the conjecture and the hypothesis;
    /// planted by the grid build and recorded by @ref arm. Every expression is
    /// in plain form (no `u_` prefixes).
    struct Test {
        /// The kinds the hypothesis qualifies for (@ref kHeadKind,
        /// @ref kContradictionKind).
        uint8_t kinds = 0;
        /// The hypothesis premises, fixed-name prefixes removed, in order.
        std::vector<std::string> premises;
        /// The hypothesis head with its output replaced by @ref testVariable
        /// (head kind only).
        std::string head;
        /// The conjecture premise with the head's operator, its output `marker`
        /// (head kind only).
        std::string key;
        /// The open slot: the head operator's output argument index (head kind
        /// only; -1 otherwise).
        int32_t openSlot = -1;
        /// The test variable `test_level_<level>_<serial>` (head kind only).
        std::string testVariable;
        /// The hypothesis's own goals (contradiction kind only): the premises
        /// of the one instance that are not premises of the conjecture, then
        /// the marked form of each of them the hypothesis install files.
        std::vector<std::string> ownGoals;
    };

    /// @brief Bind the test to its collaborators and the proof burst counter.
    ///
    /// @details The component owns no state; it borrows its collaborators for
    /// the prover's lifetime. The burst counter is the prover's own
    /// (`Prover::proofBurstNumber`, 1-based, warm-up included).
    ///
    /// @param canonicalizer        Class-canonical forms at a scope.
    /// @param definitions          Compiled definitions and their configuration.
    /// @param equivalenceQueries   Class-aware knowledge of statements.
    /// @param hashRuleInstaller    The rule install and removal doors.
    /// @param implicationSubproofs The subproof parks.
    /// @param admissionMemory      The install's demand classification
    ///                             (`AdmissionMemory::classifyChainElement`).
    /// @param proofBurstNumber     The number of the batch's current proof burst.
    /// @return None; construction binds the references.
    InductionUsefulness(Canonicalizer& canonicalizer,
                        const CompiledDefinitionRegistry& definitions,
                        EquivalenceQueries& equivalenceQueries,
                        HashRuleInstaller& hashRuleInstaller,
                        ImplicationSubproofs& implicationSubproofs,
                        const AdmissionMemory& admissionMemory,
                        const int& proofBurstNumber);

    /// @brief Decide whether a weak step block's hypothesis qualifies for the
    ///        usefulness test, and build the test when it does.
    ///
    /// @details
    /// Two kinds, decided independently. The head kind: the head is a
    /// positive operator expression with exactly one output argument, that
    /// output is a free variable (no `u_` prefix) and is listed in the
    /// operator's `uniquely_definable`, every other head argument is fixed or
    /// named in a hypothesis premise, and the conjecture has exactly one
    /// positive premise with the head's operator. The contradiction kind: the
    /// premises have one instance in the block (@ref instanceDetermined). On
    /// success @p out receives the kinds and the plain-form premises; for the
    /// head kind also the head (output replaced by the test variable
    /// `test_level_<blockLevel>_0`), the key (that premise with its output
    /// written as `marker`) and the open slot; for the contradiction kind the
    /// hypothesis's own goals. A hypothesis with more own goals than a block
    /// records (`Memory::kMaxHypothesisOwnGoals`) does not qualify for the
    /// contradiction kind. A hypothesis that qualifies for neither kind is a
    /// defined result.
    ///
    /// @param conjectureChain The conjecture's premises, anchor included, in
    ///                        order (plain form).
    /// @param anchorName      The batch anchor's name (`AnchorFTA`, ...).
    /// @param hypothesisChain The hypothesis premises (`u_` form), as built by
    ///                        `ProofGridBuilder::createAuxyImplication`.
    /// @param hypothesisHead  The hypothesis head (`u_` form).
    /// @param blockLevel      The step block's level (the test variable's level).
    /// @param out             Receives the test on success.
    /// @return `true` iff the hypothesis qualifies for at least one kind.
    /// @see arm, instanceDetermined, ownGoalsOf.
    bool qualify(const std::vector<std::string>& conjectureChain,
                 const std::string& anchorName,
                 const std::vector<std::string>& hypothesisChain,
                 const std::string& hypothesisHead,
                 int blockLevel,
                 Test& out) const;

    /// @brief Decide whether a hypothesis's premises have exactly one
    ///        instance in the block, under the conjecture's own names.
    ///
    /// @details
    /// Every premise must be a flat atom (`(c[...])` or `!(c[...])`); its
    /// arguments without `u_` are its free variables. A free variable is
    /// determined when it is the argument at a uniquely definable index
    /// (`CoreExpressionConfig::uniquelyDefinableIndices`) of a positive premise
    /// whose core is an operator and whose other arguments are fixed (`u_`) or
    /// determined, and the conjecture chain holds a positive premise equal to
    /// that premise with its `u_` prefixes removed; the determination is
    /// iterated until nothing changes. The premises have one instance, the
    /// premises with the prefixes removed, when every free variable is
    /// determined (vacuously when there is none). Reads the texts and the
    /// operators' configuration only.
    ///
    /// @param conjectureChain The conjecture's premises, anchor included
    ///                        (plain form).
    /// @param hypothesisChain The hypothesis premises (`u_` form).
    /// @return `true` iff every premise is flat and every free variable is
    ///         determined.
    /// @see qualify, contradictory.
    bool instanceDetermined(const std::vector<std::string>& conjectureChain,
                            const std::vector<std::string>& hypothesisChain) const;

    /// @brief The hypothesis's own goals: what its integration demands serve
    ///        only it.
    ///
    /// @details
    /// The premises of the one instance (each hypothesis premise with its
    /// `u_` prefixes removed) that are not premises of the conjecture, in
    /// chain order, then the marked form of each of them that the hypothesis
    /// install files: the install's own classification
    /// (`AdmissionMemory::classifyChainElement`, recursion-owned, the
    /// hypothesis's fixed names as remaining arguments) gives the premise one
    /// open argument, and the marked form is the instance with that argument
    /// written `marker`. A premise without such a demand (an atomic core, a
    /// negated or two-input compound relation, two or more open arguments)
    /// has no marked form. A premise of the conjecture is a key on the
    /// block's parent chain: it is the block's own and never the hypothesis's
    /// alone. Duplicates are kept once.
    ///
    /// @param conjectureChain The conjecture's premises (plain form).
    /// @param hypothesisChain The hypothesis premises (`u_` form), every one
    ///                        flat (asserted).
    /// @return The own goals, instance premises first.
    /// @see qualify, retireDeadHypothesis, AdmissionMemory::updateAdmissionMap.
    std::vector<std::string> ownGoalsOf(const std::vector<std::string>& conjectureChain,
                                        const std::vector<std::string>& hypothesisChain) const;

    /// @brief Record a planted test on its step block and mark it pending.
    ///
    /// @details Called by the grid build right after the test's premises (and,
    /// for the head kind, its head) entered the step block at
    /// `main_boundary_is_useful` through the statement door. Resolves the
    /// head through `main_boundary_is_useful`'s equivalence classes so an
    /// equality premise that rewrote the head at the canonical door matches the
    /// registered statement. Stores the scope id and the open kinds
    /// (`Memory::usefulnessScopeId`, `usefulnessKinds`); for the head kind also
    /// the registered head id and key id and the open slot
    /// (`usefulnessHeadId`, `usefulnessKeyId`, `usefulnessOpenSlot`); for the
    /// contradiction kind the hypothesis's own goals
    /// (`hypothesisOwnGoalIds`). Sets `Memory::usefulnessTest` to `Pending`.
    ///
    /// @param stepBlock The weak step block (resident, at grid build).
    /// @param test      The planted test.
    /// @return None.
    /// @invariant The block carries no test yet, the test has a kind, the scope
    ///            is a child of `main`, a head kind's canonical head registered
    ///            at the scope, and the own goals fit the block's record (all
    ///            asserted).
    /// @see qualify, settle.
    void arm(Memory& stepBlock, const Test& test) const;

    /// @brief Whether the key catches the planted head under the usefulness
    ///        scope's classes.
    ///
    /// @details Reads the head and the key through the classes at
    /// `main_boundary_is_useful` (text-only `canonicalFormAtScope`, which
    /// mints nothing) and compares them: the same operator and every argument
    /// equal except the open slot. Heap-free; the canonical texts ride the
    /// per-slot string scratch and are released on return.
    ///
    /// @param stepBlock A step block with a pending head kind (asserted).
    /// @return `true` iff the key catches the head: the step is useless.
    /// @see settle.
    bool caught(Memory& stepBlock) const;

    /// @brief Whether the usefulness scope has become contradictory with the
    ///        block through what was planted there.
    ///
    /// @details The scope is contradictory when (a) a row registered and known
    /// at the scope has its negation known at the scope or above, up to the
    /// scope's complete classes (`EquivalenceQueries::elementKnownAtOrAbove`),
    /// while the row itself is not known at `main`; or (b) an inequality
    /// `!(=[a,b])` known at `main` or at the scope has its equality `(=[a,b])`
    /// read with one class on both sides through the scope's classes
    /// (`Canonicalizer::canonicalFormAtScope`, text only, as @ref caught reads
    /// them) but not through `main`'s. The conditions at `main` keep a
    /// contradiction of `main` itself, which proves the step's goal, out of the
    /// catch. Mints nothing and opens nothing; the texts ride the per-slot
    /// string scratch, released on return.
    ///
    /// @param stepBlock A step block with a pending contradiction kind
    ///                  (asserted).
    /// @return `true` iff the planted instance contradicts the block.
    /// @see settle, instanceDetermined.
    bool contradictory(Memory& stepBlock) const;

    /// @brief The rows at a step block's usefulness scope.
    ///
    /// @details Counts the statement registry's rows whose validity is
    /// `Memory::usefulnessScopeId` (the scope holds no nested scope).
    ///
    /// @param stepBlock A step block carrying a usefulness test (asserted).
    /// @return The number of rows at the scope.
    /// @invariant Reads only; heap-free.
    /// @see settle.
    static int32_t usefulnessScopeRows(const Memory& stepBlock);

    /// @brief Retire a weak step block's hypothesis that can never fire, and
    ///        keep the block.
    ///
    /// @details
    /// Called by @ref settle when the contradiction kind catches. Only the
    /// hypothesis goes; the block stays active with its goal, its seed and
    /// everything else, as the case block it also is:
    /// - the hypothesis rule leaves the block's rule pool
    ///   (`HashRuleInstaller::removeRuleFromHashMemory` of
    ///   `Memory::recursionAuxyImplId`'s text at `main`, then
    ///   `finishRuleRemovals`);
    /// - every algebra admission value carrying
    ///   `kAdmissionInductionHypothesisFlag` is erased
    ///   (`eraseInductionHypothesisAdmissionValues`);
    /// - every OR-opening demand the hypothesis filed is erased
    ///   (`eraseOrdis2DemandValuesOfSource` with the hypothesis's rule id);
    /// - `Memory::hypothesisRetired` is set, so every instruction, park or
    ///   marker preparation whose original goal is one of the hypothesis's own
    ///   goals takes no fill (`CanonicalTemplateMatcher::retiredHypothesisGoal`);
    /// - the hypothesis's joint and reductio parks and the parks with one of
    ///   its own goals are erased
    ///   (`ImplicationSubproofs::eraseRetiredHypothesisParks`);
    /// - every `main`-level scope `_var…_hypo_<g>` of an own goal `g` without a
    ///   marker is queued for the wipe.
    ///
    /// The induction scopes `_is_…`, the bare subproofs already open, the
    /// integration rules of the own goals and the history stay.
    ///
    /// @param stepBlock The weak step block (resident, owned by the caller's
    ///                  worker or the single-threaded seam).
    /// @return None.
    /// @invariant Runs once per block (asserted through
    ///            `Memory::hypothesisRetired`); the block has its hypothesis
    ///            installed (asserted); heap-free.
    /// @see settle, eraseInductionHypothesisAdmissionValues,
    ///      eraseOrdis2DemandValuesOfSource,
    ///      ImplicationSubproofs::eraseRetiredHypothesisParks.
    void retireDeadHypothesis(Memory& stepBlock) const;

    /// @brief Settle a pending usefulness test at the end of a standard
    ///        processing call.
    ///
    /// @details Does nothing for a block without a pending test. The head kind
    /// is read first (@ref caught): a catch makes the test `Caught` and the
    /// barrier switches the block off (`ScopeLifecycle::switchOffUselessStep`).
    /// Otherwise the contradiction kind is read (@ref contradictory): a catch
    /// retires the hypothesis at once (@ref retireDeadHypothesis) and closes
    /// the kind. Without a catch the head kind closes after burst
    /// @ref kTestBursts and the contradiction kind after burst
    /// @ref kContradictionTestBursts since step activation. When the
    /// contradiction kind closes (caught, expired, or ended by a head-kind
    /// switch-off), the proof burst and the rows at the usefulness scope are
    /// recorded for the barrier's diagnostics line
    /// (`Memory::usefulnessReportOwed` 2, 1 or 3, `usefulnessEndBurst`,
    /// `usefulnessEndRows`). With no kind left open the test becomes `Done`.
    /// On `Caught` and `Done` the scope is queued on
    /// `Memory::pendingWipeScopes`, so the same call's scope cleanup wipes it.
    ///
    /// @param stepBlock The block whose standard processing call ends.
    /// @return None.
    /// @see caught, contradictory, retireDeadHypothesis, arm.
    void settle(Memory& stepBlock) const;

    /// @brief Return a flat expression with one argument replaced.
    ///
    /// @details Rebuilds `(<core>[a0,...,an])` with argument @p slot set to
    /// @p value; the expression must be positive and flat.
    ///
    /// @param expression A positive flat expression.
    /// @param slot       The argument index to replace (asserted in range).
    /// @param value      The replacement argument.
    /// @return The rebuilt expression.
    static std::string withArgumentAt(const std::string& expression, int32_t slot,
                                      const std::string& value);

private:
    Canonicalizer& canonicalizer;
    const CompiledDefinitionRegistry& definitions;
    EquivalenceQueries& equivalenceQueries;
    HashRuleInstaller& hashRuleInstaller;
    ImplicationSubproofs& implicationSubproofs;
    const AdmissionMemory& admissionMemory;
    const int& proofBurstNumber;
};

} // namespace gl
