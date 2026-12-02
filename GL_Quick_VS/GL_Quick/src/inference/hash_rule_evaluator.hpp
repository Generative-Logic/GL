/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "hash_key_builder.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/logic_block_identity.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
namespace gl {
class BracketOpeningProcessor;
class IfScopeIdentity;
/// @brief The premises of one firing and what the firing gates derive from
///        them.
///
/// @details
/// Filled by `HashRuleEvaluator::prepareFiringPremises` for one request of
/// the hash engine or one complete binding of the join engine, and read by
/// `HashRuleEvaluator::fireRuleRecord` for every rule record fired on these
/// premises. `premise` holds one pointer per rule premise in the caller's
/// order; one statement may stand for two premises. `combinedLevels` points
/// into the caller's gen-scratch arena and lives until the caller pops it.
/// The premises' sealed texts (`sealed`, in the origin order of a head
/// record) are made on the first head record (`premisesSealed`).
/// @brief Citation strings shared by the firing records of one block's join
///        in one burst.
///
/// @details
/// The original and scope of each row are sealed onto the burst's page set
/// once, on the first record that cites the row; the rule being joined has
/// one cell until the join moves to the next rule, and so has a marker rule's
/// sorted remaining arguments; the scope `main` and the tag `implication` are
/// sealed once. A record owns its dependency array and
/// refers to string bytes on the same page set, which outlives every record
/// (D-874). Only the join fills a premise set's
/// cache pointer; the hash engine seals every record's strings itself.
struct JoinCitationCache {
    SealedExpressionWithValidity* rows = nullptr;  ///< one cell per block row, empty until sealed
    const int32_t* rowOf = nullptr;                ///< per rule premise, its row (the current binding)
    SealedExpressionWithValidity rule;             ///< the current rule's citation, empty until sealed
    SealedSpan<SealedString> remaining;            ///< the current marker rule's sorted remaining arguments
    bool remainingSealed = false;                  ///< whether `remaining` holds the current rule's
    SealedString mainScope;                        ///< the scope `main`, empty until sealed
    SealedString implicationTag;                   ///< the tag `implication`, empty until sealed
};

struct FiringPremises {
    static constexpr int32_t kMaxPremises = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    const IntEncodedExpr* premise[kMaxPremises];
    int32_t count = 0;
    NameId consensusValidityId = 0;
    StrSpan validityView;
    bool pure = false;
    int32_t iteration = 0;
    const int* combinedLevels = nullptr;
    int32_t combinedCount = 0;
    bool premisesSealed = false;
    int32_t sealedCount = 0;
    SealedExpressionWithValidity sealed[kMaxPremises];
    JoinCitationCache* citations = nullptr;  ///< the join's shared citations; nullptr in the hash engine
    int32_t joinChunk = 0;                   ///< the join's chunk of the binding, copied into every record it fires
    bool skipKnownHead = false;              ///< the join's rule: a head known at `main` is not recorded
    bool dropKnownHead = false;              ///< a main batch's join: a head known at its scope is not recorded, apart from the kept heads (`knownHeadKept`)
};
/// @brief Evaluate hash rules and apply their ordered firing records.
/// @details Owns this algorithm boundary; logical blocks retain their physical stores.
class HashRuleEvaluator {
public:
/// @brief Bind HashRuleEvaluator inputs.
/// @details Binds the existing inputs without performing proof work or moving storage.
/// @param parameters Existing parameters interface or settings.
/// @param definitions Existing definitions interface or settings.
/// @param admissionPolicy Existing admissionPolicy interface or settings.
/// @param blockIdentity Existing blockIdentity interface or settings.
/// @param ifScopeIdentity The `_if_` scope identity the firing drain refuses
///        a repeated hypothesis instance with (D-724).
/// @param bracketOpening The bracket opening the firing drain asks whether a
///        bracket lemma's head is forced (D-881).
/// @return None; construction binds the supplied references.
HashRuleEvaluator(const ProverParameters& parameters, const CompiledDefinitionRegistry& definitions, AdmissionPolicy& admissionPolicy, const LogicBlockIdentity& blockIdentity, const IfScopeIdentity& ifScopeIdentity, BracketOpeningProcessor& bracketOpening);

public:
/// @brief Phase-2 early-exit predicate: does this freshly-fired head
        ///        prove the LB is doomed, so its hashburst can stop now?
        ///
        /// @details
        /// The join (`JoinFiring::fireBlock`, run by `performElem2`) fires a
        /// block's bindings one at a time. Contradiction / induction-goal LBs
        /// become determinably doomed the moment a single head fires;
        /// continuing to fire the rest of their bindings is the incubator's
        /// dominant wasted runtime. Run on each non-marker head `FiringRecord`
        /// a binding just produced, this predicate reports whether the LB is
        /// now doomed so the join can lower the LB's external doom line and
        /// the burst stops.
        ///
        /// It is a pure detection mirror of the phase-3 discharge sites — it
        /// emits nothing and mutates nothing. The reasons match
        /// `dischargeContradiction` (contradiction, vacuous truth) and
        /// `dischargeToBeProved` (toBeProved reached) exactly, so
        /// a `true` here
        /// is always confirmed by the authoritative phase-3 discharge: the
        /// triggering head — appended to the task's sealed-page record chain
        /// before this runs — is
        /// deposited by the still-`isActive` finalize and found by phase 3.
        ///
        /// Read-only on `body` and on the shared `NameMap`: it uses
        /// `NameMap::lookup` (never the minting `encode`) and only reads
        /// `intKnownStatements` / `intToBeProved`, so it is safe to call from the
        /// parallel part-threads sharing one LB (D-116).
        /// No member of `body` is written.
        ///
        /// @param body The LB whose part is firing. Inspected read-only:
        ///        `primedForContradiction`, `isPartOfRecursion`, `nameMap`,
        ///        `intKnownStatements`, `toBeProved`.
        /// @param fr The head firing record just produced. Must be a head
        ///        (`!fr.isMarker && !fr.isOrdis2Demand`); markers and
        ///        ordis2-demand records never deactivate (a demand's
        ///        `rplExpr2` is a demanded premise text, not a deposit).
        /// @return `true` iff one of the deactivation reasons holds for
        ///         `fr` (the LB is doomed); `false` otherwise.
        /// @invariant Mutates nothing; never mints in the `NameMap`.
        /// @see `dischargeContradiction` / `dischargeToBeProved` — the phase-3
        ///      sites this predicate mirrors and that perform the real discharge.
        /// @see `JoinFiring::fireBlock` — the phase-2 caller that, on a hit,
        ///      lowers the external per-LB doom line so the burst stops.
bool burstDeactivates(const Memory& body, const FiringRecord& fr) {
            assert(!fr.isMarker && !fr.isOrdis2Demand
                && "burstDeactivates inspects head records only");

            const bool atMain =
                equalSpans(StrSpan(fr.validityName), StrSpan("main", 4));

            // Reason "toBeProved reached": an LB — direct OR recursion — fired
            // the head closing its SOLE remaining main-scope goal
            // (toBeProved.size()==1). A single-chapter proof that reaches its goal is as
            // doomed as an induction one, so this is NOT gated on
            // isPartOfRecursion (gating it left single-chapter-proof LBs unable to
            // early-exit at all). The size()==1 guard keeps a multi-goal LB
            // alive: under LB-split its goals are owned by different parts and
            // the shared stop flag would otherwise cut a sibling before it fires
            // its own goal. Only the last goal truly dooms the LB.
            if (!parameters.compressor_mode && atMain) {
                // Non-minting packed probe — this predicate runs in the
                // phase-2 parallel read-only context, so it must not touch
                // the NameMap write side (same contract as the negation
                // scan below).
                // Sealed views materialize only on this rare branch (sole
                // remaining main-scope goal) — the string-keyed probe is
                // C++17-bound until the registries' cold migration.
                if (body.intToBeProved.count() == 1
                    && lookupToBeProved(body.intToBeProved, body.nameMap,
                                        fr.rplExpr2.toStdString(),
                                        fr.validityName.toStdString())
                       != 0) {
                    return true;
                }
            }

            // D-222: phase 2 must mirror the
            // authoritative discharge exactly. A branch-local head cannot doom
            // the LB even when its negation is inherited from `main`.
            if (!atMain) return false;

            // Reasons "contradiction" and "contradiction in vacuous truth" both
            // require neg(head) already known at `main`. Skip the probe unless
            // one of their LB-role preconditions can hold.
            const bool primed = body.primedForContradiction;
            const bool vacuousCandidate = body.isPartOfRecursion;
            if (!primed && !vacuousCandidate) return false;

            // Non-minting main-scope negation probe, mirroring
            // dischargeContradiction's detection. lookup returns 0 for an
            // un-interned negation, which is never a key in intKnownStatements.
            const NameId negId =
                body.nameMap.lookup(gl::DefinitionExpansion::negate(fr.rplExpr2.toStdString()));
            const StatementFlags* mainNegation =
                body.intKnownStatements.find(
                    StatementKey{ negId, NameMap::MAIN_ID });
            if (mainNegation == nullptr) return false;

            // Reason "contradiction" (incubator __contradiction__ LB) or
            // "contradiction in vacuous truth" (induction step).
            return primed || vacuousCandidate;
        }

public:
/// @brief Check one premise set against the firing gates and gather what
///        every rule record fired on it reads.
///
/// @details
/// The prelude of a firing of the join engine's complete bindings: the
/// consensus scope (the firing
/// join of the premises' scopes, D-732), the `_hypo_` rule, the closed-scope
/// filter, purity, the witness-generation stamp and the premises' sorted
/// level run.
///
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param premises    One pointer per premise; a statement may stand for
///                    two premises.
/// @param count       How many premises there are (1 to
///                    `FiringPremises::kMaxPremises`).
/// @param genArena    The slot's gen-scratch arena: the level run is
///                    allocated there, only when the gates pass.
/// @param fp          Receives the premises and what the gates derive.
/// @return True when the premises may fire; false when a gate rejects them
///         (nothing allocated then).
/// @see fireRuleRecord.
bool prepareFiringPremises(const Memory& memoryBlock,
            const IntEncodedExpr* const* premises, int32_t count,
            ScratchArena& genArena, FiringPremises& fp) const;
/// @brief Seal the premises' texts onto a task's pages in the origin order
///        of a head record.
///
/// @details
/// Sorted by decoded text, then decoded scope; a premise standing for two
/// rule premises is cited twice. Called once per premise set, on its first
/// head record.
///
/// @param memoryBlock The firing block (its name map decodes the texts).
/// @param fp          The premise set; its sealed texts are filled.
/// @param sealedPages The task's page set the texts are sealed onto.
static void sealFiringPremises(const Memory& memoryBlock, FiringPremises& fp,
            SealedPageSet& sealedPages);
/// @brief Whether a fired head the block already knows is still recorded
///        when the join drops known heads.
///
/// @details
/// The join of a main batch drops a binding whose head the block knows at
/// the head's scope or an ancestor (`join_drop_known_heads`, D-796). Kept:
/// the head of an
/// induction-hypothesis rule, an application of the anchor, a firing of a
/// gated OR copy, and a head that ends the block's burst (at `main`, the
/// sole remaining goal, or a head whose negation is known at `main` in a
/// primed or recursion block).
///
/// @param memoryBlock   The firing block (read-only, phase 2).
/// @param head          The fired head's text.
/// @param headId        The head's name id in the block, 0 when the block
///                      knows the head without holding its name.
/// @param scopeId       The scope the head is fired at.
/// @param recursionHead The rule is an induction-hypothesis rule of the
///                      block.
/// @param ruleText      The fired rule's text as installed.
/// @param scratchArena  The worker's scratch arena, for the negated head's
///                      bytes (released on return).
/// @return True when the record is kept; false when it is dropped.
/// @invariant Mutates nothing; never mints in the `NameMap`; a compressor
///            batch keeps every derivation (asserted).
/// @see fireRuleRecord, burstDeactivates.
bool knownHeadKept(const Memory& memoryBlock, StrSpan head, NameId headId, NameId scopeId,
            bool recursionHead, StrSpan ruleText, ScratchArena& scratchArena) const;
/// @brief Fire one rule record on one premise set.
///
/// @details
/// The record half of a firing, shared by the hash engine and the join
/// engine: the head template instantiated through @p brPairs, the deposit
/// scope (I-38), and the demand, head or marker record with its gates,
/// appended to @p sealedPages; nothing when a gate of the record rejects
/// it.
///
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param fp          The premise set (`prepareFiringPremises`).
/// @param lmv         The rule record's data.
/// @param ruleIn      The interner of the record's ids (the block's, or the
///                    theorem store's for a store rule).
/// @param fromStore   The record is a theorem store rule (D-663).
/// @param brPairs     Per variable, its decimal and its name.
/// @param numNormVars How many variables @p brPairs holds.
/// @param coreId      The worker's scratch slot.
/// @param sealedPages The task's page set the record is appended to.
/// @see prepareFiringPremises, applyFiringRecords.
void fireRuleRecord(const Memory& memoryBlock, FiringPremises& fp,
            const LmvBlobView& lmv, const ValueInterner& ruleIn, bool fromStore,
            const StrReplacement* brPairs, NameId numNormVars, unsigned coreId,
            SealedPageSet& sealedPages);

public:
/// @brief Canonically order one hashburst's firing records when needed,
        ///        then apply their deposits to the LB.
        ///
        /// @details
        /// Consumer of the `FiringRecord`s of one block's Phase 2 — written by
        /// `fireRuleRecord` (the join) — handed in as the LB's sealed part sets in part order, each
        /// carrying its records on its own record chain
        /// (`SealedPageSet::forEachRecord`, append order). Sorting before
        /// applying makes the cap-bounded `addOrigin`
        /// selection, the per-head `disintegrationSignals` last-write, and the
        /// `admissionKeysAlgebra` / `deferredIntegrationPreps` drain order a
        /// function of the firing SET rather than the request-generation ORDER —
        /// the determinism the LB split depends on (a partition of the rules
        /// reproduces the same merged deposits). The sort is a pointer INDEX
        /// permutation over the chains' stable payload addresses under the same
        /// strict total content order (I-77): a strict-total-order sort has a
        /// unique output sequence and content-identical duplicates are
        /// byte-indistinguishable in the deposit stream, so the index sort's
        /// deposit sequence is byte-identical to the former in-place record
        /// sort regardless of input permutation and sort algorithm. Head
        /// records deposit, when not already known,
        /// `sameIterationInternalMail.statements` + `.exprOriginMap` +
        /// `.disintegrationSignals`. Marker records feed `deferredIntegrationPreps`,
        /// `admissionKeysAlgebra`. In a strong step block, a head fired by a
        /// strong-step copy cites the copy's original rule
        /// (`DemandBuiltRuleRegistry::citedRule`, D-628).
        ///
        /// @param memoryBlock LB whose containers receive the deposits.
        /// @param parts     The LB's sealed part sets in part order; each set's
        ///                  record chain is read in append order (never
        ///                  mutated).
        /// @param partCount Number of part sets (`>= 0`; 0 deposits nothing).
        /// @param lastJoinChunk The last chunk of the join's enumeration whose
        ///                  records are applied: a record with a higher
        ///                  `FiringRecord::joinChunk` is left out. The finalize
        ///                  of a block the join stopped early passes the stop
        ///                  line's chunk, so the applied records are those of
        ///                  the unsplit block whichever part fired them; every
        ///                  other caller keeps the default (every record).
        /// @see `fireRuleRecord` — the records' producer.
        /// @see `FiringRecord` — the record shape.
        /// @see `D-117`.
void applyFiringRecords(Memory& memoryBlock,
            SealedPageSet* const* parts, int32_t partCount,
            int32_t lastJoinChunk = INT32_MAX);
private:
const ProverParameters& parameters;
const CompiledDefinitionRegistry& definitions;
AdmissionPolicy& admissionPolicy;
const LogicBlockIdentity& blockIdentity;
const IfScopeIdentity& ifScopeIdentity;
BracketOpeningProcessor& bracketOpening;
};
}
