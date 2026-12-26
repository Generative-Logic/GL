/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/deferred_ancestor_admission.hpp"
#include "../logical_block/marked_premise_groups.hpp"
#include "../logical_block/replay_visit_cache.hpp"
#include "../logical_block/cancellative_operation.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../memory_infra/witness_names.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
#include "../memory_infra/steward.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../logical_block/logical_block_work_queue.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
namespace gl {
class IntegrationProcessor;
class RejectedSourceReplay;
class GoalBacktrack;
namespace tests { struct AdmissionMemoryFixture; }

/// @brief Check whether any value under `pk` in `admissionMap` carries recursion status.
/// @details Scans the serialized records at `pk` without decoding record spines,
/// rewinding any arena peek frame; returns `true` iff at least one record has
/// bit 0 (`kAdmissionRecursionFlag`) or bit 2 (`kAdmissionRecursionStatusFlag`).
/// @param m      Cold algebra admission map.
/// @param pk     Packed `(markedTemplateId, validityId)` key.
/// @param gArena Scratch arena for `peekRecordBytes`.
/// @return True iff `pk` exists and any record satisfies `hasRecursionStatus()`.
/// @invariant `m.lookup(pk) == 0` returns false; non-minting; pops `gArena` to entry mark.
/// @see `AdmissionValueBlobView::hasRecursionStatus`, `kAdmissionRecursionStatusFlag`.
inline bool admissionKeyHasRecursionStatus(
    const TypedColdBlobMap<int64_t, AdmissionMapValue>& m,
    int64_t pk, ScratchArena& gArena)
{
    const int32_t runId = m.lookup(pk);
    if (runId == 0) return false;
    const ArenaOffset mark = gArena.cursor();
    const int32_t n = m.runLen(runId);
    bool hasStatus = false;
    for (int32_t i = 0; i < n; ++i) {
        int32_t bl = 0;
        const char* bp = m.peekRecordBytes(runId, i, bl, gArena);
        if (AdmissionValueBlobView(bp, bl).hasRecursionStatus()) {
            hasStatus = true;
            break;
        }
    }
    gArena.popTo(mark);
    return hasStatus;
}

/// @brief The own scopes one committed witness admission opened: induction
///        scopes (routes 1 and 5) or int scopes (route 3).
/// @details A route-1 admission through an admission value flagged "admitted
/// by induction hypothesis" (`kAdmissionInductionHypothesisFlag`) eats a
/// premise of the induction hypothesis: each eaten premise of each
/// admitting chain opens its own scope `<scope>_boundary_is_<chain>_<witness>`
/// (D-519), and the advanced chain is filed there. A
/// route-3 commit that first fills a premise-bound integration copy opens
/// the copy's int scope `<scope>_boundary_int_scope_<premise>_<witness>` and
/// continues the copy there (D-578). The
/// disintegration publishes the admitted witness subtree in every scope listed,
/// in commit order, instead of its own scope, unless `publishedHere` is set.
/// @invariant Holds distinct minted scope ids; overflow asserts.
/// @see AdmissionMemory::isAdmitted, AdmissionMemory::isAdmittedIntegration,
///      DisintegrationProcessor::disintegrateExpr2.
struct InductionScopeSink {
    static constexpr int32_t kCapacity = 8;
    NameId scopes[kCapacity] = {};
    int32_t count = 0;
    /// Set by a route-3 commit when an instruction that opens no int scope
    /// (no premise binding, or a continuation inside an int scope) accepted
    /// the witness: the witness is then published at the offering scope as
    /// before, and the int scopes see it from there
    /// (D-578).
    bool publishedHere = false;
    /// The disintegration's channel for the hypothesis's missing expressions
    /// in the scopes the eats open (`DisintProducts::hypothesisDemands`); an
    /// eat of the induction hypothesis needs it (asserted)
    /// (D-575).
    DisintPairChannel* hypothesisDemands = nullptr;

    /// @brief Record one opened induction scope.
    /// @details A scope already listed is not listed twice: the same eat
    /// reached through two equal records opens one scope (`encodePush` returns
    /// the existing id).
    /// @param scope A minted induction scope id.
    /// @return Void.
    /// @invariant At most `kCapacity` distinct scopes (asserted).
    void add(NameId scope) {
        assert(scope != 0 && "InductionScopeSink::add: an unminted scope");
        for (int32_t i = 0; i < count; ++i)
            if (scopes[i] == scope) return;
        assert(count < kCapacity && "InductionScopeSink::add: one admission opens too many induction scopes");
        scopes[count++] = scope;
    }
};

/// @brief The names in `rec`'s role and in the induction variable's role for
///        one integration instruction of a weak step block.
///
/// @details
/// Every integration of a weak step block is tied to the induction through
/// `rec` and the inducted digit n, the arguments of the block's hypothesis
/// `(in2[rec,n,s])`. A copy bound to the second premise of a twin conjecture
/// integrates that premise at the twin partner's predecessor instead, named
/// `rec2` by the copy `(=[q,rec2])`: there `rec2` takes `rec`'s role and the
/// partner l takes n's (D-589,
/// D-581). The views alias the block's NameMap
/// (I-3): a caller that mints copies them first.
struct InductionRoles {
    StrSpan rec;
    StrSpan variable;
};

/// @brief The induction roles of an integration instruction of a weak step
///        block, by the premise level it is bound to.
///
/// @details
/// A copy bound to the second twin premise (its premise level is the block's
/// `Memory::twinSecondLevel`) has `rec2`, the name of the twin partner's
/// predecessor (`Memory::twinPredecessorId`), in `rec`'s role and the partner
/// (`Memory::twinPartnerId`) in the induction variable's; every other
/// instruction, an unbound one included, has `rec` and the inducted digit,
/// the second argument of the block's hypothesis
/// (D-589).
///
/// @param mb           A step block with its recursion hypothesis
///                     `(in2[rec,<variable>,<successor>])` (asserted).
/// @param premiseLevel The instruction's premise level, 0 when unbound.
/// @return The two names, as views into the block's NameMap.
/// @invariant Mints nothing. A copy bound to the second twin premise exists
///            only once its predecessor is recorded (asserted).
/// @see stepKeyConnected, premiseCopyRefuses,
///      AdmissionMemory::fileTwinSecondGoal.
inline InductionRoles inductionRolesOf(const Memory& mb, int32_t premiseLevel) {
    if (premiseLevel != 0 && premiseLevel == mb.twinSecondLevel) {
        assert(mb.twinPredecessorId != 0 && mb.twinPartnerId != 0
            && "inductionRolesOf: a second-twin copy exists once its predecessor is recorded");
        return { mb.nameMap.decodeView(mb.twinPredecessorId), mb.nameMap.decodeView(mb.twinPartnerId) };
    }
    assert(mb.recursionHypothesisId != 0 && "inductionRolesOf: a step block with its recursion hypothesis");
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(mb.nameMap.decodeView(mb.recursionHypothesisId), args,
                                      ExecutionParameters::MAX_ARITY);
    assert(argN == 3 && equalSpans(args[0], StrSpan("rec", 3))
        && "inductionRolesOf: the recursion hypothesis is (in2[rec,<variable>,<successor>])");
    return { StrSpan("rec", 3), args[1] };
}

/// @brief Whether a premise-bound integration instruction copy refuses an
///        arriving expression, from the expression's precomputed signature.
///
/// @details
/// Only a copy bound to one premise of an identical-goal group
/// (`IntegrationForbiddenSets::premiseLevel` set) refuses. It refuses an
/// arriving expression whose signature names one of its forbidden decimal
/// variables or a forced witness of one of its forbidden levels
/// (D-579). Decided at a scope that is
/// neither an int scope nor below one, where every premise-bound copy is a
/// root copy whose fill would start its int scope, it also refuses an
/// arriving expression with a free argument that is not a number or `rec`
/// (D-578, the initiation gate); for a copy bound to
/// the second twin premise `rec2`, the name of the twin partner's
/// predecessor, stands in `rec`'s place (D-589). The route-3 probe and commit, the
/// trial gates, the enclosing fill, the park marks and the statement fill
/// decide through this one predicate.
///
/// @param nm                 The name map owning the validity forest.
/// @param scopeId            The minted scope the route is decided at.
/// @param forbidden          The instruction's split binding.
/// @param arrivingVariables  The arriving expression's decimal variables
///                           (`signatureTokenSets`).
/// @param arrivingLevels     The arriving expression's forced-witness levels.
/// @param arrivingNumbersOnly Whether every free argument of the arriving
///                           expression is a number or the name in `rec`'s
///                           role for this copy (`hasOnlyNumberFreeArguments`,
///                           `inductionRolesOf`).
/// @return True iff the copy refuses the arriving expression.
/// @invariant Pure; mints nothing.
/// @see signatureTokenSets, hasOnlyNumberFreeArguments,
///      ScopeSyntax::atOrBelowIntScope.
inline bool premiseCopyRefuses(const NameMap& nm, NameId scopeId,
        const IntegrationForbiddenSets& forbidden,
        uint64_t arrivingVariables, uint64_t arrivingLevels, bool arrivingNumbersOnly) {
    assert(scopeId > 0 && "premiseCopyRefuses: expected a minted scope");
    if (forbidden.premiseLevel == 0) {
        assert(forbidden.variables == 0 && forbidden.levels == 0
            && "premiseCopyRefuses: forbidden sets without a premise binding");
        return false;
    }
    if ((forbidden.variables & arrivingVariables) != 0 || (forbidden.levels & arrivingLevels) != 0) return true;
    return !arrivingNumbersOnly && !gl::ScopeSyntax::atOrBelowIntScope(nm, scopeId);
}

/// @brief Whether a premise-bound integration instruction copy refuses an
///        arriving expression, read from the expression text.
///
/// @details
/// The text twin of the signature overload: computes the expression's
/// signature masks (`signatureTokenSets`) and its numbers-only verdict
/// (`hasOnlyNumberFreeArguments`, with the copy's name in `rec`'s role,
/// `inductionRolesOf`; D-589) and decides as that
/// overload does. An instruction without a premise binding never refuses and
/// reads nothing (D-578).
///
/// @param mb        The block (its NameMap owns the validity forest; its
///                  twin fields name the second twin premise's roles).
/// @param scopeId   The minted scope the route is decided at.
/// @param forbidden The instruction's split binding.
/// @param arriving  The arriving expression (the existence being
///                  disintegrated, or a parked source).
/// @return True iff the copy refuses @p arriving.
/// @invariant Pure; mints nothing.
/// @see premiseCopyRefuses (signature overload).
inline bool premiseCopyRefuses(const Memory& mb, NameId scopeId,
        const IntegrationForbiddenSets& forbidden, StrSpan arriving) {
    if (forbidden.premiseLevel == 0) return premiseCopyRefuses(mb.nameMap, scopeId, forbidden, 0, 0, true);
    uint64_t variables = 0;
    uint64_t levels = 0;
    signatureTokenSets(arriving, variables, levels);
    // Only the name in `rec`'s role matters here; a copy not bound to the
    // second twin premise keeps `rec`.
    const StrSpan recRole = forbidden.premiseLevel == mb.twinSecondLevel
        ? inductionRolesOf(mb, forbidden.premiseLevel).rec : StrSpan("rec", 3);
    return premiseCopyRefuses(mb.nameMap, scopeId, forbidden, variables, levels,
                              hasOnlyNumberFreeArguments(arriving, recRole));
}

/// @brief The key of the ancestor logic block at one level of a block's
///        chain: the original premise a hypothesis premise came from.
///
/// @details
/// A step block's induction hypothesis is its conjecture's chain at `rec`;
/// chain element k came from the conjecture premise that keys the ancestor
/// block at level k + 1 (D-579). The walk
/// follows `parentMemory` to that level. The view reads the never-deloaded
/// skeleton interner, which no prover phase mints into while it is held
/// (I-97).
///
/// @param mb    The step block.
/// @param level The ancestor's level, below the block's own.
/// @return The ancestor's key.
/// @invariant Mints nothing; the ancestor exists (asserted).
/// @see AdmissionMemory::updateAdmissionMap.
inline StrSpan ancestorPremiseKeyView(const Memory& mb, int32_t level) {
    assert(level > 0 && level < mb.level
        && "ancestorPremiseKeyView: a premise level below the step block's own");
    const Memory* ancestor = mb.parentMemory;
    while (ancestor != nullptr && ancestor->level > level) ancestor = ancestor->parentMemory;
    assert(ancestor != nullptr && ancestor->level == level
        && "ancestorPremiseKeyView: no ancestor block at a premise's level");
    return ancestor->exprKeyView();
}

/// @brief The forbidden sets of the copy bound to one premise of a twin pair.
///
/// @details
/// A twin conjecture's two premises (the original premises at block levels
/// @p firstLevel and @p secondLevel, one core expression) are integrated by
/// two goals of one group: the first at `rec`, the second at the twin
/// partner's predecessor (D-589). As for an
/// identical-goal group (`premiseForbiddenSets`), the copy bound to premise
/// @p member forbids the other premise's own decimal variables and level, and
/// carries its own premise's level.
///
/// @param mb          The weak step block below both premises.
/// @param firstLevel  The first twin premise's block level.
/// @param secondLevel The second twin premise's block level.
/// @param member      0 for the first premise's copy, 1 for the second's.
/// @param out         Receives the copy's binding.
/// @return Void.
/// @invariant Pure; reads the skeleton interner only (I-97).
/// @see premiseForbiddenSets, AdmissionMemory::fileTwinSecondGoal.
inline void twinPremiseForbiddenSets(const Memory& mb, int32_t firstLevel, int32_t secondLevel,
        int32_t member, IntegrationForbiddenSets& out) {
    assert(firstLevel > 0 && secondLevel > 0 && firstLevel != secondLevel && (member == 0 || member == 1)
        && "twinPremiseForbiddenSets: two distinct premise levels and one of them assigned");
    const StrSpan premises[2] = { ancestorPremiseKeyView(mb, firstLevel), ancestorPremiseKeyView(mb, secondLevel) };
    const int32_t levels[2] = { firstLevel, secondLevel };
    assert(equalSpans(extractExpressionUniversalSpan(premises[0]), extractExpressionUniversalSpan(premises[1]))
        && "twinPremiseForbiddenSets: twin premises share their core expression");
    premiseForbiddenSets(premises, levels, 2, member, out.variables, out.levels);
    out.premiseLevel = levels[member];
}

/// @brief The commuted twin of a demand for a missing input of an operator the
///        batch declares commutative: the same atom with its two inputs
///        exchanged.
///
/// @details
/// An algebra demand names the atom it waits for with `marker` at the open
/// argument, e.g. `(in3[marker,v,y,+])` for `? + v = y`. When the atom's
/// operation is declared commutative
/// (`ProverParameters::commutativeAnchorPositions`), `? + v = y` and
/// `v + ? = y` ask for the same fact, so the demand drain files the twin as a
/// second demand (D-681): an existence whose unfolding
/// produces `v + t = y` parks under `(in3[v,marker,y,+])` and wakes only on a
/// demand of exactly that text.
///
/// The atom has a twin when (1) a commutative operator is declared and the
/// block has an anchor, (2) its expression is a configured operator with two
/// inputs, one output and one operation slot (`ce::twoInputOperationSlot`,
/// the shape the conjecturer folds), (3) the argument in the operation slot
/// is the block's anchor argument at a declared position, and (4) exactly one
/// of the two inputs is the open argument `marker`. A demand for the output
/// (`x op y = ?`) has no twin: the other order would only wake the existence
/// `y op x = w` and mint a second name for the value the demanded order
/// already names (measured: FTA1 then unfolded six sums and products in both
/// orders and one class of equal names outgrew an arena block). Otherwise
/// there is no twin; both outcomes are defined.
///
/// The twin is the atom's bytes with the two input arguments exchanged; a
/// leading `!` and every separator are copied verbatim, so its length equals
/// the atom's. It is built on @p arena's string tier; no interner is touched.
///
/// @param atom       The demanded atom, `(name[...])` or `!(name[...])`, flat
///                   (no nested brackets); a slice of stable input.
/// @param config     The atom expression's core configuration, or `nullptr`
///                   when the expression has none (no operator).
/// @param anchorArgs The block's anchor arguments
///                   (`ScopeSyntax::anchorArgumentSpans`).
/// @param anchorN    Their count; 0 when the block has no anchor.
/// @param positions  The declared commutative anchor positions, 1-based,
///                   ascending.
/// @param positionN  Their count; 0 when nothing is declared.
/// @param arena      String-tier scratch arena receiving the twin; the
///                   caller's `ScratchScope` bounds its life.
/// @param twin       Receives the twin when one exists; untouched otherwise.
/// @return `true` iff the atom has a commutative twin, written to @p twin.
/// @invariant 0% heap; mints nothing.
/// @see AdmissionMemory::drainAdmissionKeysAlgebra, ce::twoInputOperationSlot,
///      ce::resolveOperatorAnchorPositions.
/// @brief Build the commutative twin of a marked demand atom when its
///        configuration declares the atom's operation commutative (D-681).
///
/// @details
/// An atom `(name[a,b,…,out])` or `!(name[a,b,…,out])` whose core is a
/// declared commutative two-input operation (`ce::twoInputOperationSlot` and its
/// operation anchor position is in @p positions) with one input position marked
/// `marker` and the other fixed has the twin got by exchanging the two input
/// positions. A demand for the output (`marker` at output, both inputs fixed)
/// or with both inputs marked has no twin. The arguments are written back with
/// their original punctuation; every other case returns false and leaves
/// @p twin untouched.
///
/// @param atom       The demanded atom, `(name[...])` or `!(name[...])`, flat
///                   (no nested brackets); a slice of stable input.
/// @param config     The atom expression's core configuration, or `nullptr`
///                   when the expression has none (no operator).
/// @param anchorArgs The block's anchor arguments
///                   (`ScopeSyntax::anchorArgumentSpans`).
/// @param anchorN    Their count; 0 when the block has no anchor.
/// @param positions  The declared commutative anchor positions, 1-based,
///                   ascending.
/// @param positionN  Their count; 0 when nothing is declared.
/// @param arena      String-tier scratch arena receiving the twin; the
///                   caller's `ScratchScope` bounds its life.
/// @param twin       Receives the twin when one exists; untouched otherwise.
/// @return `true` iff the atom has a commutative twin, written to @p twin.
/// @invariant 0% heap; mints nothing.
/// @see AdmissionMemory::drainAdmissionKeysAlgebra, ce::twoInputOperationSlot,
///      ce::resolveOperatorAnchorPositions.
inline bool commutedDemandAtomScratch(StrSpan atom, const StaticCoreConfig* config,
        const StrSpan* anchorArgs, int32_t anchorN, const int16_t* positions, int32_t positionN,
        ScratchArena& arena, ScratchString& twin) {
    if (positionN == 0 || anchorN == 0 || config == nullptr) return false;
    int operation = -1;
    if (!ce::twoInputOperationSlot(config->arity, config->inputIndices.ptr,
            config->inputIndices.size(), config->outputIndices.ptr,
            config->outputIndices.size(), operation))
        return false;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(atom, args, ExecutionParameters::MAX_ARITY);
    assert(argN == config->arity
        && "commutedDemandAtomScratch: the atom's arguments disagree with its configuration");
    int32_t position = 0;
    for (int32_t p = 0; p < anchorN && position == 0; ++p) {
        if (equalSpans(anchorArgs[p], args[operation])) position = p + 1;
    }
    if (position == 0) return false;
    if (!std::binary_search(positions, positions + positionN, static_cast<int16_t>(position)))
        return false;
    const int first = config->inputIndices[0];
    const int second = config->inputIndices[1];
    // Exactly one input open: a demand for the output has no twin, and with
    // both inputs open the exchange gives the atom itself.
    const StrSpan marker("marker", 6);
    const bool firstOpen = equalSpans(args[first], marker);
    const bool secondOpen = equalSpans(args[second], marker);
    if (firstOpen == secondOpen) return false;

    // Prefix up to the first argument and suffix after the last are captured
    // before swapping so index swaps at endpoints cannot alias prefix/tail.
    for (int32_t a = 1; a < argN; ++a) {
        assert(args[a].ptr == args[a - 1].ptr + args[a - 1].len + 1 && args[a].ptr[-1] == ','
            && "commutedDemandAtomScratch: expected comma-separated arguments");
    }
    const StrSpan prefix(atom.ptr, static_cast<int32_t>(args[0].ptr - atom.ptr));
    const char* tail = args[argN - 1].ptr + args[argN - 1].len;
    const StrSpan suffix(tail, static_cast<int32_t>(atom.ptr + atom.len - tail));
    std::swap(args[first], args[second]);
    twin = buildAtomWithArgsScratch(arena, prefix, args, argN, suffix);
    assert(twin.size() == atom.len && "commutedDemandAtomScratch: the twin's length differs from the atom's");
    return true;
}

/// @brief The key a route-5 admission probe accepted, with its orientation.
/// @details Filled by `AdmissionMemory::isAdmittedIntegrationDouble` on a hit:
/// the packed key and the two argument positions of the constituent that
/// stood for the key's markers — the admitted witness at `markerAt`, the
/// second open argument at `otherAt`. The earlier of the two positions is the
/// key's `marker1`.
/// @see AdmissionMemory::isAdmittedIntegrationDouble,
///      AdmissionMemory::makeDoubleMarkerQueryScratch.
struct DoubleMarkerHit {
    int64_t key = 0;
    int32_t markerAt = -1;
    int32_t otherAt = -1;
};

/// @brief Which induction demand of a strong step block a double-marker key
///        is (D-502, D-566).
/// @details A strong step block files two: the bound premise `m + x = n` of
/// its first hypothesis (`Memory::inductionDoubleKey`) and the bound premise
/// `x · m = n` of its multiplication catcher (`Memory::inductionProductKey`).
/// Every other double-marker key is an ordinary demand.
/// @see AdmissionMemory::updateAdmissionMapIntegrationDouble.
enum class InductionDemand : uint8_t {
    none = 0,
    sum = 1,
    product = 2,
};

/// @brief The admission routes one witness slot of a split may use.
/// @details The split (`DisintegrationProcessor::disintegrateExpr2`) decides
/// the set once per slot; a parked integration slot keeps it in its park flags
/// (`kRejectedFlagDoubleMarkerOnly`, `kRejectedFlagStepValueOnly`), so the
/// replay check asks the same routes (D-726).
/// @see AdmissionMemory::slotConstituentRoute.
enum class SlotRoutes : uint8_t {
    /// An operator-output witness: route 1 (the admission map at the scope
    /// and its strict ancestors), then route 2 (the single-input operator
    /// gate).
    algebra = 0,
    /// Any other witness: route 3 (an integration instruction), route 4 (the
    /// integration admission set), route 5 (a double-marker demand), route 6
    /// (a marked premise group), route 7 (the value of a single-valued
    /// function at the weak step's index).
    integration = 1,
    /// An integration witness whose source has exactly one algebra-witness
    /// input and a constituent with a visible double-marker key predicate:
    /// route 5 only, the I-268 exception of I-302.
    doubleMarkerOnly = 2,
    /// An integration witness whose source has exactly one algebra-witness
    /// input, the index of an `in2` constituent with the witness at the value
    /// position, in a weak step block of a batch with single-valued slots:
    /// route 7 only, the I-268 exception of D-887.
    stepValueOnly = 3,
    /// Both exceptions at once: route 5, then route 7.
    doubleMarkerOrStepValue = 4,
};

/// @brief The gates the original of a split sets on the induction admissions
///        of its witnesses at one scope.
/// @details The original is the expression the split takes apart; for the
/// replay check it is the parked source, which becomes the original of the
/// replayed split. Both sides read the gates from
/// `AdmissionMemory::originalInductionGates`
/// (D-726).
struct OriginalInductionGates {
    /// Recursion-owned admission values may serve route 1 (I-285, D-530).
    bool recursionValues = false;
    /// The original itself, on the caller's storage: a recursion-owned value
    /// whose chain holds every argument of it that is not a number serves it
    /// even when `recursionValues` is false
    /// (D-782).
    StrSpan original;
    /// The strong step block's two induction demands may catch through
    /// route 5 (D-502, D-530, D-601, D-723).
    bool strongDemands = false;
};

/// @brief How route 3 tells which stored integration instructions accept a
///        witness.
/// @details The split knows the route's linked arguments (D-529) and the
/// expression it splits (D-579) and asks every instruction. The replay check
/// knows neither; it reads the refusal marks the split wrote into the
/// refusing instructions when it parked the source
/// (`AdmissionMemory::markWitnessLinkRefusals`) or when a slot of the source
/// ended blocked by an enclosing slot not admitted
/// (`AdmissionMemory::markBlockedSlotRefusals`, D-482), naming that source in
/// `parkedSource`. Exactly one of the two forms is given.
/// @see AdmissionMemory::isAdmittedIntegration,
///      AdmissionMemory::integrationDemandOpen.
struct InstructionRoutesGate {
    /// The route's linked arguments (split), or null.
    const StrSpan* linked = nullptr;
    /// Number of `linked`.
    int32_t linkedCount = 0;
    /// The expression the split takes apart (split), or null.
    const StrSpan* arriving = nullptr;
    /// The parked source whose refusal marks decide (replay check), or null.
    const StrSpan* parkedSource = nullptr;
};

/// @brief How an installed uniqueness rule makes an existence's witness the
///        value a known statement names
///        (D-1151).
/// @details Filled by `AdmissionMemory::witnessValueNamedByUniqueness`; the
/// premise instances themselves go to caller arrays. The determining element
/// holds the witness at a determined position; the known statement agrees
/// with it literally at every other position and names the value at that
/// position; the rule derives the equality of the witness and the value.
/// @see AdmissionMemory::witnessValueNamedByUniqueness.
struct NamedValueDerivation {
    /// Index of the determining element in the caller's element list.
    int32_t element = -1;
    /// The witness's position in the determining element.
    int32_t position = -1;
    /// The known statement's text id (its argument at `position` is the value).
    NameId knownId = 0;
    /// The scope at which the known statement is a statement.
    NameId knownScope = 0;
    /// Index of the join rule record whose rule derives the equality.
    int32_t ruleRecord = -1;
    /// The rule's text id in the block's rule interner (the text the join
    /// cites when the record fires).
    int32_t ruleId = 0;
    /// The rule's scope.
    NameId ruleScope = 0;
    /// The number of the rule's premises, one instance each.
    int32_t premiseN = 0;
};

/// @brief Admission Memory operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class AdmissionMemory {
friend struct tests::AdmissionMemoryFixture;
public:
/// @brief Bind inputs for admission memory.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param anchorInfo Borrowed ce::AnchorInfo interface or state; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param deferredAncestorAdmissionsMutex Borrowed std::mutex interface or state; must outlive this component.
/// @param deferredAncestorPages Borrowed std::optional interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param scopeTypes Borrowed ScopeTypeResolver interface or state; must outlive this component.
/// @param steward Borrowed std::optional interface or state; must outlive this component.
/// @param integrationProcessor Borrowed IntegrationProcessor interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface (the known-statement probe of the gates); must outlive this component.
/// @param goalBacktrack Borrowed GoalBacktrack (the drain of the one-shot catchers' firings); must outlive this component.
/// @return None; construction binds the supplied references.
AdmissionMemory(AdmissionPolicy& admissionPolicy, const ce::AnchorInfo& anchorInfo, CanonicalTemplateMatcher& canonicalTemplates, std::mutex& deferredAncestorAdmissionsMutex, std::optional<SealedPageSet>& deferredAncestorPages, const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters, ScopeTypeResolver& scopeTypes, std::unique_ptr<MemorySteward>& steward, IntegrationProcessor& integrationProcessor, RejectedSourceReplay& rejectedSourceReplay, EquivalenceQueries& equivalenceQueries, GoalBacktrack& goalBacktrack)
    : admissionPolicy(admissionPolicy), anchorInfo(anchorInfo), canonicalTemplates(canonicalTemplates), deferredAncestorAdmissionsMutex(deferredAncestorAdmissionsMutex), deferredAncestorPages(deferredAncestorPages), definitions(definitions), parameters(parameters), scopeTypes(scopeTypes), steward(steward), integrationProcessor(integrationProcessor), rejectedSourceReplay(rejectedSourceReplay), equivalenceQueries(equivalenceQueries), goalBacktrack(goalBacktrack) {}

/// @brief Seed the LB's admission map from a renamed key chain —
        ///        span-run-native, zero-heap interior.
        ///
        /// @details
        /// Renames the key chain via `renamingChainScratch`, and for each
        /// operator element with exactly one distinct non-remaining argument —
        /// and, in a recursion-owned chain, each positive compound element so
        /// placed that is not a two-input relation
        /// (D-413) — integrates the
        /// marker-substituted form and records the admission entry. Every
        /// string arrives as a `StrSpan` run over stable caller
        /// input; `key`/`remainingArgs` are sorted-unique runs (the former
        /// `std::vector` / `std::set` iteration orders) and `remainingArgs`
        /// MUST be sorted-unique — the frozen sequence, the `withoutRemaining`
        /// set-difference membership, and `prepareIntegration`'s sorted
        /// `unchangeableArgsSorted` all depend on it.
        ///
        /// Every single-marker key to which the call adds a demand value (its
        /// first write, or a value the key did not hold) replays the sources
        /// parked under it at the key's scope, at that scope or at an ancestor
        /// (`RejectedSourceReplay::revisitRejected2`): the demand side of the
        /// D-243 rendezvous, as the algebra drain does for the keys a firing
        /// stages. A source parked before an install wrote its key is thereby
        /// woken at the install (I-416,
        /// D-1043). A value the key already
        /// holds wakes nothing, except for a hypothesis chain filed in an
        /// induction scope, which wakes on every call (D-519).
        ///
        /// A single-marker element whose marked form is a compound operator
        /// with the marker at its uniquely definable output files its
        /// admission entry but prepares no integration when a statement known
        /// at the scope or an ancestor already names its value, or when a
        /// source is parked under its key at the scope or an ancestor
        /// (`IntegrationProcessor::markedCompoundPremiseConstruction`); a
        /// parked source that stands in for the construction is woken in the
        /// same call even when the call adds no demand value
        /// (D-1041).
        ///
        /// Where that test answers that the construction is needed, and the
        /// compound's definition is a recipe of function values whose values
        /// statements known at the scope or an ancestor already name, the
        /// ground instance with its output named is prepared beside it, as a
        /// fully bound premise is
        /// (`IntegrationProcessor::prepareEvaluatedCompoundPremise`,
        /// D-1048).
        ///
        /// @param key               The admission key chain, as spans — the
        ///                          rule's PREMISES only, never its head: a
        ///                          premise-completion demand asks for a
        ///                          missing premise instance; the head is
        ///                          the product the rule derives and can
        ///                          never be demanded (a head marker such as
        ///                          `!(in3[q,d,t,marker])` on the `×` slot is
        ///                          the D-379 bug).
        /// @param keyN              Element count of `key`.
        /// @param remainingArgs     Sorted-unique remaining-argument run.
        /// @param remN              Element count of `remainingArgs`.
        /// @param maxAdmissionDepth Recursion admission depth cap.
        /// @param maxSecondaryNumber Recursion secondary-iteration cap.
        /// @param admissionFlags    The seeded entry's flag byte:
        ///                          `kAdmissionRecursionFlag` marks it
        ///                          recursion-owned, with
        ///                          `kAdmissionInductionHypothesisFlag` it is the
        ///                          induction hypothesis's chain (0, 1 or 3). A
        ///                          hypothesis chain filed in an induction scope
        ///                          wakes the parked sources its demands can eat
        ///                          on every call, also when the value is under
        ///                          the key already (D-519); every other
        ///                          written demand wakes them once (see
        ///                          @details).
        /// @param validityName      Validity scope name for the packed key.
        /// @param recursionStatus   Files each written key's status as
        ///                          recursion although the value stays
        ///                          ordinary (`admissionFlags == 0`): a witness
        ///                          admitted through the key becomes a product
        ///                          of recursion, pure for the marker gate,
        ///                          while the value keeps the ordinary
        ///                          admission gate, which admits for originals
        ///                          with witness arguments too (I-285 reads the
        ///                          value's flag only). The forced successor
        ///                          demand's setting
        ///                          (D-571).
        /// @param weakHypothesisInstall True only when a weak step block
        ///                          installs its induction hypothesis's chain:
        ///                          if no element of the chain has an ordinary
        ///                          demand (the hypothesis cannot start
        ///                          eating), every element with exactly two
        ///                          unbound arguments demands an integration
        ///                          with the two markers `marker1` and
        ///                          `marker2`
        ///                          (D-586).
/// @brief Decide without heap or string renaming whether a non-recursion
///        chain may contain a single-marker operator demand.
/// @details Used both as the early-out of `updateAdmissionMap` when
/// `!partOfRecursion && !weakHypothesisInstall` and during theorem-store
/// precompilation. Returns `true` conservatively on any `u_`-prefixed or
/// non-numeric argument that could interact with `canonicalAdmissionChain`.
/// @param key           Ordered premise chain.
/// @param keyN          Number of elements in `key`.
/// @param remainingArgs Fixed-argument run.
/// @param remN          Number of elements in `remainingArgs`.
/// @return `true` iff any chain element may produce a single-marker demand.
/// @invariant Pure read; mints nothing; 0% heap.
bool chainMayHaveSingleMarkerDemand(const StrSpan* key, int32_t keyN,
            const StrSpan* remainingArgs, int32_t remN) const {
            bool hasPrefixed = false;
            for (int32_t i = 0; i < keyN && !hasPrefixed; ++i) {
                forEachSubstitutionToken(key[i], [&](StrSpan token) {
                    if (startsWithSpan(token, "u_", 2)) hasPrefixed = true;
                });
            }
            for (int32_t i = 0; i < keyN; ++i) {
                const StrSpan element = key[i];
                const StrSpan coreSp = extractExpressionSpan(element);
                if (!this->definitions.staticImage().isOperator(coreSp)) {
                    continue;
                }
                StrSpan argSpans[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(element, argSpans, ExecutionParameters::MAX_ARITY);
                StrSpan unbound[ExecutionParameters::MAX_ARITY];
                int32_t unboundN = 0;
                for (int32_t a = 0; a < argN; ++a) {
                    const StrSpan arg = argSpans[a];
                    if (startsWithSpan(arg, "u_", 2)) {
                        if (!spanListContains(remainingArgs, remN, stripUPrefixSpan(arg))) return true;
                        continue;
                    }
                    if (!hasPrefixed) {
                        if (spanListContains(remainingArgs, remN, arg)) continue;
                        if (!isDecimalSpan(arg)) return true;
                    }
                    if (!spanListContains(unbound, unboundN, arg)) {
                        assert(unboundN < ExecutionParameters::MAX_ARITY
                            && "chainMayHaveSingleMarkerDemand: distinct unbound arg count exceeds MAX_ARITY");
                        unbound[unboundN++] = arg;
                    }
                }
                if (unboundN == 1) return true;
            }
            return false;
        }

        /// @brief File demand-side admission keys for an implication's premise
        ///        chain in the overall memory (`overallHashMemory.admissionMap`).
        ///
        /// @details
        /// Path 2 of the hash-engine rule installation (`addToHashMemory`):
        /// for each element of @p key (in order), if the element is a compiled
        /// operator application and holds exactly one distinct argument outside
        /// @p remainingArgs (after prefixing the @p remainingArgs names with `u_`),
        /// renames that lone argument to `"marker"` via `renamingChainScratch`,
        /// removes the renamed element to build the key chain `removed`, and calls
        /// `prepareIntegration` to record `(removed, validityName)` as an admission
        /// demand for the remaining chain's constituents.
        ///
        /// Zero-heap path: every temporary expression string is allocated on the
        /// caller slot's string scratch arena (`scratchArenas()`), keeping the
        /// interner-touch sequence below frozen (`admission_value_ctor_mint_order_frozen`).
        ///
        /// @param key               Ordered premise chain.
        /// @param keyN              Element count of `key`.
        /// @param remainingArgs     Sorted-unique remaining-argument run.
        /// @param remN              Element count of `remainingArgs`.
        /// @param maxAdmissionDepth Recursion admission depth cap.
        /// @param maxSecondaryNumber Recursion secondary-iteration cap.
        /// @param admissionFlags    The seeded entry's flag byte (0, 1 or 3).
        /// @param validityName      Validity scope name for the packed key.
        /// @param recursionStatus   Files each written key's status as recursion
        ///                          while keeping the value's ordinary gate (I-285).
        /// @param weakHypothesisInstall True when a weak step block installs its
        ///                          induction hypothesis chain (D-586).
        /// @return Nothing.
        /// @invariant Frozen interner-touch order (`admission_value_ctor_mint_order_frozen`).
        /// @see renamingChainScratch, prepareIntegration, mintTemplateKey,
        ///      insertAdmissionIdsBlob, classifyChainElement,
        ///      RejectedSourceReplay::revisitRejected2, drainAdmissionKeysAlgebra,
        ///      IntegrationProcessor::markedCompoundPremiseConstruction.
inline void updateAdmissionMap(Memory& mb,
            const StrSpan* key, int32_t keyN,
            const StrSpan* remainingArgs, int32_t remN,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            StrSpan validityName,
            bool recursionStatus = false,
            bool weakHypothesisInstall = false);

/// @brief Tier-2 inner twin of @ref updateAdmissionMap sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Synchronously invokes `prepareHypothesisPremiseNoDrain` and `prepareIntegrationNoDrain` and records admission entries without creating a top-level work queue.
/// @param mb                    Owning LB.
/// @param key                   Admission key chain premise spans.
/// @param keyN                  Number of premises in @p key.
/// @param remainingArgs         Sorted-unique remaining argument spans.
/// @param remN                  Length of @p remainingArgs.
/// @param maxAdmissionDepth     Recursion admission depth cap.
/// @param maxSecondaryNumber    Recursion secondary-iteration cap.
/// @param admissionFlags        Seeded entry flag byte (`0`, `1`, or `3`).
/// @param validityName          Target validity scope spelling.
/// @param recursionStatus       Whether to file keys with `kAdmissionRecursionStatusFlag`.
/// @param weakHypothesisInstall Weak step block induction hypothesis flag.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see updateAdmissionMap, IntegrationProcessor::prepareHypothesisPremiseNoDrain, IntegrationProcessor::prepareIntegrationNoDrain.
inline void updateAdmissionMapNoDrain(Memory& mb,
            const StrSpan* key, int32_t keyN,
            const StrSpan* remainingArgs, int32_t remN,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            StrSpan validityName,
            bool recursionStatus = false,
            bool weakHypothesisInstall = false);

/// @brief Forwarder draining @p q through `IntegrationProcessor::drainWorkQueue`.
/// @details Enables `HashRuleInstaller` and `AdmissionMemory` Tier-4 entry points to drain `LogicalBlockWorkQueue` instances without direct `StatementMemory` visibility.
/// @param q Active work queue bound to the calling worker slot.
/// @return Nothing.
/// @invariant `activeWorkQueueSlot() == &q` on entry and `q.empty()` on return.
/// @see IntegrationProcessor::drainWorkQueue, StatementMemory::drainWorkQueue.
void drainWorkQueue(LogicalBlockWorkQueue& q);

        /// @brief How one element of an admission key chain takes part in the
        ///        install-time demands of `updateAdmissionMap`.
        enum class ChainElementDemand : uint8_t {
            none,              ///< No demand: no participant, or its unbound arguments do not qualify.
            fullyBoundPremise, ///< A recursion-owned compound premise with every argument fixed.
            singleMarker,      ///< Exactly one unbound argument: the marker route.
            twoUnbound         ///< Exactly two unbound arguments of a positive element the marker route takes.
        };

        /// @brief Classify one element of an admission key chain for the
        ///        install-time demands of `updateAdmissionMap`.
        ///
        /// @details
        /// The element participates when it is a functional operator or a
        /// config-backed compound relation (a non-atomic compiled entity with a
        /// core configuration); anything else has no demand. A config-less
        /// compound is a spontaneous runtime-minted compact (implication<N> /
        /// existence<N> / and<N>), not a relation the demand machinery manages.
        /// Its unbound arguments are its distinct arguments outside
        /// @p remainingArgs, written sorted-unique to @p unbound (the former
        /// `std::set` set-difference, byte for byte).
        ///
        /// An operator with one unbound argument takes the marker route. A
        /// compound relation with none is a fully bound premise of a
        /// recursion-owned chain (its integration goal is formulated at
        /// once). A compound relation with one takes the marker route only as
        /// an induction demand (D-413): in a recursion-owned chain, positive,
        /// and not a two-input relation without output (preorder,
        /// strictOrder), whose demands would re-open the per-witness pump
        /// (D-257). A positive element that would take the marker route but
        /// has exactly two unbound arguments is two-unbound: the weak
        /// hypothesis's two-marker start reads it
        /// (D-586). Mints nothing.
        ///
        /// @param element         The renamed chain element (span over a stable
        ///                        buffer).
        /// @param remainingArgs   The chain's sorted-unique remaining arguments.
        /// @param remN            Their number.
        /// @param partOfRecursion Whether the chain is recursion-owned.
        /// @param unbound         Caller buffer of `ExecutionParameters::MAX_ARITY`
        ///                        spans receiving the distinct unbound arguments,
        ///                        sorted-unique (spans into @p element).
        /// @param unboundN        Receives their number.
        /// @return The element's demand kind.
        /// @invariant Pure: no interner, map or arena is touched; 0% heap.
        /// @see updateAdmissionMap.
        ChainElementDemand classifyChainElement(StrSpan element,
            const StrSpan* remainingArgs, int32_t remN, bool partOfRecursion,
            StrSpan* unbound, int32_t& unboundN) const {
            unboundN = 0;
            const StrSpan coreSp = extractExpressionSpan(element);
            const bool isOp = this->definitions.staticImage().isOperator(coreSp);
            bool isCompoundRelation = false;
            if (!isOp) {
                const StaticLogicalEntity* ceEnt =
                    (coreSp.len > 0) ? this->definitions.staticImage().compiledEntity(coreSp) : nullptr;
                if (ceEnt == nullptr
                    || ceEnt->category == EntityCategory::Atomic) {
                    return ChainElementDemand::none;
                }
                if (this->definitions.staticImage().coreConfig(coreSp) == nullptr) {
                    return ChainElementDemand::none;
                }
                isCompoundRelation = true;
            }

            StrSpan argSpans[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(element, argSpans,
                                              ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argN; ++a) {
                if (sortedSpansContain(remainingArgs, remN, argSpans[a])) continue;
                insertSortedUniqueSpan(unbound, unboundN, ExecutionParameters::MAX_ARITY, argSpans[a],
                    "classifyChainElement: distinct unbound arg count exceeds MAX_ARITY");
            }

            if (isCompoundRelation && unboundN == 0) {
                return partOfRecursion ? ChainElementDemand::fullyBoundPremise
                                       : ChainElementDemand::none;
            }
            if (unboundN != 1 && unboundN != 2) return ChainElementDemand::none;
            const bool positive = element.len > 0 && element.ptr[0] != '!';
            if (isCompoundRelation) {
                const StaticCoreConfig* compoundCfg = this->definitions.staticImage().coreConfig(coreSp);
                assert(compoundCfg && "classifyChainElement: compound relation must be config-backed");
                const bool twoInputRelation = compoundCfg->inputIndices.size() == 2
                    && compoundCfg->outputIndices.empty();
                if (!(partOfRecursion && positive && !twoInputRelation))
                    return ChainElementDemand::none;
            }
            if (unboundN == 1) return ChainElementDemand::singleMarker;
            return positive ? ChainElementDemand::twoUnbound : ChainElementDemand::none;
        }

private:
/// @brief Normalized route-3 integration demand context resolved ahead of key probing.
/// @details Holds the resolved scope identifier and active route-3 gate flags computed
/// once by `prepareIntegrationDemandContext` and consumed by `selectedIntegrationKeyAdmitsGates`.
/// @see prepareIntegrationDemandContext, selectedIntegrationKeyAdmitsGates.
struct IntegrationDemandContext {
    NameId scopeId = 0;
    bool split = false;
    bool shared = false;
    bool checkCatch = false;
    bool gate = false;
};

/// @brief Resolved slot indices for a configured arity-4 two-input atomic operator.
/// @details Groups `inputIndices[0]`, `inputIndices[1]`, `outputIndices[0]`, and the
/// operation slot returned by `ce::twoInputOperationSlot`.
/// @see resolveConfiguredTwoInputOp, fileTwoInputOpDemand, fileTwoInputOpSlotDemand.
struct TwoInputOpSlots {
    int32_t in0 = -1;
    int32_t in1 = -1;
    int32_t outIdx = -1;
    int32_t opSlot = -1;
};

/// @brief Copy @p text onto @p strings as an owned `ScratchString`.
/// @details Wraps `ScratchString::copyFrom` so callers hold stable bytes across
/// interner reallocations (`I-3`).
/// @param strings String-tier scratch arena receiving the copied bytes.
/// @param text    Source view to copy (may be empty).
/// @return Owned `ScratchString` inside @p strings.
/// @invariant Zero heap allocation; mints nothing.
/// @see copyNameIdScratch, copyTemplateKeyScratch.
static GL_FORCEINLINE ScratchString copySpanScratch(ScratchArena& strings, StrSpan text) {
    return ScratchString::copyFrom(strings, text.ptr, text.len);
}

/// @brief Decode @p id from @p nameMap and copy its spelling onto @p strings.
/// @details Calls `nameMap.decodeView(id)` and forwards the view to `copySpanScratch`
/// so the resulting text survives subsequent `nameMap` mints (`I-3`).
/// @param nameMap Owning name map.
/// @param id      Minted non-zero `NameId` to decode.
/// @param strings String-tier scratch arena receiving the copied bytes.
/// @return Owned `ScratchString` inside @p strings.
/// @invariant Zero heap allocation; mints nothing.
/// @see copySpanScratch, serveGoalShotsRange.
static GL_FORCEINLINE ScratchString copyNameIdScratch(
        const NameMap& nameMap, NameId id, ScratchArena& strings) {
    const StrSpan view = nameMap.decodeView(id);
    return copySpanScratch(strings, view);
}

/// @brief Decide whether @p element is a positive flat parenthesized atom `(core[...])`.
/// @details Requires length at least 4, leading `'('`, trailing `")]"`, and no nested
/// `'('` or `')'` characters inside the interior slice.
/// @param element Expression span to inspect.
/// @return `true` iff @p element has positive flat paren-free atom syntax.
/// @invariant Pure read; allocates and mints nothing.
/// @see witnessValueKnownAtScopeWithTries, witnessValueNamedByUniqueness.
static GL_FORCEINLINE bool isPositiveFlatParenAtom(StrSpan element) {
    if (element.len < 4 || element.ptr[0] != '('
        || element.ptr[element.len - 1] != ')' || element.ptr[element.len - 2] != ']') {
        return false;
    }
    for (int32_t index = 1; index < element.len - 1; ++index) {
        if (element.ptr[index] == '(' || element.ptr[index] == ')') return false;
    }
    return true;
}

/// @brief Parse arguments of @p element and return @p token's unique position, or `-1`.
/// @details Populates @p argsOut and @p argNOut via `getArgsSpans` and returns the slot
/// index iff @p token appears exactly once in `argsOut[0..argNOut)`.
/// @param element Bracketed expression span to parse.
/// @param token   Target argument token span.
/// @param argsOut Caller buffer of capacity `ExecutionParameters::MAX_ARITY`.
/// @param argNOut Receives parsed argument count.
/// @return Zero-based unique position of @p token, or `-1` when absent or repeated.
/// @invariant Pure read; allocates and mints nothing.
/// @see witnessValueKnownAtScopeWithTries, witnessValueNamedByUniqueness.
static GL_FORCEINLINE int32_t findUniqueArgumentPosition(
        StrSpan element, StrSpan token, StrSpan* argsOut, int32_t& argNOut) {
    argNOut = getArgsSpans(element, argsOut, ExecutionParameters::MAX_ARITY);
    int32_t position = -1;
    int32_t occurrences = 0;
    for (int32_t index = 0; index < argNOut; ++index) {
        if (equalSpans(argsOut[index], token)) {
            position = index;
            ++occurrences;
        }
    }
    return occurrences == 1 ? position : -1;
}

/// @brief Decide whether @p allowed is non-empty and contains every entry of @p args.
/// @details Used for anchor-only statement checks in uniqueness and known-value probes.
/// @param args     Candidate argument span array.
/// @param argN     Number of entries in @p args.
/// @param allowed  Allowed span array (for example anchor arguments).
/// @param allowedN Number of entries in @p allowed.
/// @return `true` iff `allowedN > 0` and every `args[i]` appears in `allowed[0..allowedN)`.
/// @invariant Pure read; allocates and mints nothing.
/// @see witnessValueKnownAtScopeWithTries, witnessValueNamedByUniqueness.
static GL_FORCEINLINE bool allArgumentsInSpanList(
        const StrSpan* args, int32_t argN, const StrSpan* allowed, int32_t allowedN) {
    if (allowedN <= 0) return false;
    for (int32_t index = 0; index < argN; ++index) {
        if (!spanListContains(allowed, allowedN, args[index])) return false;
    }
    return true;
}

/// @brief Decide whether @p name is a marker label or `pi_` placeholder token.
/// @details Matches `"marker"`, `"marker1"`, `"marker2"`, or any token prefixed with `"pi_"`.
/// @param name Argument token span to classify.
/// @return `true` iff @p name is an admission label or placeholder.
/// @invariant Pure read; allocates and mints nothing.
/// @see goalKeyConnected, anyConnectingName.
static GL_FORCEINLINE bool isAdmissionLabelOrPlaceholder(StrSpan name) {
    return equalSpans(name, StrSpan("marker", 6))
        || equalSpans(name, StrSpan("marker1", 7))
        || equalSpans(name, StrSpan("marker2", 7))
        || startsWithSpan(name, "pi_", 3);
}

/// @brief Pick the first decimal token in `"1".."4"` absent from `fixed[0..fixedN)`.
/// @details Scans `"1"`, `"2"`, `"3"`, and `"4"` in order and returns the first unused
/// span, or an empty `StrSpan` when all four are occupied so callers retain their assertion.
/// @param fixed  Fixed argument span array.
/// @param fixedN Number of entries in @p fixed.
/// @return First unused digit span in `"1".."4"`, or empty `StrSpan` if none is free.
/// @invariant Pure read; allocates and mints nothing.
/// @see fileGoalRuleValueDemand, fileTwoInputOpSlotDemand.
static GL_FORCEINLINE StrSpan chooseFreeSmallDigit(const StrSpan* fixed, int32_t fixedN) {
    static const StrSpan kDigits[4] = {
        StrSpan("1", 1), StrSpan("2", 1), StrSpan("3", 1), StrSpan("4", 1)
    };
    for (const StrSpan digit : kDigits) {
        if (!spanListContains(fixed, fixedN, digit)) return digit;
    }
    return StrSpan();
}

/// @brief Iteratively traverse elements of @p rootEntity descending into nested `"and"` entities.
/// @details Uses a stack-allocated frame array bounded by `MAX_INSTRUCTION_ENTITIES`,
/// optionally checks @p skipA / @p skipB before inspecting child `"and"` entities when
/// @p HasSkips is `true`, optionally invokes @p onElement on `"and"` signatures before descent
/// when @p VisitAndNodes is `true` (otherwise only on non-`"and"` elements), optionally records
/// visited `"and"` nodes in @p walked when @p HasWalked is `true`, asserts acyclicity with
/// `depthOffset + stackPointer <= entityCount`, and stops as soon as @p onElement returns `true`.
/// Compile-time specialization eliminates unused skip, visited-table, and mode branches.
/// @tparam VisitAndNodes When `true`, invoke @p onElement on every visited element including
///                       `"and"` signatures before descending; when `false`, only non-`"and"` elements.
/// @tparam HasWalked     When `true`, assert non-null @p walked and visit each `"and"` entity once.
/// @tparam HasSkips      When `true`, skip elements matching non-empty @p skipA or @p skipB before descent.
/// @tparam VisitElement  Callable `bool(StrSpan elementText)`.
/// @param wi          Loaded instruction record.
/// @param rootEntity  Starting entity index inside @p wi.
/// @param walked      Visited-entity bit array of length `MAX_INSTRUCTION_ENTITIES` (non-null when @p HasWalked).
/// @param depthOffset Initial depth offset added to stack depth in the acyclicity assertion.
/// @param skipA       First element text skipped before descent when @p HasSkips (empty to disable).
/// @param skipB       Second element text skipped before descent when @p HasSkips (empty to disable).
/// @param onElement   Callback receiving visited elements; returns `true` to stop immediately.
/// @return `true` iff @p onElement returned `true`.
/// @invariant Zero heap allocation; zero recursion; asserts entity cap, root bounds, and acyclicity.
/// @see findInstructionEntity, forEachCatchGateRule, walkInstructionElements, instructionEntityNames.
template <bool VisitAndNodes, bool HasWalked, bool HasSkips, class VisitElement>
static inline bool walkInstructionAndSubtree(
        const WorkInstruction& wi, int32_t rootEntity, bool* walked, int32_t depthOffset,
        StrSpan skipA, StrSpan skipB, VisitElement&& onElement) {
    const int32_t entityCount = wi.entityCount();
    assert(entityCount <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
        && "walkInstructionAndSubtree: entity count exceeds MAX_INSTRUCTION_ENTITIES");
    assert(rootEntity >= 0 && rootEntity < entityCount
        && "walkInstructionAndSubtree: rootEntity out of bounds");
    assert(depthOffset >= 0 && depthOffset <= entityCount
        && "walkInstructionAndSubtree: invalid or cyclic depthOffset");
    if constexpr (HasWalked) {
        assert(walked != nullptr && "walkInstructionAndSubtree: walked table required when HasWalked");
    } else {
        (void)walked;
    }
    if constexpr (!HasSkips) {
        (void)skipA;
        (void)skipB;
    }
    struct WalkFrame {
        int32_t entityIndex;
        int32_t elementCursor;
    };
    WalkFrame frames[ExecutionParameters::MAX_INSTRUCTION_ENTITIES + 1];
    int32_t stackPointer = 0;
    if constexpr (HasWalked) walked[rootEntity] = true;
    frames[0] = { rootEntity, 0 };
    while (stackPointer >= 0) {
        WalkFrame& frame = frames[stackPointer];
        const int32_t elementCount = wi.elemCount(frame.entityIndex);
        bool descended = false;
        while (frame.elementCursor < elementCount) {
            const StrSpan element = wi.elemAt(frame.entityIndex, frame.elementCursor++);
            if constexpr (HasSkips) {
                if ((skipA.len > 0 && equalSpans(element, skipA))
                    || (skipB.len > 0 && equalSpans(element, skipB))) {
                    continue;
                }
            }
            if constexpr (VisitAndNodes) {
                if (onElement(element)) return true;
            }
            const int32_t child = findInstructionEntity(wi, StrSpan("and", 3), element);
            if (child >= 0) {
                if constexpr (HasWalked) {
                    if (walked[child]) continue;
                    walked[child] = true;
                }
                ++stackPointer;
                assert(depthOffset + stackPointer <= entityCount
                    && "walkInstructionAndSubtree: cyclic instruction");
                frames[stackPointer] = { child, 0 };
                descended = true;
                break;
            }
            if constexpr (!VisitAndNodes) {
                if (onElement(element)) return true;
            }
        }
        if (!descended) --stackPointer;
    }
    return false;
}

/// @brief Test whether selected integration key @p pk exists and passes active route-3 gates.
/// @details Runs `admissionMapIntegration.lookup(pk)`, `strongStepKeyAdmits`, and
/// `route3ColdRunAdmits` using the flags stored in @p ctx. Callers hold `RT_SCOPE_HERE("UAI_KEY")`.
/// @param mb          Owning logic block.
/// @param pk          Non-zero packed integration template key.
/// @param ctx         Resolved `IntegrationDemandContext` for the target scope.
/// @param linked      Route-3 linked arguments array (nullable).
/// @param linkedCount Length of @p linked.
/// @param arriving    Route-3 arriving expression span (nullable).
/// @return `true` iff @p pk is present and admitted by `strongStepKeyAdmits` and `route3ColdRunAdmits`.
/// @invariant Read-only; zero heap allocation.
/// @see probeAdmittedIntegrationKey, isAdmittedIntegrationKey, prepareIntegrationDemandContext.
GL_FORCEINLINE bool selectedIntegrationKeyAdmitsGates(
        Memory& mb, int64_t pk, const IntegrationDemandContext& ctx,
        const StrSpan* linked, int32_t linkedCount, const StrSpan* arriving) {
    if (mb.overallHashMemory.admissionMapIntegration.lookup(pk) == 0) return false;
    if (!strongStepKeyAdmits(mb, pk, ctx.scopeId)) return false;
    // The gates are read for every key: with `gate` off only the served gate can refuse.
    return route3ColdRunAdmits(mb, pk, ctx.scopeId, /*markId=*/0,
        ctx.split, ctx.shared, ctx.checkCatch, linked, linkedCount, arriving,
        /*emptyRunAdmits=*/!ctx.gate);
}

/// @brief Resolve @p ownerScope and validate @p comparisonScope for algebra admission calls.
/// @details Looks up @p validityName in `mb.nameMap`, defaults @p comparisonScope to
/// @p ownerScope when zero, and asserts equal-or-strict-ancestor ordering.
/// @param mb              Owning logic block.
/// @param validityName    Owner validity scope spelling.
/// @param ownerScope      Output resolved `NameId` of @p validityName.
/// @param comparisonScope Input/output comparison scope `NameId` (`0` defaults to @p ownerScope).
/// @return `true` iff @p validityName is minted in `mb.nameMap`.
/// @invariant Pure read; asserts `ownerScope == comparisonScope || isStrictAncestor`.
/// @see probeAdmitted, isAdmittedNoDrain.
static GL_FORCEINLINE bool resolveAlgebraAdmissionScopes(
        const Memory& mb, StrSpan validityName, NameId& ownerScope, NameId& comparisonScope) {
    ownerScope = mb.nameMap.lookup(validityName);
    if (ownerScope == 0) return false;
    if (comparisonScope == 0) comparisonScope = ownerScope;
    assert(ownerScope == comparisonScope || mb.nameMap.isStrictAncestor(ownerScope, comparisonScope));
    return true;
}

/// @brief Insert a pre-encoded admission blob under @p pk and track recursion status and growth.
/// @details Captures the prior run length, calls `insertAdmissionIdsBlob`, latches
/// `hasRecursionAdmissionStatus` when @p flags carries bit 0 or bit 2, notifies
/// `canonicalUses.algebraDemands.changed(pk)` on run growth, and returns whether the run grew.
/// Callers retain their own `valueInterner.encode` ordering ahead of this helper.
/// @param mb       Owning logic block.
/// @param pk       Packed `(templateId, validityId)` key.
/// @param maxDepth Stored maximum admission depth.
/// @param maxSec   Stored maximum secondary-variable number.
/// @param flags    Stored admission flag byte.
/// @param keyIds   Pre-encoded key element value ids (nullable when @p keyCount is 0).
/// @param keyCount Length of @p keyIds.
/// @param remIds   Pre-encoded remaining-argument value ids (nullable when @p remCount is 0).
/// @param remCount Length of @p remIds.
/// @param arena    General-tier scratch arena for blob splicing.
/// @return `true` iff the run length stored under @p pk increased.
/// @invariant Zero heap allocation; does not encode @p keyIds or @p remIds.
/// @see updateAdmissionMapNoDrain, updateAdmissionMapRecursionNoDrain.
static GL_FORCEINLINE bool insertAdmissionBlobAndTrack(
        Memory& mb, int64_t pk, int maxDepth, int maxSec, uint8_t flags,
        const int32_t* keyIds, int32_t keyCount, const int32_t* remIds, int32_t remCount,
        ScratchArena& arena) {
    const int32_t previousId = mb.overallHashMemory.admissionMap.lookup(pk);
    const int32_t previousCount = previousId == 0 ? 0 : mb.overallHashMemory.admissionMap.runLen(previousId);
    insertAdmissionIdsBlob(mb.overallHashMemory.admissionMap, pk, maxDepth, maxSec, flags,
        keyIds, keyCount, remIds, remCount, mb.valueInterner, arena);
    if ((flags & (kAdmissionRecursionFlag | kAdmissionRecursionStatusFlag)) != 0) {
        mb.lbMemory.hasRecursionAdmissionStatus = true;
    }
    const bool demandAdded = mb.overallHashMemory.admissionMap.runLen(
        mb.overallHashMemory.admissionMap.lookup(pk)) != previousCount;
    if (demandAdded) mb.lbMemory.canonicalUses.algebraDemands.changed(pk);
    return demandAdded;
}

/// @brief Validate and resolve the four slot indices of a configured arity-4 two-input operator.
/// @details Looks up @p core in `definitions.staticImage().coreConfig`, runs
/// `ce::twoInputOperationSlot`, asserts `cfg->arity == 4`, and asserts all four slot indices
/// lie in `[0, 4)`.
/// @param core Unwrapped two-input operator predicate name.
/// @return Populated `TwoInputOpSlots` (`in0`, `in1`, `outIdx`, `opSlot`).
/// @invariant Pure read; asserts configured arity-4 two-input operation.
/// @see fileTwoInputOpDemand, fileTwoInputOpSlotDemand.
GL_FORCEINLINE TwoInputOpSlots resolveConfiguredTwoInputOp(StrSpan core) const {
    const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(core);
    assert(cfg != nullptr && "resolveConfiguredTwoInputOp: operator core must be configured");
    TwoInputOpSlots slots;
    const bool isTwoInputOp = ce::twoInputOperationSlot(cfg->arity, cfg->inputIndices.ptr,
        cfg->inputIndices.size(), cfg->outputIndices.ptr, cfg->outputIndices.size(), slots.opSlot);
    assert(isTwoInputOp && cfg->arity == 4
        && "resolveConfiguredTwoInputOp: expected two-input operation config of arity 4");
    (void)isTwoInputOp;
    slots.in0 = cfg->inputIndices[0];
    slots.in1 = cfg->inputIndices[1];
    slots.outIdx = cfg->outputIndices[0];
    assert(slots.in0 >= 0 && slots.in0 < 4 && slots.in1 >= 0 && slots.in1 < 4
        && slots.outIdx >= 0 && slots.outIdx < 4 && slots.opSlot >= 0 && slots.opSlot < 4
        && "resolveConfiguredTwoInputOp: configured slot index out of bounds");
    return slots;
}

/// @brief Serve recorded goal shots in the inclusive id range `[beginId, endId]`.
/// @details Copies each shot expression and scope name onto @p strings inside a per-shot
/// `ScratchScope` before calling `integrationProcessor.serveGoalNearMiss` (`I-3`).
/// @param memoryBlock Owning logic block containing `lbMemory.goalShots`.
/// @param beginId     First 1-based shot record id to serve.
/// @param endId       Last 1-based shot record id to serve (no-op when `beginId > endId`).
/// @param strings     String-tier scratch arena for owned copies.
/// @return Nothing.
/// @invariant Zero heap allocation; rewinds @p strings after every shot.
/// @see rerunGoalShots, askRulesOfGoals.
void serveGoalShotsRange(Memory& memoryBlock, int32_t beginId, int32_t endId, ScratchArena& strings);

/// @brief Decide whether @p token is an anchor argument literally or via canonical class at @p scopeId.
/// @details When @p precomputedAnchors is null, computes `ScopeSyntax::anchorArgumentSpans` and
/// checks literal membership first; when non-null, asserts `precomputedAnchorN >= 0` and skips the
/// literal check (caller already checked it). On canonical fallback, initializes the canonical view
/// at @p scopeId and checks `canonicalArgumentAtScope` against the anchor list.
/// @param mb                 Owning logic block.
/// @param token              Argument token span (caller-stable across `initializeCanonicalScope`).
/// @param scopeId            Registered validity scope identifier.
/// @param precomputedAnchors Optional caller-fetched anchor argument array (skips literal rescan).
/// @param precomputedAnchorN Count of entries in @p precomputedAnchors when non-null.
/// @return `true` iff @p token matches an anchor argument literally or canonically at @p scopeId.
/// @invariant Asserts `scopeId != 0`; initializes canonical view only on literal miss.
/// @see goalStatesFunctionValue, fileGoalRuleValueDemand.
bool isAnchorArgumentAtScope(Memory& mb, StrSpan token, NameId scopeId,
        const StrSpan* precomputedAnchors = nullptr, int32_t precomputedAnchorN = -1);

/// @brief Prepare normalized integration demand context and Route-3 gate flags.
/// @details Asserts compiled template ownership and absence of pre-existing `u_` arguments,
/// checks integration key eligibility for @p mb, resolves @p ctx.scopeId, prefixes non-marker
/// arguments with `u_`, and computes the active Route-3 gate flags in @p ctx.
/// @param mb                Owning LB.
/// @param markedExpr        Marked template expression (`marker` at witness slot).
/// @param validityName      Target validity scope spelling.
/// @param linkedCount       Number of Route-3 linked arguments.
/// @param arriving          Nullable Route-3 arriving expression span.
/// @param renArena          String scratch arena receiving @p renamedMarkedExpr.
/// @param renamedMarkedExpr Output view of @p markedExpr with non-marker arguments prefixed by `u_`.
/// @param ctx               Output resolved `IntegrationDemandContext`.
/// @return True iff @p markedExpr is eligible and @p validityName exists in `mb.nameMap`.
/// @invariant Read-only; mints nothing into `NameMap` or `ValueInterner`; zero heap allocation.
/// @see probeAdmittedIntegration, isAdmittedIntegration, selectedIntegrationKeyAdmitsGates.
inline bool prepareIntegrationDemandContext(Memory& mb,
            StrSpan markedExpr,
            StrSpan validityName,
            int32_t linkedCount,
            const StrSpan* arriving,
            ScratchArena& renArena,
            ScratchString& renamedMarkedExpr,
            IntegrationDemandContext& ctx) {
            ctx = IntegrationDemandContext{};
            assert(this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(markedExpr))) != nullptr
                && "isAdmittedIntegration: marked core expression must be compiled");
            if (!admissionPolicy.isIntegrationDemandLookupEligibleForBlock(
                    markedExpr, mb, anchorInfo.nameSpan())) {
                return false;
            }
            StrSpan preArgs[ExecutionParameters::MAX_ARITY];
            const int32_t preArgN = getArgsSpans(StrSpan(markedExpr), preArgs,
                                                 ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < preArgN; ++a) {
                if (!equalSpans(preArgs[a], StrSpan("marker", 6))
                    && preArgs[a].len >= 2 && preArgs[a].ptr[0] == 'u'
                    && preArgs[a].ptr[1] == '_') {
                    assert(false && "Argument in isAdmittedIntegration already starts with u_");
                }
            }
            renamedMarkedExpr = gl::DefinitionExpansion::prefixNonMarkerArgumentsWithUScratch(
                renArena, StrSpan(markedExpr));
            ctx.scopeId = mb.nameMap.lookup(validityName);
            if (ctx.scopeId == 0) return false;
            ctx.split = mb.premiseSplitFiled && arriving != nullptr;
            ctx.shared = mb.weakStepBlock && arriving != nullptr;
            ctx.checkCatch = ctx.shared && gl::ScopeSyntax::atOrBelowIfScope(mb.nameMap, ctx.scopeId);
            // The instructions are read for every key whatever `gate` says
            // (`route3ColdRunAdmits`): the served gate and, in a block whose
            // hypothesis was retired, the dead-goal reason refuse with `gate`
            // off too; `gate` decides only whether a key with an empty run
            // admits.
            ctx.gate = ctx.split || ctx.shared || (mb.recursionAuxyImplId != 0 && linkedCount > 0);
            return true;
        }

/// @brief Read-only probe of one pre-selected integration admission key (`selectedKey != 0`).
/// @details Runs eligibility checks, scope resolution, `admissionMapIntegration` lookup,
/// `strongStepKeyAdmits`, and Route-3 cold-run admission gates without mutating state or calling
/// `continueIntegrationInstruction`.
/// @param mb           Target logic block.
/// @param markedExpr   Expression rewritten with `marker` at the witness slot.
/// @param validityName Target validity scope spelling.
/// @param selectedKey  Packed non-zero template/scope key (`!= 0`).
/// @param linked       Route-3 linked arguments array (nullable).
/// @param linkedCount  Length of @p linked.
/// @param arriving     Route-3 arriving expression span (nullable).
/// @return True iff @p selectedKey admits a witness under active Route-3 gates.
/// @invariant `selectedKey != 0`; read-only; non-recursive; zero heap allocation.
/// @see probeAdmittedIntegration, isAdmittedIntegrationKey.
inline bool probeAdmittedIntegrationKey(Memory& mb,
            StrSpan markedExpr,
            StrSpan validityName,
            int64_t selectedKey,
            const StrSpan* linked, int32_t linkedCount,
            const StrSpan* arriving) {
            assert(selectedKey != 0 && "probeAdmittedIntegrationKey: requires non-zero selectedKey");
            ScratchArena& renArena = workerStringScratch();
            ScratchScope renameScope(renArena);
            ScratchString renamedMarkedExprS;
            IntegrationDemandContext ctx;
            if (!prepareIntegrationDemandContext(mb, markedExpr, validityName, linkedCount, arriving,
                    renArena, renamedMarkedExprS, ctx)) {
                return false;
            }
            RT_SCOPE_HERE("UAI_KEY");
            return selectedIntegrationKeyAdmitsGates(mb, selectedKey, ctx, linked, linkedCount, arriving);
        }

/// @brief Commit one pre-selected integration admission key (`selectedKey != 0`).
/// @details Runs read-only gate checks via `prepareIntegrationDemandContext`, records recursion
/// size markers, checks ancestor hypothesis-shot visibility, snapshots `admissionMapIntegration`,
/// and invokes `continueIntegrationInstruction` on surviving records.
/// @param mb           Target logic block.
/// @param expr         Original expression containing the witness variable.
/// @param var          Witness variable token being checked.
/// @param markedExpr   Expression rewritten with `marker` at the witness slot.
/// @param validityName Target validity scope spelling.
/// @param selectedKey  Packed non-zero template/scope key (`!= 0`).
/// @param linked       Route-3 linked arguments array (nullable).
/// @param linkedCount  Length of @p linked.
/// @param arriving     Route-3 arriving expression span (nullable).
/// @param intScopes    Output sink for opened int scopes on commit (nullable).
/// @return True iff @p selectedKey admits the witness under the active gates.
/// @invariant `selectedKey != 0`; non-recursive; zero heap allocation.
/// @see isAdmittedIntegration, continueIntegrationInstruction, probeAdmittedIntegrationKey.
inline bool isAdmittedIntegrationKey(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            int64_t selectedKey,
            const StrSpan* linked, int32_t linkedCount,
            const StrSpan* arriving,
            InductionScopeSink* intScopes) {
            (void)expr;
            assert(selectedKey != 0 && "isAdmittedIntegrationKey: requires non-zero selectedKey");
            ScratchArena& renArena = workerStringScratch();
            ScratchScope renameScope(renArena);
            ScratchString renamedMarkedExprS;
            IntegrationDemandContext ctx;
            if (!prepareIntegrationDemandContext(mb, markedExpr, validityName, linkedCount, arriving,
                    renArena, renamedMarkedExprS, ctx)) {
                return false;
            }
            const StrSpan renamedMarkedExpr(renamedMarkedExprS);

            RT_SCOPE_HERE("UAI_KEY");
            const int64_t renamedPk = selectedKey;
            if (!selectedIntegrationKeyAdmitsGates(mb, renamedPk, ctx, linked, linkedCount, arriving)) {
                return false;
            }
            // The key admits the witness; in a weak or strong step block a
            // connected key makes it a size marker
            // (D-583,
            // D-584).
            if ((mb.weakStepBlock || mb.strongStepBlock) && admittingKeyConnected(mb, renamedPk))
                recordSizeMarker(mb, var);
            {
                const NameId owner = Codec<StatementKey>::decode(renamedPk).validity;
                if (owner != ctx.scopeId && !hypothesisShotOnPath(mb, ctx.scopeId, owner)) return true;
            }

            assert(!startsWithSpan(var, "u_", 2));
            const StrReplacement replacementMap2[1] = {
                { StrSpan("marker", 6), StrSpan(concatScratch(renArena, { StrSpan("u_", 2), var })) } };

            ScratchArena& aimArena = workerGenScratch();
            ArenaIntegrationMap entryMap(&aimArena, &mb.valueInterner);
            {
                RT_SCOPE_HERE("UAI_BUILD");
                entryMap.buildFromCold(
                    mb.overallHashMemory.admissionMapIntegration, renamedPk);
            }

            int32_t snapN = 0;
            const int32_t* snapshot = entryMap.sortedIndexArray(snapN);
            ScratchString catchKey;
            if (ctx.checkCatch) catchKey = copyTemplateKeyScratch(mb, renamedPk, renArena);
            const bool insideIntScope = gl::ScopeSyntax::atOrBelowIntScope(mb.nameMap, ctx.scopeId);

            for (int32_t si = 0; si < snapN; ++si) {
                ScratchScope iterationFrame(aimArena);
                WorkInstruction wiSrc(&aimArena);
                entryMap.loadInstructionInto(snapshot[si], wiSrc, mb.valueInterner);
                // With `gate` off the base gates refuse nothing; the served
                // gate refuses in every block.
                if (route3BaseGatesRefuse(mb, ctx.scopeId, wiSrc.forbidden, wiSrc.goal(), wiSrc.pathVariables(),
                        ctx.split, ctx.shared, linked, linkedCount, arriving, wiSrc.markedGoal())
                        || (ctx.checkCatch && hypothesisCatchRefuses(mb, ctx.scopeId, StrSpan(catchKey), wiSrc, *arriving)))
                    continue;
                continueIntegrationInstructionNoDrain(mb, renamedPk, wiSrc, var, renamedMarkedExpr, validityName,
                    ctx.scopeId, insideIntScope, /*fromStatementFill=*/false, replacementMap2,
                    aimArena, renArena, intScopes);
            }

            return true;
        }

public:
        /// @brief Read-only probe of integration admission without mutating block state or firing instructions.
        ///
        /// @details
        /// Mirrors the non-committing path of @ref isAdmittedIntegration across both
        /// pre-selected keys (@p selectedKey `!= 0`) and visible demand queries (@p selectedKey `== 0`),
        /// short-circuiting through `integrationDemandVisible` when no Route-3 gate or strong-step check applies,
        /// and never touching `continueIntegrationInstruction` or `isAdmittedIntegrationKey`.
        ///
        /// @param mb           Owning LB.
        /// @param expr         Constituent expression (kept for call-site parity with `isAdmittedIntegration`).
        /// @param var          Witness/replacement variable (kept for call-site parity).
        /// @param markedExpr   Marked template form (`marker` at witness slot).
        /// @param validityName Validity scope spelling.
        /// @param selectedKey  One already-matched key to probe, or `0`.
        /// @param linked       Route-3 linked arguments array (nullable).
        /// @param linkedCount  Length of @p linked.
        /// @param arriving     Route-3 arriving existence (nullable).
        /// @return True iff an eligible integration demand key admits under active Route-3 gates.
        /// @invariant Read-only: mints nothing into `NameMap` or `ValueInterner`; never calls `continueIntegrationInstruction`.
        /// @see isAdmittedIntegration, probeAdmittedIntegrationKey.
        inline bool probeAdmittedIntegration(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            int64_t selectedKey = 0,
            const StrSpan* linked = nullptr, int32_t linkedCount = 0,
            const StrSpan* arriving = nullptr) {
            (void)expr;
            (void)var;
            if (selectedKey != 0) {
                return probeAdmittedIntegrationKey(mb, markedExpr, validityName,
                    selectedKey, linked, linkedCount, arriving);
            }
            ScratchArena& renArena = workerStringScratch();
            ScratchScope renameScope(renArena);
            ScratchString renamedMarkedExprS;
            IntegrationDemandContext ctx;
            if (!prepareIntegrationDemandContext(mb, markedExpr, validityName, linkedCount, arriving,
                    renArena, renamedMarkedExprS, ctx)) {
                return false;
            }
            const StrSpan renamedMarkedExpr(renamedMarkedExprS);
            // A strong step block checks its keys one by one: outside the
            // induction scopes a key that holds nothing connected admits
            // nothing (D-602). The ungated probe reads the visible keys'
            // instructions as well: a key whose every instruction is
            // served admits nothing (`integrationDemandVisible`), as its
            // commit fills nothing.
            if (!ctx.gate && !mb.strongStepBlock)
                return integrationDemandVisible(mb, renamedMarkedExpr, validityName, ctx.scopeId);
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            const ScratchString scope = copySpanScratch(renArena, validityName);
            {
                RT_SCOPE_HERE("UAI_MATCH");
                matchingVisibleIntegrationDemands(mb, renamedMarkedExpr, StrSpan(scope), ctx.scopeId, matches, arena);
            }
            for (int32_t i = 0; i < matches.size(); ++i)
                if (strongStepKeyAdmits(mb, matches[i], ctx.scopeId)
                    && route3ColdRunAdmits(mb, matches[i], ctx.scopeId, /*markId=*/0,
                            ctx.split, ctx.shared, ctx.checkCatch, linked, linkedCount, arriving,
                            /*emptyRunAdmits=*/!ctx.gate))
                    return true;
            return false;
        }

        /// @brief Integration-side admission check — gates whether a
        /// compound integration body may fire from the given LB.
        ///
        /// @details
        /// Uses isIntegrationDemandLookupEligibleForBlock before probing or replaying.
        /// Prefixes non-marker arguments with `u_` and probes the
        /// `mb.overallHashMemory.admissionMapIntegration` keys visible at the
        /// scope: owned there or, for an OR case, at the scope its demands come
        /// from (`ancestorDemandOwner`, `matchingVisibleIntegrationDemands`,
        /// D-572).
        /// A pure probe reports whether a visible key has an instruction that
        /// is not refused, without mutation. A committed hit records the
        /// witness for each stored instruction and invokes
        /// `prepareIntegrationCore2` with its marker replaced by that witness;
        /// instructions already processed for the witness are skipped. In
        /// every block an instruction whose marked goal is already served at
        /// the scope refuses (`instructionGoalServed`, read through
        /// `route3BaseGatesRefuse` by the probe and the commit alike), so a key
        /// whose every instruction is served admits nothing. In a block whose
        /// hypothesis was retired an instruction whose goal is one of the
        /// hypothesis's own goals refuses the same way
        /// (`CanonicalTemplateMatcher::retiredHypothesisGoal`).
        ///
        /// @param mb           Owning LB.
        /// @param expr         Constituent expression (span source; read-only).
        /// @param var          Witness/replacement variable (span source).
        /// @param markedExpr   Marked template form (span source).
        /// @param validityName Validity scope (span source).
        /// @param commit       Apply successful instruction updates; false is a pure probe.
        /// @param selectedKey  One already-matched key to process, or 0.
        /// @param linked       The route's linked arguments for the witness-link
        ///                     gate (D-529): in an
        ///                     induction step block an instruction whose path
        ///                     list names one of them refuses the route — the
        ///                     probe ignores it and the commit leaves it
        ///                     untouched. Null when @p linkedCount is 0.
        /// @param linkedCount  Number of @p linked; the gate is off when it
        ///                     is 0.
        /// @param arriving     The existence being disintegrated, or null
        ///                     outside a disintegration route: in a block whose
        ///                     weak hypothesis install split identical goals by
        ///                     premise, a copy bound to one premise that refuses
        ///                     it is skipped (D-578, D-579).
        /// @param intScopes    For a commit: receives the int scopes the commit
        ///                     opened, one per first fill of a premise-bound copy
        ///                     outside every int scope, whose continuation runs
        ///                     there (D-578), and whether an
        ///                     instruction that opens none accepted the witness.
        ///                     Null for a probe.
        /// @return True iff an eligible integration instruction key exists
        ///         with an instruction that does not refuse the route (an
        ///         ungated key with an empty run counts), including when its
        ///         instructions already processed the witness.
        /// @see `isAdmitted` — disintegration-side counterpart.
        /// @see [`HashMemory::admissionMapIntegration`](memory.hpp#hashmemory).
bool isAdmittedIntegration(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            bool commit = true, int64_t selectedKey = 0,
            const StrSpan* linked = nullptr, int32_t linkedCount = 0,
            const StrSpan* arriving = nullptr,
            InductionScopeSink* intScopes = nullptr) {
            assert((intScopes == nullptr || commit)
                && "isAdmittedIntegration: only a commit opens int scopes");
            if (!commit) {
                return probeAdmittedIntegration(mb, expr, var, markedExpr, validityName,
                    selectedKey, linked, linkedCount, arriving);
            }
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            const bool admitted = isAdmittedIntegrationNoDrain(mb, expr, var, markedExpr, validityName,
                commit, selectedKey, linked, linkedCount, arriving, intScopes);
            drainWorkQueue(workQueue);
            return admitted;
        }

/// @brief Tier-2 inner twin of @ref isAdmittedIntegration sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Runs `probeAdmittedIntegration` for read-only calls (`!commit`) or `isAdmittedIntegrationKey` (`continueIntegrationInstructionNoDrain`) for commits without allocating a top-level work queue.
/// @param mb           Owning LB.
/// @param expr         Expression text.
/// @param var          Witness/replacement variable.
/// @param markedExpr   Marked template form.
/// @param validityName Target validity scope spelling.
/// @param commit       Whether to mutate integration admission state.
/// @param selectedKey  Pre-selected key, or `0`.
/// @param linked       Route-3 linked arguments array (nullable).
/// @param linkedCount  Length of @p linked.
/// @param arriving     Route-3 arriving existence (nullable).
/// @param intScopes    Optional int-scope sink for committed arrivals.
/// @return True iff an eligible integration key admits.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see isAdmittedIntegration, probeAdmittedIntegration, StatementMemory::drainWorkQueue.
bool isAdmittedIntegrationNoDrain(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            bool commit = true, int64_t selectedKey = 0,
            const StrSpan* linked = nullptr, int32_t linkedCount = 0,
            const StrSpan* arriving = nullptr,
            InductionScopeSink* intScopes = nullptr) {
            assert((intScopes == nullptr || commit)
                && "isAdmittedIntegration: only a commit opens int scopes");
            if (!commit) {
                return probeAdmittedIntegration(mb, expr, var, markedExpr, validityName,
                    selectedKey, linked, linkedCount, arriving);
            }
            if (selectedKey != 0) {
                return isAdmittedIntegrationKey(mb, expr, var, markedExpr, validityName,
                    selectedKey, linked, linkedCount, arriving, intScopes);
            }

            ScratchArena& renArena = workerStringScratch();
            ScratchScope renameScope(renArena);
            ScratchString renamedMarkedExprS;
            IntegrationDemandContext ctx;
            if (!prepareIntegrationDemandContext(mb, markedExpr, validityName, linkedCount, arriving,
                    renArena, renamedMarkedExprS, ctx)) {
                return false;
            }
            const StrSpan renamedMarkedExpr(renamedMarkedExprS);
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            const ScratchString witness = copySpanScratch(renArena, var);
            const ScratchString scope = copySpanScratch(renArena, validityName);
            const ScratchString canonical = canonicalTemplates.canonicalAdmissionText(mb, expr, ctx.scopeId, renArena, false, StrSpan(witness));
            const ScratchString query = canonicalTemplates.canonicalAdmissionText(mb, markedExpr, ctx.scopeId, renArena);
            {
                RT_SCOPE_HERE("UAI_MATCH");
                matchingVisibleIntegrationDemands(mb, renamedMarkedExpr, StrSpan(scope), ctx.scopeId, matches, arena);
            }
            bool admitted = false;
            for (int32_t i = 0; i < matches.size(); ++i)
                admitted |= isAdmittedIntegrationKey(mb, StrSpan(canonical), StrSpan(witness), StrSpan(query),
                    StrSpan(scope), matches[i], linked, linkedCount, arriving, intScopes);
            return admitted;
        }

/// @brief Open, or find, the int scope a first fill of a premise-bound
        ///        integration copy starts, and record it.
        ///
        /// @details
        /// Mints `<parent>_boundary_int_scope_<premise>_<witness>`: the
        /// premise is the key of the ancestor block at the copy's premise
        /// level, the witness the name that filled the marker
        /// (D-578). The same premise and witness
        /// reached through another key of the copy find the same scope. The
        /// scope's record holds its goal group (the copy's integration goal
        /// with `marker1` and `marker2` written `marker`, minted into the
        /// NameMap) and its premise level; the group's record holds the bit
        /// set of the group's premise levels (the copy's own and its
        /// forbidden ones). A scope a wipe has closed
        /// (`intValidityNamesToFilter`) never reopens, and a group whose
        /// record carries the promoted mark opens no scope, its integration
        /// having left through the promotion
        /// (D-582): the result is then 0 and nothing
        /// is recorded; the promoted check probes without minting.
        ///
        /// @param mb       Owning block (single-threaded seam).
        /// @param parentId The scope the first fill is decided at; neither an
        ///                 int scope nor below one (asserted).
        /// @param wi       The premise-bound instruction being filled.
        /// @param witness  The filling name (stable through the NameMap mints).
        /// @return The int scope, or 0 when it was closed or its group was
        ///         promoted.
        /// @invariant Mints into the NameMap and writes the two records only;
        ///            a scope's record never changes (asserted).
        /// @see ScopeSyntax::intScopePayloadScratch, ancestorPremiseKeyView,
        ///      StatementMemory::addStatement.
NameId openIntScope(Memory& mb, NameId parentId, const WorkInstruction& wi,
            StrSpan witness) {
            const IntegrationForbiddenSets& binding = wi.forbidden;
            assert(binding.premiseLevel > 0 && binding.premiseLevel < 62
                && "openIntScope: a premise-bound copy below the promoted mark");
            assert(!gl::ScopeSyntax::atOrBelowIntScope(mb.nameMap, parentId)
                && "openIntScope: no int scope opens at or below another");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // A copy bound to the second twin premise joins the first
            // premise's group: its goal holds `rec2` where the first goal
            // holds `rec` (D-589).
            const bool secondTwin = binding.premiseLevel == mb.twinSecondLevel;
            assert((!secondTwin || mb.twinPredecessorId != 0)
                && "openIntScope: a second-twin copy exists once its predecessor is recorded");
            const StrReplacement unlabel[3] = {
                { StrSpan("marker1", 7), StrSpan("marker", 6) },
                { StrSpan("marker2", 7), StrSpan("marker", 6) },
                { secondTwin ? mb.nameMap.decodeView(mb.twinPredecessorId) : StrSpan(), StrSpan("rec", 3) } };
            const ScratchString group = replaceKeysScratch(strings, wi.markedGoal(), unlabel, secondTwin ? 3 : 2);
            // A promoted group is closed; a group whose name was never minted
            // has no record and is open.
            const NameId knownGroup = mb.nameMap.lookup(StrSpan(group));
            if (knownGroup != 0) {
                const int64_t* knownLevels = mb.lbMemory.intScopeGroups.find(static_cast<int64_t>(knownGroup));
                if (knownLevels != nullptr && (*knownLevels & kIntScopeGroupPromoted) != 0)
                    return 0;
            }
            // The premise reads the skeleton interner, which the NameMap mints
            // below leave alone (I-97).
            const ScratchString payload = gl::ScopeSyntax::intScopePayloadScratch(strings,
                ancestorPremiseKeyView(mb, binding.premiseLevel), witness);
            const int32_t namesBefore = mb.nameMap.nameCount();
            const NameId scope = mb.nameMap.encodePush(parentId, StrSpan(payload));
            if (mb.nameMap.nameCount() == namesBefore && mb.lbMemory.intValidityNamesToFilter.lookup(scope) != 0)
                return 0;
            const NameId groupId = mb.nameMap.encode(StrSpan(group));
            const int64_t record = packInt32Pair(groupId, binding.premiseLevel);
            const int64_t* stored = mb.lbMemory.intScopes.find(static_cast<int64_t>(scope));
            if (stored == nullptr)
                mb.lbMemory.intScopes.insert(static_cast<int64_t>(scope), record);
            else
                assert(*stored == record && "openIntScope: one int scope belongs to one premise of one group");
            const int64_t levels = static_cast<int64_t>(binding.levels | forbiddenSetBit(binding.premiseLevel));
            assert((levels & kIntScopeGroupPromoted) == 0 && "openIntScope: a premise level at the promoted mark");
            const int64_t* groupLevels = mb.lbMemory.intScopeGroups.find(static_cast<int64_t>(groupId));
            if (groupLevels == nullptr)
                mb.lbMemory.intScopeGroups.insert(static_cast<int64_t>(groupId), levels);
            else
                assert((*groupLevels & ~kIntScopeGroupPromoted) == levels
                    && "openIntScope: every copy of a group names the group's premise levels");
            return scope;
        }

/// @brief Whether the step-key rule binds the route-3 keys filed at a scope
        ///        of a block.
        ///
        /// @details
        /// The rule binds where an induction hypothesis has an instance. A
        /// weak step block installs its hypothesis at `rec` on `main`, so it
        /// binds at every scope of a weak step block
        /// (D-583). A strong step block
        /// instantiates its hypothesis only at a value a strong demand
        /// catches, inside the induction scope the catch opens; `main` is the
        /// step's own goal context. So in a strong step block the rule binds
        /// at an induction scope and below
        /// (`ScopeSyntax::atOrBelowInductionScope`,
        /// D-584). It binds nowhere in any
        /// other block.
        ///
        /// @param mb           The block (single-threaded seam).
        /// @param validityName The filing scope (registered, asserted in a
        ///                     strong step block).
        /// @return `true` iff a key filed at @p validityName must be connected
        ///         (@ref stepKeyConnected).
        /// @invariant Mints nothing.
        /// @see stepKeyConnected, IntegrationProcessor::prepareIntegrationCore2.
bool stepKeyRuleBinds(Memory& mb, StrSpan validityName) {
            if (mb.weakStepBlock) return true;
            if (!mb.strongStepBlock) return false;
            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0 && "stepKeyRuleBinds: the filing scope is registered");
            return gl::ScopeSyntax::atOrBelowInductionScope(mb.nameMap, scopeId);
        }

/// @brief Whether an integration key filed in an induction step block is
        ///        connected to the induction.
        ///
        /// @details
        /// Where the step-key rule binds (@ref stepKeyRuleBinds: every scope
        /// of a weak step block, an induction scope and below in a strong
        /// one) a route-3 key is filed only when one of its arguments (a `u_`
        /// prefix stripped) is connected
        /// (D-583,
        /// D-584):
        /// - `rec` or the induction variable n, the second argument of the
        ///   block's hypothesis `(in2[rec,n,s])`
        ///   (`ScopeSyntax::keyHoldsInductionVariable`);
        /// - a size marker (`LbMemory::sizeMarkers`, `recordSizeMarker`): a
        ///   value an earlier fill admitted through a connected key, in a
        ///   strong step block the two names a strong demand caught, and in a
        ///   weak one the values route 7 admitted
        ///   (D-888); unless
        ///   the filing scope knows it equal to the induction's zero
        ///   (`Memory::inductionZeroId`, up to the scope's classes): a size of
        ///   zero bounds the key to one-point objects;
        /// - the predecessor x of `rec`, when `(in2[x,rec,s])` is known at the
        ///   filing scope or above, or the successor y of n, when
        ///   `(in2[n,y,s])` is known there, both up to the scope's classes
        ///   (`EquivalenceQueries::elementKnownAtOrAbove`).
        /// The key's `marker` and the wildcard `pi_` are open and never
        /// connect. The decision is made at filing: a key refused before its
        /// `in2` link is known is not filed later. For a copy bound to the
        /// second twin premise `rec2`, the name of the twin partner's
        /// predecessor, stands in `rec`'s place and the partner l in n's:
        /// `rec2`, l, a predecessor of `rec2` and a successor of l connect
        /// (`inductionRolesOf`, D-589).
        ///
        /// @param mb           The step block (single-threaded seam).
        /// @param key          The key text: `u_`-prefixed arguments and a
        ///                     marker, on caller-owned storage.
        /// @param validityName The filing scope (registered).
        /// @param premiseLevel The premise level of the copy filed under the
        ///                     key, 0 when unbound.
        /// @return `true` iff an argument of @p key is connected.
        /// @invariant Mints nothing; synchronizes only the arena-backed
        ///            comparison indexes the zero test and the two `in2`
        ///            probes read.
        /// @see recordSizeMarker, IntegrationProcessor::prepareIntegrationCore2.
bool stepKeyConnected(Memory& mb, StrSpan key, StrSpan validityName,
            int32_t premiseLevel = 0) {
            assert((mb.weakStepBlock || mb.strongStepBlock)
                && "stepKeyConnected: only a step block holds its keys to the induction");
            assert(mb.inductionZeroId != 0 && "stepKeyConnected: a step block knows its induction's zero");
            // The copy's roles: `rec` and n, or the twin partner's
            // predecessor and the partner (D-589).
            const InductionRoles roles = inductionRolesOf(mb, premiseLevel);
            if (gl::ScopeSyntax::keyHoldsInductionRole(key, roles.rec, roles.variable)) return true;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(key, args, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argN; ++a) {
                args[a] = stripUPrefixSpan(args[a]);
                if (equalSpans(args[a], StrSpan("marker", 6)) || equalSpans(args[a], StrSpan("pi_", 3)))
                    args[a] = StrSpan();
            }

            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0 && "stepKeyConnected: the filing scope is registered");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // The roles and the induction's zero, copied: the probes read the
            // NameMap the views would alias (I-3).
            const ScratchString recRole = copySpanScratch(strings, roles.rec);
            const ScratchString variable = copySpanScratch(strings, roles.variable);
            const ScratchString zeroCopy = copyNameIdScratch(mb.nameMap, mb.inductionZeroId, strings);
            const StrSpan zero(zeroCopy);
            // A size marker connects unless the scope knows it equal to the
            // zero (D-584).
            for (int32_t a = 0; a < argN; ++a) {
                if (args[a].empty()) continue;
                const int32_t valueId = mb.valueInterner.lookup(args[a]);
                if (valueId == 0 || mb.lbMemory.sizeMarkers.lookup(valueId) == 0) continue;
                const ScratchString equal = concatScratch(strings, { StrSpan("(=[", 3), args[a], StrSpan(",", 1), zero, StrSpan("])", 2) });
                if (!equivalenceQueries.elementKnownAtOrAbove(StrSpan(equal), scopeId, mb)) return true;
            }
            // The hypothesis's successor, copied: the probes below read the
            // NameMap the view would alias (I-3).
            StrSpan hypothesisVariable;
            StrSpan hypothesisZero;
            StrSpan successor;
            decodeStepHypothesis(mb, /*zeroBlock=*/false, strings, hypothesisVariable, hypothesisZero, successor);
            for (int32_t a = 0; a < argN; ++a) {
                if (args[a].empty()) continue;
                const ScratchString predecessorOfRec = in2AtomScratch(strings, args[a], StrSpan(recRole), successor);
                if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(predecessorOfRec), scopeId, mb)) return true;
                const ScratchString successorOfVariable = in2AtomScratch(strings, StrSpan(variable), args[a], successor);
                if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(successorOfVariable), scopeId, mb)) return true;
            }
            return false;
        }

/// @brief Whether the key a route-3 commit or a statement fill admits a
        ///        value through is connected, so the value is a size marker.
        ///
        /// @details
        /// A value is a size marker when a connected key admitted it: such a
        /// key ties it to `rec`, n or a caught value
        /// (D-583). In a weak step block every
        /// key was filed under the rule, so every admitting key is connected.
        /// In a strong step block a key filed at `main` or another scope the
        /// rule does not bind may hold nothing connected, so the admitting
        /// key's text is checked at its own scope with @ref stepKeyConnected
        /// (D-584).
        ///
        /// @param mb The step block (single-threaded seam; asserted).
        /// @param pk The admitting key: an `admissionMapIntegration` key, its
        ///           template and validity minted.
        /// @return `true` iff the key's text is connected at its scope.
        /// @invariant Mints nothing.
        /// @see stepKeyConnected, recordSizeMarker.
bool admittingKeyConnected(Memory& mb, int64_t pk) {
            assert((mb.weakStepBlock || mb.strongStepBlock)
                && "admittingKeyConnected: only a step block records size markers");
            if (mb.weakStepBlock) return true;
            const StatementKey key = Codec<StatementKey>::decode(pk);
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            const ScratchString keyText = copySpanScratch(strings, mb.templateInterner.decodeView(key.orig));
            const ScratchString scopeText = copyNameIdScratch(mb.nameMap, key.validity, strings);
            return stepKeyConnected(mb, StrSpan(keyText), StrSpan(scopeText));
        }

/// @brief Whether a route-3 key may admit a value at a scope of the block.
        ///
        /// @details
        /// A strong step block instantiates its hypothesis only inside the
        /// induction scopes its catches open (D-584). Its `main` files keys
        /// freely, and those keys serve the induction scopes and the OR cases
        /// below them (D-572). Outside the induction scopes a key that holds
        /// nothing connected to the induction (@ref admittingKeyConnected)
        /// admits nothing: the route-3 probe, the route-3 commit and the
        /// statement fill refuse it there, so the step's own goal builds no
        /// object without a size (D-602). At an
        /// induction scope and below every key admits as before; in every
        /// other block every key admits.
        ///
        /// @param mb      The block (single-threaded seam).
        /// @param pk      The admitting key: an `admissionMapIntegration` key,
        ///                its template and validity minted.
        /// @param scopeId The scope the value would be admitted at; registered
        ///                (asserted in a strong step block).
        /// @return `false` iff @p mb is a strong step block, @p scopeId is
        ///         neither an induction scope nor below one, and @p pk is not
        ///         connected at its own scope.
        /// @invariant Mints nothing.
        /// @see admittingKeyConnected, stepKeyRuleBinds, isAdmittedIntegration,
        ///      updateAdmissionMapIntegration.
bool strongStepKeyAdmits(Memory& mb, int64_t pk, NameId scopeId) {
            if (!mb.strongStepBlock) return true;
            assert(scopeId != 0 && "strongStepKeyAdmits: the admission scope is registered");
            if (gl::ScopeSyntax::atOrBelowInductionScope(mb.nameMap, scopeId)) return true;
            return admittingKeyConnected(mb, pk);
        }

/// @brief Whether a route-3 key outside the step blocks is connected to the
        ///        goal of an instruction filed under it.
        ///
        /// @details
        /// The step-key game played on the goal's own variables
        /// (D-593): a step block connects its keys
        /// through `rec`, the induction variable and the size markers (D-583),
        /// any other block through the head variables of the goal. Arguments
        /// lose their `u_` prefix, and the labels `marker`, `marker1`,
        /// `marker2`, every `pi_` name and the anchor's arguments
        /// (`ScopeSyntax::anchorArgumentSpans`, the constants every theorem of
        /// the batch shares) take no part. The goal's remaining arguments are
        /// its head variables, each read as its representative in the classes
        /// of @p scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`),
        /// as a key filed there names it; a head variable whose representative
        /// is an anchor argument is a constant there and drops out. A goal
        /// without head variables is exempt: every key of it is connected.
        /// Otherwise one of the key's remaining arguments must be a head
        /// variable or a connected value of the block: a value an earlier
        /// admission wrote into an instruction through a connected key
        /// (`LbMemory::sizeMarkers`). Names compare as written, as in D-583.
        /// `(ordered[u_1,u_4,marker])` for the goal
        /// `(hasPrimeFactorization[1,3,4,5,2,6,7,9])` under
        /// `(AnchorFTA[1,2,3,4,5,6,7,8])` names only anchor arguments and is
        /// not connected; a key naming `u_9` is. A key also connects when an
        /// anchor argument that the goal holds k > 1 times appears in the key
        /// exactly k times: the key repeats the goal's own constant shape, as
        /// `(interval[u_1,u_4,u_2,u_2,marker])` does for
        /// `(sequence[1,4,2,2,10])`, whose witness is the interval [0,0].
        ///
        /// @param mb    The block (its anchor chain, classes and connected
        ///              values).
        /// @param key   The key text: `u_`-prefixed arguments and a marker, in
        ///              the canonical form of @p scope, on caller-owned
        ///              storage.
        /// @param goal  The instruction's marked goal, on caller-owned storage.
        /// @param scope The key's scope (registered, asserted).
        /// @return `true` iff @p goal has no head variable, an argument of
        ///         @p key is a head variable of @p goal or a connected value,
        ///         or @p key repeats an anchor argument exactly as often as
        ///         @p goal does, more than once.
        /// @invariant Allocates and mints nothing.
        /// @see admittingKeyConnectedToGoal, recordSizeMarker,
        ///      IntegrationProcessor::prepareIntegrationCore2.
bool goalKeyConnected(Memory& mb, StrSpan key, StrSpan goal, NameId scope) {
            assert(scope != 0 && "goalKeyConnected: the key's scope is registered");
            StrSpan anchors[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
                anchors, ExecutionParameters::MAX_ARITY);
            const auto anchorArgument = [&](StrSpan name) {
                for (int32_t k = 0; k < anchorN; ++k)
                    if (equalSpans(anchors[k], name)) return true;
                return false;
            };
            // The argument without its `u_` prefix; empty for a label or an
            // anchor argument, which take no part.
            const auto bareVariable = [&](StrSpan argument) -> StrSpan {
                argument = stripUPrefixSpan(argument);
                if (isAdmissionLabelOrPlaceholder(argument)) return StrSpan();
                return anchorArgument(argument) ? StrSpan() : argument;
            };
            StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
            const int32_t goalN = getArgsSpans(goal, goalArgs, ExecutionParameters::MAX_ARITY);
            StrSpan heads[ExecutionParameters::MAX_ARITY];
            int32_t headN = 0;
            for (int32_t g = 0; g < goalN; ++g) {
                const StrSpan head = bareVariable(goalArgs[g]);
                if (head.empty()) continue;
                // A key filed at the scope names the head variable's
                // representative there; one that is an anchor argument is a
                // constant at the scope.
                const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, head, scope);
                if (!anchorArgument(representative)) heads[headN++] = representative;
            }
            if (headN == 0) return true;
            StrSpan keyArgs[ExecutionParameters::MAX_ARITY];
            const int32_t keyN = getArgsSpans(key, keyArgs, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < keyN; ++a) {
                const StrSpan name = bareVariable(keyArgs[a]);
                if (name.empty()) continue;
                for (int32_t h = 0; h < headN; ++h)
                    if (equalSpans(heads[h], name)) return true;
                const int32_t valueId = mb.valueInterner.lookup(name);
                if (valueId != 0 && mb.lbMemory.sizeMarkers.lookup(valueId) != 0) return true;
            }
            // An anchor argument the goal repeats, held by the key exactly as
            // often: the key repeats the goal's own constant shape.
            const auto occurrences = [](const StrSpan* args, int32_t n, StrSpan name) {
                int32_t count = 0;
                for (int32_t i = 0; i < n; ++i) {
                    StrSpan argument = args[i];
                    if (startsWithSpan(argument, "u_", 2)) argument = StrSpan(argument.ptr + 2, argument.len - 2);
                    if (equalSpans(argument, name)) ++count;
                }
                return count;
            };
            for (int32_t k = 0; k < anchorN; ++k) {
                const int32_t inGoal = occurrences(goalArgs, goalN, anchors[k]);
                if (inGoal > 1 && occurrences(keyArgs, keyN, anchors[k]) == inGoal) return true;
            }
            return false;
        }

/// @brief Whether the key a route-3 commit or a statement fill admits a
        ///        value through, outside the step blocks, is connected to the
        ///        accepting instruction's goal.
        ///
        /// @details
        /// Such a value becomes a connected value of the block, so the
        /// instruction's continuation keys that hold it are filed
        /// (D-593). The key's text is read from its
        /// template and checked with @ref goalKeyConnected at the key's own
        /// scope; a key that equivalence classes re-keyed was not checked at
        /// its filing and is checked here as written.
        ///
        /// @param mb   The block, neither a weak nor a strong step block
        ///             (asserted; single-threaded seam).
        /// @param pk   The admitting key: an `admissionMapIntegration` key, its
        ///             template minted.
        /// @param goal The accepting instruction's marked goal, on caller-owned
        ///             storage.
        /// @return `true` iff the key's text is connected to @p goal.
        /// @invariant Mints nothing.
        /// @see goalKeyConnected, recordSizeMarker, isAdmittedIntegration,
        ///      updateAdmissionMapIntegration.
bool admittingKeyConnectedToGoal(Memory& mb, int64_t pk, StrSpan goal) {
            assert(!mb.weakStepBlock && !mb.strongStepBlock
                && "admittingKeyConnectedToGoal: a step block connects its keys to the induction");
            // The template's view stays valid: the check mints nothing. The key
            // text is canonical at the key's own scope.
            const StatementKey key = Codec<StatementKey>::decode(pk);
            return goalKeyConnected(mb, mb.templateInterner.decodeView(key.orig), goal, key.validity);
        }

/// @brief Whether, in a weak step block, an integration instruction refuses
        ///        a source that shares no input variable with its goal.
        ///
        /// @details
        /// The induction connects a step block's keys through `rec`, the
        /// induction variable and the size markers (D-583); this check
        /// connects an instruction to the source that feeds it through the
        /// goal's own variables (D-783). The
        /// base variables of @p goal are the names it holds at an input slot
        /// of one of its leaves: the configured input arguments of the leaf's
        /// predicate, or every argument but the configured outputs when the
        /// predicate lists no inputs, all arguments when it has no
        /// configuration. A name bound inside the expression, a label
        /// (`marker`, `marker1`, `marker2`, `pi_` names), an anchor argument
        /// (`ScopeSyntax::anchorArgumentSpans`) and the two induction roles of
        /// the instruction's premise level (`inductionRolesOf`: `rec` and the
        /// induction variable, or their twin counterparts) take no part. Each
        /// name is read as its representative in the classes of @p scope
        /// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`); a
        /// representative that is an anchor argument or a role drops out too.
        /// When the goal has a base variable, the instruction accepts
        /// @p source only when the source holds one of the base variables, by
        /// the same reading, at an input slot of one of its own leaves:
        /// `c^rec` (`power` of c and `rec`) feeds the goal `cⁿ` through c, the
        /// premise `aⁿ` feeds the hypothesis demand `a^rec` through a, and a
        /// sequence that holds neither feeds neither. A goal without a base
        /// variable connects through the names it holds, with the same
        /// exclusions and reading, at the configured output slots of its
        /// leaves: `powSeq[…,marker,n,P]` asks which base produced P, holds
        /// the marker and the induction variable at its inputs and P at its
        /// output, and only a source that holds P, at any slot of one of its
        /// leaves, feeds it; the interval of another sequence does not. A
        /// slot that is neither input nor output connects nothing (`fold`'s
        /// sequence in `fold[…,f,i0,rec,marker]`, a forward computation whose
        /// accumulator may come from a related sequence), and a goal that
        /// holds no connecting name refuses nothing.
        ///
        /// @param mb           A weak step block (asserted) with its recursion
        ///                     hypothesis.
        /// @param goal         The instruction's original integration goal
        ///                     (its marked goal for a root,
        ///                     D-777), on
        ///                     caller-owned storage; never empty (asserted:
        ///                     only a park carries an empty goal).
        /// @param source       The expression whose disintegration or deposit
        ///                     brings the value (the arriving expression), on
        ///                     caller-owned storage.
        /// @param scope        The scope whose classes read the names
        ///                     (registered, asserted).
        /// @param premiseLevel The instruction's premise level, 0 when
        ///                     unbound; selects the induction roles.
        /// @return `true` iff @p goal holds a connecting name and @p source
        ///         holds none of them where the connection requires: at an
        ///         input slot for base variables, at any slot for the output
        ///         names of a goal without a base variable.
        /// @invariant Allocates and mints nothing.
        /// @see goalKeyConnected, stepKeyConnected, isAdmittedIntegration,
        ///      updateAdmissionMapIntegration, integrationDemandOpen.
bool sharedInputRefuses(Memory& mb, StrSpan goal, StrSpan source, NameId scope,
            int32_t premiseLevel) {
            assert(mb.weakStepBlock && "sharedInputRefuses: only a weak step block connects through shared inputs");
            assert(scope != 0 && "sharedInputRefuses: the scope is registered");
            assert(goal.len > 0 && "sharedInputRefuses: an instruction serves a non-empty original goal");
            StrSpan anchors[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
                anchors, ExecutionParameters::MAX_ARITY);
            const InductionRoles roles = inductionRolesOf(mb, premiseLevel);
            constexpr int32_t kMaxCachedGoalNames = 64;
            StrSpan goalNames[kMaxCachedGoalNames];
            int32_t goalNameN = 0;
            bool goalOverflow = false;
            collectConnectingNames(mb, anchors, anchorN, roles, goal, scope, ConnectingSlots::Input,
                goalNames, kMaxCachedGoalNames, goalNameN, goalOverflow);
            if (goalNameN > 0) {
                return !anyConnectingName(mb, anchors, anchorN, roles, source, scope, ConnectingSlots::Input,
                    [&](StrSpan held) {
                        for (int32_t g = 0; g < goalNameN; ++g)
                            if (equalSpans(goalNames[g], held)) return true;
                        return goalOverflow && anyConnectingName(mb, anchors, anchorN, roles, goal, scope,
                            ConnectingSlots::Input, [&](StrSpan base) { return equalSpans(base, held); });
                    });
            }
            // A goal without a base variable connects through the names at its
            // output slots, held by the source anywhere; a goal without any
            // connecting name refuses nothing.
            collectConnectingNames(mb, anchors, anchorN, roles, goal, scope, ConnectingSlots::Output,
                goalNames, kMaxCachedGoalNames, goalNameN, goalOverflow);
            if (goalNameN == 0) return false;
            return !anyConnectingName(mb, anchors, anchorN, roles, source, scope, ConnectingSlots::All,
                [&](StrSpan held) {
                    for (int32_t g = 0; g < goalNameN; ++g)
                        if (equalSpans(goalNames[g], held)) return true;
                    return goalOverflow && anyConnectingName(mb, anchors, anchorN, roles, goal, scope,
                        ConnectingSlots::Output, [&](StrSpan name) { return equalSpans(name, held); });
                });
        }

private:
enum class ConnectingSlots : uint8_t { Input, Output, All };

/// @brief Test whether any interface name in @p text under @p slots appears in @p anchors.
/// @details Resolves interface names against the canonical representatives at @p scope
/// using scratch memory and invokes @p visit for matching names without allocation.
/// @tparam Visit Callable receiving a `StrSpan` representative and returning `bool`.
/// @param mb Owning memory block.
/// @param anchors Anchor name array from the goal or source.
/// @param anchorN Number of entries in @p anchors.
/// @param roles Induction role table for the instruction.
/// @param text Expression text whose arguments are inspected.
/// @param scope Scope identifier for canonical class lookup.
/// @param slots Selector for input, output, or all induction slots.
/// @param visit Predicate invoked on each candidate representative.
/// @return True when @p visit returns true for at least one slot argument.
template <class Visit>
bool anyConnectingName(Memory& mb, const StrSpan* anchors, int32_t anchorN,
            const InductionRoles& roles, StrSpan text, NameId scope,
            ConnectingSlots slots, Visit&& visit) {
            const auto connectsNothing = [&](StrSpan name) {
                if (name.empty() || isAdmissionLabelOrPlaceholder(name)) return true;
                if (equalSpans(name, roles.rec) || equalSpans(name, roles.variable)) return true;
                for (int32_t k = 0; k < anchorN; ++k)
                    if (equalSpans(anchors[k], name)) return true;
                return false;
            };
            const auto nameDelimiter = [](char c) {
                return c == '(' || c == ')' || c == '!' || c == '&' || c == '|' || c == '[' || c == ']' || c == ',';
            };
            const auto argumentListEnd = [](StrSpan txt, int32_t open) {
                int32_t close = open + 1;
                while (close < txt.len && txt.ptr[close] != ']') ++close;
                assert(close < txt.len && "sharedInputRefuses: every argument list closes");
                return close;
            };
            const auto boundIn = [&](StrSpan txt, StrSpan name) {
                for (int32_t i = 1; i < txt.len; ++i) {
                    if (txt.ptr[i] != '[' || txt.ptr[i - 1] != '>') continue;
                    const int32_t close = argumentListEnd(txt, i);
                    StrSpan bound[ExecutionParameters::MAX_ARITY];
                    const int32_t boundN = getArgsSpans(StrSpan(txt.ptr + i - 1, close - i + 2), bound,
                        ExecutionParameters::MAX_ARITY);
                    for (int32_t b = 0; b < boundN; ++b)
                        if (equalSpans(bound[b], name)) return true;
                    i = close;
                }
                return false;
            };
            const bool hasBinder = findSpanFrom(text, StrSpan(">[", 2), 0) >= 0;
            for (int32_t i = 0; i < text.len; ++i) {
                if (text.ptr[i] != '[') continue;
                int32_t start = i;
                while (start > 0 && !nameDelimiter(text.ptr[start - 1])) --start;
                const int32_t close = argumentListEnd(text, i);
                const StrSpan name(text.ptr + start, i - start);
                const StrSpan leaf(text.ptr + start, close - start + 1);
                i = close;
                // A binder list holds no input.
                if (equalSpans(name, StrSpan(">", 1))) continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(leaf, args, ExecutionParameters::MAX_ARITY);
                const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(name);
                const auto inputSlot = [&](int32_t position) {
                    if (cfg == nullptr) return true;
                    if (!cfg->inputIndices.empty()) {
                        for (const int32_t idx : cfg->inputIndices)
                            if (idx == position) return true;
                        return false;
                    }
                    for (const int32_t idx : cfg->outputIndices)
                        if (idx == position) return false;
                    return true;
                };
                const auto outputSlot = [&](int32_t position) {
                    return cfg != nullptr && std::find(cfg->outputIndices.begin(), cfg->outputIndices.end(),
                        position) != cfg->outputIndices.end();
                };
                for (int32_t a = 0; a < argN; ++a) {
                    if ((slots == ConnectingSlots::Input && !inputSlot(a))
                        || (slots == ConnectingSlots::Output && !outputSlot(a)))
                        continue;
                    if (connectsNothing(args[a]) || (hasBinder && boundIn(text, args[a]))) continue;
                    const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, args[a], scope);
                    if (connectsNothing(representative)) continue;
                    if (visit(representative)) return true;
                }
            }
            return false;
        }

/// @brief Collect distinct interface names in @p text under @p slots up to @p cap.
/// @details Resolves connecting arguments against canonical representatives at @p scope
/// into caller-owned @p out and sets @p overflow if more than @p cap unique names exist.
/// @param mb Owning memory block.
/// @param anchors Anchor name array from the goal or source.
/// @param anchorN Number of entries in @p anchors.
/// @param roles Induction role table for the instruction.
/// @param text Expression text whose arguments are inspected.
/// @param scope Scope identifier for canonical class lookup.
/// @param slots Selector for input, output, or all induction slots.
/// @param out Caller-owned output buffer receiving unique representative spans.
/// @param cap Maximum capacity of @p out.
/// @param outN Output count written into @p out.
/// @param overflow Set to true when distinct names exceed @p cap.
/// @return Nothing.
void collectConnectingNames(Memory& mb, const StrSpan* anchors, int32_t anchorN,
            const InductionRoles& roles, StrSpan text, NameId scope,
            ConnectingSlots slots, StrSpan* out, int32_t cap, int32_t& outN, bool& overflow) {
            outN = 0;
            overflow = false;
            anyConnectingName(mb, anchors, anchorN, roles, text, scope, slots, [&](StrSpan rep) {
                for (int32_t g = 0; g < outN; ++g)
                    if (equalSpans(out[g], rep)) return false;
                if (outN < cap) {
                    out[outN++] = rep;
                } else {
                    overflow = true;
                }
                return false;
            });
        }

public:

/// @brief The entity of an integration instruction whose existence binds the
        ///        open witness of one of its admission keys, or -1
        ///        (D-880).
        ///
        /// @details
        /// A filed copy of an instruction holds its key's open witness as
        /// `marker`; the existence that binds it lists the key among its
        /// elements, directly or inside the `and` entities below its elements.
        /// The first such existence in table order is the witness's place in
        /// the instruction's definition tree. A key whose witness no
        /// existence of the instruction binds (the output of the marked goal
        /// itself) has no place.
        ///
        /// @param wi      The filed instruction copy (the key's witness read as
        ///                `marker`).
        /// @param keyText The key text in the copy's `u_` form.
        /// @return The entity index, or -1 when no existence binds the witness.
        /// @invariant Allocates and mints nothing; the walk is bounded by the
        ///            entity count (asserted at most `MAX_INSTRUCTION_ENTITIES`).
        /// @see hypothesisCatchRefuses, forEachCatchGateRule,
        ///      integrationEnclosingFill.
int32_t catchExistenceEntity(WorkInstruction& wi, StrSpan keyText) const {
            const int32_t entityN = wi.entityCount();
            assert(entityN <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
                && "catchExistenceEntity: entity count exceeds the walk table");
            for (int32_t e = 0; e < entityN; ++e)
                if (equalSpans(wi.category(e), StrSpan("existence", 9))
                        && instructionEntityNames(wi, e, keyText))
                    return e;
            return -1;
        }

/// @brief The fixed arguments of a catcher's admission key, each without its
        ///        `u_` spelling (D-880).
        ///
        /// @details
        /// A filed integration key spells a bound value as `u_<name>`, the
        /// admitted value as `marker` and a wildcard's other open argument as
        /// `pi_`; the fixed arguments are the `u_` arguments, written to
        /// @p out in key order as spans into @p keyText with the prefix
        /// sliced off. The value gate of `hypothesisCatchRefuses` and the
        /// forced-witness test of `hypothesisCatchApplies` read the key
        /// through this one notion.
        ///
        /// @param keyText The key text in the copy's `u_` form (a compact
        ///                expression, asserted).
        /// @param out     Caller array receiving the fixed argument names.
        /// @param cap     Capacity of @p out; a key with more arguments
        ///                asserts.
        /// @return The number of fixed arguments written.
        /// @invariant Pure: allocates and mints nothing; the spans alias
        ///            @p keyText and share its lifetime.
        /// @see hypothesisCatchApplies, hypothesisCatchRefuses.
static int32_t catchKeyFixedArguments(StrSpan keyText, StrSpan* out, int32_t cap) {
            assert(keyText.len >= 2 && keyText[0] == '(' && keyText[1] != '>'
                && "catchKeyFixedArguments: an admission key is a compact expression");
            const int32_t argN = getArgsSpans(keyText, out, cap);
            int32_t fixedN = 0;
            for (int32_t k = 0; k < argN; ++k)
                if (startsWithSpan(out[k], "u_", 2)) out[fixedN++] = StrSpan(out[k].ptr + 2, out[k].len - 2);
            return fixedN;
        }

/// @brief Whether the catch gate of an induction step block applies to one
        ///        admission (D-880, D-879,
        ///        D-890).
        ///
        /// @details
        /// The cheap conditions, tested before an instruction is read: a weak
        /// step block, a scope at or below an `_if_` scope of the induction
        /// hypothesis, and an arriving existence in compact form whose
        /// interface holds a forced (`force_`) witness that is not a fixed
        /// argument of the catcher's key (`catchKeyFixedArguments`, compared
        /// by name). A key that fixes every forced witness of the interface
        /// asks for a value at given arguments and catches nothing, so the
        /// admission proceeds as for an interface without a forced witness.
        /// Every instruction is gated, whichever goal it serves (D-879).
        ///
        /// @param mb       The owning block.
        /// @param scopeId  The admission scope (registered).
        /// @param keyText  The catcher's key text in the copy's `u_` form.
        /// @param goal     The instruction's original integration goal (non-empty).
        /// @param arriving The existence whose witness the key would admit.
        /// @return `true` iff all conditions hold.
        /// @invariant Non-minting probes only.
        /// @see hypothesisCatchRefuses, catchKeyFixedArguments.
bool hypothesisCatchApplies(Memory& mb, NameId scopeId, StrSpan keyText, StrSpan goal,
            StrSpan arriving) {
            assert(scopeId != 0 && "hypothesisCatchApplies: the scope is registered");
            assert(!goal.empty() && "hypothesisCatchApplies: an admission key's instruction serves a non-empty goal");
            if (!mb.weakStepBlock) return false;
            if (!gl::ScopeSyntax::atOrBelowIfScope(mb.nameMap, scopeId)) return false;
            // A compact existence `(name[...])`: its argument list is its
            // interface.
            if (arriving.len < 2 || arriving[0] != '(' || arriving[1] == '>') return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(arriving, args, ExecutionParameters::MAX_ARITY);
            StrSpan fixed[ExecutionParameters::MAX_ARITY];
            const int32_t fixedN = catchKeyFixedArguments(keyText, fixed, ExecutionParameters::MAX_ARITY);
            // A forced witness the key fixes is asked for, not caught.
            bool forced = false;
            for (int32_t a = 0; a < argN && !forced; ++a) {
                if (classifyWitnessName(args[a], false).kind != WitnessNameKind::Forced) continue;
                bool keyFixes = false;
                for (int32_t f = 0; f < fixedN && !keyFixes; ++f) keyFixes = equalSpans(args[a], fixed[f]);
                forced = !keyFixes;
            }
            return forced;
        }

/// @brief Whether a forced witness of the induction hypothesis sits at the
        ///        place of a catcher's open witness, length aside
        ///        (D-880).
        ///
        /// @details
        /// The role gate ("no role swap"): every element of the existence that
        /// binds the catcher's open witness, with @p forced in the witness's
        /// place, the instruction's fixed arguments as they stand and the
        /// induction variable replaced by `rec` (the roles of the instruction's
        /// premise level, `inductionRolesOf`), is known at @p scopeId or above
        /// up to the scope's classes. The instruction's other open witnesses
        /// (`pi_` names) are free, each taking one value across the elements:
        /// the elements are matched in order and every filling row's values
        /// are carried into the next element.
        ///
        /// @param mb           The owning block.
        /// @param wi           The filed instruction copy.
        /// @param entity       The binding existence (`catchExistenceEntity`).
        /// @param forced       The forced witness to test.
        /// @param scopeId      The admission scope.
        /// @param premiseLevel The instruction's premise level.
        /// @return `true` iff every element holds for @p forced at rec.
        /// @invariant Mints no proof rows, `NameMap`, or `ValueInterner` entries;
        ///            may update derived canonical index projections in
        ///            `mb.templateInterner` via `statementKnownAtOrAbove`; scratch only.
        /// @see hypothesisCatchRefuses,
        ///      EquivalenceQueries::collectOpenElementRows.
bool catchRoleMatches(Memory& mb, WorkInstruction& wi, int32_t entity, StrSpan forced,
            NameId scopeId, int32_t premiseLevel) {
            assert(entity >= 0 && entity < wi.entityCount()
                && "catchRoleMatches: the binding existence lies in the table");
            const int32_t elementN = wi.elemCount(entity);
            assert(elementN > 0 && elementN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "catchRoleMatches: an existence lists its elements");
            ScratchArena& strings = workerStringScratch();
            ScratchArena& gen = workerGenScratch();
            ScratchScope frame(strings);
            ScratchScope genFrame(gen);
            const InductionRoles roles = inductionRolesOf(mb, premiseLevel);
            const StrSpan marker("marker", 6);
            // The probes: each element with the forced witness in the open
            // witness's place, the fixed arguments without their `u_`
            // spelling and the induction variable read as rec.
            StrSpan probes[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            for (int32_t j = 0; j < elementN; ++j) {
                const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(strings, wi.elemAt(entity, j));
                const StrReplacement pairs[2] = { { marker, forced }, { roles.variable, roles.rec } };
                probes[j] = StrSpan(replaceKeysScratch(strings, StrSpan(clean), pairs, 2));
            }
            // Whether a probe still holds an open witness.
            const auto open = [&](StrSpan text) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < argN; ++a)
                    if (equalSpans(args[a], marker) || startsWithSpan(args[a], "pi_", 3)) return true;
                return false;
            };
            // Check all initially closed probes first so a failing ground element
            // rejects before enumerating rows for open elements.
            int32_t openIdx[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t openN = 0;
            for (int32_t j = 0; j < elementN; ++j) {
                if (!open(probes[j])) {
                    if (!equivalenceQueries.elementKnownAtOrAbove(probes[j], scopeId, mb)) return false;
                } else {
                    openIdx[openN++] = j;
                }
            }
            if (openN == 0) return true;
            return equivalenceQueries.matchOpenElementChain(mb, scopeId, probes, openIdx, openN, open,
                [&](StrSpan probe) { return equivalenceQueries.elementKnownAtOrAbove(probe, scopeId, mb); },
                /*assertPositiveBinding=*/true, gen, strings);
        }

/// @brief Visit the gate rules of the value elements of a catcher's open
        ///        witness (D-880).
        ///
        /// @details
        /// From the binding existence through `and` entities, an implication
        /// with exactly one premise naming the open witness (`marker`) whose
        /// head does not name it is a candidate; its head is flattened one
        /// level, an existence through each of its compiled flat integration
        /// records (`IntegrationRuleKind::Flat`, owner tokens filled with the
        /// head's arguments, bound placeholders renamed `pi_gate_<n>`), an
        /// atomic head as itself. A variant is a value element when one of its
        /// atoms holds a variable of the premise naming the witness at an
        /// index its configuration lists as output and as uniquely definable.
        /// Its gate rule is the variant's atoms after the implication's other
        /// premises, at most `MAX_ADMISSION_KEY_ELEMENTS` of them (the storage
        /// cap of a rule, asserted), every variable of the
        /// witness premise among them, implying the witness premise with
        /// `marker` in the witness's place: the rule shoots the index and the
        /// value an element of the witness must have. The visit order is the
        /// walk order, so the identities are a pure function of the
        /// instruction.
        ///
        /// @tparam Sink Callable `void(int32_t valueElement, const StrSpan* key,
        ///              int32_t keyN, StrSpan markedArg, StrSpan identity)`:
        ///              @p key holds the atoms and the witness premise last,
        ///              ready for `HashRuleInstaller::installGoalDemandVariant`.
        /// @param mb      The owning block.
        /// @param wi      The filed instruction copy.
        /// @param entity  The binding existence.
        /// @param strings String scratch receiving every visited text (held by
        ///                the caller's scope).
        /// @param sink    The visitor.
        /// @return The number of value elements (implications with at least
        ///         one visited variant).
        /// @invariant Mints into no interner; scratch only.
        /// @see hypothesisCatchRefuses, IntegrationProcessor::prepareIntegrationCore2.
template <class Sink>
int32_t forEachCatchGateRule(Memory& mb, WorkInstruction& wi, int32_t entity,
            ScratchArena& strings, Sink&& sink) {
            (void)mb;
            const int32_t entityN = wi.entityCount();
            assert(entity >= 0 && entity < entityN && entityN <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
                && "forEachCatchGateRule: the binding existence lies in the table");
            const StrSpan marker("marker", 6);
            // The implications over the witness's elements, through the and
            // entities below the existence, in walk order.
            int32_t implications[ExecutionParameters::MAX_INSTRUCTION_ENTITIES];
            int32_t implicationN = 0;
            bool walked[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
            walkInstructionAndSubtree<false, true, false>(wi, entity, walked, 0, StrSpan(), StrSpan(),
                [&](StrSpan element) {
                    const int32_t implication = findInstructionEntity(wi, StrSpan("implication", 11), element);
                    if (implication >= 0 && !walked[implication]) {
                        walked[implication] = true;
                        implications[implicationN++] = implication;
                    }
                    return false;
                });

            int32_t valueElements = 0;
            for (int32_t q = 0; q < implicationN; ++q) {
                const int32_t implication = implications[q];
                const int32_t elemN = wi.elemCount(implication);
                assert(elemN >= 2 && "forEachCatchGateRule: an implication holds premises and a head");
                const StrSpan head = wi.elemAt(implication, elemN - 1);
                if (AdmissionPolicy::elementContainsArg(head, marker)) continue;
                int32_t witnessPremise = -1;
                int32_t witnessPremiseN = 0;
                for (int32_t p = 0; p + 1 < elemN; ++p) {
                    if (!AdmissionPolicy::elementContainsArg(wi.elemAt(implication, p), marker)) continue;
                    witnessPremise = p;
                    ++witnessPremiseN;
                }
                if (witnessPremiseN != 1) continue;
                const StrSpan premise = wi.elemAt(implication, witnessPremise);
                // The witness premise's variables: its arguments other than
                // the witness and the fixed arguments.
                StrSpan premiseArgs[ExecutionParameters::MAX_ARITY];
                const int32_t premiseArgN = getArgsSpans(premise, premiseArgs, ExecutionParameters::MAX_ARITY);
                StrSpan variables[ExecutionParameters::MAX_ARITY];
                int32_t variableN = 0;
                for (int32_t a = 0; a < premiseArgN; ++a) {
                    if (equalSpans(premiseArgs[a], marker) || startsWithSpan(premiseArgs[a], "u_", 2)) continue;
                    bool seen = false;
                    for (int32_t v = 0; v < variableN && !seen; ++v) seen = equalSpans(variables[v], premiseArgs[a]);
                    if (!seen) variables[variableN++] = premiseArgs[a];
                }
                if (variableN == 0) continue;
                bool visited = false;
                // One variant's gate rule, when it is a value element.
                const auto visitVariant = [&](const StrSpan* atoms, int32_t atomN) {
                    const int32_t keyN = (elemN - 2) + atomN;
                    assert(keyN >= 1 && keyN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "forEachCatchGateRule: a gate rule holds at most the storage cap of a rule");
                    bool value = false;
                    for (int32_t x = 0; x < atomN && !value; ++x) {
                        const StaticCoreConfig* config =
                            this->definitions.staticImage().coreConfig(extractExpressionUniversalSpan(atoms[x]));
                        if (config == nullptr) continue;
                        StrSpan atomArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t atomArgN = getArgsSpans(atoms[x], atomArgs, ExecutionParameters::MAX_ARITY);
                        for (const int32_t index : config->outputIndices) {
                            assert(index >= 0 && index < atomArgN
                                && "forEachCatchGateRule: a configured output lies within the atom");
                            if (!AdmissionPolicy::isUniquelyDefinableSlot(*config, index)) continue;
                            for (int32_t v = 0; v < variableN && !value; ++v)
                                value = equalSpans(atomArgs[index], variables[v]);
                        }
                    }
                    if (!value) return;
                    StrSpan key[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
                    int32_t n = 0;
                    for (int32_t p = 0; p + 1 < elemN; ++p)
                        if (p != witnessPremise) key[n++] = wi.elemAt(implication, p);
                    for (int32_t x = 0; x < atomN; ++x) key[n++] = atoms[x];
                    for (int32_t v = 0; v < variableN; ++v) {
                        bool held = false;
                        for (int32_t k = 0; k < n && !held; ++k) held = AdmissionPolicy::elementContainsArg(key[k], variables[v]);
                        if (!held) return;
                    }
                    ScratchScope identityFrame(strings);
                    const ScratchString identity =
                        gl::ImplicationBuilder::reconstructImplicationFullBindScratch(strings, key, n, premise);
                    key[n] = premise;
                    sink(valueElements, static_cast<const StrSpan*>(key), n + 1, marker, StrSpan(identity));
                    visited = true;
                };
                const StrSpan headCore = extractExpressionUniversalSpan(head);
                const StaticLogicalEntity* entityDef = this->definitions.staticImage().compiledEntity(headCore);
                if (entityDef == nullptr || entityDef->category == EntityCategory::Atomic) {
                    visitVariant(&head, 1);
                } else if (entityDef->category == EntityCategory::Existence) {
                    for (const StaticIntegrationImpl& record : entityDef->integrationImplications) {
                        if (record.kind != IntegrationRuleKind::Flat) continue;
                        ScratchScope variantFrame(strings);
                        // The owner tokens u_1..u_k filled with the head's
                        // arguments.
                        StrSpan owners[ExecutionParameters::MAX_ARITY];
                        const int32_t ownerN = getArgsSpans(head, owners, ExecutionParameters::MAX_ARITY);
                        char ownerNames[ExecutionParameters::MAX_ARITY][16];
                        StrReplacement fill[ExecutionParameters::MAX_ARITY];
                        for (int32_t i = 0; i < ownerN; ++i) {
                            const int len = std::snprintf(ownerNames[i], sizeof(ownerNames[i]), "u_%d", i + 1);
                            assert(len > 0 && len < static_cast<int>(sizeof(ownerNames[i])));
                            fill[i] = StrReplacement{ StrSpan(ownerNames[i], len), owners[i] };
                        }
                        StrSpan tokens[ExecutionParameters::MAX_ARITY];
                        const int32_t tokenN = getArgsSpans(record.compact, tokens, ExecutionParameters::MAX_ARITY);
                        for (int32_t t = 0; t < tokenN; ++t) {
                            bool owned = false;
                            for (int32_t i = 0; i < ownerN && !owned; ++i) owned = equalSpans(tokens[t], fill[i].key);
                            assert(owned && "forEachCatchGateRule: a flat record names only owner tokens");
                            (void)owned;
                        }
                        const ScratchString filled = replaceKeysScratch(strings, record.compact, fill, ownerN);
                        // The record's rule: formals by the filled arguments,
                        // bound placeholders by fresh gate names.
                        const StaticLogicalEntity* rule =
                            this->definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(filled)));
                        assert(rule != nullptr && rule->category == EntityCategory::Implication && rule->elements.size() >= 2
                            && "forEachCatchGateRule: a flat record names an implication entity");
                        StrSpan formals[ExecutionParameters::MAX_ARITY];
                        const int32_t formalN = getArgsSpans(rule->signature, formals, ExecutionParameters::MAX_ARITY);
                        StrSpan actuals[ExecutionParameters::MAX_ARITY];
                        const int32_t actualN = getArgsSpans(StrSpan(filled), actuals, ExecutionParameters::MAX_ARITY);
                        assert(formalN == actualN && "forEachCatchGateRule: a flat record's arity is its rule's");
                        (void)actualN;
                        constexpr int32_t kPairCap = ExecutionParameters::MAX_ARITY + ExecutionParameters::MAX_INSTRUCTION_ELEMENTS;
                        StrReplacement pairs[kPairCap];
                        char freshNames[kPairCap][24];
                        int32_t pairN = 0;
                        int32_t freshN = 0;
                        for (int32_t i = 0; i < formalN; ++i) pairs[pairN++] = StrReplacement{ formals[i], actuals[i] };
                        for (const StrSpan element : rule->elements) {
                            StrSpan elementArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t elementArgN = getArgsSpans(element, elementArgs, ExecutionParameters::MAX_ARITY);
                            for (int32_t a = 0; a < elementArgN; ++a) {
                                bool known = false;
                                for (int32_t p = 0; p < pairN && !known; ++p) known = equalSpans(pairs[p].key, elementArgs[a]);
                                if (known) continue;
                                assert(pairN < kPairCap && "forEachCatchGateRule: bound placeholders exceed the cap");
                                const int len = std::snprintf(freshNames[freshN], sizeof(freshNames[freshN]), "pi_gate_%d", freshN + 1);
                                assert(len > 0 && len < static_cast<int>(sizeof(freshNames[freshN])));
                                pairs[pairN++] = StrReplacement{ elementArgs[a], StrSpan(freshNames[freshN], len) };
                                ++freshN;
                            }
                        }
                        const int32_t atomN = rule->elements.size() - 1;
                        assert(atomN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                            && "forEachCatchGateRule: a flat record holds at most the storage cap of a rule");
                        StrSpan atoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                        for (int32_t e = 0; e < atomN; ++e)
                            atoms[e] = StrSpan(replaceKeysScratch(strings,
                                rule->elements[e], pairs, pairN));
                        visitVariant(atoms, atomN);
                    }
                }
                if (visited) ++valueElements;
            }
            return valueElements;
        }

/// @brief Whether the catch gate of an induction step block refuses an
        ///        arriving existence for one instruction
        ///        (D-880).
        ///
        /// @details
        /// Applies only as `hypothesisCatchApplies` says for @p keyText: an
        /// arriving interface whose every forced witness is a fixed argument
        /// of the key is not gated. The instruction's key
        /// witness must have a place (`catchExistenceEntity`); a key without one
        /// is not gated. Gate 1: one forced witness of the arriving interface
        /// passes `catchRoleMatches`, else the existence is refused. Gate 2:
        /// every value element of the witness (`forEachCatchGateRule`) needs a
        /// permission of one of its gate rules at @p scopeId or above (a fired
        /// gate rule, `LbMemory::catchPermissions`) whose shot values all occur
        /// among the arriving interface arguments, up to the scope's classes,
        /// every other argument being the role-matched witness or a fixed
        /// argument of the key (`catchKeyFixedArguments`); without a value
        /// element gate 1 alone decides.
        /// A refused existence parks as any refused route-3 source does, and a
        /// new permission wakes it (`drainCatchPermissions`).
        ///
        /// @param mb       The owning block.
        /// @param scopeId  The admission scope.
        /// @param keyText  The key text in the copy's `u_` form.
        /// @param wi       The filed instruction copy.
        /// @param arriving The existence whose witness the key would admit.
        /// @return `true` iff the gate applies and refuses.
        /// @invariant A pure function of the arriving text, the instruction
        ///            and the block's known rows and permissions: the probe and
        ///            the commit of one admission agree; mints no proof rows,
        ///            `NameMap`, or `ValueInterner` entries (role checks may
        ///            update derived canonical statement projections in
        ///            `mb.templateInterner`).
        /// @see isAdmittedIntegration, integrationDemandOpen,
        ///      integrationTrialGates, integrationEnclosingFill.
bool hypothesisCatchRefuses(Memory& mb, NameId scopeId, StrSpan keyText, WorkInstruction& wi,
            StrSpan arriving) {
            if (!hypothesisCatchApplies(mb, scopeId, keyText, wi.goal(), arriving)) return false;
            return hypothesisCatchRefusesChecked(mb, scopeId, keyText, wi, arriving);
        }

private:
/// @brief Check whether a catch gate applies and refuses an arriving source.
/// @details Precondition-checked implementation shared after gate metadata validation.
/// Evaluates recorded catch permissions at @p scopeId against @p keyText and @p arriving
/// using @ref catchRoleMatches (Gate 1) and @ref forEachCatchGateRule +
/// @ref catchGateShotMatches (Gate 2).
/// @param mb Owning memory block.
/// @param scopeId Admission scope identifier.
/// @param keyText Admission key text in `u_` placeholder form (caller-stable across canonical index mints).
/// @param wi Filed work instruction copy.
/// @param arriving Arriving existence expression under evaluation.
/// @return True when an active catch gate refuses the source.
/// @invariant Allocates 0% heap; mints no proof rows, `NameMap`, or `ValueInterner`
///            entries (role checks may extend derived canonical projections in `mb.templateInterner`).
/// @see hypothesisCatchRefuses, catchRoleMatches, catchGateShotMatches.
bool hypothesisCatchRefusesChecked(Memory& mb, NameId scopeId, StrSpan keyText,
            WorkInstruction& wi, StrSpan arriving) {
            const int32_t entity = catchExistenceEntity(wi, keyText);
            if (entity < 0) return false;
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(arriving, args, ExecutionParameters::MAX_ARITY);
            // Gate 1: a forced witness at the open witness's place.
            StrSpan role;
            for (int32_t a = 0; a < argN && role.empty(); ++a) {
                if (classifyWitnessName(args[a], false).kind != WitnessNameKind::Forced) continue;
                if (catchRoleMatches(mb, wi, entity, args[a], scopeId, wi.forbidden.premiseLevel)) role = args[a];
            }
            if (role.empty()) return true;
            // Gate 2. The role check matched every element, so the scope's
            // class view is initialized for the canonical reads below.
            StrSpan fixed[ExecutionParameters::MAX_ARITY];
            const int32_t fixedN = catchKeyFixedArguments(keyText, fixed, ExecutionParameters::MAX_ARITY);
            StrSpan canonArgs[ExecutionParameters::MAX_ARITY];
            for (int32_t a = 0; a < argN; ++a)
                canonArgs[a] = canonicalTemplates.canonicalArgumentAtScope(mb, args[a], scopeId);
            StrSpan canonFixed[ExecutionParameters::MAX_ARITY];
            for (int32_t f = 0; f < fixedN; ++f)
                canonFixed[f] = canonicalTemplates.canonicalArgumentAtScope(mb, fixed[f], scopeId);
            bool satisfied[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
            const int32_t valueElements = forEachCatchGateRule(mb, wi, entity, strings,
                [&](int32_t element, const StrSpan*, int32_t, StrSpan, StrSpan identity) {
                    if (satisfied[element]) return;
                    const int32_t ruleId = mb.ruleInterner.lookup(identity);
                    if (ruleId == 0) return;
                    const int32_t ancN = mb.nameMap.ancLen(scopeId);
                    for (int32_t k = 0; k < ancN && !satisfied[element]; ++k) {
                        const int32_t row = mb.lbMemory.catchPermissions.lookup(
                            packInt32Pair(ruleId, mb.nameMap.ancAt(scopeId, k)));
                        if (row == 0) continue;
                        for (int32_t j = 0; j < mb.lbMemory.catchPermissions.runLen(row) && !satisfied[element]; ++j)
                            satisfied[element] = catchGateShotMatches(mb, scopeId, role, argN, args, canonArgs,
                                fixedN, canonFixed,
                                mb.templateInterner.decodeView(mb.lbMemory.catchPermissions.valueAt(row, j)));
                    }
                });
            for (int32_t v = 0; v < valueElements; ++v)
                if (!satisfied[v]) return true;
            return false;
        }

/// @brief Test whether a catch-gate shot matches the witness role and fixed arguments.
/// @details Checks role binding against @p role and verifies every remaining argument equals
/// its fixed key slot or appears in @p canonArgs at @p scopeId.
/// @param mb Owning memory block.
/// @param scopeId Admission scope identifier.
/// @param role Witness role name bound by the gate rule.
/// @param argN Number of interface arguments.
/// @param args Raw interface argument spans.
/// @param canonArgs Canonicalized interface argument spans at @p scopeId.
/// @param fixedN Number of fixed key arguments.
/// @param canonFixed Canonicalized fixed key arguments at @p scopeId.
/// @param shot Catch-gate shot expression text.
/// @return True when @p shot matches under the role and fixed constraints.
/// @invariant Pure read; allocates and mints nothing.
/// @see hypothesisCatchRefusesChecked, catchKeyFixedArguments.
bool catchGateShotMatches(Memory& mb, NameId scopeId, StrSpan role, int32_t argN,
            const StrSpan* args, const StrSpan* canonArgs, int32_t fixedN,
            const StrSpan* canonFixed, StrSpan shot) {
            const StrSpan marker("marker", 6);
            StrSpan shotArgs[ExecutionParameters::MAX_ARITY];
            const int32_t shotArgN = getArgsSpans(shot, shotArgs, ExecutionParameters::MAX_ARITY);
            StrSpan values[ExecutionParameters::MAX_ARITY];
            int32_t valueN = 0;
            for (int32_t s = 0; s < shotArgN; ++s)
                if (!equalSpans(shotArgs[s], marker))
                    values[valueN++] = canonicalTemplates.canonicalArgumentAtScope(mb, shotArgs[s], scopeId);
            for (int32_t v = 0; v < valueN; ++v) {
                bool held = false;
                for (int32_t a = 0; a < argN && !held; ++a) held = equalSpans(canonArgs[a], values[v]);
                if (!held) return false;
            }
            for (int32_t a = 0; a < argN; ++a) {
                if (equalSpans(args[a], role)) continue;
                const StrSpan value = canonArgs[a];
                bool covered = false;
                for (int32_t v = 0; v < valueN && !covered; ++v) covered = equalSpans(value, values[v]);
                for (int32_t f = 0; f < fixedN && !covered; ++f) covered = equalSpans(value, canonFixed[f]);
                if (!covered) return false;
            }
            return true;
        }

public:

/// @brief Drain the permissions the catch gate rules fired this burst
        ///        (D-880).
        ///
        /// @details
        /// Every staged record (`Memory::catchPermissionRecords`, filled by the
        /// marker branch of `HashRuleEvaluator::applyFiringRecords`) files its
        /// instantiated head under its gate rule and firing scope in
        /// `LbMemory::catchPermissions`; a new permission wakes the parks of the
        /// rule's catcher keys (`LbMemory::catchGateKeys`) at the firing scope
        /// and below, as a filed key does. Single-threaded post-merge seam.
        ///
        /// @param memoryBlock The block whose staging vector is drained.
        /// @return Nothing.
        /// @invariant Mints the heads into the template interner; records
        ///            drain in firing order.
        /// @see hypothesisCatchRefuses, drainDeferredIntegrationPreps.
void drainCatchPermissions(Memory& memoryBlock);

/// @brief Record a value as a size marker of an induction step block, or as
        ///        a connected value of any other block.
        ///
        /// @details
        /// A value filled into an integration instruction of a weak or strong
        /// step block, at the route-3 commit or at the statement fill,
        /// through a connected key (@ref admittingKeyConnected) carries a
        /// size bound by `rec`, n or a caught smaller value; every later key
        /// holding it is connected too (D-583).
        /// In a strong step block the two names a strong demand catches, the
        /// smaller value m and its distance x (`m + x = n`, or the cofactor
        /// of `x * m = n`), are recorded when the catch opens its induction
        /// scope: they are the strong step's sizes, as `rec` is the weak
        /// step's (D-584). In a weak step block
        /// the value route 7 admits, a function's value at k or s(k), is
        /// recorded at its admission: the induction bounds it as it bounds
        /// k (D-888). In any other block a
        /// value admitted through a key connected to the accepting
        /// instruction's goal (@ref admittingKeyConnectedToGoal) is a
        /// connected value, and the instruction's continuation keys that hold
        /// it are connected (D-593). The record holds
        /// for the whole block: the value is interned in the block's
        /// `valueInterner` and its id kept in `LbMemory::sizeMarkers`; a
        /// witness name is never reused within a block, so no scope wipe
        /// removes it.
        ///
        /// @param mb    The block (single-threaded seam).
        /// @param value The bare value (no `u_` prefix, not a marker).
        /// @invariant Mints the value into `valueInterner` when absent and its
        ///            id into `sizeMarkers`; idempotent.
        /// @see stepKeyConnected, goalKeyConnected.
void recordSizeMarker(Memory& mb, StrSpan value) {
            assert(!value.empty() && !startsWithSpan(value, "u_", 2)
                && !equalSpans(value, StrSpan("marker", 6)) && !equalSpans(value, StrSpan("pi_", 3))
                && "recordSizeMarker: a bare filled value");
            mb.lbMemory.sizeMarkers.mint(mb.valueInterner.encode(value));
        }

/// @brief Record a witness as an inner witness of a compound operator's
        ///        integration (D-886).
        ///
        /// @details
        /// The witnesses of one compound operator's integration share one
        /// integration depth: one plus the deepest integration name among
        /// the root's inputs. The route-3 commit (`isAdmittedIntegration`)
        /// calls this for a witness it writes into an instruction whose
        /// marked goal is a compound operator with its output marked
        /// (`AdmissionPolicy::marksCompoundOutput`) and whose root entity
        /// still holds its output open: the witness fills an inner part, as
        /// the product t fills `mac[+,*,p,d,w,e]`'s existence before the sum
        /// e = p + t names the output. A later expansion whose source holds
        /// the witness counts it at its depth minus one
        /// (`assignedIntegrationDepth` with a predicate, in
        /// `DisintegrationProcessor::disintegrateExpr2`), so the sum names e
        /// at t's depth. The witness is interned in the block's
        /// `valueInterner` and its id kept in
        /// `LbMemory::compoundInternalWitnesses`; a witness name is never
        /// reused within a block, so no scope wipe removes it.
        ///
        /// @param mb      The block (single-threaded seam).
        /// @param witness The bare witness name (no `u_` prefix, not a
        ///                marker).
        /// @invariant Mints the witness into `valueInterner` when absent and
        ///            its id into `compoundInternalWitnesses`; idempotent.
        /// @see isAdmittedIntegration, assignedIntegrationDepth.
void recordCompoundInternalWitness(Memory& mb, StrSpan witness) {
            assert(!witness.empty() && !startsWithSpan(witness, "u_", 2)
                && !equalSpans(witness, StrSpan("marker", 6)) && !startsWithSpan(witness, "pi_", 3)
                && "recordCompoundInternalWitness: a bare witness name");
            mb.lbMemory.compoundInternalWitnesses.mint(mb.valueInterner.encode(witness));
        }

/// @brief File the second twin premise's integration goal at the twin
        ///        partner's predecessor.
        ///
        /// @details
        /// In a weak step block whose hypothesis install filed the first twin
        /// premise's goal (`Memory::twinFirstGoalId`), the registration of
        /// `(in2[q,l,s])` at `main` or in the released successor case of the
        /// partner's zero-or-successor OR (`Memory::twinCaseScopeId`), l the
        /// twin partner and s the anchor's successor, names a predecessor q
        /// of the partner. The scope of that registration receives the copy
        /// `(=[q,rec2])` on internal mail (inside an absorb on its output
        /// channel, `Memory::replayMailDuringAbsorb`, since the drained input
        /// is cleared), origin `variable copy`: `rec2`
        /// names the partner's predecessor as `rec` names the induction
        /// variable's (D-581). The second twin
        /// premise's goal is the first goal with `rec2` in place of `rec`:
        /// exchanging the twins maps the one premise onto the other, and the
        /// partner stands where the first premise holds `rec`. It is prepared
        /// at that scope with both markers changeable and every other
        /// argument fixed, as the copy bound to the second premise
        /// (`twinPremiseForbiddenSets`: its premise level, the first premise's
        /// own variables and level forbidden); its int scopes join the first
        /// goal's group, so the two integrations are promoted together, each
        /// into its own parent scope (D-589). `rec2` is
        /// recorded (`Memory::twinPredecessorId`) and takes `rec`'s role for
        /// that copy (`inductionRolesOf`); the goal is filed once.
        ///
        /// @param mb          The weak step block (single-threaded seam).
        /// @param predecessor The NameMap id of q.
        /// @param scopeId     The registration's scope: `main` or the twin
        ///                    successor case (asserted).
        /// @return Void.
        /// @invariant Mints the copy's staging and the goal's preparation
        ///            only.
        /// @see updateAdmissionMap, inductionRolesOf, openIntScope,
        ///      StatementMemory::addStatement.
inline void fileTwinSecondGoal(Memory& mb, NameId predecessor, NameId scopeId);

/// @brief Record a witness that its route-3 admission wrote into an
        ///        integration instruction as a one-way witness.
        ///
        /// @details
        /// A witness admitted through an `admissionMapIntegration` key updates
        /// the instructions waiting under that key once, at its admission; its
        /// role there is fixed (D-585). The route-3 commit
        /// (`isAdmittedIntegration`) calls this for every witness it writes into
        /// an instruction, and from then on the statement fill
        /// (`updateAdmissionMapIntegration`) never tries the witness, or a name
        /// of its class at the deposit scope, as a marker again
        /// (`oneWayWitnessAtScope`). The witness is interned in the block's
        /// `NameMap` and its id kept in `LbMemory::oneWayWitnesses`; a witness
        /// name is never reused within a block, so no scope wipe removes it.
        ///
        /// @param mb      The owning block (single-threaded seam).
        /// @param witness The bare admitted witness (no `u_` prefix, not a marker).
        /// @invariant Mints the witness into the NameMap when absent and its id
        ///            into `oneWayWitnesses`; idempotent.
        /// @see oneWayWitnessAtScope, isAdmittedIntegration.
void recordOneWayWitness(Memory& mb, StrSpan witness) {
            assert(!witness.empty() && !startsWithSpan(witness, "u_", 2)
                && !equalSpans(witness, StrSpan("marker", 6))
                && "recordOneWayWitness: a bare admitted witness");
            mb.lbMemory.oneWayWitnesses.mint(mb.nameMap.encode(witness));
        }

/// @brief Whether a statement-fill argument is a one-way witness or a name
        ///        of a one-way witness's class at the deposit scope.
        ///
        /// @details
        /// The decision of the one-way rule (D-585): the
        /// statement fill skips such an argument and tries no key with it as the
        /// marker. The argument itself is looked up first; otherwise its
        /// representative in the scope's complete class view is compared with
        /// each recorded witness's representative there
        /// (`CanonicalTemplateMatcher::canonicalMemberIdAtScope`), so a class-equal
        /// spelling of a recorded witness is skipped as well. A name the block's
        /// `NameMap` never interned is neither recorded nor in a class.
        ///
        /// @param mb    The owning block, with its classes at @p scope current.
        /// @param value The bare argument (any lifetime; not copied).
        /// @param scope The deposit scope (registered, nonzero).
        /// @return `true` iff @p value or a name of its class at @p scope is
        ///         recorded in `LbMemory::oneWayWitnesses`.
        /// @invariant Mints nothing; `false` at once while nothing is recorded.
        /// @see recordOneWayWitness, updateAdmissionMapIntegration.
bool oneWayWitnessAtScope(Memory& mb, StrSpan value, NameId scope) {
            assert(scope != 0 && "oneWayWitnessAtScope: a registered scope");
            const ColdHashSet<PodKeyStore<int32_t>>& witnesses = mb.lbMemory.oneWayWitnesses;
            if (witnesses.empty()) return false;
            const NameId member = mb.nameMap.lookup(value);
            if (member == 0) return false;
            if (witnesses.lookup(member) != 0) return true;
            const NameId representative = canonicalTemplates.canonicalMemberIdAtScope(mb, member, scope);
            for (int32_t id = 1; id <= witnesses.count(); ++id)
                if (canonicalTemplates.canonicalMemberIdAtScope(mb, witnesses.keyAt(id), scope) == representative)
                    return true;
            return false;
        }

/// @brief Whether a statement known at a scope or an ancestor already names
        ///        the value an existence's witness would get, so that unfolding
        ///        the existence there would only add a second name for it.
        ///
        /// @details
        /// The elements are the witness's constituents (`NewVarStore` order),
        /// the witness spelled @p token (D-680; unconditional one-name-per-value
        /// checking, D-1020):
        ///   1. Every element is one positive atom `(core[args])`, a compact
        ///      existence `(existence<N>[args])` included; a negated atom, an
        ///      expanded existence or an implication answers false.
        ///   2. A determining element holds @p token at exactly one position,
        ///      and its other arguments determine that position: the core's
        ///      configuration lists it in `uniquely_definable` (the result of
        ///      an operator), or it is an input of a two-input operator atom
        ///      (`ce::twoInputOperationSlot`) whose operation is the anchor
        ///      argument at a position the batch declares cancellative
        ///      (`ProverParameters::cancellativeAnchorPositions`). The first
        ///      such element in element order is used. With one name per value
        ///      and no such element, the first element that holds @p token at
        ///      exactly one input or output of an operator atom
        ///      (`witnessAtOperatorPosition`) is used, a position no
        ///      declaration determines: the cofactor of x * w = y, the
        ///      predecessor of s(w) = x. None answers false.
        ///   3. Operator positions over anchor values (one name per value
        ///      only): the reading of an operator position (a position no
        ///      declaration determines) is not applied to an element whose
        ///      arguments besides @p token are all anchor arguments, read
        ///      through the classes of @p scope
        ///      (`CanonicalTemplateMatcher::canonicalArgumentAtScope`; the
        ///      anchor's own variables represent their classes); such a
        ///      witness answers false and is minted as before. Such an element
        ///      ties the witness to an anchor value through an anchor fact
        ///      (the predecessor of 1 through s(0) = 1): every version of it
        ///      ends as that anchor fact once its arguments are rewritten to
        ///      the anchor's, a version that names an alias of the anchor
        ///      value included, and GL fires no rule on an anchor fact, so the
        ///      new name is how GL reasons with that relation. When the
        ///      determining element comes from the operator positions, every
        ///      element at an operator position is checked, so the answer
        ///      does not depend on the elements' order. A determined position
        ///      keeps D-680's rules, its exception for a version that is an
        ///      anchor fact (step 4) included.
        ///   4. A known version of the determining element names the value: a
        ///      statement known at @p scope or an ancestor of it (the statement
        ///      index's shape postings, read as
        ///      `IntegrationProcessor::knownVersionSettlesMarkedPremise` reads
        ///      them), positive, of the same core, equal to the element by
        ///      equivalence class at @p scope at every other position. Its
        ///      argument at the token's position is the value. A statement
        ///      whose arguments are all anchor arguments (an anchor fact such
        ///      as s(0) = 1) names no value: GL fires no rule on such a fact
        ///      (s(x) = y => x < y fires on s(0) = w, never on s(0) = 1), so the
        ///      new witness is the only way GL reasons with that value. The
        ///      versions are read in the index's order
        ///      (`CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove`:
        ///      the scope's ancestors from `main` down to @p scope itself, at
        ///      each the newest posting first). Without one name per value the
        ///      first such version decides. With it the versions are taken in
        ///      turn until one names a value for which step 5 holds, since at
        ///      a position no declaration determines several versions may name
        ///      different values; the answer is then whether such a version
        ///      exists, whatever the order. Each value is tried once per call:
        ///      a version whose argument has the same representative at
        ///      @p scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`)
        ///      as the argument of a version tried before in the same call is
        ///      not tried again (see "Tried once per value" below).
        ///   5. Every element, the token read as that value, has a known
        ///      version at @p scope or an ancestor, equal at every position by
        ///      class at @p scope.
        ///   6. Inputs exchanged (D-804): when no
        ///      version of an element is known directly and the element is an
        ///      atom of the core the law states (`ce::kCommutativeLawCore`,
        ///      `in3`; another core of the same shape, such as `residual`, is
        ///      read as written only) over a declared commutative operator
        ///      whose law is in force
        ///      (`ProverParameters::commutativeLawPositions`, read with
        ///      `declaredOperationSlots`), a known statement that holds the
        ///      element with the operator's two inputs exchanged is a version
        ///      too: in step 4 its argument at the exchanged token position is
        ///      the value, in step 5 it confirms the element. The direct
        ///      comparison runs first and decides exactly as without the
        ///      exchange; the exchanged one runs only after a miss, and not
        ///      when the two inputs are equal by class (it would repeat the
        ///      direct comparison). An anchor fact names no value in either
        ///      order.
        /// A new witness would then satisfy only what the value already
        /// satisfies, so no consequence that does not mention the new name is
        /// lost logically: an existence says only that some object satisfies
        /// its elements, and the known value does, whether or not the new
        /// witness would equal it. The answer therefore does not rest on the
        /// declarations of `uniquely_definable` and cancellative operators
        /// being true; they only choose where a value is looked up. The
        /// admission machinery that follows a mint is skipped with it,
        /// however, and the known value does not always get it from
        /// elsewhere. A true answer on route 1 (the caller's code 8) skips the
        /// admission commit (`isAdmittedIncludingAncestors` with commit): the
        /// demand chain that admitted the witness is not advanced with the
        /// value (its later premises are not demanded over the value), a key
        /// with recursion status does not mark the value in
        /// `productsOfRecursionIds`, and an eat of the induction hypothesis
        /// opens no induction scope. The statement door
        /// (`updateAdmissionMapRecursion`) does the same for an arriving
        /// statement only through a key with recursion status, only at an
        /// operator's output, and only for a key filed before the statement
        /// arrived; an ordinary chain, and every chain at an input position
        /// (a cofactor, a predecessor, a difference), is never advanced with
        /// the value. Route 2 commits nothing after the mint, so nothing is
        /// skipped there. An element confirmed with exchanged inputs holds for
        /// the value by the commutative law: an earlier batch proved it
        /// (I-369), and before the list of laws in force is filled the
        /// broadcast installs in every block the law or the kept theorems it
        /// is derivable from. The list rests on exact text equality with the
        /// law rows the run compile supplied (D-735).
        ///
        /// Tried once per value (one name per value only). Step 5 reads the
        /// value only through its representative at @p scope: each other
        /// element's wanted arguments are
        /// `CanonicalTemplateMatcher::canonicalArgumentAtScope` of the value,
        /// and every comparison after that, the exchanged one of step 6
        /// included, reads those wanted arguments, never the value as
        /// spelled. Two versions whose arguments have the same representative
        /// at @p scope therefore get the same answer from step 5, and nothing
        /// changes between the tries of one call: the derived statement index
        /// is synchronized once before the reads, and the reads mint nothing,
        /// change no class and add no statement. So step 5 runs once per
        /// representative: a later version with a representative already
        /// tried in the call is passed over, since the earlier try answered
        /// false (a true answer would have ended the call). The answer, and
        /// the order in which the versions and their values are reached, are
        /// those of trying every version. The representatives tried are kept
        /// on the worker's container scratch arena and released before the
        /// call returns.
        ///
        /// Verify instrument (`GL_KNOWN_VALUE_VERIFY=1`,
        /// `knownValueVerifyEnabled`; off by default): every version passed
        /// over runs step 5 as well, which must answer false (asserted), and
        /// a call that offered more than one version appends one line with
        /// its counts (`KnownValueTries`) to `kKnownValueVerifyLogPath`. The
        /// instrument's only heap is the log file's stream.
        ///
        /// @param mb       The owning block; its canonical view at @p scope is
        ///                 initialized (`Canonicalizer::initializeCanonicalScope`,
        ///                 the caller's precondition).
        /// @param token    The witness's temporary token (no `u_` prefix).
        /// @param elements The witness's elements without `u_` prefixes,
        ///                 holding no other temporary token.
        /// @param elementN Their count (positive).
        /// @param scope    The unfolding's scope (registered, nonzero).
        /// @return True iff a known value fills a determined position of the
        ///         witness (with one name per value, failing that, its
        ///         position in an operator atom, when no element at an
        ///         operator position has anchor arguments alone) and satisfies
        ///         every element.
        /// @invariant Mints nothing into the name map and allocates no heap
        ///            outside the verify instrument; synchronizes only the
        ///            derived statement index (`canonicalUses.statementMatches`).
        /// @see witnessValueKnownAtScopeWithTries — the check with its counts;
        ///      DisintegrationProcessor::disintegrateExpr2 — the caller;
        ///      IntegrationProcessor::knownVersionSettlesMarkedPremise — the
        ///      integration twin; updateAdmissionMapRecursion — the statement
        ///      door.
bool witnessValueKnownAtScope(Memory& mb, StrSpan token,
            const StrSpan* elements, int32_t elementN, NameId scope) {
            RT_SCOPE_HERE("KNOWN_WITNESS_VALUE");
            assert(scope != 0 && token.len > 0 && elementN > 0
                && "witnessValueKnownAtScope: a registered scope, a token and elements");
            // 1. Every element one positive atom: an opening parenthesis, a
            //    core, one bracketed argument list, the closing parenthesis.
            for (int32_t i = 0; i < elementN; ++i) {
                if (!isPositiveFlatParenAtom(elements[i])) return false;
            }
            // 2. The determining element and the token's position in it.
            StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
                anchorArgs, ExecutionParameters::MAX_ARITY);
            // Whether every argument of an element but the token's is an
            // anchor argument, read through the classes of the scope.
            const auto overAnchorsOnly = [&](const StrSpan* args, int32_t argN, int32_t at) {
                if (anchorN <= 0) return false;
                for (int32_t k = 0; k < argN; ++k) {
                    if (k == at) continue;
                    const StrSpan canonical = canonicalTemplates.canonicalArgumentAtScope(mb, args[k], scope);
                    bool anchorArgument = false;
                    for (int32_t a = 0; a < anchorN && !anchorArgument; ++a)
                        anchorArgument = equalSpans(canonical, anchorArgs[a]);
                    if (!anchorArgument) return false;
                }
                return true;
            };
            int32_t determining = -1;
            int32_t open = -1;
            int32_t operatorElement = -1;
            int32_t operatorAt = -1;
            bool operatorOverAnchors = false;
            for (int32_t i = 0; i < elementN; ++i) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                int32_t argN = 0;
                const int32_t at = findUniqueArgumentPosition(elements[i], token, args, argN);
                if (at < 0) continue;
                const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(elements[i]));
                if (cfg == nullptr) continue;
                assert(argN == cfg->arity
                    && "witnessValueKnownAtScope: an element's arguments disagree with its configuration");
                const bool determined = witnessPositionDetermined(*cfg, args, argN, at, anchorArgs, anchorN);
                const bool operatorPosition = !determined && witnessAtOperatorPosition(*cfg, at);
                if (operatorPosition && !operatorOverAnchors && overAnchorsOnly(args, argN, at))
                    operatorOverAnchors = true;
                if (determined) {
                    if (determining < 0) {
                        determining = i;
                        open = at;
                    }
                } else if (operatorPosition && operatorElement < 0) {
                    operatorElement = i;
                    operatorAt = at;
                }
            }
            if (determining < 0) {
                if (operatorElement < 0) return false;
                // 3. An operator position over anchor values: the reading of
                //    an operator position is not applied when an element at
                //    one has only anchor arguments besides the token.
                if (operatorOverAnchors) return false;
                determining = operatorElement;
                open = operatorAt;
            }

            {
                ScratchArena& arena = workerGenScratch();
                ScratchScope frame(arena);
                canonicalTemplates.ensureCanonicalTemplateIndex(
                    mb, mb.intKnownStatements, mb.lbMemory.canonicalUses.statementMatches, arena, true);
            }
            // A known version of `pattern` at the scope or an ancestor: same
            // core, equal by class at every position but `skip` (-1: none),
            // the token read as `value`, that `accept` takes when given the
            // version's argument at `skip` (an empty span for -1). The
            // versions are offered in the statement index's order (`main`
            // first, the scope last) until one is taken. A version that names
            // the value (`namesValue`) has an argument outside the anchor's.
            // Nothing mints between the reads, so the spans stay valid, also
            // across the nested reads of `accept`. After a direct miss, an
            // atom over a commutative operator whose law is in force also
            // offers the known statements with the operator's two inputs
            // exchanged (step 6).
            const auto knownVersion = [&](StrSpan pattern, int32_t skip, StrSpan value, bool namesValue,
                                          const auto& accept) {
                const int32_t label = canonicalTemplates.knownStatementShapeLabel(mb, pattern, /*ensureIndex=*/false);
                if (label == 0) return false;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(pattern, args, ExecutionParameters::MAX_ARITY);
                StrSpan wanted[ExecutionParameters::MAX_ARITY];
                for (int32_t i = 0; i < argN; ++i)
                    wanted[i] = i == skip ? StrSpan() : canonicalTemplates.canonicalArgumentAtScope(mb,
                        equalSpans(args[i], token) ? value : args[i], scope);
                // Position i of a known statement is compared with position
                // order[i] of the pattern. The order is the identity or
                // exchanges the two inputs, so it is its own inverse: the
                // version's argument at the pattern's `skip` sits at
                // order[skip].
                int32_t order[ExecutionParameters::MAX_ARITY];
                for (int32_t i = 0; i < argN; ++i) order[i] = i;
                const auto scan = [&]() {
                    return CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove(
                        mb, label, scope, [&](StrSpan known) {
                            StrSpan knownArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t knownN = getArgsSpans(known, knownArgs, ExecutionParameters::MAX_ARITY);
                            assert(knownN == argN
                                && "witnessValueKnownAtScope: a known statement with the element's core has another arity");
                            if (namesValue && allArgumentsInSpanList(knownArgs, knownN, anchorArgs, anchorN))
                                return false;
                            for (int32_t i = 0; i < argN; ++i)
                                if (order[i] != skip
                                    && !equalSpans(wanted[order[i]],
                                        canonicalTemplates.canonicalArgumentAtScope(mb, knownArgs[i], scope)))
                                    return false;
                            return static_cast<bool>(accept(skip >= 0 ? knownArgs[order[skip]] : StrSpan()));
                        });
                };
                if (scan()) return true;
                // 6. The inputs exchanged: only for an atom of the core the
                //    commutative law states over an operator whose law is in
                //    force, and not when its two inputs are equal by class.
                if (parameters.commutativeLawPositionCount == 0) return false;
                const StrSpan core = extractExpressionSpan(pattern);
                if (!equalSpans(core, StrSpan(ce::kCommutativeLawCore,
                        static_cast<int32_t>(sizeof(ce::kCommutativeLawCore) - 1))))
                    return false;
                const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(core);
                assert(cfg != nullptr
                    && "witnessValueKnownAtScope: a batch with a commutative law in force configures the law's core");
                int32_t firstInput = -1;
                int32_t secondInput = -1;
                int32_t output = -1;
                if (!declaredOperationSlots(*cfg, args, argN, anchorArgs, anchorN,
                        parameters.commutativeLawPositions, parameters.commutativeLawPositionCount,
                        firstInput, secondInput, output))
                    return false;
                if (firstInput != skip && secondInput != skip
                        && equalSpans(wanted[firstInput], wanted[secondInput]))
                    return false;
                RT_SCOPE_HERE("KNOWN_WITNESS_COMMUTED");
                order[firstInput] = secondInput;
                order[secondInput] = firstInput;
                return scan();
            };
            const auto anyVersion = [](StrSpan) { return true; };
            // 5. Every other element holds for a value.
            const auto everyOtherHolds = [&](StrSpan value) {
                assert(value.len > 0 && !equalSpans(value, token)
                    && "witnessValueKnownAtScope: a known statement names a value, not the temporary token");
                for (int32_t i = 0; i < elementN; ++i)
                    if (i != determining && !knownVersion(elements[i], -1, value, false, anyVersion))
                        return false;
                return true;
            };
            // 4. The value a known version of the determining element names;
            //    an anchor fact names none. With one name per value the
            //    versions are taken until one names a value every element
            //    holds for, each representative at the scope tried once;
            //    otherwise the first version decides.
            DirtyState triedDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> triedValues(&workerGenScratch(), &triedDirty);
            const auto tryValue = [&](StrSpan value) {
                assert(value.len > 0 && !equalSpans(value, token)
                    && "witnessValueKnownAtScope: a known statement names a value, not the temporary token");
                const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, value, scope);
                if (triedValues.lookup(representative) != 0) return false;
                triedValues.mint(representative);
                return everyOtherHolds(value);
            };
            const bool named = knownVersion(elements[determining], open, token, true, tryValue);
            triedValues.release();
            return named;
        }

/// @brief Whether a witness's position in an element is determined by the
        ///        element's other arguments.
        ///
        /// @details
        /// The determined test of the known witness value check (step 2 of
        /// `witnessValueKnownAtScope`, D-680): the position is a result
        /// position the core's configuration lists in `uniquely_definable`,
        /// or one of the two inputs of a two-input operator atom whose
        /// operation is the anchor argument at a position the batch declares
        /// cancellative (`ProverParameters::cancellativeAnchorPositions`, read
        /// with `cancellativeOperationSlots`). The reading of an operator
        /// position under one name per value (D-1020) is not part of it. The
        /// rule of the named value (`witnessValueNamedByUniqueness`) reads the
        /// same test.
        ///
        /// @param cfg        The configuration of the element's core.
        /// @param args       The element's arguments, without `u_` prefixes.
        /// @param argN       Their count, the core's arity (asserted).
        /// @param at         The witness's position (asserted in range).
        /// @param anchorArgs The block's anchor arguments, read only when the
        ///                   batch declares cancellative operators.
        /// @param anchorN    Their count; not negative when the batch declares
        ///                   cancellative operators (asserted).
        /// @return True iff the other arguments determine position @p at.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see witnessValueKnownAtScopeWithTries, witnessValueNamedByUniqueness,
        ///      cancellativeOperationSlots.
bool witnessPositionDetermined(const StaticCoreConfig& cfg, const StrSpan* args,
            int32_t argN, int32_t at, const StrSpan* anchorArgs, int32_t anchorN) const {
            assert(argN == cfg.arity && at >= 0 && at < argN
                && "witnessPositionDetermined: a position of an element of the core's arity");
            if (AdmissionPolicy::isUniquelyDefinableSlot(cfg, at)) return true;
            if (parameters.cancellativeAnchorPositionCount == 0) return false;
            assert(anchorN >= 0 && "witnessPositionDetermined: the anchor arguments are read");
            int32_t firstInput = -1;
            int32_t secondInput = -1;
            int32_t output = -1;
            return cancellativeOperationSlots(cfg, args, argN, anchorArgs, anchorN, parameters,
                    firstInput, secondInput, output)
                && (firstInput == at || secondInput == at);
        }

/// @brief Whether an installed uniqueness rule makes an existence's witness
        ///        the value a known statement names, and the derivation of the
        ///        equality of the two
        ///        (D-1151).
        ///
        /// @details
        /// The rule of the named value, asked where the known witness value
        /// check (`witnessValueKnownAtScope`) answered no. The elements are the
        /// witness's constituents (`NewVarStore` order), the witness spelled
        /// @p witness: its temporary token when the disintegration decides,
        /// its permanent name when the disintegration writes the derivation.
        ///   1. Every element is one positive atom `(core[args])` whose core is
        ///      atomic or an existence (a compound such as a compact
        ///      existence); an element whose core is an OR, a conjunction or an
        ///      implication answers false.
        ///   2. A determining element holds @p witness at exactly one position,
        ///      which its other arguments determine
        ///      (`witnessPositionDetermined`). The elements are taken in order.
        ///   3. A known version of it: a statement known at @p scope or an
        ///      ancestor (the statement index's shape postings, `main` first,
        ///      at each scope the newest posting first), of the same core, its
        ///      other arguments literally equal to the element's (equality by
        ///      class does not count), and not an anchor fact (a statement whose
        ///      arguments are all anchor arguments names no value, as in step 4
        ///      of `witnessValueKnownAtScope`). Its argument at the witness's
        ///      position is the value V. The versions are taken in turn.
        ///   4. Every other element that types the witness, `(in[witness,X])`,
        ///      has `(in[V,X])` known at @p scope or an ancestor.
        ///   5. A uniqueness rule is installed: a record of the block's join
        ///      rule store in the pool of all rules, its scope @p scope or an
        ///      ancestor, not a marker and not an OR demand, justified as an
        ///      implication, whose rule text (the installed copy,
        ///      `LmvBlobView::originalImplicationId`, the text the join cites
        ///      when the record fires) has typing premises `(in[..])` and
        ///      exactly two premises of the element's core. The two agree in
        ///      every argument but the witness's position, where they hold two
        ///      different bound variables; the head is the equality of those
        ///      two; every fixed argument (a `u_` name) equals the element's
        ///      argument at its position. The head's first variable is bound to
        ///      @p witness and its second to V, the others to the element's
        ///      arguments, so the head instance is `(=[witness,V])` in either
        ///      orientation of the rule's head. Every premise instance is a
        ///      statement known at @p scope or an ancestor (cited at the
        ///      shallowest such scope) or an element of the witness (cited at
        ///      @p scope, where the unfolding writes the elements); the premise
        ///      with the witness is the determining element and the other
        ///      premise of the core is the known version. A premise variable
        ///      that neither premise of the core binds rejects the rule. The
        ///      records are taken in store order; the first that fits decides.
        /// The first determining element, known version and rule for which
        /// steps 4 and 5 hold decide; the answer and the choice do not depend on
        /// the witness's spelling.
        ///
        /// @param mb            The owning block; its canonical view at @p scope
        ///                      is initialized (the caller's precondition).
        /// @param witness       The witness's name in the elements (no `u_`).
        /// @param elements      The witness's elements without `u_` prefixes,
        ///                      naming no other temporary witness.
        /// @param elementN      Their count (1 to `MAX_INSTRUCTION_ELEMENTS`).
        /// @param scope         The unfolding's scope (registered, nonzero).
        /// @param strings       The caller's string scratch arena; receives the
        ///                      premise instances, valid until the caller
        ///                      rewinds it.
        /// @param out           [out] The derivation when the answer is true.
        /// @param premises      [out] The instances of the rule's premises in
        ///                      the rule's order, `out.premiseN` of them;
        ///                      capacity `MAX_ADMISSION_KEY_ELEMENTS`.
        /// @param premiseScopes [out] The scope each instance is cited at.
        /// @return True iff steps 1 to 5 hold for some determining element,
        ///         known version and rule.
        /// @invariant Mints nothing into the block's interners and allocates no
        ///            heap; synchronizes only the derived statement index
        ///            (`canonicalUses.statementMatches`).
        /// @see witnessValueKnownAtScope, witnessPositionDetermined,
        ///      DisintegrationProcessor::disintegrateExpr2.
bool witnessValueNamedByUniqueness(Memory& mb, StrSpan witness, const StrSpan* elements,
            int32_t elementN, NameId scope, ScratchArena& strings, NamedValueDerivation& out,
            StrSpan* premises, NameId* premiseScopes) {
            RT_SCOPE_HERE("NAMED_WITNESS_VALUE");
            assert(scope != 0 && witness.len > 0 && elementN > 0
                && elementN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "witnessValueNamedByUniqueness: a registered scope, a witness and its elements");
            out = NamedValueDerivation{};
            // 1. Every element one positive atom of an atomic or an existence core.
            for (int32_t i = 0; i < elementN; ++i) {
                const StrSpan e = elements[i];
                if (!isPositiveFlatParenAtom(e)) return false;
                const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionSpan(e));
                if (entity != nullptr && entity->category != EntityCategory::Atomic && entity->category != EntityCategory::Existence)
                    return false;
            }
            StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
                anchorArgs, ExecutionParameters::MAX_ARITY);
            {
                ScratchArena& arena = workerGenScratch();
                ScratchScope frame(arena);
                canonicalTemplates.ensureCanonicalTemplateIndex(
                    mb, mb.intKnownStatements, mb.lbMemory.canonicalUses.statementMatches, arena, true);
            }
            const StrSpan typingCore("in", 2);
            const NameId typingCoreId = mb.nameMap.lookup(typingCore);
            // The shallowest scope at or above `scope` at which a statement is
            // known literally; 0 for none.
            const auto knownScopeOf = [&](StrSpan text) -> NameId {
                const NameId id = mb.nameMap.lookup(text);
                if (id == 0) return 0;
                const int32_t ancestorN = mb.nameMap.ancLen(scope);
                for (int32_t k = 0; k < ancestorN; ++k) {
                    const NameId ancestor = mb.nameMap.ancAt(scope, k);
                    if (mb.intKnownStatements.find(StatementKey{ id, ancestor }) != nullptr) return ancestor;
                }
                return 0;
            };
            // 4. Every other element that types the witness types the value.
            const auto typingsHold = [&](int32_t determining, StrSpan value) {
                for (int32_t j = 0; j < elementN; ++j) {
                    if (j == determining) continue;
                    StrSpan typingArgs[ExecutionParameters::MAX_ARITY];
                    if (getArgsSpans(elements[j], typingArgs, ExecutionParameters::MAX_ARITY) != 2
                        || !equalSpans(extractExpressionSpan(elements[j]), typingCore)
                        || !equalSpans(typingArgs[0], witness))
                        continue;
                    const StrReplacement named{ witness, value };
                    const ScratchString typing = replaceKeysScratch(strings, elements[j], &named, 1);
                    if (knownScopeOf(StrSpan(typing)) == 0) return false;
                }
                return true;
            };
            // 5, for one rule text: its shape, the binding and the premise
            // instances.
            const auto ruleDerives = [&](StrSpan rule, int32_t determining, const StrSpan* args, int32_t argN,
                                         int32_t at, StrSpan known, NameId knownScope, StrSpan value) {
                const StrSpan core = extractExpressionSpan(elements[determining]);
                StrSpan head;
                StrSpan rulePremises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t rulePremiseN = 0;
                StrSpan bound[ExecutionParameters::MAX_KEY_SLOTS];
                int32_t boundN = 0;
                ce::disintegrateImplicationSpans(rule, head,
                    [&](StrSpan premise, const StrSpan* variables, int32_t variableN) {
                        assert(rulePremiseN < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                            && boundN + variableN <= ExecutionParameters::MAX_KEY_SLOTS
                            && "witnessValueNamedByUniqueness: an installed rule fits the key bounds");
                        rulePremises[rulePremiseN++] = premise;
                        for (int32_t v = 0; v < variableN; ++v) bound[boundN++] = variables[v];
                    });
                const auto isBound = [&](StrSpan token) { return spanListContains(bound, boundN, token); };
                StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                if (head.len < 4 || head.ptr[0] != '('
                    || !equalSpans(extractExpressionSpan(head), StrSpan("=", 1))
                    || getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY) != 2)
                    return false;
                const StrSpan first = headArgs[0];
                const StrSpan second = headArgs[1];
                if (equalSpans(first, second) || !isBound(first) || !isBound(second)) return false;
                int32_t corePremises[2] = { -1, -1 };
                int32_t coreN = 0;
                for (int32_t p = 0; p < rulePremiseN; ++p) {
                    const StrSpan premise = rulePremises[p];
                    if (premise.len < 4 || premise.ptr[0] != '(' || premise.ptr[premise.len - 1] != ')')
                        return false;
                    for (int32_t k = 1; k < premise.len - 1; ++k)
                        if (premise.ptr[k] == '(' || premise.ptr[k] == ')') return false;
                    StrSpan premiseArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t n = getArgsSpans(premise, premiseArgs, ExecutionParameters::MAX_ARITY);
                    const StrSpan premiseCore = extractExpressionSpan(premise);
                    if (equalSpans(premiseCore, core) && n == argN) {
                        if (coreN == 2) return false;
                        corePremises[coreN++] = p;
                    } else if (!equalSpans(premiseCore, typingCore) || n != 2) {
                        return false;
                    }
                }
                if (coreN != 2) return false;
                StrSpan left[ExecutionParameters::MAX_ARITY];
                StrSpan right[ExecutionParameters::MAX_ARITY];
                getArgsSpans(rulePremises[corePremises[0]], left, ExecutionParameters::MAX_ARITY);
                getArgsSpans(rulePremises[corePremises[1]], right, ExecutionParameters::MAX_ARITY);
                // The premise of the core whose variable at the witness's
                // position is the head's first: its instance is the
                // determining element.
                int32_t witnessPremise = -1;
                int32_t valuePremise = -1;
                if (equalSpans(left[at], first) && equalSpans(right[at], second)) {
                    witnessPremise = corePremises[0];
                    valuePremise = corePremises[1];
                } else if (equalSpans(left[at], second) && equalSpans(right[at], first)) {
                    witnessPremise = corePremises[1];
                    valuePremise = corePremises[0];
                } else {
                    return false;
                }
                for (int32_t k = 0; k < argN; ++k)
                    if (k != at && !equalSpans(left[k], right[k])) return false;
                StrReplacement binding[ExecutionParameters::MAX_ARITY + 2];
                int32_t bindingN = 0;
                binding[bindingN++] = { first, witness };
                binding[bindingN++] = { second, value };
                for (int32_t k = 0; k < argN; ++k) {
                    if (k == at) continue;
                    const StrSpan token = left[k];
                    if (startsWithSpan(token, "u_", 2)) {
                        if (!equalSpans(StrSpan(token.ptr + 2, token.len - 2), args[k])) return false;
                        continue;
                    }
                    if (!isBound(token)) return false;
                    bool boundBefore = false;
                    for (int32_t b = 0; b < bindingN && !boundBefore; ++b) {
                        if (!equalSpans(binding[b].key, token)) continue;
                        if (!equalSpans(binding[b].value, args[k])) return false;
                        boundBefore = true;
                    }
                    if (!boundBefore) binding[bindingN++] = { token, args[k] };
                }
                for (int32_t p = 0; p < rulePremiseN; ++p) {
                    StrSpan premiseArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t n = getArgsSpans(rulePremises[p], premiseArgs, ExecutionParameters::MAX_ARITY);
                    StrReplacement pairs[ExecutionParameters::MAX_ARITY];
                    int32_t pairN = 0;
                    for (int32_t k = 0; k < n; ++k) {
                        const StrSpan token = premiseArgs[k];
                        if (replacementPairsContainKey(pairs, pairN, token)) continue;
                        if (startsWithSpan(token, "u_", 2)) {
                            pairs[pairN++] = { token, StrSpan(token.ptr + 2, token.len - 2) };
                            continue;
                        }
                        int32_t b = 0;
                        while (b < bindingN && !equalSpans(binding[b].key, token)) ++b;
                        if (b == bindingN) return false;
                        pairs[pairN++] = binding[b];
                    }
                    premises[p] = StrSpan(replaceKeysScratch(strings, rulePremises[p], pairs, pairN));
                    if (p == witnessPremise) {
                        assert(equalSpans(premises[p], elements[determining])
                            && "witnessValueNamedByUniqueness: the premise with the witness is the determining element");
                        premiseScopes[p] = scope;
                    } else if (p == valuePremise) {
                        assert(equalSpans(premises[p], known)
                            && "witnessValueNamedByUniqueness: the premise with the value is the known version");
                        premiseScopes[p] = knownScope;
                    } else {
                        const NameId knownAt = knownScopeOf(premises[p]);
                        if (knownAt != 0) premiseScopes[p] = knownAt;
                        else if (spanListContains(elements, elementN, premises[p])) premiseScopes[p] = scope;
                        else return false;
                    }
                }
                out.premiseN = rulePremiseN;
                return true;
            };
            // 5. The installed rules in store order.
            const auto uniquenessRule = [&](int32_t determining, const StrSpan* args, int32_t argN, int32_t at,
                                            StrSpan known, NameId knownScope, StrSpan value) {
                // A rule premise's core is a name of the block's name map
                // (`JoinAtom::nameId`): a core the map does not hold is the
                // core of no installed rule.
                const NameId coreId = mb.nameMap.lookup(extractExpressionSpan(elements[determining]));
                if (coreId == 0) return false;
                const JoinRuleStore& store = mb.joinRules;
                ScratchArena& arena = workerGenScratch();
                for (int32_t r = 0; r < store.rules.size(); ++r) {
                    const JoinRuleRecord record = store.rules[r];
                    if (!store.inPool(record, JoinRuleStore::kPoolAll)) continue;
                    if (record.validityId != scope && !mb.nameMap.isStrictAncestor(record.validityId, scope))
                        continue;
                    if (record.premiseCount < 2) continue;
                    int32_t coreAtoms = 0;
                    bool shaped = true;
                    for (int32_t p = 0; p < record.premiseCount && shaped; ++p) {
                        const JoinAtom& atom = store.atoms[record.firstAtom + p];
                        if (atom.negation != 0) shaped = false;
                        else if (atom.nameId == coreId && atom.arity == argN) ++coreAtoms;
                        else shaped = typingCoreId != 0 && atom.nameId == typingCoreId && atom.arity == 2;
                    }
                    if (!shaped || coreAtoms != 2) continue;
                    int32_t ruleId = 0;
                    {
                        ScratchScope blobFrame(arena);
                        char* blob = allocScratchArray<char>(arena, record.dataLength);
                        store.copyData(record, blob);
                        const LmvBlobView data(blob, record.dataLength);
                        assert(data.validityId() == record.validityId
                            && "witnessValueNamedByUniqueness: a rule record and its data name one scope");
                        if (!data.isMarker() && !data.ordis2Demand()
                            && data.justification() == RuleJustification::implication)
                            ruleId = data.originalImplicationId();
                    }
                    // The induction hypothesis is no rule of this derivation:
                    // its head belongs in its `_if_` scope and its shot is the
                    // join's to record (D-723).
                    if (ruleId == 0 || mb.isInductionHypothesisRule(ruleId)) continue;
                    const LbArena::Mark mark = strings.mark();
                    if (ruleDerives(mb.ruleInterner.decodeView(ruleId), determining, args, argN, at, known,
                            knownScope, value)) {
                        out.ruleRecord = r;
                        out.ruleId = ruleId;
                        out.ruleScope = record.validityId;
                        return true;
                    }
                    strings.rewind(mark);
                }
                return false;
            };
            const CanonicalTemplateIndex& index = mb.lbMemory.canonicalUses.statementMatches;
            const int32_t ancestorN = mb.nameMap.ancLen(scope);
            for (int32_t i = 0; i < elementN; ++i) {
                // 2. A determining element.
                StrSpan args[ExecutionParameters::MAX_ARITY];
                int32_t argN = 0;
                const int32_t at = findUniqueArgumentPosition(elements[i], witness, args, argN);
                if (at < 0) continue;
                const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(elements[i]));
                if (cfg == nullptr) continue;
                assert(argN == cfg->arity
                    && "witnessValueNamedByUniqueness: an element's arguments disagree with its configuration");
                if (!witnessPositionDetermined(*cfg, args, argN, at, anchorArgs, anchorN)) continue;
                const int32_t label = canonicalTemplates.knownStatementShapeLabel(mb, elements[i], false);
                if (label == 0) continue;
                // 3. Its literal known versions in the index's order.
                bool named = false;
                for (int32_t k = 0; k < ancestorN && !named; ++k) {
                    index.keysByShape.forEachWhile(packInt32Pair(label, mb.nameMap.ancAt(scope, k)),
                        [&](int64_t key) {
                            if (mb.intKnownStatements.lookup(key) == 0) return true;
                            const StatementKey statement = Codec<StatementKey>::decode(key);
                            const StrSpan known = mb.nameMap.decodeView(statement.orig);
                            StrSpan knownArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t knownN = getArgsSpans(known, knownArgs, ExecutionParameters::MAX_ARITY);
                            assert(knownN == argN
                                && "witnessValueNamedByUniqueness: a known statement with the element's core has another arity");
                            if (allArgumentsInSpanList(knownArgs, knownN, anchorArgs, anchorN)) return true;
                            for (int32_t p = 0; p < argN; ++p)
                                if (p != at && !equalSpans(knownArgs[p], args[p])) return true;
                            const StrSpan value = knownArgs[at];
                            assert(value.len > 0 && !equalSpans(value, witness)
                                && "witnessValueNamedByUniqueness: a known statement names a value, not the witness");
                            const LbArena::Mark mark = strings.mark();
                            if (typingsHold(i, value)
                                && uniquenessRule(i, args, argN, at, known, statement.validity, value)) {
                                out.element = i;
                                out.position = at;
                                out.knownId = statement.orig;
                                out.knownScope = statement.validity;
                                named = true;
                                return false;
                            }
                            strings.rewind(mark);
                            return true;
                        });
                }
                if (named) return true;
            }
            return false;
        }

/// @brief The scope whose route-3 integration demands also serve a scope.
        ///
        /// @details
        /// An integration demand serves its own scope and, beyond it, only an
        /// induction scope (`_is_`, `ScopeSyntax::isInductionScope`), an `_if_`
        /// scope (`ScopeSyntax::isIfScope`, D-723) or an OR case
        /// (`ScopeSyntax::classifyOrScopeView` kind `Disintegration`) whose
        /// parent chain up to the demand's scope runs through such fences
        /// only: the owner is `ScopeSyntax::fenceRootOf` of the scope's parent
        /// (D-572, maintainer design). Every other
        /// scope reads its own demands only; no owner is a defined result,
        /// returned as 0.
        ///
        /// @param mb      Owning block.
        /// @param scopeId A minted validity id.
        /// @return The id of the serving owner, a strict ancestor of
        ///         @p scopeId, for an induction scope, an `_if_` scope or an OR
        ///         case; 0 for any other scope.
        /// @invariant Pure; allocates and mints nothing.
        /// @see integrationDemandVisible, matchingVisibleIntegrationDemands,
        ///      hypothesisShotOnPath,
        ///      RejectedSourceReplay::wakeDescendantIntegrationParks.
NameId ancestorDemandOwner(const Memory& mb, NameId scopeId) {
            assert(scopeId > 0 && "ancestorDemandOwner: expected a minted validity id");
            StrSpan signature, disjunct;
            if (!gl::ScopeSyntax::isInductionScope(mb.nameMap, scopeId)
                    && !gl::ScopeSyntax::isIfScope(mb.nameMap, scopeId)
                    && gl::ScopeSyntax::classifyOrScopeView(mb.nameMap, scopeId, signature, disjunct)
                        != OrScopeKind::Disintegration)
                return 0;
            const NameId parent = mb.nameMap.parentOf(scopeId);
            assert(parent != 0 && "ancestorDemandOwner: a fence scope or an OR case has a parent");
            return gl::ScopeSyntax::fenceRootOf(mb.nameMap, parent);
        }

/// @brief Whether the induction hypothesis shot on the path from a scope up to
        ///        the owner of the demand that serves it.
        ///
        /// @details
        /// A commit served by an ancestor's integration demand always admits
        /// the witness; it records the witness in the ancestor's instruction and
        /// continues that instruction at @p scopeId only after the hypothesis
        /// shot at @p scopeId or at a scope between it and @p owner
        /// (`LbMemory::hypothesisShots`, minted by the statement door for a
        /// `recursionHead` statement; D-572,
        /// maintainer design).
        ///
        /// @param mb      Owning block.
        /// @param scopeId The served scope, a minted validity id.
        /// @param owner   The serving owner, a strict ancestor of @p scopeId.
        /// @return True iff a scope from @p scopeId up to, not including,
        ///         @p owner is in `LbMemory::hypothesisShots`.
        /// @invariant Pure; allocates and mints nothing.
        /// @see ancestorDemandOwner, isAdmittedIntegration.
bool hypothesisShotOnPath(const Memory& mb, NameId scopeId, NameId owner) {
            assert(scopeId > 0 && owner > 0 && mb.nameMap.isStrictAncestor(owner, scopeId)
                && "hypothesisShotOnPath: the owner is a strict ancestor of the scope");
            for (NameId scope = scopeId; scope != owner; scope = mb.nameMap.parentOf(scope))
                if (mb.lbMemory.hypothesisShots.lookup(scope) != 0) return true;
            return false;
        }

/// @brief Whether a route-3 integration demand for a marked template is
        ///        visible at a scope.
        ///
        /// @details
        /// A demand of `admissionMapIntegration` is visible at its own scope
        /// and at every OR case it serves (`ancestorDemandOwner`), so the case
        /// that can build a witness serves the integration prepared where its
        /// case split began (D-572). The
        /// probe tests the scope itself first, then the serving owner; every
        /// comparison is canonical at @p scopeId
        /// (`CanonicalTemplateMatcher::canonicalTemplatePresent` with the
        /// owning scope as source and @p scopeId as target).
        /// A wildcard key (`pi_` at one non-marker position,
        /// D-586) matches when a
        /// single-position variant of the query (`makeWildcardQueryScratch`)
        /// equals it; the variants are probed after the query itself and only
        /// in a block that filed such a key (`integrationWildcardFiled`).
        ///
        /// A matching key is a demand only while one of its instructions is
        /// not served at @p scopeId (`instructionGoalServed`, read through
        /// `route3ColdRunAdmits` with every other gate off; a key with an
        /// empty run counts) and, in a block whose hypothesis was retired,
        /// has a goal that is not one of the hypothesis's own goals
        /// (`CanonicalTemplateMatcher::retiredHypothesisGoal`, read by the
        /// same gate): a key whose every instruction is served or dead fills
        /// nothing, so the ungated route-3 probe and the replay prefilter
        /// that caches its answer do not count it. The check is the accept
        /// predicate of `CanonicalTemplateMatcher::canonicalTemplatePresentIf`,
        /// so the exact-key hits are tested first and the class-aware index
        /// is projected only after a served exact hit.
        ///
        /// @param mb           Owning block.
        /// @param renamedMarked The marked template in key spelling (`u_`
        ///                     prefixes on every non-marker argument), on
        ///                     storage stable across template mints.
        /// @param validityName The probe scope, registered.
        /// @param scopeId      The id of @p validityName.
        /// @return True iff a key owned at @p validityName or at its serving
        ///         owner matches canonically at @p validityName and holds an
        ///         instruction that is not served there (or no instruction).
        /// @invariant Adds no admission record; may extend the derived
        ///            class-aware template and statement indexes only.
        /// @see matchingVisibleIntegrationDemands, isAdmittedIntegration,
        ///      RejectedSourceReplay::hasPotentialParkedDemand, instructionGoalServed.
bool integrationDemandVisible(Memory& mb, StrSpan renamedMarked,
            StrSpan validityName, NameId scopeId) {
            assert(scopeId != 0 && mb.nameMap.lookup(validityName) == scopeId
                && "integrationDemandVisible: the probe scope is registered under its id");
            const auto& demands = mb.overallHashMemory.admissionMapIntegration;
            if (demands.empty()) return false;
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // Owned copies before any probe: the class-aware match mints
            // templates.
            const ScratchString scope = copySpanScratch(strings, validityName);
            const NameId owner = ancestorDemandOwner(mb, scopeId);
            const StrSpan ownerView = owner == 0 ? StrSpan() : mb.nameMap.decodeView(owner);
            const ScratchString ownerName = copySpanScratch(strings, ownerView);
            // A matching key counts while one of its instructions is not
            // served; the exact-key hits are tested first, so an open key is
            // found without projecting the class-aware index.
            const auto admits = [&](int64_t pk) {
                return route3ColdRunAdmits(mb, pk, scopeId, /*markId=*/0, /*checkCross=*/false,
                    /*checkShared=*/false, /*checkCatch=*/false, nullptr, 0, nullptr, /*emptyRunAdmits=*/true);
            };
            return forEachIntegrationQueryVariant(mb, renamedMarked, strings, [&](StrSpan query) {
                if (canonicalTemplates.canonicalTemplatePresentIf(mb, demands, mb.lbMemory.canonicalUses.integrationMatches,
                        query, StrSpan(scope), scopeId, admits)) return true;
                return owner != 0 && canonicalTemplates.canonicalTemplatePresentIf(mb, demands,
                    mb.lbMemory.canonicalUses.integrationMatches, query, StrSpan(ownerName), scopeId, admits);
            });
        }

/// @brief Collect the route-3 integration demand keys visible at a scope
        ///        that canonically match a marked template.
        ///
        /// @details
        /// The matching keys owned at @p validityName come first, in the
        /// order `matchingCanonicalTemplates` returns them, then, for an OR
        /// case, those owned at the scope its demands come from
        /// (`ancestorDemandOwner`, D-572). The wildcard keys follow
        /// (D-586): for each
        /// non-marker position in order, the keys equal to the query's variant
        /// with `pi_` there (`makeWildcardQueryScratch`), own scope before
        /// owner, probed only in a block that filed such a key
        /// (`integrationWildcardFiled`).
        /// Every comparison is canonical at @p scopeId. The keys are the packed
        /// (template, owning scope) keys of `admissionMapIntegration`, so a
        /// caller reads and commits the instructions of an ancestor's key
        /// exactly as those of its own.
        ///
        /// @param mb            Owning block.
        /// @param renamedMarked The marked template in key spelling (`u_`
        ///                      prefixes on every non-marker argument).
        /// @param validityName  The probe scope, registered.
        /// @param scopeId       The id of @p validityName.
        /// @param out           Empty caller-owned vector receiving the keys.
        /// @param arena         The caller's page-tier scratch arena.
        /// @return Nothing.
        /// @invariant Adds no admission record; may extend the derived
        ///            class-aware template index only.
        /// @see integrationDemandVisible, isAdmittedIntegration,
        ///      integrationTrialGates, integrationEnclosingFill,
        ///      integrationDemandOpen, markWitnessLinkRefusals.
void matchingVisibleIntegrationDemands(Memory& mb, StrSpan renamedMarked,
            StrSpan validityName, NameId scopeId, PagedVector<int64_t>& out, ScratchArena& arena) {
            assert(scopeId != 0 && mb.nameMap.lookup(validityName) == scopeId
                && "matchingVisibleIntegrationDemands: the probe scope is registered under its id");
            assert(out.size() == 0 && "matchingVisibleIntegrationDemands: the output starts empty");
            collectIntegrationDemandMatches(mb, renamedMarked, scopeId, ancestorDemandOwner(mb, scopeId), out, arena);
        }

/// @brief Whether an integration instruction's path list refuses an
        ///        admission route (D-529).
        ///
        /// @details
        /// The witness-link gate. A route admits one or more witnesses; the
        /// other part of each admitted witness's existence names some
        /// arguments of the witness's own definition set — @p linked
        /// (`witnessLinkArguments`). The instruction refuses the route when
        /// one of them is a member of @p pathList: an original variable of the
        /// instruction's integration goal or a value admitted earlier on the
        /// same path. Both sides are compared in canonical form at @p scope
        /// (the complete class view, `canonicalAdmissionText`), so a linked
        /// argument equal by class to a list member refuses as well. Only
        /// induction step blocks (`Memory::recursionAuxyImplId != 0`) gate; in
        /// any other block, with an empty list or no linked argument, nothing
        /// refuses.
        ///
        /// @param mb          Owning block.
        /// @param pathList    The instruction's path list `[name,...]`, or empty.
        /// @param linked      The route's linked arguments (null when
        ///                    @p linkedCount is 0).
        /// @param linkedCount Number of @p linked.
        /// @param scope       The admission scope (registered).
        /// @return True iff the instruction refuses the route.
        /// @invariant Mints nothing; reads the canonical view only.
        /// @see witnessLinkArguments, isAdmittedIntegration.
bool witnessLinkRefuses(Memory& mb, StrSpan pathList,
            const StrSpan* linked, int32_t linkedCount, NameId scope) {
            if (mb.recursionAuxyImplId == 0 || linkedCount == 0 || pathList.empty()) return false;
            assert(scope != 0 && "witnessLinkRefuses: expected a registered scope");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            const ScratchString canonicalList = canonicalPathListScratch(mb, pathList, scope, strings);
            StrSpan members[ExecutionParameters::MAX_PATH_VARIABLES];
            const int32_t memberN = getArgsSpans(StrSpan(canonicalList), members,
                ExecutionParameters::MAX_PATH_VARIABLES);
            for (int32_t i = 0; i < linkedCount; ++i) {
                const ScratchString canonical = canonicalTemplates.canonicalAdmissionText(mb, linked[i], scope, strings);
                for (int32_t m = 0; m < memberN; ++m)
                    if (equalSpans(members[m], StrSpan(canonical))) return true;
            }
            return false;
        }

/// @brief The definition set of a witness in one element of its existence.
        ///
        /// @details Types @p part by position (`ScopeTypeResolver::definitionSetOf`)
        /// and returns the witness's definition set: a forced witness of
        /// definition set `(1)` that indexes a forced witness of definition
        /// set `P(...)` demands its successor (D-571,
        /// D-739).
        ///
        /// @param part    One element of the witness's existence, in its
        ///                spelling.
        /// @param witness The witness's spelling in @p part.
        /// @return The definition-set label, or empty when @p part does not
        ///         name @p witness.
        /// @invariant Allocates and mints nothing.
        /// @see ScopeTypeResolver::definitionSetOf.
StrSpan witnessDefinitionSet(StrSpan part, StrSpan witness) {
            return scopeTypes.definitionSetOf(part, witness);
        }

/// @brief Append the arguments one existence part links its witness to
        ///        (D-529).
        ///
        /// @details
        /// The arguments of @p part whose definition set equals the witness's
        /// (`ScopeTypeResolver::sameDefinitionSetArguments`), the witness
        /// itself and the batch's anchor arguments (the constants every
        /// theorem shares, `ScopeSyntax::anchorArgumentSpans`) excluded, are
        /// appended to `out[count..)` unless already present.
        ///
        /// @param mb      Owning block (its anchor chain).
        /// @param part    The other part of the witness's existence (flat MPL).
        /// @param witness The witness's spelling in @p part.
        /// @param out     Caller array receiving spans into @p part.
        /// @param count   Spans already in @p out.
        /// @param cap     Capacity of @p out.
        /// @return The new span count.
        /// @invariant Allocates and mints nothing.
        /// @see witnessLinkRefuses, ScopeTypeResolver::sameDefinitionSetArguments.
int32_t witnessLinkArguments(Memory& mb, StrSpan part, StrSpan witness,
            StrSpan* out, int32_t count, int32_t cap) {
            StrSpan same[ExecutionParameters::MAX_ARITY];
            const int32_t sameN = scopeTypes.sameDefinitionSetArguments(part, witness, same,
                ExecutionParameters::MAX_ARITY);
            if (sameN == 0) return count;
            StrSpan anchors[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
                anchors, ExecutionParameters::MAX_ARITY);
            for (int32_t i = 0; i < sameN; ++i) {
                bool skip = false;
                for (int32_t k = 0; k < anchorN && !skip; ++k) skip = equalSpans(anchors[k], same[i]);
                for (int32_t k = 0; k < count && !skip; ++k) skip = equalSpans(out[k], same[i]);
                if (skip) continue;
                assert(count < cap && "witnessLinkArguments: linked argument count exceeds capacity");
                out[count++] = same[i];
            }
            return count;
        }

/// @brief The path list of a new integration tree: the non-anchor fixed
        ///        arguments of its goal (D-529).
        ///
        /// @details
        /// Strips a `u_` prefix from each of @p fixedArgs, drops the batch's
        /// anchor arguments and builds the list text (`buildPathListScratch`).
        /// The caller passes the arguments the integration keeps fixed.
        ///
        /// @param mb        Owning block (its anchor chain).
        /// @param fixedArgs The goal's fixed arguments (null when @p n is 0).
        /// @param n         Number of @p fixedArgs.
        /// @param arena     String-tier scratch arena receiving the text.
        /// @return The list text, or empty when nothing remains.
        /// @invariant Mints nothing.
        /// @see IntegrationProcessor::prepareIntegration, buildPathListScratch.
ScratchString rootPathListScratch(Memory& mb, const StrSpan* fixedArgs,
            int32_t n, ScratchArena& arena) {
            StrSpan anchors[ExecutionParameters::MAX_ARITY];
            const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
                anchors, ExecutionParameters::MAX_ARITY);
            StrSpan names[ExecutionParameters::MAX_PATH_VARIABLES];
            int32_t nameN = 0;
            for (int32_t i = 0; i < n; ++i) {
                StrSpan name = fixedArgs[i];
                if (startsWithSpan(name, "u_", 2)) name = StrSpan(name.ptr + 2, name.len - 2);
                bool anchor = false;
                for (int32_t k = 0; k < anchorN && !anchor; ++k) anchor = equalSpans(anchors[k], name);
                if (anchor) continue;
                assert(nameN < ExecutionParameters::MAX_PATH_VARIABLES
                    && "rootPathListScratch: name count exceeds MAX_PATH_VARIABLES");
                names[nameN++] = name;
            }
            return buildPathListScratch(arena, names, nameN);
        }

/// @brief A path list in canonical form at a scope
        ///        (D-529).
        ///
        /// @details
        /// Replaces every name by its class representative in the complete
        /// view at @p scope (`canonicalAdmissionText`) and rebuilds the sorted,
        /// duplicate-free text — the form every stored list keeps, like the
        /// rest of `admissionMapIntegration`.
        ///
        /// @param mb    Owning block.
        /// @param list  The list text, or empty.
        /// @param scope The scope (registered).
        /// @param arena String-tier scratch arena receiving the text.
        /// @return The canonical list text, or empty for the empty list.
        /// @invariant Mints nothing into the block's interners.
        /// @see buildPathListScratch, IntegrationProcessor::prepareIntegrationCore2.
ScratchString canonicalPathListScratch(Memory& mb, StrSpan list, NameId scope,
            ScratchArena& arena) {
            if (list.empty()) return ScratchString();
            // Name by name: a list may hold more names than one expression
            // has arguments (the canonical rewrite of a text is MAX_ARITY-bound).
            StrSpan names[ExecutionParameters::MAX_PATH_VARIABLES];
            const int32_t nameN = getArgsSpans(list, names, ExecutionParameters::MAX_PATH_VARIABLES);
            for (int32_t i = 0; i < nameN; ++i)
                names[i] = StrSpan(canonicalTemplates.canonicalAdmissionText(mb, names[i], scope, arena));
            return buildPathListScratch(arena, names, nameN);
        }

/// @brief Mark, under one marked key, the instructions whose path list
        ///        refused a parked source (D-529).
        ///
        /// @details
        /// Called when an expansion parks a witness under @p markedExpr in an
        /// induction step block. Every instruction stored under the keys that
        /// canonically match @p markedExpr at @p validityName (owned there or at a strict ancestor) and refuses the
        /// route (`witnessLinkRefuses` with @p linked) records the refusal mark
        /// of @p source (`refusalMarkScratch`) in its payload. A replay probe
        /// (`integrationDemandOpen`) then no longer counts that instruction as
        /// a demand for the source, so the park-time rendezvous cannot replay
        /// a source the same instructions refuse again; a new or unmarked
        /// instruction still wakes it. A copy bound to one premise whose
        /// forbidden sets @p source hits refuses it too, and records the same
        /// mark: the replay decides on the source as its arriving expression
        /// (D-579); so does a root copy
        /// outside every int scope whose initiation gate @p source fails
        /// (`premiseCopyRefuses`, D-578).
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param markedExpr   The park key, bare form.
        /// @param validityName The park scope (registered).
        /// @param linked       The route's linked arguments (null when
        ///                     @p linkedCount is 0).
        /// @param linkedCount  Number of @p linked.
        /// @param source       The parked source existence.
        /// @return Void.
        /// @invariant Writes only payload values of refusing instructions; in
        ///            an induction step block @p linkedCount is positive,
        ///            unless the block split identical goals by premise.
        /// @see integrationDemandOpen, witnessLinkRefuses, argumentsHitForbiddenSets,
        ///      markBlockedSlotRefusals.
void markWitnessLinkRefusals(Memory& mb, StrSpan markedExpr, StrSpan validityName,
            const StrSpan* linked, int32_t linkedCount, StrSpan source) {
            assert((mb.premiseSplitFiled || (mb.recursionAuxyImplId != 0 && linkedCount > 0))
                && "markWitnessLinkRefusals: only a gated park in an induction step block");
            markInstructionRefusals(mb, markedExpr, validityName, source,
                [&](const ArenaIntegrationMap& entries, int32_t i, NameId scopeId) {
                    const int32_t listId = entries.entries[i].pathVarsId;
                    const StrSpan pathVars = listId == 0 ? StrSpan() : mb.valueInterner.decodeView(listId);
                    const int32_t goalId = entries.entries[i].goalId;
                    assert(goalId != 0 && "markWitnessLinkRefusals: every filed instruction carries its original goal");
                    return route3BaseGatesRefuse(mb, scopeId, entries.entries[i].forbidden,
                        mb.valueInterner.decodeView(goalId), pathVars,
                        /*checkCross=*/true, /*checkShared=*/false, linked, linkedCount, &source);
                });
        }

/// @brief Mark, under one marked key, every instruction as refusing a source
        ///        whose slot under that key ended blocked (D-529, D-482).
        ///
        /// @details
        /// Called by the split (`DisintegrationProcessor::disintegrateExpr2`)
        /// in an induction step block for an integration slot that found a
        /// route while a slot enclosing it is not admitted and fills no level
        /// of the instruction (a blocked slot, D-482). Such a slot is not
        /// parked; its source waits in the parks of its enclosing slots. Every
        /// instruction stored under the keys that canonically match
        /// @p markedExpr at @p validityName (owned there or at its serving
        /// owner, `matchingVisibleIntegrationDemands`) records the refusal
        /// mark of @p source (`refusalMarkScratch`) in its payload, without a
        /// condition per instruction: none of them can admit the slot while
        /// its enclosing slots are not admitted. The replay check
        /// (`integrationDemandOpen`) then no longer counts these instructions
        /// as a demand for the source, so an older park of the source under
        /// the key is not woken again; an instruction filed later carries no
        /// mark and wakes it (G-89, I-384). A key that is not
        /// instruction-eligible (`isIntegrationDemandLookupEligibleForBlock`)
        /// holds no instruction and has nothing to mark.
        ///
        /// @param mb           Owning block, an induction step block
        ///                     (single-threaded seam).
        /// @param markedExpr   The slot's park key, bare form.
        /// @param validityName The scope of the split (registered).
        /// @param source       The source the slot's park would store.
        /// @return Void.
        /// @invariant Writes only payload values of the matched instructions;
        ///            mints the mark into `valueInterner`.
        /// @see markWitnessLinkRefusals, integrationDemandOpen,
        ///      integrationEnclosingFill.
void markBlockedSlotRefusals(Memory& mb, StrSpan markedExpr, StrSpan validityName,
            StrSpan source) {
            assert(mb.recursionAuxyImplId != 0
                && "markBlockedSlotRefusals: only a blocked slot in an induction step block");
            assert(mb.nameMap.lookup(validityName) != 0 && "markBlockedSlotRefusals: expected a registered scope");
            markInstructionRefusals(mb, markedExpr, validityName, source,
                [](const ArenaIntegrationMap&, int32_t, NameId) { return true; });
        }

private:
/// @brief Record the refusal mark of a source in each instruction a
        ///        decision refuses, under one marked key (D-529).
        ///
        /// @details
        /// The marking loop that `markWitnessLinkRefusals` and
        /// `markBlockedSlotRefusals` share. A key that is not
        /// instruction-eligible (`isIntegrationDemandLookupEligibleForBlock`)
        /// holds no instruction and marks nothing. Otherwise every instruction
        /// stored under the keys that canonically match @p markedExpr at
        /// @p validityName (`resolveVisibleIntegrationDemands`) for which
        /// @p refuses answers true records the mark of @p source
        /// (`refusalMarkScratch`, canonical at @p validityName) once; a key
        /// whose instructions change is written back to the cold store and its
        /// canonical uses are told.
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param markedExpr   The park key, bare form.
        /// @param validityName The scope (registered).
        /// @param source       The source the mark names.
        /// @param refuses      The decision per instruction, called as
        ///                     `refuses(entries, index, scopeId)` with the
        ///                     key's `ArenaIntegrationMap`, the instruction's
        ///                     index in it and the id of @p validityName;
        ///                     true marks the instruction.
        /// @return Void.
        /// @invariant Writes only payload values of the instructions
        ///            @p refuses accepts; allocates on scratch arenas only.
        /// @see markWitnessLinkRefusals, markBlockedSlotRefusals,
        ///      integrationDemandOpen.
template <class Refuses>
void markInstructionRefusals(Memory& mb, StrSpan markedExpr, StrSpan validityName,
            StrSpan source, Refuses&& refuses) {
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena);
            ScratchScope stringFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            const NameId scopeId = resolveVisibleIntegrationDemands(mb, markedExpr, validityName,
                /*checkEligible=*/true, /*assertRegistered=*/true, matches, arena);
            if (scopeId == 0) return;
            const ScratchString mark = refusalMarkScratch(mb, source, scopeId, strings);
            for (int32_t m = 0; m < matches.size(); ++m) {
                const int64_t pk = matches[m];
                ScratchScope matchFrame(arena);
                ArenaIntegrationMap current(&arena, &mb.valueInterner);
                current.buildFromCold(mb.overallHashMemory.admissionMapIntegration, pk);
                bool changed = false;
                for (int32_t i = 0; i < current.entries.size(); ++i) {
                    if (!refuses(static_cast<const ArenaIntegrationMap&>(current), i, scopeId)) continue;
                    const int32_t markId = mb.valueInterner.encode(StrSpan(mark));
                    if (current.countValue(i, markId)) continue;
                    current.insertValue(i, markId);
                    changed = true;
                }
                if (!changed) continue;
                current.writeToCold(mb.overallHashMemory.admissionMapIntegration, pk);
                mb.lbMemory.canonicalUses.integrationDemands.changed(pk);
            }
        }

public:
/// @brief Whether an integration instruction under a marked key still
        ///        demands a parked source (D-529).
        ///
        /// @details
        /// The replay twin of the route-3 probe in an induction step block: a
        /// key counts as a demand for @p source only if one instruction under
        /// the keys that canonically match @p markedExpr at @p validityName (owned there or at a strict ancestor)
        /// carries no refusal mark of @p source. The split writes the marks:
        /// on the instructions that refused the route it parked
        /// (`markWitnessLinkRefusals`), and on every instruction under the
        /// keys of a slot that ended blocked because an enclosing slot is not
        /// admitted (`markBlockedSlotRefusals`, D-482). An instruction filed
        /// later carries no mark and is a demand again. Like the probe and the
        /// commit, it skips a key that admits nothing at @p validityName
        /// (@ref strongStepKeyAdmits: in a strong step block, outside the
        /// induction scopes, a key holding nothing connected, D-602), so the
        /// park-time rendezvous does not replay a source those doors would
        /// refuse and park again. Outside step blocks it is the plain probe.
        ///
        /// @param mb                   Owning block.
        /// @param markedExpr           The park key, bare form.
        /// @param validityName         The demanding scope.
        /// @param source               The parked source existence.
        /// @param precomputedMatches   Optional array of matched visible key IDs already
        ///                             filtered by `strongStepKeyAdmits`, or nullptr.
        /// @param precomputedMatchCount Number of entries in @p precomputedMatches when `>= 0`;
        ///                             `-1` to run the full key lookup.
        /// @return True iff an unmarked instruction is stored under a key that
        ///         admits at @p validityName.
        /// @invariant Adds no admission or proof record and mints nothing into `NameMap`
        ///            or `ValueInterner`; may extend derived canonical index projections in
        ///            `mb.templateInterner` and `mb.lbMemory.canonicalUses`.
        /// @see markWitnessLinkRefusals, markBlockedSlotRefusals, strongStepKeyAdmits,
        ///      RejectedSourceReplay::queueParkedExistence.
bool integrationDemandOpen(Memory& mb, StrSpan markedExpr, StrSpan validityName,
            StrSpan source, const int64_t* precomputedMatches = nullptr, int32_t precomputedMatchCount = -1) {
            const StrSpan marker("marker", 6);
            if (mb.recursionAuxyImplId == 0) {
                if (precomputedMatchCount >= 0) return precomputedMatchCount > 0;
                return probeAdmittedIntegration(mb, markedExpr, marker, markedExpr, validityName);
            }
            if (precomputedMatchCount == 0) return false;
            const NameId scopeId = mb.nameMap.lookup(validityName);
            if (scopeId == 0) return false;
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena);
            ScratchScope stringFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> localMatches(&arena, &dirty);
            int32_t matchCount = precomputedMatchCount;
            if (precomputedMatchCount < 0) {
                if (resolveVisibleIntegrationDemands(mb, markedExpr, validityName, /*checkEligible=*/true,
                        /*assertRegistered=*/false, localMatches, arena, scopeId) == 0)
                    return false;
                matchCount = localMatches.size();
            }
            if (matchCount == 0) return false;
            const ScratchString mark = refusalMarkScratch(mb, source, scopeId, strings);
            const int32_t markId = mb.valueInterner.lookup(StrSpan(mark));
            const bool targetAtOrBelowIfScope = mb.weakStepBlock
                && gl::ScopeSyntax::atOrBelowIfScope(mb.nameMap, scopeId);

            for (int32_t m = 0; m < matchCount; ++m) {
                const int64_t pk = (precomputedMatchCount >= 0) ? precomputedMatches[m] : localMatches[m];
                // A key the route-3 probe and commit skip at this scope
                // (D-602) is no demand: its replay would be refused there and
                // parked again. When precomputedMatchCount >= 0, caller already
                // filtered by strongStepKeyAdmits.
                if (precomputedMatchCount < 0 && !strongStepKeyAdmits(mb, pk, scopeId)) continue;
                // In a weak step block an instruction whose goal shares no
                // input variable with the source refuses it as the probe and
                // the commit do (D-783). In every block a served instruction,
                // and in a block whose hypothesis was retired one with a dead
                // goal, refuses it as the probe and the commit do, so a key
                // whose every instruction is served or dead is no demand.
                if (route3ColdRunAdmits(mb, pk, scopeId, markId, /*checkCross=*/false, mb.weakStepBlock,
                        targetAtOrBelowIfScope, nullptr, 0, &source,
                        /*emptyRunAdmits=*/markId == 0 && !mb.weakStepBlock))
                    return true;
            }
            return false;
        }

/// The prefix that spells a refusal mark in an instruction's value list
        /// (`refusalMarkScratch`, D-529); no value name holds it.
static constexpr char kRefusalMarkPrefix[] = "refused:";
/// The length of `kRefusalMarkPrefix` without its terminating zero.
static constexpr int32_t kRefusalMarkPrefixLength = static_cast<int32_t>(sizeof(kRefusalMarkPrefix) - 1);

/// @brief The payload value recording that an instruction refused a source
        ///        (D-529).
        ///
        /// @details `refused:` followed by the source in canonical form at
        /// @p scope, so a later class merge leaves the mark comparable. The
        /// split writes it (`markWitnessLinkRefusals` for a refused route it
        /// parks, `markBlockedSlotRefusals` for a slot left blocked by an
        /// enclosing slot not admitted); the replay check reads it
        /// (`integrationDemandOpen`).
        ///
        /// @param mb     Owning block.
        /// @param source The source existence.
        /// @param scope  The scope (registered).
        /// @param arena  String-tier scratch arena receiving the text.
        /// @return The mark text.
        /// @invariant Mints nothing into the block's interners.
        /// @see markWitnessLinkRefusals, markBlockedSlotRefusals, integrationDemandOpen.
ScratchString refusalMarkScratch(Memory& mb, StrSpan source, NameId scope,
            ScratchArena& arena) {
            const char* const kPrefix = kRefusalMarkPrefix;
            constexpr int32_t prefixLen = kRefusalMarkPrefixLength;
            const ScratchString canonical = canonicalTemplates.canonicalAdmissionText(mb, source, scope, arena);
            const StrSpan body(canonical);
            char* bytes = arena.allocBytes(prefixLen + body.len);
            std::memcpy(bytes, kPrefix, static_cast<std::size_t>(prefixLen));
            std::memcpy(bytes + prefixLen, body.ptr, static_cast<std::size_t>(body.len));
            return ScratchString::wrap(arena, bytes, prefixLen + body.len);
        }

/// @brief Whether one element of an and gates an integration witness's
        ///        admission (D-481).
        ///
        /// @details
        /// The integration twin of the implication-subproof gate element
        /// (`ImplicationSubproofs::isSubproofGateElement`): a non-implication
        /// element — atomic, negated or compound — whose every argument is
        /// fixed (`u_`-prefixed) or is @p variable, the argument the candidate
        /// witness fills: the `marker` on the witness's own route, the bound
        /// variable of the existence it fills on a coadmission route. Once the
        /// witness stands in for that argument the element is a ground
        /// statement that can become known. An implication element — a
        /// numbered `(implication<N>[…])` or a configured definition whose
        /// whole body is one implication (D-467) — is integrated through its
        /// own subproof and never gates; an element with any other argument
        /// (another bound variable, a `pi_` pattern, the marker on a
        /// coadmission route) is not a statement about the witness and never
        /// gates.
        ///
        /// @param element     One element of an and entity of a marked
        ///                    integration instruction (flat MPL, at least one
        ///                    argument).
        /// @param variable    The argument the candidate witness fills.
        /// @param definitions The compiled registry naming the configured
        ///                    implication definitions.
        /// @return True iff @p element gates the witness's admission.
        /// @invariant Pure; allocates nothing.
        /// @see integrationTrialGates, ImplicationSubproofs::isSubproofGateElement,
        ///      CompiledDefinitionRegistry::isConfiguredImplication.
static bool isIntegrationTrialGateElement(StrSpan element, StrSpan variable,
            const CompiledDefinitionRegistry& definitions) {
            assert(variable.len > 0 && "isIntegrationTrialGateElement: the witness fills an argument");
            if (startsWithSpan(element, "(implication", 12)
                || definitions.staticImage().isConfiguredImplication(element))
                return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
            assert(argN > 0 && "isIntegrationTrialGateElement: an and element carries arguments");
            for (int32_t a = 0; a < argN; ++a)
                if (!startsWithSpan(args[a], "u_", 2) && !equalSpans(args[a], variable))
                    return false;
            return true;
        }

/// @brief Collect the gates of every new name one integration admission
        ///        creates (D-481,
        ///        D-482).
        ///
        /// @details
        /// Reads every instruction stored under the `admissionMapIntegration`
        /// keys that canonically match @p markedExpr at @p validityName (owned there or at a strict ancestor) — the
        /// keys the route-3 probe of `isAdmittedIntegration` finds — and takes
        /// in each the existence entities that list the matched key, directly
        /// or through an and on one of their sides.
        ///
        /// The matched name @p matched stands for the marker. Its gates are the
        /// gate elements (`isIntegrationTrialGateElement` for the `marker`) of
        /// the ands on the sides of those existences, nested ands included. The
        /// matched key is the admission premise, never a gate: an element equal
        /// to it is skipped and an and entity equal to it is not walked.
        ///
        /// Every other new name of the admission (@p others — the names on the
        /// admitted other sides, enclosing or nested) takes on the gates of its
        /// place in the instruction. A text fills a variable when its one
        /// argument that is neither fixed nor the marker is that variable and
        /// the text, with the marker read as @p matched and the variable as the
        /// name, is one of @p facts. Beside: an existence on a side of the
        /// key's existence, directly or inside an and below a side, one of
        /// whose sides fills its bound variable; the gates are the gate
        /// elements for that variable of the existence's other and sides.
        /// Above: the key's existence or an entity enclosing it, one of whose
        /// texts (signature, side, element of an and below a side; the key
        /// excluded) fills a variable; the gates are the gate elements for that
        /// variable of that entity's ands. The filling text and the matched key
        /// are never gates. A name without a place has no gates.
        ///
        /// Gate elements become ground statements by replacing the filled
        /// argument with the name and stripping the `u_` prefixes. One naming a
        /// new name is unknown by construction, and a fixed one counts only
        /// while it is not known at the scope (`elementKnownAtOrAbove`). An
        /// instruction with no unknown gate among all the names is ungated.
        ///
        /// With @p record null the call is a pure probe and mints nothing. With
        /// a record it appends one group per gated instruction — the gates of
        /// all the names encoded into the NameMap, in instruction order; a
        /// group equal in gates to an existing one (the same instruction filed
        /// under another key) is not appended again.
        ///
        /// @param mb           Owning block.
        /// @param markedExpr   Marked constituent of @p matched, bare form (the
        ///                     marked text the route-3 probe receives).
        /// @param validityName Registered scope of the admission.
        /// @param matched      Name of the witness the key matched; it stands
        ///                     for the marker. Materialized when @p record is
        ///                     set.
        /// @param others       The admission's other new names (null when
        ///                     @p otherCount is zero); materialized when
        ///                     @p record is set.
        /// @param otherCount   Number of @p others.
        /// @param facts        The constituents of all the admission's new
        ///                     names, in their spelling (null when @p factCount
        ///                     is zero).
        /// @param factCount    Number of @p facts.
        /// @param record       Optional out: groups and gates appended in place.
        /// @param linked       The route's linked arguments: an instruction
        ///                     the witness-link gate refuses is skipped
        ///                     (D-529). Null when
        ///                     @p linkedCount is 0.
        /// @param linkedCount  Number of @p linked.
        /// @param arriving     The existence being disintegrated, or null
        ///                     outside a disintegration route: a copy bound to
        ///                     one premise that refuses it is skipped
        ///                     (D-578, D-579).
        /// @return True iff at least one instruction matched and every matched
        ///         instruction is gated.
        /// @invariant Group and gate capacities are asserted, never truncated.
        /// @see isAdmittedIntegration, integrationEnclosingFill,
        ///      DisintegrationProcessor::disintegrateExpr2,
        ///      EquivalenceQueries::elementKnownAtOrAbove.
bool integrationTrialGates(Memory& mb,
            StrSpan markedExpr,
            StrSpan validityName,
            StrSpan matched,
            const StrSpan* others,
            int32_t otherCount,
            const StrSpan* facts,
            int32_t factCount,
            IntegrationTrialRec* record,
            const StrSpan* linked = nullptr, int32_t linkedCount = 0,
            const StrSpan* arriving = nullptr) {
            assert(matched.len > 0 && otherCount >= 0 && factCount >= 0
                && (otherCount == 0 || others != nullptr) && (factCount == 0 || facts != nullptr)
                && "integrationTrialGates: an admission names its matched witness");
            const StrSpan marker("marker", 6);
            bool matchedAny = false;
            bool rejectedUngated = false;
            forEachAdmittingRouteInstruction(mb, markedExpr, validityName, linked, linkedCount, arriving,
                    [&](NameId scopeId, StrSpan key, WorkInstruction& wi, ScratchArena& strings) {
                matchedAny = true;
                const int32_t entityN = wi.entityCount();
                NameId groupGates[IntegrationTrialRec::kMaxGates];
                int32_t groupN = 0;
                bool gated = false;
                const auto addGate = [&](StrSpan clean) {
                    gated = true;
                    if (record == nullptr) return;
                    const NameId gate = mb.nameMap.encode(clean);
                    for (int32_t i = 0; i < groupN; ++i)
                        if (groupGates[i] == gate) return;
                    assert(groupN < IntegrationTrialRec::kMaxGates
                        && "integrationTrialGates: gate elements exceed IntegrationTrialRec::kMaxGates");
                    groupGates[groupN++] = gate;
                };
                const auto entityGates = [&](int32_t p, StrSpan premise, StrSpan variable, StrSpan name) {
                    walkInstructionElements(wi, p, premise, key, /*andSidesOnly=*/true,
                            /*visitDirectAndSide=*/false, [&](StrSpan element) {
                        if (!isIntegrationTrialGateElement(element, variable, this->definitions)) return false;
                        ScratchScope gateFrame(strings);
                        if (AdmissionPolicy::elementContainsArg(element, variable)) {
                            const StrReplacement filled{ variable, name };
                            const ScratchString bound = replaceKeysScratch(strings, element, &filled, 1);
                            addGate(StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(bound))));
                        } else {
                            const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(strings, element);
                            if (!equivalenceQueries.elementKnownAtOrAbove(StrSpan(clean), scopeId, mb))
                                addGate(StrSpan(clean));
                        }
                        return false;
                    });
                };
                for (int32_t e = 0; e < entityN; ++e) {
                    if (!equalSpans(wi.category(e), StrSpan("existence", 9))
                            || !instructionEntityNames(wi, e, key))
                        continue;
                    entityGates(e, key, marker, matched);
                    for (int32_t o = 0; o < otherCount; ++o) {
                        const StrSpan name = others[o];
                        forEachBesideExistenceFiller(wi, e, key, [&](int32_t f, StrSpan filler) {
                            StrSpan variable;
                            if (instructionTextFillsFact(strings, filler, matched, name, facts, factCount, &variable))
                                entityGates(f, filler, variable, name);
                            return false;
                        });
                        forEachEnclosingInstructionText(wi, e, key, /*visitDirectAndSide=*/true,
                                [&](int32_t current, StrSpan text) {
                            StrSpan variable;
                            if (instructionTextFillsFact(strings, text, matched, name, facts, factCount, &variable))
                                entityGates(current, text, variable, name);
                            return false;
                        });
                    }
                }
                if (!gated) {
                    rejectedUngated = true;
                    return false;
                }
                if (record == nullptr) return true;
                bool duplicate = false;
                for (int32_t g = 0; g < record->groupCount && !duplicate; ++g) {
                    const int32_t begin = g == 0 ? 0 : record->groupEnd[g - 1];
                    if (record->groupEnd[g] - begin != groupN) continue;
                    duplicate = true;
                    for (int32_t i = 0; i < groupN; ++i)
                        if (record->gates[begin + i] != groupGates[i]) duplicate = false;
                }
                if (duplicate) return true;
                assert(record->groupCount < IntegrationTrialRec::kMaxGroups
                    && "integrationTrialGates: gated instructions exceed IntegrationTrialRec::kMaxGroups");
                const int32_t begin = record->groupCount == 0 ? 0 : record->groupEnd[record->groupCount - 1];
                assert(begin + groupN <= IntegrationTrialRec::kMaxGates
                    && "integrationTrialGates: gate elements exceed IntegrationTrialRec::kMaxGates");
                for (int32_t i = 0; i < groupN; ++i) record->gates[begin + i] = groupGates[i];
                record->groupEnd[record->groupCount] = begin + groupN;
                ++record->groupCount;
                return true;
            });
            return !rejectedUngated && matchedAny;
        }

/// The enclosing witness fills no level of the matched instruction.
static constexpr int32_t kEnclosingFillNone = 0;
/// The enclosing witness fills a variable at or above the matched key's
/// existence: it leads up to the nested witness's admission.
static constexpr int32_t kEnclosingFillAbove = 1;
/// The enclosing witness fills the bound variable of an existence on a side
/// of the matched key's existence: it results from the nested admission.
static constexpr int32_t kEnclosingFillBeside = 2;

/// @brief Build a canonical `(in2[<first>,<middle>,<third>])` atom on @p strings.
/// @details Delegates to `concatScratch` to format `(in2[...])` uniformly across route-7 wakes and `in2` demand builders.
/// @param strings String-tier scratch arena receiving the atom buffer.
/// @param first   First argument span.
/// @param middle  Second argument span.
/// @param third   Third argument span.
/// @return Wrapped `ScratchString` inside @p strings.
/// @invariant 0% heap; mints nothing.
/// @see concatScratch, fileIn2Demand, writeGoalFunctionValueDemand, wakeStepFunctionValues,
///      stepFunctionValueAdmits.
static inline ScratchString in2AtomScratch(ScratchArena& strings, StrSpan first,
        StrSpan middle, StrSpan third) {
    return concatScratch(strings, { StrSpan("(in2[", 5), first, StrSpan(",", 1),
        middle, StrSpan(",", 1), third, StrSpan("])", 2) });
}

/// @brief Choose a small decimal argument distinct from both @p first and @p second.
/// @details Probes `"1"`, `"2"`, and `"3"` in order so a caller-supplied free digit placeholder cannot collide with two fixed arguments.
/// @param first  First fixed argument.
/// @param second Second fixed argument.
/// @return `"1"`, `"2"`, or `"3"` whichever first differs from both @p first and @p second.
/// @invariant Pure; allocates and mints nothing.
/// @see fileForcedSuccessorDemand, fileTwinValueDemands, writeGoalFunctionValueDemand.
static inline StrSpan chooseFreeIn2Arg(StrSpan first, StrSpan second) {
    const StrSpan one("1", 1), two("2", 1);
    if (!equalSpans(first, one) && !equalSpans(second, one)) return one;
    if (!equalSpans(first, two) && !equalSpans(second, two)) return two;
    return StrSpan("3", 1);
}

/// @brief Decode `mb.recursionHypothesisId` into owned string-scratch spans for variable, zero, and successor.
/// @details Uses `(in2[rec,<variable>,<successor>])` outside zero blocks and `(=[<variable>,<zero>])` with `mb.inductionSuccessorId` in zero blocks; copies all decoded views onto @p strings (`I-3`).
/// @param mb        Owning step or zero block.
/// @param zeroBlock True for a zero block, false for a weak or strong step block.
/// @param strings   String-tier scratch arena receiving owned copies.
/// @param variable  Output span for the induction variable name.
/// @param zero      Output span for the zero name (`empty` when `!zeroBlock`).
/// @param successor Output span for the successor function name.
/// @return Nothing.
/// @invariant Mints nothing; output spans stay valid until @p strings rewinds past the caller's frame.
/// @see stepFunctionValueAdmits, wakeStepFunctionValues.
static inline void decodeStepHypothesis(const Memory& mb, bool zeroBlock, ScratchArena& strings,
        StrSpan& variable, StrSpan& zero, StrSpan& successor) {
    assert(mb.recursionHypothesisId != 0 && "decodeStepHypothesis: step or zero block holds recursion hypothesis");
    StrSpan hypothesis[ExecutionParameters::MAX_ARITY];
    const int32_t hypothesisN = getArgsSpans(mb.nameMap.decodeView(mb.recursionHypothesisId),
        hypothesis, ExecutionParameters::MAX_ARITY);
    assert((zeroBlock ? hypothesisN == 2 : (hypothesisN == 3 && equalSpans(hypothesis[0], StrSpan("rec", 3))))
        && "decodeStepHypothesis: expected (in2[rec,<variable>,<successor>]) or (=[<variable>,<zero>])");
    (void)hypothesisN;
    const StrSpan variableView = zeroBlock ? hypothesis[0] : hypothesis[1];
    variable = StrSpan(copySpanScratch(strings, variableView));
    zero = zeroBlock
        ? StrSpan(copySpanScratch(strings, hypothesis[1]))
        : StrSpan();
    const StrSpan successorView = zeroBlock ? mb.nameMap.decodeView(mb.inductionSuccessorId) : hypothesis[2];
    successor = StrSpan(copySpanScratch(strings, successorView));
}

/// @brief Append @p pk to @p wakePks once when absent from @p seenPks, preserving first-seen order.
/// @details Used to coalesce post-fixpoint drain wakes per distinct packed `(template, scope)` key while recording every admission/demand blob (`D-929`).
/// @param wakePks Caller output vector preserving first-seen key order.
/// @param seenPks Deduplication set tracking keys already added to @p wakePks.
/// @param pk      Packed `(template, scope)` key to record if unseen.
/// @return Nothing.
/// @invariant 0% heap; mints only into caller scratch @p seenPks and @p wakePks.
/// @see wakeCoalescedTemplateKeys, drainAdmissionKeysAlgebra, drainAdmissionKeysOrdis2.
static inline void recordUniqueKey(PagedVector<int64_t>& wakePks, ColdHashSet<PodKeyStore<int64_t>>& seenPks,
        int64_t pk) {
    if (!seenPks.contains(pk)) {
        seenPks.mint(pk);
        wakePks.push_back(pk);
    }
}

/// @brief Decode each packed key in @p wakePks onto string scratch and invoke @p wakeFn.
/// @details Copies both key and scope views into @p stringArena inside a per-key `ScratchScope` before invoking @p wakeFn so replay handlers may mint `templateInterner` and `nameMap` safely (`I-3`).
/// @tparam WakeFn     Callable `void(StrSpan keyCopy, StrSpan scopeCopy)`.
/// @param mb          Owning block providing `templateInterner` and `nameMap`.
/// @param wakePks     Ordered vector of packed `(template, scope)` keys.
/// @param stringArena String-tier scratch arena receiving owned copies.
/// @param wakeFn      Callback invoked once per entry in @p wakePks.
/// @return Nothing.
/// @invariant Allocates 0% heap; rewinds @p stringArena after each key.
/// @see recordUniqueKey, drainAdmissionKeysAlgebra, wakeStepFunctionValues, drainAdmissionKeysOrdis2.
template <typename WakeFn>
static inline void wakeCoalescedTemplateKeys(Memory& mb, const PagedVector<int64_t>& wakePks,
        ScratchArena& stringArena, WakeFn&& wakeFn) {
    for (int32_t w = 0; w < wakePks.size(); ++w) {
        StrSpan keyView;
        StrSpan scopeView;
        decodeTemplateKeyView(wakePks[w], mb.templateInterner, mb.nameMap, keyView, scopeView);
        ScratchScope wakeFrame(stringArena);
        const ScratchString keyCopy = copySpanScratch(stringArena, keyView);
        const ScratchString scopeCopy = copySpanScratch(stringArena, scopeView);
        wakeFn(StrSpan(keyCopy), StrSpan(scopeCopy));
    }
}

/// @brief Copy the template key spelling packed in @p pk onto @p strings.
/// @details Decodes `pk.orig` from `mb.templateInterner` and allocates an owned copy on @p strings (`I-3`).
/// @param mb      Owning block providing `templateInterner`.
/// @param pk      Packed `(templateId, validityId)` key.
/// @param strings String-tier scratch arena receiving the owned copy.
/// @return Owned copy of the key template text on @p strings.
/// @invariant Mints nothing; copy survives later `templateInterner` reallocations.
/// @see decodeTemplateKeyView, forEachAdmittingRouteInstruction, route3ColdRunAdmits.
static inline ScratchString copyTemplateKeyScratch(const Memory& mb, int64_t pk, ScratchArena& strings) {
    const StrSpan view = mb.templateInterner.decodeView(
        static_cast<int32_t>(static_cast<uint64_t>(pk) >> 32));
    return copySpanScratch(strings, view);
}

/// @brief Mint `(expr, scope)` into `mb` and insert an `admissionMapOrdis2` blob under `gArena` mark control.
/// @details Executes the fixed interner-touch sequence shared by `drainAdmissionKeysOrdis2` and `fileHypothesisOrDemand`: `mintTemplateKey` followed by `insertAdmissionOrdis2IdsBlob`, restoring @p gArena cursor before returning.
/// @param mb           Owning block whose template/rule interners and `admissionMapOrdis2` are updated.
/// @param expr         Demand expression text (caller-stable across `mintTemplateKey`).
/// @param scope        Demand validity scope name (caller-stable across `mintTemplateKey`).
/// @param sourceImplId Source implication rule identifier.
/// @param levels       Optional forced-level array, or null when @p levelCount is 0.
/// @param levelCount   Number of entries in @p levels.
/// @param gArena       General-tier scratch arena for blob serialization (rewound before return).
/// @return Packed `(template, scope)` key minted/looked up in `mb`.
/// @invariant Rewinds @p gArena cursor on exit; `valueInterner` untouched.
/// @see drainAdmissionKeysOrdis2, fileHypothesisOrDemand.
static inline int64_t fileOrdis2DemandKey(Memory& mb, StrSpan expr, StrSpan scope, int32_t sourceImplId,
        const int32_t* levels, int32_t levelCount, ScratchArena& gArena) {
    const ArenaOffset mark = gArena.cursor();
    const int64_t pk = mintTemplateKey(mb.templateInterner, mb.nameMap, expr, scope);
    insertAdmissionOrdis2IdsBlob(mb.overallHashMemory.admissionMapOrdis2, pk,
        sourceImplId, levels, levelCount, mb.ruleInterner, gArena);
    gArena.popTo(mark);
    return pk;
}

/// @brief Insert @p value into a sorted duplicate-free `StrSpan` array (`compareSpans` order).
/// @details Scans in ascending `compareSpans` order, skips duplicates, asserts capacity only on new insertions, shifts trailing elements, and increments @p count.
/// @param out      Caller array of at least @p capacity spans.
/// @param count    Current element count; updated on insertion.
/// @param capacity Maximum capacity allowed for @p out.
/// @param value    Candidate span to insert.
/// @param capMsg   Assertion message if insertion exceeds @p capacity.
/// @return Nothing.
/// @invariant Preserves ascending `compareSpans` order and duplicate freedom; allocates and mints nothing.
/// @see updateAdmissionMapIntegration, isAdmitted, updateAdmissionMapRecursion, fileTwinSecondGoal, goalSeedFixedArguments.
static inline void insertSortedUniqueSpan(StrSpan* out, int32_t& count, int32_t capacity,
        StrSpan value, const char* capMsg) {
    gl::insertSortedUniqueSpan(out, count, capacity, value, capMsg);
}

/// @brief Return whether @p value appears in the sorted `compareSpans` run @p sorted.
/// @details Executes `std::binary_search` over `[sorted, sorted + count)` with `compareSpans` ordering.
/// @param sorted Sorted `StrSpan` array.
/// @param count  Element count in @p sorted.
/// @param value  Target span to test.
/// @return True iff @p value compares equal to some entry in @p sorted.
/// @invariant Pure read; allocates and mints nothing.
/// @see insertSortedUniqueSpan, fullyBoundElement, updateAdmissionMapRecursion.
static inline bool sortedSpansContain(const StrSpan* sorted, int32_t count, StrSpan value) {
    return gl::sortedSpansContain(sorted, count, value);
}

/// @brief Open a child induction scope under @p parentScope and copy its spelling onto @p strings.
/// @details Asserts `!inductionScopeForbiddenAt`, constructs the payload via `inductionScopePayloadScratch`, calls `nameMap.encodePush`, and copies the decoded view onto @p strings so @p outValidity survives later interner mints (`I-3`).
/// @param mb          Owning block whose `nameMap` receives the child scope.
/// @param parentScope Registered parent scope identifier.
/// @param markedChain Chain element spans written into the scope payload.
/// @param chainN      Element count of @p markedChain.
/// @param names       Admitted witness names recorded in the payload.
/// @param nameN       Element count of @p names.
/// @param strings     String-tier scratch arena receiving @p outValidity.
/// @param outValidity Output owned string copy of the opened scope spelling.
/// @return Minted or existing child `NameId` under @p parentScope.
/// @invariant Asserts @p parentScope is neither at/below an `_if_` scope nor a positive-product contradiction scope.
/// @see isAdmitted, updateAdmissionMapRecursion, DisintegrationProcessor::disintegrateExpr2,
///      ScopeSyntax::inductionScopeForbiddenAt.
static inline NameId openInductionScopeScratch(Memory& mb, NameId parentScope,
        const StrSpan* markedChain, int32_t chainN, const StrSpan* names, int32_t nameN,
        ScratchArena& strings, ScratchString& outValidity) {
    assert(!gl::ScopeSyntax::inductionScopeForbiddenAt(mb.nameMap, parentScope, mb.stepHeadContradictionScope)
        && "openInductionScopeScratch: no induction scope opens at or below an _if_ or positive-product contradiction scope");
    const ScratchString payload = gl::ScopeSyntax::inductionScopePayloadScratch(
        strings, markedChain, chainN, names, nameN);
    const NameId opened = mb.nameMap.encodePush(parentScope, StrSpan(payload));
    const StrSpan view = mb.nameMap.decodeView(opened);
    outValidity = copySpanScratch(strings, view);
    return opened;
}

/// @brief Find the first entity index in @p wi matching @p category and @p signature, or `-1`.
/// @details Scans entities in `[0, wi.entityCount())` sequentially for exact span matches on category and signature.
/// @param wi        Loaded instruction record.
/// @param category  Entity category tag (`"and"`, `"existence"`, and so forth).
/// @param signature Entity signature text.
/// @return Zero-based entity index in `[0, wi.entityCount())`, or `-1` when absent.
/// @invariant Pure read; allocates and mints nothing.
/// @see instructionEntityNames, walkInstructionElements.
static inline int32_t findInstructionEntity(const WorkInstruction& wi, StrSpan category, StrSpan signature) {
    const int32_t entityN = wi.entityCount();
    for (int32_t p = 0; p < entityN; ++p)
        if (equalSpans(wi.category(p), category) && equalSpans(wi.signature(p), signature))
            return p;
    return -1;
}

/// @brief Whether entity @p entityIndex of @p wi names @p text directly or through nested `"and"` entities.
/// @details Walks elements of @p entityIndex recursively into any child `"and"` entity, asserting acyclic nesting within `wi.entityCount()`.
/// @param wi          Loaded instruction record.
/// @param entityIndex Starting entity index in @p wi.
/// @param text        Target element text.
/// @param depth       Current recursion depth (default 0; asserted at most `wi.entityCount()`).
/// @return True iff @p text appears directly or inside nested `"and"` entities under @p entityIndex.
/// @invariant Pure read; allocates and mints nothing; asserts acyclic entities.
/// @see findInstructionEntity, forEachEnclosingEntity, catchExistenceEntity.
static inline bool instructionEntityNames(const WorkInstruction& wi, int32_t entityIndex, StrSpan text,
        int32_t depth = 0) {
    return walkInstructionAndSubtree<true, false, false>(wi, entityIndex, nullptr, depth, StrSpan(), StrSpan(),
        [&](StrSpan element) { return equalSpans(element, text); });
}

/// @brief Return the lone argument of @p text that is neither `u_`-prefixed nor `"marker"`, or empty.
/// @details Scans flat canonical arguments of @p text and rejects expressions with zero non-fixed non-marker arguments or two distinct ones.
/// @param text Flat canonical MPL element text.
/// @return Span of the lone open variable inside @p text, or empty `StrSpan`.
/// @invariant Pure read; allocates and mints nothing.
/// @see instructionTextFillsFact.
static inline StrSpan instructionOpenVariable(StrSpan text) {
    const StrSpan marker("marker", 6);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
    StrSpan variable;
    for (int32_t a = 0; a < argN; ++a) {
        if (startsWithSpan(args[a], "u_", 2) || equalSpans(args[a], marker)) continue;
        if (variable.len > 0 && !equalSpans(variable, args[a])) return StrSpan();
        variable = args[a];
    }
    return variable;
}

/// @brief Whether @p text fills its single open variable with @p name to match a statement in @p facts.
/// @details Obtains `instructionOpenVariable(text)`, substitutes `"marker"` -> @p matched and that variable -> @p name, strips `u_` prefixes inside a temporary scratch scope on @p strings, and compares against @p facts.
/// @param strings     String-tier scratch arena for temporary substitution.
/// @param text        Instruction element text (in `u_`-prefixed spelling).
/// @param matched     Replacement for `"marker"`.
/// @param name        Replacement for the open variable of @p text.
/// @param facts       Candidate clean facts.
/// @param factCount   Number of entries in @p facts.
/// @param outVariable Optional output receiving the matched open variable span (into @p text).
/// @return True iff the substituted clean text equals some entry of @p facts.
/// @invariant Mints nothing; temporary string scratch is popped before return.
/// @see instructionOpenVariable, integrationTrialGates, integrationEnclosingFill.
static inline bool instructionTextFillsFact(ScratchArena& strings, StrSpan text, StrSpan matched, StrSpan name,
        const StrSpan* facts, int32_t factCount, StrSpan* outVariable = nullptr) {
    const StrSpan variable = instructionOpenVariable(text);
    if (variable.len == 0) return false;
    ScratchScope probeFrame(strings);
    const StrReplacement pairs[2] = { { StrSpan("marker", 6), matched }, { variable, name } };
    const ScratchString named = replaceKeysScratch(strings, text, pairs, 2);
    const ScratchString probe = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(named));
    for (int32_t x = 0; x < factCount; ++x) {
        if (equalSpans(facts[x], StrSpan(probe))) {
            if (outVariable != nullptr) *outVariable = variable;
            return true;
        }
    }
    return false;
}

/// @brief Walk @p startEntity and every entity enclosing it in @p wi upward once per entity.
/// @details Runs a bounded DFS upward from @p startEntity across entities whose elements name the current signature (`instructionEntityNames`), invoking @p visit once per distinct entity until traversal finishes or @p visit returns true.
/// @tparam Visit Callable `bool(int32_t enclosingEntityIndex)`.
/// @param wi          Loaded instruction record (`wi.entityCount() <= MAX_INSTRUCTION_ENTITIES`, asserted).
/// @param startEntity Initial entity index.
/// @param visit       Visitor returning true to stop traversal.
/// @return True iff @p visit returned true.
/// @invariant Allocates and mints nothing.
/// @see instructionEntityNames, walkInstructionElements, integrationTrialGates, integrationEnclosingFill.
template <typename Visit>
static inline bool forEachEnclosingEntity(const WorkInstruction& wi, int32_t startEntity, Visit&& visit) {
    const int32_t entityN = wi.entityCount();
    assert(entityN <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
        && "forEachEnclosingEntity: entity count exceeds the walk table");
    bool seen[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
    int32_t frontier[ExecutionParameters::MAX_INSTRUCTION_ENTITIES];
    int32_t frontierN = 0;
    frontier[frontierN++] = startEntity;
    seen[startEntity] = true;
    while (frontierN > 0) {
        const int32_t current = frontier[--frontierN];
        if (visit(current)) return true;
        const StrSpan sig = wi.signature(current);
        for (int32_t p = 0; p < entityN; ++p) {
            if (seen[p] || !instructionEntityNames(wi, p, sig)) continue;
            seen[p] = true;
            frontier[frontierN++] = p;
        }
    }
    return false;
}

/// @brief Walk leaf or side elements of @p entityIndex across nested `"and"` entities while skipping @p skipA / @p skipB.
/// @details When @p andSidesOnly is true and @p entityIndex is `"and"`, walks its elements recursively without requiring top-level `"and"` wrappers; otherwise inspects sides of @p entityIndex (optionally visiting `"and"` side signatures first when @p visitDirectAndSide is true), descending once per reachable `"and"` entity.
/// @tparam Visit Callable `bool(StrSpan elementText)`.
/// @param wi                 Loaded instruction record (`wi.entityCount() <= MAX_INSTRUCTION_ENTITIES`, asserted).
/// @param entityIndex        Starting entity index.
/// @param skipA              First skipped element text (or empty).
/// @param skipB              Second skipped element text (or empty).
/// @param andSidesOnly       If true, restrict visitation to `"and"` subtrees (directly on an `"and"` entity, or `"and"` sides of a non-`"and"` entity).
/// @param visitDirectAndSide If true, invoke @p visit on a top-level side that names an `"and"` entity before descending into it.
/// @param visit              Visitor returning true to stop traversal.
/// @return True iff @p visit returned true.
/// @invariant Allocates and mints nothing; asserts acyclic `"and"` structure.
/// @see findInstructionEntity, forEachEnclosingEntity, integrationTrialGates, integrationEnclosingFill.
template <typename Visit>
static inline bool walkInstructionElements(const WorkInstruction& wi, int32_t entityIndex,
        StrSpan skipA, StrSpan skipB, bool andSidesOnly, bool visitDirectAndSide, Visit&& visit) {
    assert(wi.entityCount() <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
        && "walkInstructionElements: entity count exceeds the walk table");
    bool walked[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
    if (andSidesOnly && equalSpans(wi.category(entityIndex), StrSpan("and", 3)))
        return walkInstructionAndSubtree<false, true, true>(wi, entityIndex, walked, 0, skipA, skipB, visit);
    for (int32_t j = 0; j < wi.elemCount(entityIndex); ++j) {
        const StrSpan side = wi.elemAt(entityIndex, j);
        if ((skipA.len > 0 && equalSpans(side, skipA))
            || (skipB.len > 0 && equalSpans(side, skipB))) {
            continue;
        }
        const int32_t a = findInstructionEntity(wi, StrSpan("and", 3), side);
        if (a >= 0) {
            if (visitDirectAndSide && visit(side)) return true;
            if (!walked[a] && walkInstructionAndSubtree<false, true, true>(wi, a, walked, 0, skipA, skipB, visit))
                return true;
            continue;
        }
        if (!andSidesOnly && visit(side)) return true;
    }
    return false;
}

/// @brief Visit each filler element of a side existence attached to @p existenceEntity in @p wi.
/// @details Walks elements of @p existenceEntity skipping @p key, looks up child `"existence"` entities, and invokes @p visit(fillerEntity, fillerElement) in element order until @p visit returns true.
/// @tparam Visit          Callable `bool(int32_t fillerEntity, StrSpan fillerElement)`.
/// @param wi              Loaded instruction record.
/// @param existenceEntity Existence entity index referencing @p key.
/// @param key             Matched key text skipped during element walk.
/// @param visit           Visitor returning true to stop iteration.
/// @return True iff @p visit returned true.
/// @invariant Pure read; allocates and mints nothing.
/// @see walkInstructionElements, integrationTrialGates, integrationEnclosingFill.
template <typename Visit>
static inline bool forEachBesideExistenceFiller(const WorkInstruction& wi, int32_t existenceEntity,
        StrSpan key, Visit&& visit) {
    return walkInstructionElements(wi, existenceEntity, key, StrSpan(), /*andSidesOnly=*/false,
            /*visitDirectAndSide=*/false, [&](StrSpan element) {
        const int32_t fillerEntity = findInstructionEntity(wi, StrSpan("existence", 9), element);
        if (fillerEntity < 0) return false;
        for (int32_t i = 0; i < wi.elemCount(fillerEntity); ++i) {
            if (visit(fillerEntity, wi.elemAt(fillerEntity, i))) return true;
        }
        return false;
    });
}

/// @brief Visit candidate texts on @p existenceEntity and every enclosing entity in @p wi.
/// @details Traverses @p existenceEntity and ancestors via `forEachEnclosingEntity`, visiting each non-@p key signature and elements from `walkInstructionElements` with @p visitDirectAndSide until @p visit returns true.
/// @tparam Visit              Callable `bool(int32_t entityIndex, StrSpan text)`.
/// @param wi                 Loaded instruction record.
/// @param existenceEntity    Starting existence entity index.
/// @param key                Matched key text excluded from visited texts.
/// @param visitDirectAndSide Forwarded to `walkInstructionElements`.
/// @param visit              Visitor returning true to stop traversal.
/// @return True iff @p visit returned true.
/// @invariant Pure read; allocates and mints nothing.
/// @see forEachEnclosingEntity, integrationTrialGates, integrationEnclosingFill.
template <typename Visit>
static inline bool forEachEnclosingInstructionText(const WorkInstruction& wi, int32_t existenceEntity,
        StrSpan key, bool visitDirectAndSide, Visit&& visit) {
    return forEachEnclosingEntity(wi, existenceEntity, [&](int32_t current) {
        return (!equalSpans(wi.signature(current), key) && visit(current, wi.signature(current)))
            || walkInstructionElements(wi, current, key, StrSpan(), /*andSidesOnly=*/false,
                visitDirectAndSide, [&](StrSpan text) { return visit(current, text); });
    });
}

/// @brief Which level of the matched integration instruction an enclosing
        ///        witness fills when a witness nested in it is admitted under
        ///        an integration key (D-482).
        ///
        /// @details
        /// A nested witness @p descendant was matched by a key of
        /// `admissionMapIntegration` (route 3) through the marked constituent
        /// @p markedExpr. Its admission may carry an enclosing witness of the
        /// same source along only when that witness has a place in the matched
        /// instruction. Reads every instruction stored under the keys that
        /// canonically match @p markedExpr at @p validityName (owned there or at a strict ancestor) and takes in each
        /// the existence entities that list the key, directly or through an
        /// and on one of their sides.
        ///
        /// A text of the instruction fills a variable when its one argument
        /// that is neither fixed (`u_`) nor the marker is that variable and the
        /// text, with the marker read as @p descendant and the variable as
        /// @p enclosing and the `u_` prefixes stripped, is one of @p facts.
        ///
        /// Above (`kEnclosingFillAbove`): a text of the key's existence or of an
        /// entity enclosing it — its signature, a side, or an element of an and
        /// below a side, other than the key — fills a variable. Such a variable
        /// is bound before the key's existence (a goal's output, an enclosing
        /// existence's witness), so the enclosing witness leads up to the
        /// nested admission.
        ///
        /// Beside (`kEnclosingFillBeside`): a side of an existence entity that
        /// stands on a side of the key's existence, directly or inside an and
        /// below a side, fills that existence's bound variable. The enclosing witness is then constructed after the key's
        /// witness (the gates it takes on are `integrationTrialGates` on a
        /// coadmission route).
        ///
        /// Above wins over beside in any matched instruction; with no fill the
        /// result is `kEnclosingFillNone`.
        ///
        /// @param mb           Owning block.
        /// @param markedExpr   Marked constituent of @p descendant, bare form
        ///                     (the marked text the route-3 probe receives).
        /// @param validityName Registered scope of the admission.
        /// @param enclosing    Name of the enclosing witness in @p facts.
        /// @param descendant   Name of the nested witness in @p facts; it stands
        ///                     for the marker.
        /// @param facts        The constituents of the witnesses from
        ///                     @p descendant up to @p enclosing, in their
        ///                     spelling.
        /// @param factCount    Number of @p facts (positive).
        /// @param linked       The route's linked arguments: an instruction
        ///                     the witness-link gate refuses is skipped
        ///                     (D-529). Null when
        ///                     @p linkedCount is 0.
        /// @param linkedCount  Number of @p linked.
        /// @param arriving     The existence being disintegrated, or null
        ///                     outside a disintegration route: a copy bound to
        ///                     one premise that refuses it is skipped
        ///                     (D-578, D-579).
        /// @return `kEnclosingFillNone`, `kEnclosingFillAbove` or
        ///         `kEnclosingFillBeside`.
        /// @invariant Pure probe: mints nothing and writes no record.
        /// @see integrationTrialGates, isAdmittedIntegration,
        ///      DisintegrationProcessor::disintegrateExpr2, I-252.
int32_t integrationEnclosingFill(Memory& mb,
            StrSpan markedExpr,
            StrSpan validityName,
            StrSpan enclosing,
            StrSpan descendant,
            const StrSpan* facts,
            int32_t factCount,
            const StrSpan* linked = nullptr, int32_t linkedCount = 0,
            const StrSpan* arriving = nullptr) {
            assert(enclosing.len > 0 && descendant.len > 0 && facts != nullptr && factCount > 0
                && "integrationEnclosingFill: a nested admission names both witnesses and their facts");
            bool above = false;
            bool beside = false;
            forEachAdmittingRouteInstruction(mb, markedExpr, validityName, linked, linkedCount, arriving,
                    [&](NameId, StrSpan key, WorkInstruction& wi, ScratchArena& strings) {
                const int32_t entityN = wi.entityCount();
                const auto fills = [&](StrSpan text) {
                    return instructionTextFillsFact(strings, text, descendant, enclosing, facts, factCount);
                };
                for (int32_t e = 0; e < entityN; ++e) {
                    if (!equalSpans(wi.category(e), StrSpan("existence", 9))
                            || !instructionEntityNames(wi, e, key))
                        continue;
                    if (forEachEnclosingInstructionText(wi, e, key, /*visitDirectAndSide=*/false,
                            [&](int32_t, StrSpan text) { return fills(text); })) {
                        above = true;
                        return false;
                    }
                    if (!beside) {
                        beside = forEachBesideExistenceFiller(wi, e, key,
                            [&](int32_t, StrSpan filler) { return fills(filler); });
                    }
                }
                return true;
            });
            return above ? kEnclosingFillAbove : (beside ? kEnclosingFillBeside : kEnclosingFillNone);
        }

/// @brief Whether a route-5 admission of a nested witness reaches each of
        ///        its unadmitted enclosing witnesses through the facts that
        ///        link them (D-501).
        ///
        /// @details
        /// A double-marker key carries no instruction, so an enclosing witness
        /// has no place in one (`integrationEnclosingFill` is route 3's
        /// test). It comes along with the nested witness @p descendant when
        /// @p facts link it to that witness: starting from @p descendant, a
        /// fact one of whose arguments is a reached name reaches every
        /// enclosing name among its arguments, until a pass reaches nothing
        /// new. In G3's step block D1's innermost constituent `in3[r,p,b,+]`
        /// reaches `r`, and `t`'s constituent `and30[q,b,t,*,r,a,+,N]` then
        /// reaches `t` and `q`. Only the witness names link: a fixed argument
        /// shared by two facts is never one of the names.
        ///
        /// @param descendant     Name of the nested witness in @p facts.
        /// @param enclosing      Names of the unadmitted enclosing witnesses,
        ///                       from the nested witness's parent outwards.
        /// @param enclosingCount Number of @p enclosing (1 to
        ///                       `MAX_INSTRUCTION_ELEMENTS`, asserted).
        /// @param facts          The constituents of @p descendant and of the
        ///                       enclosing witnesses, in their spelling.
        /// @param factCount      Number of @p facts (positive).
        /// @return True iff every enclosing witness is reached.
        /// @invariant Pure: reads the spans only and allocates nothing.
        /// @see integrationEnclosingFill, isAdmittedIntegrationDouble,
        ///      DisintegrationProcessor::disintegrateExpr2.
static bool doubleMarkerEnclosingLinked(StrSpan descendant, const StrSpan* enclosing,
            int32_t enclosingCount, const StrSpan* facts, int32_t factCount) {
            assert(descendant.len > 0 && enclosing != nullptr && facts != nullptr && factCount > 0
                && enclosingCount > 0 && enclosingCount <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "doubleMarkerEnclosingLinked: a nested admission names its enclosing witnesses and their facts");
            bool reached[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS] = {};
            int32_t reachedCount = 0;
            bool grew = true;
            while (grew && reachedCount < enclosingCount) {
                grew = false;
                for (int32_t f = 0; f < factCount; ++f) {
                    StrSpan args[ExecutionParameters::MAX_ARITY];
                    const int32_t n = getArgsSpans(facts[f], args, ExecutionParameters::MAX_ARITY);
                    bool touches = false;
                    for (int32_t i = 0; i < n && !touches; ++i) {
                        touches = equalSpans(args[i], descendant);
                        for (int32_t e = 0; e < enclosingCount && !touches; ++e)
                            touches = reached[e] && equalSpans(args[i], enclosing[e]);
                    }
                    if (!touches) continue;
                    for (int32_t i = 0; i < n; ++i)
                        for (int32_t e = 0; e < enclosingCount; ++e)
                            if (!reached[e] && equalSpans(args[i], enclosing[e])) {
                                reached[e] = true;
                                ++reachedCount;
                                grew = true;
                            }
                }
            }
            return reachedCount == enclosingCount;
        }

private:
struct EvaluatedAdmissionRecord {
    int32_t keyN = 0;
    int32_t remN = 0;
    int maxAdmissionDepth = 0;
    int maxSecondaryNumber = 0;
    uint8_t flagByte = 0;
    bool hypothesisChain = false;
    StrSpan keyVec[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
    StrSpan remVec[ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
    StrSpan eatVars[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
    int32_t eatN = 0;
};

/// @brief Compute unique witness split spans (@p part0, @p part1) and look up @p selectedKey in `admissionMap`.
/// @details Locates the single occurrence of @p varS inside @p exprS (asserting uniqueness), splits @p exprS into prefix @p part0 and suffix @p part1, and returns the cold bucket row id for @p selectedKey in `mb.overallHashMemory.admissionMap`.
/// @param mb          Target logic block.
/// @param exprS       Expression containing @p varS once (asserted).
/// @param varS        Witness variable token.
/// @param selectedKey Non-zero template/scope key.
/// @param part0       Prefix span before @p varS in @p exprS.
/// @param part1       Suffix span after @p varS in @p exprS.
/// @return Cold bucket row id in `mb.overallHashMemory.admissionMap`, or `0` if absent.
/// @invariant Read-only; zero heap allocation.
/// @see evaluateAdmissionRecord, probeAdmittedKey, isAdmittedKey.
static inline int32_t prepareAlgebraKeyLookup(const Memory& mb,
            StrSpan exprS,
            StrSpan varS,
            int64_t selectedKey,
            StrSpan& part0,
            StrSpan& part1) {
            const int32_t fpos = findSpanFrom(exprS, varS, 0);
            assert(fpos >= 0);
            const int32_t fpos2 = findSpanFrom(exprS, varS, fpos + varS.len);
            assert(fpos2 < 0);
            part0 = StrSpan(exprS.ptr, fpos);
            part1 = StrSpan(exprS.ptr + fpos + varS.len, exprS.len - fpos - varS.len);
            return mb.overallHashMemory.admissionMap.lookup(selectedKey);
        }

/// @brief Evaluate one admission blob record for witness suitability and replacement extraction.
/// @details Checks recursion-ownership gates (`chainHoldsOriginal`), active induction hypothesis
/// slot/scope gates, depth and secondary budgets, and optionally extracts all matching replacement
/// variables in `sArena` after applying `canonicalAdmissionChain` and `inductionChainOnPath` filtering.
/// When @p probeEarlyReturn is true and `!pathChecked`, returns true immediately before touching @p sArena,
/// matching the fast probe short-circuit without changing evaluation semantics.
/// @param mb                Target logic block.
/// @param blobBytes         Serialized `AdmissionValueBlobView` byte buffer.
/// @param blobLength        Byte length of @p blobBytes.
/// @param exprS             Expression containing @p varS once.
/// @param varS              Witness variable token.
/// @param part0             Prefix span of @p exprS before @p varS.
/// @param part1             Suffix span of @p exprS after @p varS.
/// @param markedPk          Packed admission template key.
/// @param ownerScope        Resolved owner validity `NameId`.
/// @param comparisonScope   Scope at which chain and recursion guards apply.
/// @param metrics           Optional temporary-witness metrics.
/// @param inductionAllowed  Whether recursion-owned values may admit without holding original non-numbers.
/// @param inductionOriginal Original expression for recursion-owned chains.
/// @param probeEarlyReturn  True in read-only probe mode to preserve the fast `!pathChecked` exit.
/// @param sArena            String scratch arena keeping output spans in @p rec alive.
/// @param rec               Output decoded record and matching @p eatVars when returning true.
/// @return True iff the record admits the witness.
/// @invariant Read-only; zero heap allocation.
/// @see probeAdmittedKey, isAdmittedKey, prepareAlgebraKeyLookup.
inline bool evaluateAdmissionRecord(Memory& mb,
            const char* blobBytes,
            int32_t blobLength,
            StrSpan exprS,
            StrSpan varS,
            StrSpan part0,
            StrSpan part1,
            int64_t markedPk,
            NameId ownerScope,
            NameId comparisonScope,
            const WitnessAdmissionMetrics* metrics,
            bool inductionAllowed,
            StrSpan inductionOriginal,
            bool probeEarlyReturn,
            ScratchArena& sArena,
            EvaluatedAdmissionRecord& rec) {
            const AdmissionValueBlobView v(blobBytes, blobLength);
            rec.keyN = v.keyCount();
            assert(rec.keyN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
            rec.remN = v.remCount();
            assert(rec.remN <= ExecutionParameters::MAX_ADMISSION_REM_ARGS);
            rec.maxAdmissionDepth = v.depth();
            rec.maxSecondaryNumber = v.sec();
            rec.flagByte = v.flagByte();
            const bool partOfRecursion = v.isRecursionOwned();
            // A recursion-owned value serves only a disintegration whose
            // original has numbers as its only arguments; it neither admits
            // nor moves its chain otherwise (I-285). The exception is an
            // original whose other arguments the chain itself holds, such as
            // the product of two values the hypothesis already filled (D-782).
            bool chainHeldOriginal = false;
            if (partOfRecursion && !inductionAllowed) {
                StrSpan held[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                for (int32_t r = 0; r < rec.remN; ++r) held[r] = mb.valueInterner.decodeView(v.remId(r));
                if (!chainHoldsOriginal(mb, inductionOriginal, held, rec.remN, comparisonScope)) return false;
                chainHeldOriginal = true;
            }
            // The generation limit of the witness this value admits. A
            // chain-held original is the chain's next premise, built on a
            // value the chain already filled, so its witness stands one
            // generation above that value: the batch cap limits it, and the
            // value's own depth (`inductionMaxAdmissionDepth` for the
            // hypothesis's values) only when it is larger. Every other
            // original keeps the stored depth, and the advanced chain keeps
            // the stored depth (`rec.maxAdmissionDepth`) in every case
            // (D-1026, I-285).
            const int depthLimit = chainHeldOriginal
                ? std::max(rec.maxAdmissionDepth, parameters.maxIterationNumberVariable)
                : rec.maxAdmissionDepth;
            rec.hypothesisChain = v.inductionHypothesis();
            const int32_t eatSlot = Codec<StatementKey>::decode(markedPk).orig;
            if (rec.hypothesisChain
                && (gl::ScopeSyntax::inductionEatingPosition(mb.nameMap, comparisonScope) != ownerScope
                    || !mb.inductionSlotOpen(comparisonScope, eatSlot)
                    || mb.inductionTreeSettled(comparisonScope)
                    || gl::ScopeSyntax::inductionScopeForbiddenAt(mb.nameMap, comparisonScope,
                        mb.stepHeadContradictionScope))) {
                return false;
            }

            const int mn = metrics ? metrics->generation : admissionPolicy.extractMaxIterationNumber(varS);
            // The constituent lives at the comparison scope, where its
            // canonical text was made; its unknowns are counted there
            // (D-1040).
            const int cnt = metrics ? metrics->secondaryCount
                : admissionPolicy.countPatternOccurrences(exprS, mb, comparisonScope);

            if (mn > depthLimit || cnt > parameters.maxNumberSecondaryVariables) {
                return false;
            }
            const bool pathChecked = rec.hypothesisChain
                && gl::ScopeSyntax::atOrBelowInductionScope(mb.nameMap, comparisonScope);
            if (probeEarlyReturn && !pathChecked) {
                return true;
            }

            for (int32_t e = 0; e < rec.keyN; ++e) {
                const StrSpan dv = mb.valueInterner.decodeView(v.keyId(e));
                rec.keyVec[e] = StrSpan(copySpanScratch(sArena, dv));
            }
            for (int32_t r = 0; r < rec.remN; ++r) {
                const StrSpan dv = mb.valueInterner.decodeView(v.remId(r));
                rec.remVec[r] = StrSpan(copySpanScratch(sArena, dv));
            }
            bool excludedAnchor = false;
            rec.remN = canonicalTemplates.canonicalAdmissionChain(mb, rec.keyVec, rec.keyN, rec.remVec, rec.remN,
                comparisonScope, sArena, rec.keyVec, rec.remVec, excludedAnchor);

            rec.eatN = 0;
            int32_t matchedN = 0;
            for (int32_t e = 0; e < rec.keyN; ++e) {
                const StrSpan element = rec.keyVec[e];
                bool startsOk = false;
                if (element.len >= part0.len) {
                    startsOk = compareSpans(StrSpan(element.ptr, part0.len), part0) == 0;
                }
                bool endsOk = false;
                if (element.len >= part1.len) {
                    const int32_t off = element.len - part1.len;
                    endsOk = compareSpans(StrSpan(element.ptr + off, part1.len), part1) == 0;
                }
                if (!(startsOk && endsOk)) continue;
                assert(element.len >= part0.len + part1.len && "admission-key element overlap: part0/part1 must not overlap");
                const StrSpan varForRepl(element.ptr + part0.len,
                    element.len - part0.len - part1.len);
                ++matchedN;
                if (pathChecked) {
                    StrSpan marked[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    for (int32_t k = 0; k < rec.keyN; ++k)
                        marked[k] = StrSpan(markArgScratch(sArena, rec.keyVec[k], varForRepl));
                    if (gl::ScopeSyntax::inductionChainOnPath(mb.nameMap, comparisonScope, marked, rec.keyN))
                        continue;
                }
                rec.eatVars[rec.eatN++] = varForRepl;
            }
            if (rec.hypothesisChain && matchedN != 0 && rec.eatN == 0) return false;
            return true;
        }

/// @brief Build witness/scope/canonical/query scratch strings shared by algebra probe and commit entry points.
/// @details Copies @p var and @p validityName onto @p strings and computes the canonicalized admission text forms of @p expr and @p markedExpr at @p comparisonScope for exact lookup and canonical matching.
/// @param mb              Target logic block.
/// @param expr            Constituent expression.
/// @param var             Witness variable token.
/// @param markedExpr      Marked template expression.
/// @param validityName    Owner validity scope spelling.
/// @param comparisonScope Scope used for canonicalization.
/// @param strings         String scratch arena receiving outputs.
/// @param witness         Copied @p var string.
/// @param scope           Copied @p validityName string.
/// @param canonical       Canonicalized admission form of @p expr.
/// @param query           Canonicalized admission form of @p markedExpr.
/// @return Void.
/// @invariant Zero heap allocation.
/// @see probeAdmitted, isAdmitted.
inline void prepareAlgebraQueryStrings(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            NameId comparisonScope,
            ScratchArena& strings,
            ScratchString& witness,
            ScratchString& scope,
            ScratchString& canonical,
            ScratchString& query) {
            witness = copySpanScratch(strings, var);
            scope = copySpanScratch(strings, validityName);
            canonical = canonicalTemplates.canonicalAdmissionText(mb, expr, comparisonScope, strings, false, StrSpan(witness));
            query = canonicalTemplates.canonicalAdmissionText(mb, markedExpr, comparisonScope, strings);
        }

/// @brief Read-only probe of one pre-selected algebra/recursion admission key (`selectedKey != 0`).
/// @details Peeks `admissionMap` records in place and evaluates them via `evaluateAdmissionRecord`
/// without opening induction scopes or calling `updateAdmissionMap`.
/// @param mb                Target logic block.
/// @param expr              Expression containing @p var once.
/// @param var               Witness variable token.
/// @param metrics           Optional temporary-witness metrics.
/// @param selectedKey       Packed non-zero template/scope key (`!= 0`).
/// @param ownerScope        Resolved owner validity `NameId`.
/// @param comparisonScope   Scope at which chain/recursion guards apply.
/// @param inductionAllowed  Whether induction hypothesis advancement is allowed.
/// @param inductionOriginal Original expression for recursion-owned chains.
/// @return True iff @p selectedKey admits @p var without side effects.
/// @invariant `selectedKey != 0`; read-only; non-recursive; zero heap allocation.
/// @see probeAdmitted, isAdmittedKey, evaluateAdmissionRecord.
inline bool probeAdmittedKey(Memory& mb,
            StrSpan expr,
            StrSpan var,
            const WitnessAdmissionMetrics* metrics,
            int64_t selectedKey, NameId ownerScope, NameId comparisonScope,
            bool inductionAllowed, StrSpan inductionOriginal) {
            assert(selectedKey != 0 && "probeAdmittedKey: requires non-zero selectedKey");
            RT_SCOPE_HERE("UA_KEY");
            StrSpan part0, part1;
            const int32_t admittedId = prepareAlgebraKeyLookup(mb, expr, var, selectedKey, part0, part1);
            if (admittedId == 0) return false;
            ScratchArena& gArena = workerGenScratch();
            const ArenaOffset gMark = gArena.cursor();
            ScratchArena& sArena = workerStringScratch();
            const int32_t runN = mb.overallHashMemory.admissionMap.runLen(admittedId);
            for (int32_t i = 0; i < runN; ++i) {
                ScratchScope tupleScope(sArena);
                int32_t blobLength = 0;
                const char* blobBytes = mb.overallHashMemory.admissionMap.peekRecordBytes(
                    admittedId, i, blobLength, gArena);
                EvaluatedAdmissionRecord rec;
                if (evaluateAdmissionRecord(mb, blobBytes, blobLength, expr, var, part0, part1,
                        selectedKey, ownerScope, comparisonScope, metrics, inductionAllowed,
                        inductionOriginal, /*probeEarlyReturn=*/true, sArena, rec)) {
                    gArena.popTo(gMark);
                    return true;
                }
            }
            gArena.popTo(gMark);
            return false;
        }

/// @brief Commit one pre-selected algebra/recursion admission key (`selectedKey != 0`).
/// @details Evaluates canonical admission records for @p selectedKey, updates metrics, opens
/// induction scopes on hypothesis eats, and advances remaining chains via
/// `updateAdmissionMap` without recursing into `isAdmitted`.
/// @param mb                Target logic block.
/// @param expr              Expression containing @p var once.
/// @param var               Witness variable token.
/// @param markedExpr        Marked template expression.
/// @param validityName      Owner validity scope spelling.
/// @param metrics           Optional instrumentation counters.
/// @param selectedKey       Packed non-zero template/scope key (`!= 0`).
/// @param ownerScope        Resolved `NameId` of @p validityName.
/// @param comparisonScope   Scope at which chain/recursion guards apply.
/// @param inductionAllowed  Whether induction hypothesis advancement is allowed.
/// @param inductionScopes   Sink receiving opened induction scopes on commit.
/// @param inductionOriginal Original expression for recursion-owned chains.
/// @return True iff @p selectedKey admits the witness.
/// @invariant `selectedKey != 0`; non-recursive; zero heap allocation.
/// @see isAdmitted, updateAdmissionMap, evaluateAdmissionRecord.
inline bool isAdmittedKey(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics,
            int64_t selectedKey, NameId ownerScope, NameId comparisonScope,
            bool inductionAllowed, InductionScopeSink* inductionScopes, StrSpan inductionOriginal) {
            (void)markedExpr;
            assert(selectedKey != 0 && "isAdmittedKey: requires non-zero selectedKey");
            RT_SCOPE_HERE("UA_KEY");
            bool result = false;

            StrSpan part0, part1;
            const int32_t admittedId = prepareAlgebraKeyLookup(mb, expr, var, selectedKey, part0, part1);
            if (admittedId == 0) {
                return result;
            }

            ScratchArena& gArena = workerGenScratch();
            const ArenaOffset gMark = gArena.cursor();
            struct AdmBlob { ArenaOffset off; int32_t len; };
            DirtyState blobsDirty = DirtyState::Clean;
            PagedVector<AdmBlob> blobs(&gArena, &blobsDirty);
            const int32_t runN = mb.overallHashMemory.admissionMap.runLen(admittedId);
            bool keyHasRecursionStatus = false;
            for (int32_t j = 0; j < runN; ++j) {
                int32_t bl = 0;
                const char* bp = mb.overallHashMemory.admissionMap.peekRecordBytes(
                    admittedId, j, bl, gArena);
                keyHasRecursionStatus |= AdmissionValueBlobView(bp, bl).hasRecursionStatus();
                const ArenaOffset off = gArena.alloc(bl, 1);
                std::memcpy(gArena.resolve(off), bp, static_cast<std::size_t>(bl));
                blobs.push_back(AdmBlob{ off, bl });
            }
            ScratchArena& sArena = workerStringScratch();

            for (int32_t i = 0; i < runN; ++i) {
                ScratchScope tupleScope(sArena);
                const int32_t blobLength = blobs[i].len;
                const char* blobBytes = gArena.resolve(blobs[i].off);
                EvaluatedAdmissionRecord rec;
                if (!evaluateAdmissionRecord(mb, blobBytes, blobLength, expr, var, part0, part1,
                        selectedKey, ownerScope, comparisonScope, metrics, inductionAllowed,
                        inductionOriginal, /*probeEarlyReturn=*/false, sArena, rec)) {
                    continue;
                }
                result = true;
                if (keyHasRecursionStatus) {
                    mb.overallHashMemory.productsOfRecursionIds.mint(mb.nameMap.encode(var));
                }
                const int32_t eatSlot = Codec<StatementKey>::decode(selectedKey).orig;
                if (rec.hypothesisChain && rec.eatN != 0) {
                    mb.recordInductionEat(comparisonScope, eatSlot);
                }

                for (int32_t k = 0; k < rec.eatN; ++k) {
                    const StrSpan varForRepl = rec.eatVars[k];
                    StrReplacement rp[1];
                    rp[0].key = varForRepl;
                    rp[0].value = var;

                    StrSpan replKey[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    for (int32_t r = 0; r < rec.keyN; ++r)
                        replKey[r] = StrSpan(replaceKeysScratch(sArena, rec.keyVec[r], rp, 1));

                    StrSpan newRem[ExecutionParameters::MAX_ADMISSION_REM_ARGS + 1];
                    int32_t newRemN = rec.remN;
                    for (int32_t r = 0; r < rec.remN; ++r) newRem[r] = rec.remVec[r];
                    insertSortedUniqueSpan(newRem, newRemN, ExecutionParameters::MAX_ADMISSION_REM_ARGS + 1,
                        var, "isAdmitted: remaining args exceed MAX_ADMISSION_REM_ARGS + 1");

                    StrSpan chainScope(validityName);
                    ScratchString inductionValidity;
                    if (rec.hypothesisChain) {
                        assert(inductionScopes != nullptr
                            && "isAdmitted: an eat of the induction hypothesis needs a scope sink");
                        StrSpan marked[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                        for (int32_t km = 0; km < rec.keyN; ++km)
                            marked[km] = StrSpan(markArgScratch(sArena, rec.keyVec[km], varForRepl));
                        const StrSpan names[1] = { var };
                        const NameId inductionScope = openInductionScopeScratch(
                            mb, comparisonScope, marked, rec.keyN, names, 1, sArena, inductionValidity);
                        inductionScopes->add(inductionScope);
                        chainScope = StrSpan(inductionValidity);
                        assert(inductionScopes->hypothesisDemands != nullptr
                            && "isAdmitted: an eat of the induction hypothesis needs a demand channel");
                        forEachBoundHypothesisDemand(mb, replKey, rec.keyN, newRem, newRemN, [&](StrSpan element) {
                            inductionScopes->hypothesisDemands->append(element, chainScope,
                                mb.ruleInterner.decodeView(mb.recursionAuxyImplId));
                        });
                    }

                    updateAdmissionMapNoDrain(mb,
                        replKey, rec.keyN,
                        newRem, newRemN,
                        rec.maxAdmissionDepth,
                        rec.maxSecondaryNumber,
                        static_cast<uint8_t>(rec.flagByte & ~kAdmissionRecursionStatusFlag),
                        chainScope);
                }
            }
            gArena.popTo(gMark);

            return result;
        }

/// @brief Read-only disintegration-side probe at a single validity scope without mutating admission state.
/// @details Resolves @p ownerScope (defaulting @p comparisonScope when 0) and probes either a
/// pre-selected key or exact/canonical `admissionMap` template matches through `probeAdmittedKey`,
/// never invoking `updateAdmissionMap`.
/// @param mb                Owning LB.
/// @param expr              Constituent expression.
/// @param var               Witness/replacement variable.
/// @param markedExpr        Marked template form.
/// @param validityName      Owner validity scope spelling.
/// @param metrics           Optional temporary-witness budgets.
/// @param selectedKey       Already-matched template key, or `0`.
/// @param comparisonScope   Scope at which chain/recursion guards apply, or `0`.
/// @param inductionAllowed  Whether recursion-owned values may admit.
/// @param inductionOriginal Original expression for recursion-owned chains.
/// @return True iff at least one matching admission slot admits the probe.
/// @invariant Read-only; never calls `updateAdmissionMap` or `isAdmittedKey`.
/// @see isAdmitted, probeAdmittedKey, probeAdmittedIncludingAncestors.
inline bool probeAdmitted(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics = nullptr,
            int64_t selectedKey = 0, NameId comparisonScope = 0,
            bool inductionAllowed = true, StrSpan inductionOriginal = StrSpan()) {
            NameId ownerScope = 0;
            if (!resolveAlgebraAdmissionScopes(mb, validityName, ownerScope, comparisonScope)) return false;
            if (selectedKey != 0) {
                return probeAdmittedKey(mb, expr, var, metrics, selectedKey,
                    ownerScope, comparisonScope, inductionAllowed, inductionOriginal);
            }
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            ScratchString witness, scope, canonical, query;
            prepareAlgebraQueryStrings(mb, expr, var, markedExpr, validityName, comparisonScope,
                strings, witness, scope, canonical, query);
            const int32_t text = mb.templateInterner.lookup(StrSpan(query));
            if (text != 0 && probeAdmittedKey(mb, StrSpan(canonical), StrSpan(witness), metrics,
                    packInt32Pair(text, ownerScope), ownerScope, comparisonScope,
                    inductionAllowed, inductionOriginal)) {
                return true;
            }
            {
                RT_SCOPE_HERE("UA_MATCH");
                canonicalTemplates.matchingCanonicalTemplates(mb, mb.overallHashMemory.admissionMap,
                    mb.lbMemory.canonicalUses.algebraMatches, StrSpan(query), ownerScope, comparisonScope, matches, arena);
            }
            for (int32_t i = 0; i < matches.size(); ++i) {
                if (probeAdmittedKey(mb, StrSpan(canonical), StrSpan(witness), metrics, matches[i],
                        ownerScope, comparisonScope, inductionAllowed, inductionOriginal)) {
                    return true;
                }
            }
            return false;
        }

        /// @brief Disintegration-side admission check — gates whether a
        /// disintegration head may fire from the given LB.
        ///
        /// @details
        /// Walks `mb.overallHashMemory.admissionMap` for the
        /// `(expression, validity)` pair, looks up the matching
        /// `AdmissionMapValue`s, and checks each against the current
        /// depth / secondary-iteration budget. Returns true iff at
        /// least one admission slot is alive and all sibling premises
        /// of that slot are present in `mb.intLocalEncodedStatementsSet`.
        ///
        /// The depth test admits a witness whose generation is at most the
        /// value's stored depth. A recursion-owned value that serves an
        /// original only because its chain holds the original's other
        /// arguments (@p inductionOriginal, D-782) admits up to the larger of
        /// its stored depth and the batch cap `maxIterationNumberVariable`:
        /// that original is the chain's next premise, one generation above the
        /// chain value it is built on
        /// (D-1026). The advanced chain keeps the stored
        /// depth.
        ///
        /// Companion to `isAdmittedIntegration` for the disintegration
        /// path; revival
        /// from the rejection map (per
        /// [I-22](../../docs/agentic_swdd/30_invariants.md#i-22)) does not clean
        /// the admission entry.
        ///
        /// @param mb           Owning LB.
        /// @param expr         Constituent expression (span source; read-only).
        /// @param var          Witness/replacement variable (span source).
        /// @param markedExpr   Marked template form (span source).
        /// @param validityName Validity scope (span source).
        /// @param metrics      Temporary-witness budgets, or null for permanent text.
        /// @param commit       Apply successful demand updates; false reads scalar
        ///                     record fields directly and creates no update payload or string copies.
        /// @param selectedKey  Optional already-matched template key (`0` to query all matches).
        /// @param comparisonScope Optional comparison scope (`0` to default to owner scope).
        /// @param inductionAllowed Whether a recursion-owned value (flag set)
        ///                     may admit: false when the original expression being disintegrated
        ///                     has an argument that is not a number (`hasOnlyNumberArguments`); an
        ///                     ordinary value admits either way
        ///                     (I-285).
        /// @param inductionScopes Receives, on a commit, the induction scopes
        ///                     the induction hypothesis's values opened (flag
        ///                     `kAdmissionInductionHypothesisFlag`; a recursion-owned value without
        ///                     it opens none): each element of such a chain the constituent fills
        ///                     is one eat of the hypothesis, opens
        ///                     `<comparison scope>_boundary_is_<chain with marker>_<var>` and files
        ///                     the advanced chain there; required on a commit that eats. An eat of
        ///                     the hypothesis whose marked chain already names an induction scope
        ///                     on the comparison scope's path is refused, probe and commit alike
        ///                     (D-519).
        /// @param inductionOriginal The original being disintegrated, or empty:
        ///                     when @p inductionAllowed is false, a recursion-owned value still
        ///                     admits if its chain holds every argument of the original that is
        ///                     not a number (@ref chainHoldsOriginal,
        ///                     D-782), and then up to the batch's generation cap
        ///                     (D-1026).
        /// @return True iff the disintegration head fires on this LB.
        /// @see `isAdmittedIntegration` — integration-side counterpart.
        /// @see [I-22](../../docs/agentic_swdd/30_invariants.md#i-22).
bool isAdmitted(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics = nullptr,
            bool commit = true,
            int64_t selectedKey = 0, NameId comparisonScope = 0,
            bool inductionAllowed = true, InductionScopeSink* inductionScopes = nullptr, StrSpan inductionOriginal = StrSpan()) {
            assert((commit || inductionScopes == nullptr)
                && "isAdmitted: only a commit opens induction scopes");
            if (!commit) {
                return probeAdmitted(mb, expr, var, markedExpr, validityName, metrics,
                    selectedKey, comparisonScope, inductionAllowed, inductionOriginal);
            }
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            const bool admitted = isAdmittedNoDrain(mb, expr, var, markedExpr, validityName,
                metrics, commit, selectedKey, comparisonScope, inductionAllowed, inductionScopes,
                inductionOriginal);
            drainWorkQueue(workQueue);
            return admitted;
        }

/// @brief Tier-2 inner twin of @ref isAdmitted sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Runs `probeAdmitted` when `!commit` or `isAdmittedKey` (`updateAdmissionMapNoDrain`) when committing without creating a top-level work queue.
/// @param mb                Owning LB.
/// @param expr              Constituent expression text.
/// @param var               Witness/replacement variable.
/// @param markedExpr        Marked template form.
/// @param validityName      Target validity scope spelling.
/// @param metrics           Optional temporary-witness metrics.
/// @param commit            Whether to apply demand updates.
/// @param selectedKey       Pre-selected admission key, or `0`.
/// @param comparisonScope   Comparison scope id, or `0`.
/// @param inductionAllowed  Whether recursion-owned entries may admit.
/// @param inductionScopes   Sink receiving opened induction scopes.
/// @param inductionOriginal Original expression for recursion chains.
/// @return True iff at least one matching entry admits.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see isAdmitted, probeAdmitted, StatementMemory::drainWorkQueue.
bool isAdmittedNoDrain(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics = nullptr,
            bool commit = true,
            int64_t selectedKey = 0, NameId comparisonScope = 0,
            bool inductionAllowed = true, InductionScopeSink* inductionScopes = nullptr, StrSpan inductionOriginal = StrSpan()) {
            assert((commit || inductionScopes == nullptr)
                && "isAdmitted: only a commit opens induction scopes");
            if (!commit) {
                return probeAdmitted(mb, expr, var, markedExpr, validityName, metrics,
                    selectedKey, comparisonScope, inductionAllowed, inductionOriginal);
            }
            NameId ownerScope = 0;
            if (!resolveAlgebraAdmissionScopes(mb, validityName, ownerScope, comparisonScope)) return false;
            if (selectedKey == 0) {
                ScratchArena& arena = workerGenScratch();
                ScratchArena& strings = workerStringScratch();
                ScratchScope frame(arena), textFrame(strings);
                DirtyState dirty = DirtyState::Clean;
                PagedVector<int64_t> matches(&arena, &dirty);
                ScratchString witness, scope, canonical, query;
                prepareAlgebraQueryStrings(mb, expr, var, markedExpr, validityName, comparisonScope,
                    strings, witness, scope, canonical, query);
                {
                    RT_SCOPE_HERE("UA_MATCH");
                    canonicalTemplates.matchingCanonicalTemplates(mb, mb.overallHashMemory.admissionMap,
                        mb.lbMemory.canonicalUses.algebraMatches, StrSpan(query), ownerScope, comparisonScope, matches, arena);
                }
                bool admitted = false;
                for (int32_t i = 0; i < matches.size(); ++i) {
                    admitted |= isAdmittedKey(mb, StrSpan(canonical), StrSpan(witness), StrSpan(query),
                        StrSpan(scope), metrics, matches[i], ownerScope, comparisonScope, inductionAllowed,
                        inductionScopes, inductionOriginal);
                }
                return admitted;
            }
            return isAdmittedKey(mb, expr, var, markedExpr, validityName, metrics,
                selectedKey, ownerScope, comparisonScope, inductionAllowed, inductionScopes, inductionOriginal);
        }

public:
/// @brief Read-only ancestor-inclusive twin of @ref probeAdmitted.
/// @details Probes @p validityName first and then each strict ancestor scope (stopping at the first
/// match) via @ref probeAdmitted, never mutating admission maps or opening induction scopes.
/// @param mb                Owning LB.
/// @param expr              Constituent expression (span source; read-only).
/// @param var               Witness/replacement variable (span source).
/// @param markedExpr        Marked template form (span source).
/// @param validityName      Deposit validity scope (span source).
/// @param metrics           Temporary-witness budgets, or null for permanent text.
/// @param inductionAllowed  Whether recursion-owned values may admit (I-285).
/// @param inductionOriginal Original expression being disintegrated, or empty (D-782).
/// @param admittingScope    Receives, on a hit, the validity id of the scope whose key admitted (the
///                          deposit validity or the first strict ancestor that hit); untouched on a miss;
///                          null when the caller does not ask (D-1042).
/// @return True iff the disintegration head is admitted at @p validityName or any strict ancestor.
/// @invariant Read-only; never calls `updateAdmissionMap` or `isAdmitted`.
/// @see probeAdmitted, isAdmittedIncludingAncestors.
inline bool probeAdmittedIncludingAncestors(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics = nullptr,
            bool inductionAllowed = true,
            StrSpan inductionOriginal = StrSpan(),
            NameId* admittingScope = nullptr) {
            if (probeAdmitted(mb, expr, var, markedExpr, validityName, metrics,
                    0, 0, inductionAllowed, inductionOriginal)) {
                if (admittingScope != nullptr) *admittingScope = mb.nameMap.lookup(validityName);
                return true;
            }

            ScratchArena& sArena = workerStringScratch();
            ScratchScope sc(sArena);
            StrSpan owned[ExecutionParameters::MAX_SCOPE_DEPTH];
            const int32_t ancN = gl::ScopeSyntax::copyStrictAncestorSpans(mb, validityName,
                owned, sArena);
            if (ancN == 0) return false;
            const NameId compScope = mb.nameMap.lookup(validityName);
            for (int32_t i = 0; i < ancN; ++i) {
                if (probeAdmitted(mb, expr, var, markedExpr, owned[i], metrics, 0,
                        compScope, inductionAllowed, inductionOriginal)) {
                    if (admittingScope != nullptr) *admittingScope = mb.nameMap.lookup(owned[i]);
                    return true;
                }
            }
            return false;
        }

/// @brief Ancestor-inclusive twin of @ref isAdmitted — probe the
        ///        exact deposit validity first, then every strict ancestor
        ///        scope (D-288).
        ///
        /// @details
        /// A demand key at an ancestor scope demands the product for every
        /// descendant, and a fired (instantiated) key lands at
        /// `deeperOf(subkey constituents)` — for the C8 shape, `main`,
        /// while the witness-minting disintegration deposits inside the
        /// released `_ordis_` branch. The exact-validity probe alone can
        /// therefore never connect the two; this twin closes the gap. The
        /// exact probe runs first (unchanged semantics when it hits), then
        /// the strict ancestors in `strictAncestorSpans`' deterministic
        /// `compareSpans` order, first hit winning. Each hit runs the full
        /// @ref isAdmitted interior against the ANCESTOR validity — the
        /// replKey propagation addresses the key that actually admitted. The
        /// ancestor names are `decodeView` spans copied onto the per-slot
        /// string scratch BEFORE any probe (I-3: an admitting probe's
        /// interior mints).
        ///
        /// @param mb           Owning LB.
        /// @param expr         Constituent expression (span source).
        /// @param var          Witness/replacement variable (span source).
        /// @param markedExpr   Marked template form (span source).
        /// @param validityName Deposit validity scope (span source).
        /// @return True iff the disintegration head is admitted at the
        ///         deposit validity or any strict ancestor of it.
        /// @invariant Misses mint nothing (the walk is non-minting probe
        ///            chains); at most one validity's key admits and is
        ///            consumed.
        /// @see isAdmitted — the exact-validity interior;
        ///      `NameMap::strictAncestorSpans` — the ancestor enumeration.
        /// @param metrics Temporary-witness budgets, or null for permanent text.
        /// @param commit Apply successful demand updates; false is a pure probe.
        /// @param inductionAllowed Whether recursion-owned values may admit;
        /// forwarded to every @ref isAdmitted probe
        /// (I-285).
        /// @param inductionScopes Receives the induction scopes a commit
        /// opened; forwarded to every @ref isAdmitted probe, compared at
        /// @p validityName (D-519).
        /// @param inductionOriginal The original being disintegrated, or
        /// empty; forwarded to every @ref isAdmitted probe
        /// (D-782).
        /// @param admittingScope Receives, on a hit, the validity id of the scope
        /// whose key admitted (the deposit validity or the first strict ancestor
        /// that hit); untouched on a miss; null when the caller does not ask
        /// (D-1042).
bool isAdmittedIncludingAncestors(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics = nullptr,
            bool commit = true,
            bool inductionAllowed = true,
            InductionScopeSink* inductionScopes = nullptr,
            StrSpan inductionOriginal = StrSpan(),
            NameId* admittingScope = nullptr) {
            assert((commit || inductionScopes == nullptr)
                && "isAdmittedIncludingAncestors: only a commit opens induction scopes");
            if (!commit) {
                return probeAdmittedIncludingAncestors(mb, expr, var, markedExpr, validityName, metrics,
                    inductionAllowed, inductionOriginal, admittingScope);
            }
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            const bool admitted = isAdmittedIncludingAncestorsNoDrain(mb, expr, var, markedExpr, validityName,
                metrics, commit, inductionAllowed, inductionScopes, inductionOriginal, admittingScope);
            drainWorkQueue(workQueue);
            return admitted;
        }

/// @brief Tier-2 inner twin of @ref isAdmittedIncludingAncestors sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Runs `probeAdmittedIncludingAncestors` on read-only calls or walks @p validityName and its strict ancestors via `isAdmittedNoDrain` without creating a top-level work queue.
/// @param mb                Owning LB.
/// @param expr              Constituent expression text.
/// @param var               Witness/replacement variable.
/// @param markedExpr        Marked template form.
/// @param validityName      Deposit validity scope spelling.
/// @param metrics           Optional temporary-witness metrics.
/// @param commit            Whether to commit demand updates.
/// @param inductionAllowed  Whether recursion-owned entries may admit.
/// @param inductionScopes   Optional sink for opened induction scopes.
/// @param inductionOriginal Original expression being disintegrated, or empty.
/// @param admittingScope    Receives, on a hit, the validity id of the scope whose key admitted (the
///                          deposit validity or the first strict ancestor that hit); untouched on a miss;
///                          null when the caller does not ask (D-1042).
/// @return True iff admitted at @p validityName or a strict ancestor.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see isAdmittedIncludingAncestors, isAdmittedNoDrain, StatementMemory::drainWorkQueue.
bool isAdmittedIncludingAncestorsNoDrain(Memory& mb,
            StrSpan expr,
            StrSpan var,
            StrSpan markedExpr,
            StrSpan validityName,
            const WitnessAdmissionMetrics* metrics = nullptr,
            bool commit = true,
            bool inductionAllowed = true,
            InductionScopeSink* inductionScopes = nullptr,
            StrSpan inductionOriginal = StrSpan(),
            NameId* admittingScope = nullptr) {
            assert((commit || inductionScopes == nullptr)
                && "isAdmittedIncludingAncestors: only a commit opens induction scopes");
            if (!commit) {
                return probeAdmittedIncludingAncestors(mb, expr, var, markedExpr, validityName, metrics,
                    inductionAllowed, inductionOriginal, admittingScope);
            }
            if (isAdmittedNoDrain(mb, expr, var, markedExpr, validityName, metrics, commit,
                    0, 0, inductionAllowed, inductionScopes, inductionOriginal)) {
                if (admittingScope != nullptr) *admittingScope = mb.nameMap.lookup(validityName);
                return true;
            }

            ScratchArena& sArena = workerStringScratch();
            ScratchScope sc(sArena);
            StrSpan owned[ExecutionParameters::MAX_SCOPE_DEPTH];
            const int32_t ancN = gl::ScopeSyntax::copyStrictAncestorSpans(mb, validityName,
                owned, sArena);
            if (ancN == 0) return false;
            for (int32_t i = 0; i < ancN; ++i) {
                if (isAdmittedNoDrain(mb, expr, var, markedExpr, owned[i], metrics, commit, 0,
                        mb.nameMap.lookup(validityName), inductionAllowed, inductionScopes, inductionOriginal)) {
                    if (admittingScope != nullptr) *admittingScope = mb.nameMap.lookup(owned[i]);
                    return true;
                }
            }
            return false;
        }

/// @brief Whether an induction chain holds every argument of an original
        ///        that is not a number.
        ///
        /// @details
        /// A recursion-owned admission value serves a disintegration only when
        /// the original being disintegrated has numbers as its only arguments
        /// (I-285): a chain must not move for every construction the block
        /// makes over its witnesses. The chain's own values are no such
        /// construction: the product existence ∃z: x·y = z of two values the
        /// hypothesis chain already filled is the next premise of that chain
        /// (D-782). This test decides it: every flat
        /// top-level argument of @p original (a `u_` prefix stripped) is a
        /// number (`isNumberArgument`) or one of the chain's held names
        /// @p held: equal as written, or in one class of @p scope, that is with
        /// equal representatives there
        /// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`, I-218);
        /// and no argument repeats (D-530). An empty original holds nothing.
        ///
        /// @param mb       Owning block (its classes).
        /// @param original The original being disintegrated, or empty.
        /// @param held     The chain's remaining arguments (the names it has
        ///                 filled and the numbers it names).
        /// @param heldN    Their number.
        /// @param scope    The scope whose classes read the names (registered).
        /// @return True iff @p original is nonempty, repeats no argument, and
        ///         each of its arguments is a number or held.
        /// @invariant Allocates and mints nothing.
        /// @see isAdmitted, originalInductionGates, hasOnlyNumberArguments.
bool chainHoldsOriginal(Memory& mb, StrSpan original, const StrSpan* held,
            int32_t heldN, NameId scope) {
            if (original.len == 0 || hasRepeatedArgument(original)) return false;
            assert(scope != 0 && "chainHoldsOriginal: the scope is registered");
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(original, arguments, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argumentN; ++a) {
                if (isNumberArgument(arguments[a])) continue;
                const StrSpan bare = stripUPrefixSpan(arguments[a]);
                const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, bare, scope);
                bool found = false;
                for (int32_t h = 0; h < heldN && !found; ++h)
                    found = equalSpans(held[h], bare) || equalSpans(
                        canonicalTemplates.canonicalArgumentAtScope(mb, held[h], scope), representative);
                if (!found) return false;
            }
            return true;
        }


/// @brief Fill the integration demands a statement deposited at `main`, at
///        an int scope or in a twin successor case satisfies: each distinct
///        argument in turn becomes the marker, and every instruction under a
///        matching key owned at the deposit scope records the value and files
///        its continuation.
///
/// @details
/// The statement fill of route 3. An instruction copy bound to one premise
/// refuses the fill when the expression whose deposit produced the statement
/// names a forbidden variable or a forced witness of a forbidden level
/// (@p arrivingVariables / @p arrivingLevels, the masks
/// `signatureTokenSets` computes; D-579).
/// At `main` such a copy is a root copy: it also refuses unless every free
/// argument of that expression is a number or `rec`, and an accepted fill
/// opens the copy's int scope (`openIntScope`), where the copy continues. At
/// an int scope the scope's own keys fill in place
/// (D-578). In the weak step block's twin successor
/// case (`Memory::twinCaseScopeId`) only the copies bound to the second twin
/// premise fill, as root copies with `rec2` for `rec`
/// (D-589). In a weak step block an instruction whose goal shares no input
/// variable with the arriving expression refuses the fill
/// (@ref sharedInputRefuses, D-783), and so does an instruction whose goal
/// is one of a retired hypothesis's own goals
/// (`CanonicalTemplateMatcher::retiredHypothesisGoal`). In every block an
/// instruction whose marked goal is already served at the deposit scope
/// refuses the fill (@ref instructionGoalServed), as the route-3 commit
/// does.
///
/// @param expression          The deposited statement (any lifetime; copied).
/// @param mb                  The owning LB.
/// @param validityName        The deposit scope; only `main`, int scopes and
///                            the twin successor case fill.
/// @param arrivingVariables   Decimal variables the arriving expression's
///                            signature names, as a mask (0 = none).
/// @param arrivingLevels      Forced-witness levels it names, as a mask (0 = none).
/// @param arrivingNumbersOnly Whether every free argument of the arriving
///                            expression is a number or `rec`
///                            (`hasOnlyNumberFreeArguments`).
/// @param arrivingTwinNumbersOnly Whether every free argument of the arriving
///                            expression is a number or `rec2`, the name of
///                            the twin partner's predecessor: the gate of a
///                            copy bound to the second twin premise
///                            (D-589); unread in a block
///                            without one.
/// @param arriving            The arriving expression, the one whose deposit
///                            or disintegration produced @p expression, for
///                            the shared-input check; null when no arriving
///                            expression is given, which checks nothing.
/// @return Void.
/// @see isAdmittedIntegration, signatureTokenSets, premiseCopyRefuses,
///      sharedInputRefuses.
void updateAdmissionMapIntegration(StrSpan expression,
            Memory& mb,
            StrSpan validityName,
            uint64_t arrivingVariables,
            uint64_t arrivingLevels,
            bool arrivingNumbersOnly,
            bool arrivingTwinNumbersOnly = true,
            const StrSpan* arriving = nullptr) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            updateAdmissionMapIntegrationNoDrain(expression, mb, validityName, arrivingVariables,
                arrivingLevels, arrivingNumbersOnly, arrivingTwinNumbersOnly, arriving);
            drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref updateAdmissionMapIntegration sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Fills matching integration demands using `continueIntegrationInstructionNoDrain` without creating a top-level work queue.
/// @param expression            Added statement expression text.
/// @param mb                    Owning logic block.
/// @param validityName          Statement validity scope spelling.
/// @param arrivingVariables     Decimal variable bitmask of the arriving expression.
/// @param arrivingLevels        Forced-witness level bitmask.
/// @param arrivingNumbersOnly   Whether free arguments are all numeric (`rec`).
/// @param arrivingTwinNumbersOnly Whether free arguments are all numeric (`rec2`).
/// @param arriving              Optional arriving expression span for shared-input refusal checks.
/// @return Void.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see updateAdmissionMapIntegration, continueIntegrationInstructionNoDrain, StatementMemory::drainWorkQueue.
void updateAdmissionMapIntegrationNoDrain(StrSpan expression,
            Memory& mb,
            StrSpan validityName,
            uint64_t arrivingVariables,
            uint64_t arrivingLevels,
            bool arrivingNumbersOnly,
            bool arrivingTwinNumbersOnly = true,
            const StrSpan* arriving = nullptr) {
            if (mb.overallHashMemory.admissionMapIntegration.count() == 0) return;
            if (!admissionPolicy.isIntegrationDemandLookupEligibleForBlock(
                    expression, mb, anchorInfo.nameSpan())) return;
            const NameId canonicalScope = mb.nameMap.lookup(validityName);
            assert(canonicalScope != 0);
            // `main` fills, and so does an int scope from its own keys
            // (D-578); a weak step block's twin
            // successor case fills the second twin premise's copies
            // (D-589).
            const bool atIntScope = gl::ScopeSyntax::isIntScope(mb.nameMap, canonicalScope);
            const bool atTwinCase = mb.twinFirstGoalId != 0 && mb.twinCaseScopeId != 0
                && canonicalScope == mb.twinCaseScopeId;
            if (!equalSpans(validityName, StrSpan("main", 4)) && !atIntScope && !atTwinCase) return;

            ScratchArena& canonicalStrings = workerStringScratch();
            ScratchScope canonicalFrame(canonicalStrings);
            const ScratchString originalInput = copySpanScratch(canonicalStrings, expression);
            expression = StrSpan(originalInput);
            // The arriving expression, copied like the statement: the fills
            // below mint into the interners a caller's view may alias.
            ScratchString arrivingCopy;
            if (arriving != nullptr) arrivingCopy = copySpanScratch(canonicalStrings, *arriving);
            const StrSpan arrivingText = arriving != nullptr ? StrSpan(arrivingCopy) : StrSpan();
            // Arg list as zero-copy spans; uniqueArgs as a sorted-unique StrSpan
            // array reproducing the former std::set's ascending iteration order —
            // observable, it drives the per-arg key mint / admission touch
            // (I-138).
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(
                expression, args, ExecutionParameters::MAX_ARITY);
            StrSpan uniqueArgs[ExecutionParameters::MAX_ARITY];
            int32_t uniqueN = 0;
            for (int32_t i = 0; i < argN; ++i)
                insertSortedUniqueSpan(uniqueArgs, uniqueN, ExecutionParameters::MAX_ARITY, args[i],
                    "updateAdmissionMapIntegration: unique arg count exceeds MAX_ARITY");

            for (int32_t ui = 0; ui < uniqueN; ++ui) {
                // A witness its admission wrote into an instruction, or a name
                // of its class here, is never tried as the marker again
                // (D-585).
                if (oneWayWitnessAtScope(mb, uniqueArgs[ui], canonicalScope)) continue;

                // Marker-form template key on the per-slot BYTE-scratch arena.
                // replaceKeysScratch is the byte-exact twin of replaceKeysToString
                // and addMissingUScratch of addMissingU, so the bytes reproduce the
                // former heap std::string. The arena is disjoint from the value /
                // template / NameMap interners this loop mints into, so replacedCopy
                // stays valid to its last use (cleanInstructionWork). A tight
                // ScratchScope frees it each iteration.
                ScratchArena& strArena = workerStringScratch();
                ScratchScope replScope(strArena);
                const ScratchString markedScratch = markArgScratch(strArena, expression, uniqueArgs[ui]);
                const ScratchString canonicalMarked = canonicalTemplates.canonicalAdmissionText(mb, StrSpan(markedScratch), canonicalScope, strArena, true);
                const ScratchString replacedCopy = gl::DefinitionExpansion::addMissingUScratch(strArena, StrSpan(canonicalMarked));
                const StrSpan appliedArgument = StrSpan(canonicalTemplates.canonicalAdmissionText(mb, uniqueArgs[ui], canonicalScope, strArena));

                ScratchArena& matchArena = workerGenScratch();
                ScratchScope matchScope(matchArena);
                DirtyState matchDirty = DirtyState::Clean;
                PagedVector<int64_t> matchingKeys(&matchArena, &matchDirty);
                collectIntegrationDemandMatches(mb, StrSpan(replacedCopy), canonicalScope, 0, matchingKeys, matchArena);
                for (int32_t match=0;match<matchingKeys.size();++match) {
                    const int64_t replacedPk=matchingKeys[match];
                    // Outside the induction scopes of a strong step block a
                    // key that holds nothing connected fills nothing
                    // (D-602).
                    if (!strongStepKeyAdmits(mb, replacedPk, canonicalScope)) continue;
                    ScratchScope matchStrFrame(strArena);
                    const StrReplacement changeableMap[1] = {
                        { StrSpan("marker", 6), StrSpan(uPrefixScratch(strArena, appliedArgument)) } };

                    ScratchArena& aimArena = workerGenScratch();
                    ScratchScope aimOuterFrame(aimArena);
                    ArenaIntegrationMap entryMap(&aimArena, &mb.valueInterner);
                    entryMap.buildFromCold(
                        mb.overallHashMemory.admissionMapIntegration, replacedPk);

                    int32_t snapN = 0;
                    const int32_t* snapshot = entryMap.sortedIndexArray(snapN);

                    for (int32_t si = 0; si < snapN; ++si) {
                        ScratchScope iterationFrame(aimArena);
                        WorkInstruction wiSrc(&aimArena);
                        entryMap.loadInstructionInto(snapshot[si], wiSrc, mb.valueInterner);
                        const bool secondTwin = wiSrc.forbidden.premiseLevel != 0
                            && wiSrc.forbidden.premiseLevel == mb.twinSecondLevel;
                        if (atTwinCase && !secondTwin) continue;
                        if (premiseCopyRefuses(mb.nameMap, canonicalScope, wiSrc.forbidden,
                                arrivingVariables, arrivingLevels,
                                secondTwin ? arrivingTwinNumbersOnly : arrivingNumbersOnly)) continue;
                        if (mb.weakStepBlock && arriving != nullptr
                                && sharedInputRefuses(mb, wiSrc.goal(), arrivingText, canonicalScope,
                                    wiSrc.forbidden.premiseLevel)) continue;
                        // An instruction serving only a retired hypothesis
                        // takes no fill.
                        if (canonicalTemplates.retiredHypothesisGoal(mb, wiSrc.goal(), canonicalScope)) continue;
                        // A served instruction takes no new fill, as on the
                        // route-3 commit.
                        if (instructionGoalServed(mb, wiSrc.markedGoal(), canonicalScope)) continue;
                        continueIntegrationInstructionNoDrain(mb, replacedPk, wiSrc, appliedArgument,
                            StrSpan(replacedCopy), validityName, canonicalScope, atIntScope,
                            /*fromStatementFill=*/true, changeableMap, aimArena, strArena, nullptr);
                    }
                }
            }
        }

/// @brief Replays the per-burst staged algebra-`admissionMap` writes
    ///        recorded on `Memory::admissionKeysAlgebra`, once, after the
    ///        hashburst fixpoint loop.
    ///
    /// @details
    /// Companion drain to the record append in
    /// the marker branch of `HashRuleEvaluator::fireRuleRecord`. For each
    /// `AdmissionKeyAlgebraRecord` on `memoryBlock.admissionKeysAlgebra`, in
    /// firing order, it replays the four writes the marker branch used to
    /// perform inline mid-burst:
    ///   1. insert `record.value` into `overallHashMemory.admissionMap` under
    ///      `record.key` (carrying its recursion/hypothesis flag byte);
    ///   2. fire `revisitRejected2`, depositing any revival cohort on
    ///      `sameIterationInternalMail`.
    /// When the staged key demands a missing input of an operator the batch
    /// declares commutative (`commutedDemandAtomScratch`: two inputs, one
    /// output, the operation the block's anchor argument at a declared
    /// position, exactly one input open), the same writes are replayed right
    /// after for its twin with the two inputs exchanged, under the same value:
    /// `? + v = y` and `v + ? = y` demand the same fact, and a parked existence
    /// wakes only on its own text. A demand for the output (`x op y = ?`) has
    /// no twin (D-681).
    /// Called once from `performElemPhase2`, immediately before phase 3's
    /// post-burst `standardProcessing`, so the revival cohorts are present for
    /// that absorb and `admissionMap` is current before its `isAdmitted` reads
    /// it.
    ///
    /// @param memoryBlock The LB whose `admissionKeysAlgebra` buffer is
    ///        replayed and whose `overallHashMemory` admission containers
    ///        receive the writes. The buffer is left intact; the burst-start
    ///        clear in `performElem2` empties it.
    /// @return (void)
    /// @invariant Drains in append (firing) order.
    /// @invariant FROZEN interner-touch sequence per record: (1)
    ///            `templateInterner.encode(key.original)` inside
    ///            `mintTemplateKey`, (2) `nameMap.encode(key.validityName)`
    ///            inside `mintTemplateKey`, (3) `valueInterner.encode` per
    ///            staged key element in RULE order inside `stagedToArenaBlob`,
    ///            (4) `valueInterner.encode` per staged remainingArg in
    ///            presorted LEX order inside `stagedToArenaBlob` (the same
    ///            positions the retained `stagedToIdValue` oracle touches),
    ///            (5)
    ///            (5) `revisitRejected2`'s
    ///            interior mints; then the same sequence for the record's
    ///            commutative twin when it has one. Same bytes at the same
    ///            positions → identical ids → identical deload streams.
    /// @see `HashRuleEvaluator::fireRuleRecord` — the producer.
    /// @see `AdmissionKeyAlgebraRecord` — the staged record type.
    /// @see commutedDemandAtomScratch — the twin.
void drainAdmissionKeysAlgebra(Memory& memoryBlock);

/// @brief Replays the per-burst staged integration-template registrations
    ///        recorded on `Memory::deferredIntegrationPreps`, once, after the
    ///        hashburst fixpoint loop.
    ///
    /// @details
    /// Integration-side companion of `drainAdmissionKeysAlgebra`. For each
    /// `DeferredIntegrationPrep` on `memoryBlock.deferredIntegrationPreps`, in
    /// firing order, it replays the `prepareIntegration` call that
    /// marker branch of `HashRuleEvaluator::fireRuleRecord` deferred — registering the
    /// integration admission template (`admissionMapIntegration`, via `prepareIntegrationCore2`).
    /// A record whose missing premise needs no construction is not replayed:
    /// its uniquely definable open argument is already named by a statement
    /// known at the firing scope or an ancestor
    /// (`IntegrationProcessor::knownVersionSettlesMarkedPremise`, D-568), or
    /// the premise has the shape of
    /// `IntegrationProcessor::markedUniqueCompoundOutput` and is an instance
    /// of a held part inside the definition of a computed compound
    /// (`IntegrationProcessor::markedPremiseInsideComputedCompound`,
    /// D-1045). Both skip the record
    /// in the same way: no goal-shot search or record, no preparation. The
    /// known answer is kept per question while its stamp stands; the second
    /// answer is asked at the record's turn and kept for the drain only when
    /// it is positive, since a preparation earlier in the same drain may store
    /// the instruction that holds the part.
    /// A record owned by an integration rule whose owner scope sits
    /// strictly above a guarded positive-product contradiction scope
    /// (`ScopeSyntax::hasPositiveContradictionBelow`) or a numbered implication
    /// reductio scope (`ScopeSyntax::hasNumberedImplicationContradictionBelow`,
    /// D-1161) on the firing scope's path is
    /// skipped so outer goals do not expand fresh preparations inside nested
    /// `contradiction_(...)` or `contradiction_!(implication<digits>...)`
    /// subtrees. Nor is a record whose integration rule serves one of a retired
    /// hypothesis's own goals (`CanonicalTemplateMatcher::retiredHypothesisGoal`).
    /// The sealed views feed the `prepareIntegration` span core directly —
    /// no set rebuild and no string materialization at this boundary; the
    /// core's two compiled-definition edge strings are built inside it, past
    /// its early-return gates. Called once from `performElemPhase2`,
    /// immediately before phase 3's post-burst `standardProcessing`, so the
    /// templates are registered before that absorb's
    /// `updateAdmissionMapIntegration` cascade consumes them.
    ///
    /// @param memoryBlock The LB whose `deferredIntegrationPreps` buffer is
    ///        replayed; its `overallHashMemory` integration-admission containers
    ///        receive the writes. The buffer is left intact; the burst-start
    ///        clear in `performElem2` empties it.
    /// @return (void)
    /// @invariant Drains in append (firing) order.
    /// @see `HashRuleEvaluator::fireRuleRecord` — the producer.
    /// @see `DeferredIntegrationPrep` — the staged record type.
void drainDeferredIntegrationPreps(Memory& memoryBlock);

/// @brief Record a goal shot, so its rule search reruns when the block's
///        rules or goals change (D-892, D-1051).
///
/// @details
/// A goal shot is a fired shot of a goal's flat integration rule or a shot
/// the rule read forms from a rule that concludes a goal (`askRulesOfGoals`).
/// Its rule search sees only the rules visible at that moment; a rule
/// concluding the shot's operator may arrive later through the theorem
/// store. The record keeps the shot's marked expression and scope in
/// `LbMemory::goalShots`; `rerunGoalShots` serves it again, and a scope wipe
/// removes it with its scope.
///
/// @param memoryBlock The block (single-threaded seam).
/// @param expression  The shot: a compound operator with `marker` at its
///                    output (asserted).
/// @param validity    The shot's scope: the firing scope of a fired shot,
///                    the goal's scope of a rule-read shot (registered,
///                    asserted).
/// @return Nothing.
/// @invariant Mints the expression into `valueInterner` when absent and its
///            record into `goalShots`; idempotent.
/// @see rerunGoalShots, drainDeferredIntegrationPreps.
void recordGoalShot(Memory& memoryBlock, StrSpan expression, StrSpan validity);

/// @brief Rerun the rule search of every fired goal shot of the block when
///        its rules or its goals have changed since the last rerun (D-892,
///        D-1051).
///
/// @details
/// The stamp packs the count of the block's originals, its theorem-store
/// cursor and the key-set generation of its goal registry
/// (`intToBeProved`'s `insertEpoch`, which moves whenever a goal is added) and
/// is compared with `Memory::goalShotRulesStamp`; when it differs, the goals
/// first ask the rules that conclude them and a goal that states the value
/// of a function at an index asks for that value (`askRulesOfGoals`; not in
/// a block that phase 1 discharged, `isActive` false, D-816), then every
/// record of `LbMemory::goalShots` that existed before is served again
/// through `IntegrationProcessor::serveGoalNearMiss`, which installs each
/// marked-head implication once. Called at the end of every
/// `drainDeferredIntegrationPreps`.
///
/// @param memoryBlock The block (single-threaded seam).
/// @return Nothing.
/// @invariant Writes only `goalShotRulesStamp`, the shot records the goals
///            add, what the serves install, and the function value demands
///            the goals file (D-1052) and the demands of their rules' atomic
///            value questions
///            (D-1114), with what
///            their writer prepares and wakes.
/// @see recordGoalShot, askRulesOfGoals, writeGoalFunctionValueDemand,
///      fileGoalRuleValueDemand, IntegrationProcessor::serveGoalNearMiss.
void rerunGoalShots(Memory& memoryBlock);

/// @brief Let every goal of the block ask the rules that conclude it
///        (D-1051), and a goal that states the value
///        of a function at an index ask for that value
///        (D-1052).
///
/// @details
/// Every goal of `intToBeProved` (in decoded text order) that is positive,
/// not the anchor and flat (`(name[arguments])`, no nested expression) reads
/// the visible rules whose head has its predicate at its scope
/// (`IntegrationProcessor::forEachGoalRuleShot`); each shot a rule gives (a
/// compound operator premise whose only open argument is its uniquely
/// definable output, every other premise of the rule naming nothing open but
/// that output: the value does not depend on them, and a premise on the
/// value is a condition on the value found) is recorded at the
/// goal's scope (`recordGoalShot`). Before its walk each goal is asked once
/// whether it states the value of a function at an index
/// (`goalStatesFunctionValue`: a goal `(in2[i,b,F])` whose F is a function at
/// the goal's scope and no anchor argument). Such a goal files the demand
/// `(in2[i,marker,F])` for that value at its scope after the walk
/// (`writeGoalFunctionValueDemand`, through the writer `updateAdmissionMap`,
/// whose deduplication makes it once per value), and only for such a goal a
/// rule that gives no shot may ask for its one open atomic function value
/// (D-1114): the rule read hands the
/// question (`in2` or `in3` with `marker` at the output, in the names of the
/// reading that bound: the class representatives when the canonical reading
/// bound),
/// the distinct questions of the goal are collected during the walk and then
/// filed at the goal's scope (`fileGoalRuleValueDemand`, after the goal's own
/// function value demand). Every other goal reads its rules for shots only:
/// the value path is not walked. The records the call adds are
/// then served (`IntegrationProcessor::serveGoalNearMiss`): the marked rule
/// search asks the rules that conclude the shot's operator for the premise
/// carrying its value. A shot that was recorded before is served by the
/// caller's rerun instead. A shot prepares no integration of its marked
/// premise: the shot's value is to be found, not constructed. Under
/// `ban_disintegration` nothing is asked, since a serve installs nothing
/// there.
///
/// @param memoryBlock The block (single-threaded seam).
/// @return Nothing.
/// @invariant Writes only the shot records it adds, what their serves
///            install, and the function value demands the goals and their
///            rules file with what their writer `updateAdmissionMap` does for
///            them (the prepared marker and its integration key, the demand
///            value, the wake of a new value); initializes the canonical view
///            of a goal's scope seen for the first time (the rule read's
///            canonical reading); texts are copied before every mint (I-3);
///            0% heap (the questions ride the gen-tier page tier, released on
///            return).
/// @see rerunGoalShots — the caller;
///      IntegrationProcessor::forEachGoalRuleShot — the rule read;
///      goalStatesFunctionValue — the goal class asked once per goal;
///      writeGoalFunctionValueDemand — the function value demand;
///      fileGoalRuleValueDemand — the demand of a rule's value question.
void askRulesOfGoals(Memory& memoryBlock);

/// @brief Whether a goal states the value of a function at an index: a goal
///        `(in2[i,b,F])` whose F is a function at the goal's scope and no
///        argument of the block's anchor (D-1052,
///        D-1114).
///
/// @details
/// The goal class of the function value demand of a goal and of the atomic
/// value questions of the rules that conclude it, the one test both read. A
/// function has one value at an index, so that value can be named first and
/// compared with b afterwards, and a rule that concludes a value of the
/// function (a rule of the block or of the theorem store) may compute it at
/// the index. The answer is true when all of this holds, the cheap tests
/// first:
/// 1. the goal is an `in2` statement (any other predicate answers false, a
///    defined result; an `in2` statement has three arguments in every
///    configuration, asserted);
/// 2. F is no argument of the block's anchor (`ScopeSyntax::anchorArgumentSpans`),
///    neither as written nor as its class representative at the goal's
///    scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`): the
///    anchor's functions (the successor, the identity) are computed by the
///    forward search and keep their own demand routes;
/// 3. F is a function at the goal's scope (`functionKnownAtOrAbove`: a row
///    known at the scope or above holds F at a slot the uniqueness probe
///    marked single-valued). A relation that is no function has no "the
///    value".
/// The function is copied before the tests that read it (I-3): the function
/// test may extend derived indexes, and the canonical view of the scope is
/// initialized when it is seen for the first time.
///
/// @param mb      The block (single-threaded seam).
/// @param goal    The goal: a positive flat expression that is not the
///                anchor (asserted), on storage that outlives the call.
/// @param scopeId The goal's scope (registered, asserted).
/// @return True iff the goal states the value of a function at an index.
/// @invariant Writes no statement and no demand; may initialize the
///            canonical view of @p scopeId
///            (`Canonicalizer::initializeCanonicalScope`, with what that
///            rebuild writes) and extend the caches of the function test;
///            0% heap (the worker's string scratch, released on return). The
///            index is not the function (asserted for an `in2` goal whose
///            function is no anchor argument as written).
/// @see askRulesOfGoals — the reader, once per goal before its rule read;
///      writeGoalFunctionValueDemand — the write for a goal of the class;
///      functionKnownAtOrAbove — the function test.
bool goalStatesFunctionValue(Memory& mb, StrSpan goal, NameId scopeId);

/// @brief Write the demand for the function value of a goal that states one:
///        `(in2[i,marker,F])` at the goal's scope (D-1052).
///
/// @details
/// The goal is the strongest connection a demand can have. A function has
/// one value at an index, so that value can be named first and compared with
/// b afterwards: any proof of F(i) = b may run through the name. The caller
/// has already asked `goalStatesFunctionValue` and got true (`askRulesOfGoals`
/// asks it once per goal, before the goal's rule read). The demand is written
/// at the goal's scope by the writer itself, `updateAdmissionMap`, with the
/// arguments the other `in2` value demands pass through `fileIn2Demand`: the
/// one chain element `(in2[i,f,F])`, f a free number (`chooseFreeIn2Arg`), the
/// fixed arguments i and F, flag byte 0, no recursion status. For this
/// single-marker demand of an atomic `in2` the writer registers the marked
/// premise `(in2[i,marker,F])` as prepared and files its integration key at
/// the scope (`IntegrationProcessor::prepareIntegration`), writes the demand
/// value under the key and, only when it adds the value, wakes the sources
/// parked under the key at the scope or an ancestor
/// (`RejectedSourceReplay::revisitRejected2`). "Once per goal and scope" is
/// the writer's own deduplication, and it is per value: an identical value
/// adds nothing and wakes nothing, and the prepared marker stops a second
/// preparation at its gate; a value of another kind under the same key (a
/// hypothesis chain's, a recursion-owned one) does not stand in for the
/// goal's ordinary demand, and neither does a key at an ancestor.
/// `fileIn2Demand` is not used because it wakes on every call. Every text it
/// passes on is an owned copy made before the calls that mint into the name
/// map (I-3).
///
/// @param mb      The block (single-threaded seam).
/// @param goal    The goal `(in2[i,b,F])` (asserted to be an `in2` statement
///                of three arguments) for which `goalStatesFunctionValue`
///                holds, on storage that outlives the call.
/// @param scopeId The goal's scope (registered, asserted).
/// @return Nothing.
/// @invariant A second call with the same goal and scope adds no demand
///            value, prepares nothing and wakes nothing (the writer's
///            deduplication); 0% heap (the worker's string scratch, released
///            on return).
/// @see goalStatesFunctionValue — the test the caller made;
///      askRulesOfGoals — the caller; updateAdmissionMap — the writer;
///      fileIn2Demand, fileTwinValueDemands, fileForcedSuccessorDemand — the
///      other `in2` value demands.
void writeGoalFunctionValueDemand(Memory& mb, StrSpan goal, NameId scopeId);

/// @brief File the demand for the atomic function value a rule that
///        concludes a goal lacks
///        (D-1114).
///
/// @details
/// The rule read of a goal that states the value of a function at an index
/// (`goalStatesFunctionValue`, asked by `askRulesOfGoals` before the walk;
/// `IntegrationProcessor::forEachGoalRuleShot`) hands a question when a rule
/// that concludes the goal, bound to the goal and to the block's anchor, has
/// no premise of a shot's shape and exactly
/// one premise that is a function application `in2` or an operation `in3`
/// with only its output open, every other premise naming nothing open but
/// that output. The question is that premise, in the names of the reading
/// that bound, with `marker` at its output. The value is the rule's only open
/// variable; the rule's other premises may still be unknown, and then the
/// value is built without the rule firing (the zero cell rule of
/// `shiftRight`, whose order premise may not hold). The demand is filed when
/// the function exists and is single-valued there, judged by its relation
/// argument (the last argument):
/// 1. it is an argument of the block's anchor (`ScopeSyntax::anchorArgumentSpans`:
///    the successor and the identity as `in2`, the sum and the product as
///    `in3`), as written or as its class representative at the goal's scope
///    (`CanonicalTemplateMatcher::canonicalArgumentAtScope`); an anchor
///    argument that is no function (N, the constants) passes this test but
///    cannot occur as the relation of a well-typed `in2` or `in3` premise. A
///    goal about an anchor function is no goal of the class (it has its own
///    routes), but as the question of a rule that concludes a word's cell
///    the successor of a named index is the same kind of argument as i + k;
///    or
/// 2. for an `in2` question only, it is a function at the goal's scope
///    (`functionKnownAtOrAbove`, the test of `goalStatesFunctionValue`).
///    That test reads the slots the uniqueness probe marks single-valued,
///    which make a relation a function of one argument; no such test exists
///    for an operation of two, so an `in3` question asks only of an anchor
///    operation.
/// Any other question files nothing, a defined result. The demand is then
/// written at the goal's scope by the writer itself, `updateAdmissionMap`,
/// in the manner of the other value demands (`writeGoalFunctionValueDemand`,
/// `fileTwoInputOpSlotDemand`): the one chain element is the question with a
/// free number at its output (the first of 1 to 4 that no other argument
/// is), the fixed arguments are its other arguments, sorted and distinct,
/// flag byte 0, no recursion status. The writer registers the marked premise
/// as prepared and files its integration key, writes the demand value under
/// the key spelled in the class representatives of the scope, and wakes the
/// sources parked under the key at the scope or an ancestor only when it
/// adds the value; its deduplication makes the demand once per value.
/// `fileTwoInputOpSlotDemand` is not used because it wakes on every call.
/// Every text passed on is an owned copy made before the calls that mint
/// (I-3). Nothing else is written: no rule installed, no shot recorded.
///
/// @param mb       The block (single-threaded seam).
/// @param question The question: `(in2[...])` or `(in3[...])` with `marker`
///                 at its output slot and nowhere else (asserted), on storage
///                 that outlives the call.
/// @param scopeId  The goal's scope (registered, asserted).
/// @return Nothing.
/// @invariant A second call with the same question and scope adds no demand
///            value, prepares nothing and wakes nothing (the writer's
///            deduplication); 0% heap (the worker's string scratch, released
///            on return).
/// @see askRulesOfGoals — the caller; IntegrationProcessor::forEachGoalRuleShot
///      — the rule read that forms the question; updateAdmissionMap — the
///      writer; functionKnownAtOrAbove — the function test.
void fileGoalRuleValueDemand(Memory& mb, StrSpan question, NameId scopeId);

/// @brief Drain the per-burst ordis2 demand records into
        ///        `admissionMapOrdis2` and wake the or heads filed in
        ///        `rejectedMapOrdis2` under the same keys
        ///        (D-267).
        ///
        /// @details
        /// Third sibling of `drainAdmissionKeysAlgebra` /
        /// `drainDeferredIntegrationPreps` at the same post-fixpoint seam
        /// (`performElemPhase2`, fixed call order after the integration
        /// drain). Per record, a FROZEN interner-touch sequence:
        /// (1) `mintTemplateKey(expression, validity)` — the packed demand
        /// key; (2) `insertAdmissionOrdis2IdsBlob` — the canonical RMW into
        /// `admissionMapOrdis2` (re-demands dedup); (3)
        /// `revisitRejectedOrdis2(expression, ...)` — the pair's key
        /// rendezvous: `rejectedMapOrdis2` is keyed by disjunct clean
        /// GROUND texts, the demand's own key language, so an or filed
        /// under a byte-equal text is un-known and re-deposited on
        /// `sameIterationInternalMail`; the post-burst absorb re-runs the
        /// opener, whose route (c) reads the fresh demand entry and opens
        /// (consuming it). Never a mid-burst map write — the records were
        /// staged in canonical firing order by `applyFiringRecords`
        /// (D-117).
        /// A record of a goal near-miss (`Ordis2DemandRecord::goalNearMiss`)
        /// is no OR demand: it goes, in the same order, to
        /// `IntegrationProcessor::serveGoalNearMiss`, the goal-driven rule
        /// search, and touches neither map
        /// (D-574).
        /// A record of a one-shot catcher of goal back tracking
        /// (`Ordis2DemandRecord::goalBacktrack`) is no OR demand either: the
        /// loop passes it over, and `GoalBacktrack::drainCatcherFirings`
        /// judges every catcher by all its records of the burst after the
        /// OR-demand wake.
        ///
        /// @param memoryBlock The LB whose `admissionKeysOrdis2` buffer is
        ///        replayed; its `overallHashMemory.admissionMapOrdis2` and
        ///        `rejectedMapOrdis2` receive the writes. The caller
        ///        (`performElemPhase2`) clears the buffer post-drain.
        /// @return (void)
        /// @invariant Drains in append (canonical firing) order;
        ///            single-threaded seam only (I-83).
        /// @see `Ordis2DemandRecord` — the staged record type.
        /// @see `consumeOrLeavesCohort` — route (c), the opener-side reader.
        /// @see `IntegrationProcessor::serveGoalNearMiss` — the near-miss
        ///      reader.
void drainAdmissionKeysOrdis2(Memory& memoryBlock);

/// @brief File one missing expression of the induction hypothesis as a
        ///        ground OR demand at its scope.
        ///
        /// @details
        /// GL sees a missing expression in the induction hypothesis: at `main`
        /// a fully specified premise of the installed hypothesis, in an
        /// induction scope a premise the eats up to that scope left fully
        /// specified. When the premise is not known at the scope or an
        /// ancestor, it is a reason to open an OR one of whose disjuncts it is
        /// (D-575). The reason is written in the
        /// ordis2 demand language: the one record a firing's demand would
        /// stage, replayed like `drainAdmissionKeysOrdis2` replays it —
        /// `mintTemplateKey`, the canonical RMW insert into
        /// `admissionMapOrdis2` with the hypothesis rule as source and no
        /// levels, then the `revisitRejectedOrdis2` wake of an OR already
        /// parked under the key. A later OR arrival meets the demand through
        /// the route-(c) probe of `consumeOrLeavesCohort`, which opens the
        /// cohort with this disjunct as its first case. A premise outside the
        /// park-key language (`ordis2KeyEligible`: compiled, non-atomic, at
        /// least four arguments) can be no disjunct the pair rendezvous meets
        /// and files nothing; a known premise is no missing expression and
        /// files nothing (the D-358 rule of the firing producers).
        ///
        /// @param mb           The step block.
        /// @param element      The fully specified premise, ground text.
        /// @param validityName The scope the hypothesis misses it at (interned).
        /// @param sourceImplId The hypothesis rule (`isInductionHypothesisRule`).
        /// @return (void)
        /// @invariant Single-threaded per block (a worker's claim or the grid
        ///            build); writes `admissionMapOrdis2` and, through the
        ///            wake, the internal mail, nothing else.
        /// @see drainAdmissionKeysOrdis2, CaseProcessor::consumeOrLeavesCohort,
        ///      RejectedSourceReplay::revisitRejectedOrdis2.
void fileHypothesisOrDemand(Memory& mb, StrSpan element, StrSpan validityName, int32_t sourceImplId);

/// @brief File the missing expressions of a freshly installed induction
        ///        hypothesis at `main`.
        ///
        /// @details
        /// At `main` no eat has happened: the hypothesis's missing expressions
        /// are its premises with only fixed arguments, the `u_` names of its
        /// instruction form (D-575). Each one is
        /// written as a ground statement (`groundHypothesisPremisesScratch`)
        /// and offered to @ref fileHypothesisOrDemand at `main`. The step
        /// block is new, so no OR is parked there yet.
        ///
        /// @param mb           The step block, just after the install.
        /// @param premises     The hypothesis premises, instruction form.
        /// @param premiseN     Number of premises.
        /// @param sourceImplId The installed hypothesis rule.
        /// @return (void)
        /// @invariant Called at the grid build, once per installed rule.
        /// @see fileHypothesisOrDemand, ScopeSyntax::groundHypothesisPremisesScratch.
void fileHypothesisDemandsAtMain(Memory& mb, const StrSpan* premises, int32_t premiseN, int32_t sourceImplId);

/// @brief Demand the successor of a forced witness of a strong step block at
        ///        the scope that minted it.
        ///
        /// @details
        /// A forced witness of the strong step block (the induction head's or
        /// a seed's forced disintegration) whose definition set is `(1)` and
        /// which indexes a structure of its expansion (the caller,
        /// `DisintegrationProcessor::disintegrateExpr2`, decides:
        /// D-739) is a position the induction apparatus
        /// works with, such as the length of the hypothesis's factorization;
        /// extending what the hypothesis gave needs its successor. The successor function is the third argument
        /// of the block's recursion hypothesis `(in2[rec,n,s])`. The demand
        /// `(in2[w,marker,s])` is written through `updateAdmissionMap` at
        /// @p validityName, the scope the witness was minted at, so only
        /// disintegrations at that scope or below it read it
        /// (`isAdmittedIncludingAncestors`). The chain handed over is
        /// `(in2[w,f,s])` with fixed arguments w and s and a free number f:
        /// `updateAdmissionMap` puts the marker in place of the one argument
        /// outside the fixed run, as for every regular chain, and the
        /// canonical renaming at a scope with equivalence classes accepts
        /// only fixed and numbered arguments. The `revisitRejected2` wake then
        /// replays a successor existence already parked under the key
        /// (D-571).
        ///
        /// @param mb           The strong step block.
        /// @param witness      The forced witness's permanent name.
        /// @param validityName The scope the witness was minted at.
        /// @return (void)
        /// @invariant Single-threaded per block (a worker's claim). Asserts the
        ///            strong step block and its in2 recursion hypothesis.
        /// @see updateAdmissionMap, RejectedSourceReplay::revisitRejected2.
void fileForcedSuccessorDemand(Memory& mb, StrSpan witness, StrSpan validityName);

/// @brief Tier-2 inner twin of @ref fileForcedSuccessorDemand sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Builds the successor `in2` demand for @p witness and calls `fileIn2DemandNoDrain` without creating a top-level work queue.
/// @param mb           Strong step block owning the hypothesis.
/// @param witness      Forced witness name.
/// @param validityName Scope where @p witness was minted.
/// @return Nothing.
/// @invariant Single-threaded per block; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see fileForcedSuccessorDemand, fileIn2DemandNoDrain, StatementMemory::drainWorkQueue.
void fileForcedSuccessorDemandNoDrain(Memory& mb, StrSpan witness, StrSpan validityName);

/// @brief Demand, in a base-case block's released successor case, the
        ///        partner's values of the functions the second twin premise
        ///        names.
        ///
        /// @details
        /// A base-case block of a twin conjecture refutes the successor case
        /// l = s(q) of its partner l (D-588).
        /// The refutation needs the value at l of a function the second twin
        /// premise is about, Q's last entry `(in2[l,x,Q])` for the full I5,
        /// whose existence is known at `main` but parked under
        /// `(in2[l,marker,Q])` while nothing demands it. Every premise of the
        /// block that holds l is read (`ancestorPremiseKeyView`); each of its
        /// arguments X that is neither l nor an anchor argument and whose
        /// definition set there is the one `in2` gives its function slot
        /// (`ScopeTypeResolver::definitionSetOf`) is demanded at
        /// @p scopeId: `updateAdmissionMap` with the chain `(in2[l,f,X])`,
        /// fixed arguments l and X and a free number f, as
        /// `fileForcedSuccessorDemand` writes its successor demand, then the
        /// `revisitRejected2` wake at that scope, which replays a source
        /// parked at an ancestor into it. The block records that it filed
        /// (`Memory::twinValueDemandsFiled`).
        ///
        /// @param mb      The base-case block (single-threaded seam).
        /// @param scopeId The released successor case (`Memory::twinCaseScopeId`,
        ///                asserted).
        /// @return (void)
        /// @invariant Filed once per block (asserted); a premise of the block
        ///            holds the partner (asserted).
        /// @see fileForcedSuccessorDemand, updateAdmissionMap,
        ///      RejectedSourceReplay::revisitRejected2,
        ///      StatementMemory::addStatement.
void fileTwinValueDemands(Memory& mb, NameId scopeId);

/// @brief Tier-2 inner twin of @ref fileTwinValueDemands sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Files `fileIn2DemandNoDrain` entries for twin partner values at @p scopeId without creating a top-level work queue.
/// @param mb      Base-case block.
/// @param scopeId Released successor case scope (`Memory::twinCaseScopeId`).
/// @return Nothing.
/// @invariant Filed once per block; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see fileTwinValueDemands, fileIn2DemandNoDrain, StatementMemory::drainWorkQueue.
void fileTwinValueDemandsNoDrain(Memory& mb, NameId scopeId);

/// @brief Whether every argument of a premise is one of the fixed arguments.
        ///
        /// @details
        /// An admission chain stores its fixed arguments as a sorted,
        /// duplicate-free run (`remainingArgs`); a premise whose arguments all
        /// lie in it names no variable any more — the fully bound premise
        /// `updateAdmissionMap` prepares for integration and the hypothesis may
        /// miss (D-575).
        ///
        /// @param element     The premise, `(...)` or `!(...)`.
        /// @param fixedSorted The fixed arguments, `compareSpans`-ascending
        ///                    and unique.
        /// @param fixedN      Number of fixed arguments.
        /// @return `true` iff each argument of @p element is in the run.
        /// @invariant Pure; allocates nothing.
        /// @see updateAdmissionMap, fileHypothesisOrDemand.
static bool fullyBoundElement(StrSpan element, const StrSpan* fixedSorted, int32_t fixedN);

/// @brief Seed the recursion admission budget for a freshly-registered
///        operator GOAL at the scope that owns the goal's numeral.
///
/// @details
/// Sole caller: `addExprToMemoryBlock`'s `status == 2` (toBeProved) branch,
/// when the goal's head operator has input args. The goal `(op[…,X])` is an
/// operator output to be PROVED; the admission budget seeded here is what lets
/// the hash engine unfold that operator backward while chasing the goal, capped
/// by `maxAdmissionDepth` / `maxSecondaryNumber`. The back-climb finds the first
/// ancestor LB whose `exprKey` shares a digit argument with the goal — the
/// recursion/fold block that introduced that numeral — and seeds the admission
/// there (delegating to `updateAdmissionMap`). A self-match seeds the calling
/// LB. This is goal-side backward-admission setup, NOT result aggregation.
///
/// I-28 detect-and-defer (trial): when the climb lands on a STRICT ANCESTOR and
/// the caller is a parallel worker (`g_inParallelWorkerPhase`: phases 1 and 3
/// and the phase-2 finalize pool),
/// writing the ancestor would be a cross-LB write that races sibling recursion
/// children sharing one fold ancestor. In that case the resolved
/// `updateAdmissionMap` call is sealed onto the shared `deferredAncestorPages`
/// `SealedPageSet` record chain and replayed single-threaded by
/// `drainDeferredAncestorAdmissions` post-join. A
/// self-write (always the worker's own LB) and any write outside the parallel
/// sweep (grid build, the drain itself) stay inline.
///
/// @param expr               Operator goal whose admission budget is seeded.
/// @param memoryBlock        LB the goal was registered in (climb start).
/// @param maxAdmissionDepth  Recursion admission depth cap.
/// @param maxSecondaryNumber Recursion secondary-iteration cap.
/// @param partOfRecursion    Marks the seeded entry as recursion-owned.
/// @invariant [I-28](../../docs/agentic_swdd/30_invariants.md#i-28) — a
///            cross-LB ancestor seed never lands inline in a parallel worker.
/// @see `drainDeferredAncestorAdmissions`, `g_inParallelWorkerPhase`,
///      `updateAdmissionMap`.
void updateAdmissionMap3(StrSpan expr,
    Memory& memoryBlock,
    int maxAdmissionDepth,
    int maxSecondaryNumber,
    bool partOfRecursion) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    updateAdmissionMap3NoDrain(expr, memoryBlock, maxAdmissionDepth, maxSecondaryNumber, partOfRecursion);
    drainWorkQueue(workQueue);
}

/// @brief Tier-2 inner twin of @ref updateAdmissionMap3 sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Defers cross-LB ancestor seeds as before and invokes `updateAdmissionMapNoDrain` for same-LB/non-parallel inline seeds without creating a top-level work queue.
/// @param expr               Operator goal whose admission budget is seeded.
/// @param memoryBlock        LB the goal was registered in.
/// @param maxAdmissionDepth  Recursion admission depth cap.
/// @param maxSecondaryNumber Recursion secondary-iteration cap.
/// @param partOfRecursion    Marks seeded entry as recursion-owned.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see updateAdmissionMap3, updateAdmissionMapNoDrain, StatementMemory::drainWorkQueue.
void updateAdmissionMap3NoDrain(StrSpan expr,
    Memory& memoryBlock,
    int maxAdmissionDepth,
    int maxSecondaryNumber,
    bool partOfRecursion) {
    // 1) + 2) The block that owns the goal's numeral: the first block from
    // the goal's own block up whose exprKey shares a digit argument with the
    // goal (goalAdmissionBlock). digitBuf is sorted-unique (== the former
    // std::set<std::string> order), the run the remaining arguments below
    // start from; that run is deload-observable through the deferred-admission
    // replay.
    StrSpan digitBuf[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t digitN = 0;
    Memory* const tempMb = goalAdmissionBlock(expr, memoryBlock, digitBuf, digitN);
    if (tempMb == nullptr) return;
    // Remaining args = digitArgs ∪ { last argument of expr }
    StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
    const int32_t exprArgsN = getArgsSpans(StrSpan(expr), exprArgs,
                                           ExecutionParameters::MAX_ARITY);
    if (exprArgsN > 0) {
        // remainingArgs: the goal's fixed arguments, sorted-unique
        // (goalSeedFixedArguments). This run is DELOAD-OBSERVABLE via the
        // deferred-admission replay, so it MUST reproduce the former
        // std::set ascending order byte-for-byte (compareSpans ==
        // std::string::compare). Every span aliases `expr` or digitBuf
        // (caller-stable) -- no interner mint touches them (I-3).
        StrSpan remRun[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t remRunN = goalSeedFixedArguments(expr, digitBuf, digitN, tempMb == &memoryBlock, remRun);

        // I-28 detect-and-defer: a STRICT-ANCESTOR seed (the climb left
        // the calling LB) reached from inside a parallel worker is a
        // cross-LB write — seal it onto the shared page set for the
        // single-threaded post-join drain. A self-seed (tempMb ==
        // &memoryBlock, the worker's own LB) and any seed outside the
        // parallel sweep (grid build, the drain's own re-entry) apply
        // inline. The mutex serializes ALL page-set writes (alloc /
        // appendRecord are not internally thread-safe).
        // A grid-build seed task defers the same way a write outside its
        // blocks: the climb of a sub-goal registered inside a seed is not known
        // when the seed work is recorded (D-650); a write
        // into a block the task holds stays inline.
        SealedPageSet* const held = memoryBlock.weakTransferAdmissions
            ? &memoryBlock.weakTransferAdmissions->pages : nullptr;
        if (tempMb != &memoryBlock && (held != nullptr || gl::WorkerContext::inParallelWorkerPhase()
                || !gl::WorkerContext::seedTaskMayWrite(tempMb))) {
            std::lock_guard<std::mutex> lock(this->deferredAncestorAdmissionsMutex);
            assert((held != nullptr || this->deferredAncestorPages)
                && "updateAdmissionMap3: deferredAncestorPages not emplaced (proveKernel or the grid-build sweep)");
            SealedPageSet& ps = held != nullptr ? *held : *this->deferredAncestorPages;
            // key = [expr] : one SealedString + a 1-element SealedSpan.
            SealedString keyElems[1] = {
                SealedString::copyFrom(ps, expr.ptr, expr.len) };
            SealedSpan<SealedString> keySpan =
                SealedSpan<SealedString>::copyFrom(ps, keyElems, 1);
            // remainingArgs : seal each remRun element, then the run
            // (byte-identical to the former sorted-unique set order).
            SealedString remElems[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            for (int32_t i = 0; i < remRunN; ++i)
                remElems[i] = SealedString::copyFrom(ps, remRun[i].ptr, remRun[i].len);
            SealedSpan<SealedString> remSpan =
                SealedSpan<SealedString>::copyFrom(ps, remElems, remRunN);
            ps.appendRecord(DeferredAncestorAdmission{ tempMb, keySpan,
                remSpan, maxAdmissionDepth, maxSecondaryNumber,
                partOfRecursion });
        }
        else {
            // Inline: key = [expr], remainingArgs = the sorted-unique
            // remRun. Both outlive the call (expr caller-stable; remRun a
            // stack copy of spans over stable input).
            StrSpan keyRun[1] = { StrSpan(expr) };
            assert(gl::WorkerContext::seedTaskMayWrite(tempMb)
                && "updateAdmissionMap3: a grid-build seed task's goal admission leaves its blocks");
            this->updateAdmissionMapNoDrain(*tempMb,
                keyRun, 1,
                remRun, remRunN,
                maxAdmissionDepth,
                maxSecondaryNumber,
                partOfRecursion,
                StrSpan("main", 4));
            // WAKE DOOR 3 (inline twin, D-194): an
            // inline (single-threaded) admission write into tempMb — its
            // own LB when self-seeding (harmless), or an ancestor on a
            // non-parallel re-entry climb — is rule state that can fire
            // next burst; keep the target swept.
            tempMb->hasWork = true;
        }
    }
}
/// @brief The block whose admission map a goal's `updateAdmissionMap3`
///        call writes.
///
/// @details
/// The climb of `updateAdmissionMap3` without its write: computes the goal's
/// digit arguments into @p digitBuf (`ScopeTypeResolver::findDigitArgs`) and
/// fetches the block chain's anchor arguments
/// (`ScopeSyntax::anchorArgumentSpans`). Non-anchor blocks repeat anchor
/// constants in their premise signatures without owning them, so anchor
/// constants are excluded from the climb set (`climbDigits`) when matching
/// non-anchor blocks:
/// - When at least one non-anchor digit remains (`climbN > 0`), walks from
///   @p memoryBlock up `parentMemory` to the batch root returning the first
///   block whose `exprKey` arguments share a non-anchor digit argument.
/// - When every input digit is an anchor argument (`climbN == 0`), climbs past
///   all non-anchor blocks to the batch's `(Anchor*[...])` block on the
///   `parentMemory` chain provided the goal's last argument is also an anchor
///   argument (such as `(in2[2,repl,3])`, which demands `s(0)` at the anchor
///   block); goals whose last argument is a non-anchor/local witness return
///   `nullptr`.
/// @p digitBuf retains all input digit arguments (including any anchor
/// constants) so `goalSeedFixedArguments` keeps anchor inputs fixed on mixed
/// goals. `updateAdmissionMap3` takes its target from here, and the grid
/// build's parallel seeding (D-650) orders a goal seed against the work of
/// the block returned here, so the two can never disagree. Reads only block
/// keys and the chain's immutable anchor arguments; writes nothing.
///
/// @param expr        Operator goal; its digit arguments are computed here.
/// @param memoryBlock Block the goal is registered in (climb start).
/// @param digitBuf    Out: the goal's digit arguments (including any anchor
///                    inputs), sorted and unique; capacity
///                    `ExecutionParameters::MAX_ADMISSION_REM_ARGS`.
/// @param digitN      Out: the number of digit arguments written to @p digitBuf.
/// @return The first block on the chain sharing a non-anchor digit argument with
///         the goal (`@p memoryBlock` itself on a self-match), the batch's
///         `(Anchor*[...])` block when `climbN == 0` and the goal's last
///         argument is an anchor argument, or `nullptr` otherwise — then the
///         goal seeds no admission.
/// @see updateAdmissionMap3, goalSeedFixedArguments, ProofGridBuilder::prepareBatch.
Memory* goalAdmissionBlock(StrSpan expr,
    Memory& memoryBlock,
    StrSpan* digitBuf,
    int32_t& digitN) {
    digitN = scopeTypes.findDigitArgs(expr, this->anchorInfo, digitBuf,
                                      ExecutionParameters::MAX_ADMISSION_REM_ARGS);
    if (digitN == 0) return nullptr;
    const StrSpan anchorName = this->anchorInfo.nameSpan();
    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = ScopeSyntax::anchorArgumentSpans(
        memoryBlock, anchorName, anchorArgs, ExecutionParameters::MAX_ARITY);
    const auto isAnchorArg = [&anchorArgs, anchorN](StrSpan span) {
        for (int32_t a = 0; a < anchorN; ++a)
            if (equalSpans(span, anchorArgs[a])) return true;
        return false;
    };
    StrSpan climbDigits[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    int32_t climbN = 0;
    for (int32_t i = 0; i < digitN; ++i)
        if (!isAnchorArg(digitBuf[i])) climbDigits[climbN++] = digitBuf[i];
    if (climbN == 0) {
        assert(anchorN > 0 && !anchorName.empty() && "goalAdmissionBlock: climbN == 0 requires a non-empty anchor");
        StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
        const int32_t exprArgsN = getArgsSpans(expr, exprArgs, ExecutionParameters::MAX_ARITY);
        if (exprArgsN == 0 || !isAnchorArg(exprArgs[exprArgsN - 1])) return nullptr;
        for (Memory* block = &memoryBlock; block != nullptr; block = block->parentMemory) {
            const StrSpan key = block->exprKeyView();
            if (key.len >= anchorName.len + 2 && key.ptr[0] == '('
                && std::memcmp(key.ptr + 1, anchorName.ptr,
                               static_cast<std::size_t>(anchorName.len)) == 0
                && key.ptr[1 + anchorName.len] == '[')
                return block;
        }
        return nullptr;
    }
    for (Memory* block = &memoryBlock; block != nullptr; block = block->parentMemory) {
        // Args of this block's exprKey (zero-copy slices; the intersection is a
        // pure membership test, order not observable).
        StrSpan keyArgs[ExecutionParameters::MAX_ARITY];
        const int32_t keyArgsN = getArgsSpans(block->exprKeyView(), keyArgs,
                                              ExecutionParameters::MAX_ARITY);
        for (int32_t i = 0; i < climbN; ++i)
            for (int32_t j = 0; j < keyArgsN; ++j)
                if (equalSpans(climbDigits[i], keyArgs[j])) return block;
    }
    return nullptr;
}

/// @brief The arguments a goal's admission seed keeps fixed.
///
/// @details
/// `updateAdmissionMap3` seeds the goal's own admission chain with these
/// arguments fixed; `updateAdmissionMap` then gives an element with exactly
/// one other argument the marker route, so the goal demands that argument's
/// value.
///
/// An atomic operator goal (`in2`, `in3`: the operator or set is the last
/// argument) keeps its digit arguments and its last argument fixed, which
/// leaves its output open. A positive compound operator goal (a configured,
/// compiled non-atomic core with output slots, such as
/// `(remainder[N,+,*,c,m,r])`) writes its anchor slots first and its output
/// last, so that rule would fix the output and open the anchor slots. When
/// its seed lands in its own block, it keeps every argument outside its
/// uniquely definable output slots fixed instead, provided exactly one name
/// is then left open: the goal c mod m = 0 demands c mod m
/// (D-741). A seed that climbs to an ancestor block
/// keeps the atomic rule: the ancestor's admission map serves every
/// conjecture below it, and a value request there made FTA2's shared block
/// `(appendToSequence[10,12,11,13])` spend 32.9 s in one burst. Any other
/// compound goal keeps the atomic rule too.
///
/// @param expr     The goal; it has at least one argument.
/// @param digits   The goal's digit arguments, sorted-unique (`goalAdmissionBlock`).
/// @param digitN   Number of @p digits.
/// @param ownBlock Whether the seed lands in the goal's own block (the
///                 block `goalAdmissionBlock` returns is the goal's block).
/// @param out      Out: the fixed arguments, sorted-unique (`compareSpans`),
///               spans into @p expr and @p digits; capacity
///               `ExecutionParameters::MAX_ADMISSION_REM_ARGS`.
/// @return Number of fixed arguments written.
/// @invariant Pure: reads the definition registry, mints nothing.
/// @see updateAdmissionMap3, classifyChainElement.
int32_t goalSeedFixedArguments(StrSpan expr, const StrSpan* digits,
    int32_t digitN, bool ownBlock, StrSpan* out) const {
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(expr, args, ExecutionParameters::MAX_ARITY);
    assert(argN > 0 && "goalSeedFixedArguments: a goal has arguments");
    assert(digitN <= ExecutionParameters::MAX_ADMISSION_REM_ARGS
        && "goalSeedFixedArguments: digit-arg count exceeds cap");
    int32_t outN = 0;
    // Sorted-unique insert (compareSpans order, the former std::set order).
    const auto insert = [&](StrSpan value) {
        insertSortedUniqueSpan(out, outN, ExecutionParameters::MAX_ADMISSION_REM_ARGS, value,
            "goalSeedFixedArguments: fixed-arg count exceeds cap");
    };
    // A compound operator: configured with output slots and compiled to a
    // non-atomic entity (the operator name set holds atomic and compound
    // operators alike).
    const StrSpan core = extractExpressionSpan(expr);
    const bool positive = expr.len > 0 && expr.ptr[0] != '!';
    const StaticCoreConfig* cfg = (positive && ownBlock) ? this->definitions.staticImage().coreConfig(core) : nullptr;
    const StaticLogicalEntity* entity = (cfg != nullptr) ? this->definitions.staticImage().compiledEntity(core) : nullptr;
    if (entity != nullptr && !cfg->outputIndices.empty()
            && entity->category != EntityCategory::Atomic) {
        for (int32_t i = 0; i < argN; ++i) {
            bool isOut = false;
            for (const int32_t idx : cfg->outputIndices) if (idx == i) { isOut = true; break; }
            bool isUniq = false;
            for (const int32_t idx : cfg->uniquelyDefinableIndices) if (idx == i) { isUniq = true; break; }
            const bool valueSlot = isOut && isUniq;
            if (!valueSlot) insert(args[i]);
        }
        // The distinct names left open: the value request needs exactly one.
        StrSpan open[2];
        int32_t openN = 0;
        for (int32_t i = 0; i < argN && openN < 2; ++i) {
            bool fixed = false;
            for (int32_t k = 0; k < outN && !fixed; ++k) fixed = equalSpans(out[k], args[i]);
            if (!fixed && !(openN == 1 && equalSpans(open[0], args[i]))) open[openN++] = args[i];
        }
        if (openN == 1) return outN;
        outN = 0;
    }
    for (int32_t i = 0; i < digitN; ++i) insert(digits[i]);
    insert(args[argN - 1]);
    return outN;
}

private:
/// @brief Element-wise byte-lexicographic compare of two
        ///        `SealedSpan<SealedString>` runs — the `std::vector`/`std::set`
        ///        `operator<` twin over sealed strings.
        ///
        /// @details
        /// Three-way (`<0` / `0` / `>0`) comparison identical to
        /// `std::lexicographical_compare` over the decoded `std::string`
        /// elements: element `k` compared by `compareSpans` (byte-lex, ==
        /// `std::string::compare`), shorter-run-is-prefix on a common prefix
        /// (`std::vector`/`std::set` `operator<` semantics). One helper serves
        /// both the `key` (vector) and `remainingArgs` (set) runs — both are
        /// element-wise lex.
        ///
        /// @param a Left run.
        /// @param b Right run.
        /// @return Negative when `a < b`, 0 when equal, positive when `a > b`.
        /// @see deferredAncestorAdmissionLess.
static int sealedStringRunLexCompare(const SealedSpan<SealedString>& a,
                                             const SealedSpan<SealedString>& b);

/// @brief Deterministic replay order of two deferred ancestor admission
        ///        records — the byte-twin of the retired drain sort's 6-field
        ///        chain.
        ///
        /// @details
        /// Three-way compare returning at the first non-zero field, in order:
        ///  1. `ancestor->exprKeyView()` (byte-lex; `exprKeyView` bytes ==
        ///     `exprKey()`, skeletonInterner never deloads). exprKey is NOT
        ///     unique across recursion sub-LBs, so the chain continues.
        ///  2. `key` run (`sealedStringRunLexCompare`; the `std::vector<std::string>`
        ///     twin).
        ///  3. `remainingArgs` run (`sealedStringRunLexCompare`; the
        ///     `std::set<std::string>` twin).
        ///  4. `partOfRecursion` (false < true).
        ///  5. `maxAdmissionDepth`.
        ///  6. `maxSecondaryNumber`.
        /// Two fully-equal records tie (returns 0) → `std::sort` leaves them in
        /// input (append) order, exactly as the retired code did (identical
        /// records replay to the same admission state; not a regression).
        ///
        /// @param a Left record.
        /// @param b Right record.
        /// @return Negative when `a` sorts before `b`, 0 when equal, positive
        ///         otherwise.
        /// @invariant Byte-identical replay order to the retired heap sort
        ///            (I-107).
        /// @see drainDeferredAncestorAdmissions, sealedStringRunLexCompare,
        ///      Memory::exprKeyView.
int deferredAncestorAdmissionLess(const DeferredAncestorAdmission& a,
                                          const DeferredAncestorAdmission& b) const;

public:
/// @brief Replay every deferred cross-LB admission seed single-threaded, in
        ///        `proveKernel`'s post-join drain (I-28 detect-and-defer trial).
        ///
        /// @details
        /// `updateAdmissionMap3`, reached from a status-2 goal registration inside a
        /// parallel phase-1/phase-3 worker, may climb `parentMemory` to a strict
        /// ancestor (the fold/recursion block that owns the goal's numeral) and seed
        /// that ancestor's admission map. Writing the ancestor from the child's
        /// worker is a cross-LB write forbidden during the parallel phase
        /// ([I-28](../../docs/agentic_swdd/30_invariants.md#i-28)): sibling recursion
        /// children sharing one fold ancestor would mint its cold maps concurrently.
        /// Instead each worker seals the resolved write's strings and
        /// `appendRecord`s it on the shared `deferredAncestorPages`
        /// `SealedPageSet` (under `deferredAncestorAdmissionsMutex`); this drain,
        /// run once after `pool.join()` alongside `activateZeroCondition` /
        /// `updateGlobal`, replays them.
        ///
        /// Replay order is made deterministic by an index sort under
        /// `deferredAncestorAdmissionLess` (the retired 6-field chain: exprKey,
        /// key, remainingArgs, partOfRecursion, maxAdmissionDepth,
        /// maxSecondaryNumber) before applying — grant/timing order must not leak
        /// into proof output (I-107). A `dischargedForever` ancestor is skipped
        /// (a permanently-deactivated LB has no next step and must not be
        /// resurrected — I-102 / I-112); a still-live ancestor is `ensureLoaded` (the
        /// working-set pager may have evicted it during the parallel phase) and then
        /// receives the inline `updateAdmissionMap` call (this drain runs on the main
        /// thread, where `g_inParallelWorkerPhase` is false, so the recursive
        /// re-entry applies inline rather than re-deferring). The page set is
        /// sealed, `freePages`'d, and the `std::optional` reset after the drain.
        ///
        /// @return (void)
        /// @invariant [I-28](../../docs/agentic_swdd/30_invariants.md#i-28) — the
        ///            single-threaded post-join drain is the sole writer of a
        ///            deferred ancestor admission.
        /// @see `updateAdmissionMap3` — the producer; `g_inParallelWorkerPhase` — the
        ///      detect gate; `deferredAncestorAdmissionLess` — the replay order.
void drainDeferredAncestorAdmissions();

/// @brief Open the deferred ancestor-admission page set for the grid build's
///        parallel seeding.
///
/// @details
/// The grid build's counterpart of `proveKernel`'s per-iteration emplace: a
/// seed task whose goal admission climbs to a block it does not hold
/// (`updateAdmissionMap3`, `WorkerContext::seedTaskMayWrite`) seals the write
/// onto this page set instead of applying it, and
/// `drainGridBuildAncestorAdmissions` replays the writes after the sweep
/// (D-650). Runs single-threaded, before the sweep and
/// outside `prove()`.
///
/// @return Nothing.
/// @invariant No page set is open and no steward exists on entry; afterwards
///            an empty page set bound to the static pool is open.
/// @see drainGridBuildAncestorAdmissions, updateAdmissionMap3.
void openGridBuildAncestorAdmissions();

/// @brief Replay the grid build's deferred ancestor admissions after its
///        parallel seeding.
///
/// @details
/// The steward-free twin of `drainDeferredAncestorAdmissions`: the same index
/// sort under `deferredAncestorAdmissionLess`, the same skip of a
/// `dischargedForever` ancestor, the same inline `updateAdmissionMap` and
/// `hasWork` mark, without the steward's load and claim — outside `prove()`
/// no steward exists, and the grid build evicts only childless blocks, never
/// an ancestor (`ProofGridBuilder::bindSeedEviction`). Seals, frees and resets the
/// page set `openGridBuildAncestorAdmissions` opened. Runs single-threaded,
/// after the sweep (D-650).
///
/// @return Nothing.
/// @invariant The page set is open and no steward exists on entry; it is
///            closed afterwards.
/// @see openGridBuildAncestorAdmissions, drainDeferredAncestorAdmissions,
///      deferredAncestorAdmissionLess.
void drainGridBuildAncestorAdmissions();

/// @brief Replay a parked weak step's strict-ancestor admissions.
///
/// @details Uses the same sorted admission replay and steward claims as the
/// ordinary post-join drain. A step takes this path once when all its checks
/// have proved and its original goal is still open.
///
/// @param step The newly activated step with its sealed grid seed records.
/// @return Nothing.
/// @invariant Runs at the proof barrier with no worker in flight.
/// @see drainDeferredAncestorAdmissions.
void replayWeakTransferAdmissions(Memory& step);

/// @brief Propagate a newly added statement through the
        ///        recursion-owned admission chains that demand it.
        ///
        /// @details
        /// Called at the deposit door (`addExprToMemoryBlock`) for every added
        /// statement row (D-413).
        /// Participants: an operator (either polarity), which binds only its
        /// output, and a positive config-backed compound that is not a
        /// two-input relation, which binds any argument; relations, atomic
        /// cores and config-less compounds return at once. The door marks the
        /// operator's output, or each distinct argument of the compound, and
        /// matches the marked form against the `admissionMap` templates. Only
        /// a template with recursion status (`admissionKeyHasRecursionStatus`:
        /// bit 0 or bit 2 on any record)
        /// propagates: each chain element whose bindable free argument marks
        /// to the same form is re-keyed with the statement's argument. In the
        /// re-keyed chain, an operator with only its output free and a compound
        /// with exactly one free argument gain a derived admission entry (that
        /// argument marked) preserving ownership flags or setting bit 2; for a positive element the
        /// marker form's integration is prepared as well
        /// (`prepareIntegration`), so the chain's missing argument is
        /// constructed, not only admitted. A compound operator's value that a
        /// statement known at the scope or an ancestor already names, or that
        /// a source parked under the derived key offers, is not prepared; its
        /// derived entry and its wakes stay
        /// (`IntegrationProcessor::markedCompoundPremiseConstruction`,
        /// D-1041). An unmatched
        /// probe leaves nothing.
        ///
        /// A recursion-owned template propagates only when @p inductionAllowed
        /// holds. The door clears it for a product of a disintegration whose
        /// original expression has an argument that is not a number
        /// (`hasOnlyNumberArguments`); unmatched probes do not mutate map state
        /// (I-285).
        ///
        /// An in-place feed of the induction hypothesis's own chain (a value with the
        /// induction-hypothesis flag) advances the chain in place at the
        /// statement's scope like any other chain. In an unsettled tree it is also
        /// an eat like a witness admission: under `isAdmitted`'s eat gates (the
        /// chain filed at the scope's eating position, the slot open at the scope,
        /// no backward readmission) it records the eaten slot at the statement's
        /// scope, opens the induction scope
        /// `<scope>_boundary_is_<chain with marker>_<name>` named by the existing
        /// name it fills, and files a copy of the advanced chain's demands there
        /// with their parked-source wakes. The integration preparations stay at
        /// the statement's scope, whose constructions the new scope sees. A
        /// refused eat opens nothing (D-520, D-546).
        ///
        /// @param expression   The added statement (span over a caller-stable
        ///                     buffer; copied on entry).
        /// @param mb           The owning LB.
        /// @param validityName The statement's scope (copied on entry).
        /// @param inductionAllowed Whether a recursion-owned template may
        ///                     propagate this statement; forwarded unchanged
        ///                     to the per-match call.
        /// @param selectedKey  0 on the door call; a matched template's packed
        ///                     key on the per-match recursive call.
        /// @param boundSlot    -1 on the door call; on the per-match call, the
        ///                     slot of the statement argument the matched
        ///                     template marks.
        /// @invariant Heap-free; mutates `admissionMap` inside its value loop,
        ///            so the loop walks a verbatim snapshot
        ///            (`snapshotAdmissionRun`).
        /// @see updateAdmissionMap (the install-time marker branch),
        ///      prepareIntegration, revisitRejected2.
void updateAdmissionMapRecursion(StrSpan expression,
            Memory& mb,
            StrSpan validityName, bool inductionAllowed,
            int64_t selectedKey = 0, int32_t boundSlot = -1);

/// @brief Tier-2 inner twin of @ref updateAdmissionMapRecursion sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Walks matching recursion-owned admission records and drives `prepareHypothesisPremiseNoDrain` / `prepareIntegrationNoDrain` without creating a top-level work queue.
/// @param expression       Candidate statement text.
/// @param mb               Owning logic block.
/// @param validityName     Target validity scope spelling.
/// @param inductionAllowed Whether induction admission applies for @p expression.
/// @param selectedKey      Pre-matched admission template key, or `0`.
/// @param boundSlot        Argument slot bound to @p selectedKey, or `-1`.
/// @return Nothing.
/// @invariant Heap-free; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see updateAdmissionMapRecursion, prepareIntegrationNoDrain, StatementMemory::drainWorkQueue.
void updateAdmissionMapRecursionNoDrain(StrSpan expression,
            Memory& mb,
            StrSpan validityName, bool inductionAllowed,
            int64_t selectedKey = 0, int32_t boundSlot = -1);

/// @brief Register integration-side admission triggers and wakeup checks for one implication element.
        ///
        /// @param impl         The implication-chain elements (premise order,
        ///                     head last); cap `MAX_ADMISSION_KEY_ELEMENTS + 1`.
        /// @param implN        Number of chain elements in @p impl.
        /// @param expr         The candidate expression.
        /// @param localMemory  HashMemory to register the trigger / admission keys.
        /// @param validityName Validity scope.
        /// @param mb           Owning LB.
        /// @return (void)
        /// @see mintTemplateKey, revisitRejectedIntegration2.
void makeAdmissionKeys(const StrSpan* impl, int32_t implN,
            StrSpan expr,
            HashMemory& localMemory,
            StrSpan validityName,
            Memory& mb);

/// @brief Extract the two distinct open arguments of @p expression when present.
/// @details Scans flat arguments of @p expression skipping `u_`-prefixed entries and succeeds iff exactly two open argument positions occur and hold distinct names.
/// @param expression Instruction or flat expression in `u_`-prefixed form.
/// @param outOpen    Caller array receiving scanned open argument spans (may be partially written on false return).
/// @return True iff @p expression has two distinct open arguments.
/// @invariant Pure read; allocates and mints nothing.
/// @see makeDoubleMarkerKeyScratch, singleTwoOpenFlatPremise.
static inline bool twoDistinctOpenArguments(StrSpan expression, StrSpan outOpen[2]) {
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(expression, args, ExecutionParameters::MAX_ARITY);
    int32_t openN = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (startsWithSpan(args[i], "u_", 2)) continue;
        if (openN == 2) return false;
        outOpen[openN++] = args[i];
    }
    return openN == 2 && !equalSpans(outOpen[0], outOpen[1]);
}

/// @brief Build the double-marker demand template of one disjunct with two
        ///        open arguments (D-492).
        ///
        /// @details
        /// An open argument is one without the `u_` prefix. The disjunct
        /// qualifies when it has exactly two argument positions that are open
        /// and the two hold different names; the earlier open position becomes
        /// `marker1`, the later `marker2`, and every other argument keeps its
        /// `u_` spelling. Any other shape (no, one or three open positions, or
        /// one name at both open positions) is not a double-marker disjunct —
        /// a defined classification, not a failure.
        ///
        /// @param disjunct One OR disjunct in its `u_`-prefixed instruction form.
        /// @param arena    String-tier scratch arena receiving the template.
        /// @param out      Receives the template when the disjunct qualifies.
        /// @return True iff the disjunct has exactly two distinct open arguments.
        /// @invariant Pure: mints nothing; allocates only on @p arena.
        /// @see updateAdmissionMapIntegrationDouble, makeDoubleMarkerQueryScratch.
static bool makeDoubleMarkerKeyScratch(StrSpan disjunct, ScratchArena& arena,
            ScratchString& out) {
            StrSpan open[2];
            if (!twoDistinctOpenArguments(disjunct, open)) return false;
            // Each open name occurs once among the arguments, so the token
            // replacement rewrites exactly the two open positions.
            const StrReplacement pairs[2] = {
                { open[0], StrSpan("marker1", 7) },
                { open[1], StrSpan("marker2", 7) } };
            out = replaceKeysScratch(arena, disjunct, pairs, 2);
            return true;
        }

/// @brief The one condition of a root goal's flat integration variant that
        ///        holds both of its open witnesses, when the variant has
        ///        exactly that shape (D-725).
        ///
        /// @details
        /// A goal whose definition tree dissolves into the typing of two
        /// witnesses and one condition that binds both (the flat variant
        /// `in[x,S], in[y,T], P(…x…y…) ⇒ goal`) needs both witnesses at once,
        /// exactly as an OR disjunct with two open arguments does; the
        /// condition then files its double-marker demand like such a
        /// disjunct (D-492). The variant qualifies when its premises are
        /// exactly three: one positive condition whose core is a compiled
        /// non-atomic entity other than an OR (an existence, a conjunction or
        /// an implication) and which has exactly two open argument positions
        /// holding different names (an open argument has no `u_` prefix), and
        /// two positive typing atoms `in[w,S]` whose first arguments are those
        /// two names, one each. Any other shape — a negated, atomic (`in3`,
        /// `=`, …) or OR condition, one or three open positions (also one name
        /// at two of them, as in `P[x,y,x]`), a second condition, a typing
        /// atom naming another argument — does not qualify: a defined
        /// classification, not a failure.
        ///
        /// @param premises    The flat variant's expanded premises in their
        ///                    `u_`-prefixed instruction form.
        /// @param premiseN    Their number.
        /// @param definitions The compiled registry, which names every
        ///                    premise's core.
        /// @param condition   Receives the condition when the variant
        ///                    qualifies.
        /// @return True iff the variant has exactly that shape.
        /// @invariant Pure: mints and allocates nothing. Every premise's core
        ///            is a compiled entity and every typing atom has two
        ///            arguments (both asserted).
        /// @see IntegrationProcessor::installRootIntegrationFamily,
        ///      updateAdmissionMapIntegrationDouble, makeDoubleMarkerKeyScratch.
static bool singleTwoOpenFlatPremise(const StrSpan* premises, int32_t premiseN,
            const CompiledDefinitionRegistry& definitions, StrSpan& condition) {
            if (premiseN != 3) return false;
            const StrSpan typingCore("in", 2);
            int32_t conditionAt = -1;
            for (int32_t i = 0; i < premiseN; ++i) {
                const StrSpan core = extractExpressionUniversalSpan(premises[i]);
                assert(definitions.staticImage().compiledEntity(core) != nullptr
                    && "singleTwoOpenFlatPremise: a flat premise's core is compiled");
                if (equalSpans(core, typingCore) && premises[i].ptr[0] != '!') continue;
                if (conditionAt != -1) return false;
                conditionAt = i;
            }
            if (conditionAt == -1) return false;
            const StrSpan body = premises[conditionAt];
            if (body.ptr[0] == '!') return false;
            // Only a compiled non-atomic condition other than an OR qualifies.
            const EntityCategory category = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(body))->category;
            if (category == EntityCategory::Atomic || category == EntityCategory::Or) return false;
            StrSpan open[2];
            if (!twoDistinctOpenArguments(body, open)) return false;
            // The two typing atoms name the two witnesses, one each.
            bool typed[2] = { false, false };
            for (int32_t i = 0; i < premiseN; ++i) {
                if (i == conditionAt) continue;
                StrSpan typing[ExecutionParameters::MAX_ARITY];
                const int32_t typingN = getArgsSpans(premises[i], typing, ExecutionParameters::MAX_ARITY);
                assert(typingN == 2 && "singleTwoOpenFlatPremise: a typing atom has two arguments");
                (void)typingN;
                if (!typed[0] && equalSpans(typing[0], open[0])) typed[0] = true;
                else if (!typed[1] && equalSpans(typing[0], open[1])) typed[1] = true;
                else return false;
            }
            condition = body;
            return true;
        }

/// @brief Build one double-marker probe template from a single-marker
        ///        constituent (D-492).
        ///
        /// @details
        /// The constituent carries `marker` at @p markerAt (the witness being
        /// admitted) and a value at @p otherAt that stands for the second open
        /// argument. Of the two positions the earlier becomes `marker1` and the
        /// later `marker2`; every other argument is prefixed with `u_`, the
        /// spelling the stored keys carry. The text outside the argument list
        /// (sign, predicate, brackets) is copied unchanged.
        ///
        /// @param markedExpr Bare single-marker constituent (no `u_` arguments).
        /// @param markerAt   Position of `marker`.
        /// @param otherAt    Position standing for the second open argument;
        ///                   differs from @p markerAt.
        /// @param arena      String-tier scratch arena receiving the template.
        /// @return The probe template on @p arena.
        /// @invariant No argument of @p markedExpr carries `u_` (asserted);
        ///            both positions are inside the argument list (asserted).
        /// @see isAdmittedIntegrationDouble, makeDoubleMarkerKeyScratch.
static ScratchString makeDoubleMarkerQueryScratch(StrSpan markedExpr,
            int32_t markerAt, int32_t otherAt, ScratchArena& arena) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(markedExpr, args, ExecutionParameters::MAX_ARITY);
            assert(n > 0 && markerAt >= 0 && markerAt < n && otherAt >= 0 && otherAt < n
                && markerAt != otherAt && "makeDoubleMarkerQueryScratch: positions outside the arguments");
            const int32_t first = markerAt < otherAt ? markerAt : otherAt;
            const int32_t second = markerAt < otherAt ? otherAt : markerAt;
            const int32_t head = static_cast<int32_t>(args[0].ptr - markedExpr.ptr);
            const int32_t tail = static_cast<int32_t>(args[n - 1].ptr - markedExpr.ptr) + args[n - 1].len;
            assert(head > 0 && markedExpr.ptr[head - 1] == '[' && tail < markedExpr.len
                && markedExpr.ptr[tail] == ']' && "makeDoubleMarkerQueryScratch: not a flat argument list");
            StrSpan argPrefixes[ExecutionParameters::MAX_ARITY] = {};
            const StrSpan uPrefix("u_", 2);
            for (int32_t i = 0; i < n; ++i) {
                assert(!startsWithSpan(args[i], "u_", 2)
                    && "makeDoubleMarkerQueryScratch: a bare constituent carries a u_ argument");
                if (i != first && i != second) argPrefixes[i] = uPrefix;
            }
            args[first] = StrSpan("marker1", 7);
            args[second] = StrSpan("marker2", 7);
            return buildAtomWithArgsScratch(arena, StrSpan(markedExpr.ptr, head), args, n,
                StrSpan(markedExpr.ptr + tail, markedExpr.len - tail), argPrefixes);
        }

/// @brief Visit visible double-marker keys in @p mb whose predicate matches @p expression.
/// @details Scans `admissionMapIntegrationDouble` keys valid at @p scope or a strict ancestor whose text before `'['` equals @p expression's predicate until @p visit(packedKey, keyText) returns true.
/// @tparam Visit     Callable `bool(int64_t packedKey, StrSpan keyText)`.
/// @param mb         Owning block.
/// @param expression Constituent or disjunct expression with bracketed arguments.
/// @param scope      Registered scope identifier.
/// @param visit      Visitor returning true to stop scanning.
/// @return True iff @p visit returned true for some visible matching key.
/// @invariant Pure read; allocates and mints nothing.
/// @see doubleMarkerPredicateVisible, doubleMarkerKeyCanCatch.
template <typename Visit>
static inline bool forEachVisibleDoubleMarkerKey(const Memory& mb, StrSpan expression, NameId scope,
        Visit&& visit) {
    const TypedColdMap<int64_t, int64_t>& keys = mb.overallHashMemory.admissionMapIntegrationDouble;
    if (keys.empty() || scope == 0) return false;
    int32_t predicate = 0;
    while (predicate < expression.len && expression.ptr[predicate] != '[') ++predicate;
    assert(predicate < expression.len && "forEachVisibleDoubleMarkerKey: an expression without arguments");
    for (int32_t id = 1; id <= keys.count(); ++id) {
        const int64_t packed = keys.keyAt(id);
        const StatementKey key = Codec<StatementKey>::decode(packed);
        if (key.validity != scope && !mb.nameMap.isStrictAncestor(key.validity, scope)) continue;
        const StrSpan text = mb.templateInterner.decodeView(key.orig);
        if (text.len <= predicate || text.ptr[predicate] != '['
            || std::memcmp(text.ptr, expression.ptr, static_cast<std::size_t>(predicate)) != 0)
            continue;
        if (visit(packed, text)) return true;
    }
    return false;
}

/// @brief Whether a live double-marker key with the predicate of
        ///        @p expression is visible at @p scope
        ///        (D-492).
        ///
        /// @details
        /// Visible means filed at @p scope or at a strict ancestor of it. The
        /// predicate is the text of @p expression up to its argument list
        /// (sign included); stored keys compare without their arguments. This
        /// is the cheap first test of the double-marker check: a constituent
        /// without such a key can match none. Whether a slot with one
        /// algebra-witness input is left to route 5 is the sharper
        /// `doubleMarkerKeyCanCatch`.
        ///
        /// @param mb         Owning block (read only).
        /// @param expression Constituent or disjunct text.
        /// @param scope      Registered scope of the probe.
        /// @return True iff such a key exists.
        /// @invariant Pure: mints nothing.
        /// @see isAdmittedIntegrationDouble, doubleMarkerKeyCanCatch.
static bool doubleMarkerPredicateVisible(const Memory& mb, StrSpan expression,
            NameId scope) {
            return forEachVisibleDoubleMarkerKey(mb, expression, scope, [](int64_t, StrSpan) { return true; });
        }

/// @brief Whether some double-marker key visible at @p scope can ever catch
        ///        @p constituent: the filing condition of a slot with one
        ///        algebra-witness input (I-302, D-726).
        ///
        /// @details
        /// A slot whose source has exactly one algebra-witness input is
        /// admitted through route 5 alone (the I-268 exception of I-302). The
        /// split keeps such a slot, and parks it on a miss, only when one of
        /// its constituents passes this test at the split's scope; otherwise
        /// the slot is disabled under I-268 and neither parks nor wakes. A key
        /// passes when it is visible (filed at @p scope or at a strict
        /// ancestor), has the predicate of @p constituent (the text up to the
        /// argument list, sign included, as `doubleMarkerPredicateVisible`
        /// compares) and passes two checks that no later event can change:
        ///
        /// 1. **Operator.** For `in3[a,b,c,f]` (a f b = c) the key's operator
        ///    place, the fourth argument, holds the constituent's operator
        ///    (both read without the `u_` prefix), or is one of the key's two
        ///    open places (`marker1`, `marker2`), which take any value. The
        ///    sum catch `a + d = b` therefore never takes a product `1 * k = x`.
        ///    The operators are the anchor's constants, which no input states
        ///    equal to anything, so they share no equality class and the
        ///    comparison of their names is final. Other predicates keep the
        ///    name test alone.
        /// 2. **Scope.** The strong step's two induction keys
        ///    (`Memory::inductionDoubleKey`, `Memory::inductionProductKey`)
        ///    never catch at or below an `_if_` scope (D-723), so
        ///    they pass only above every `_if_` scope. Goal-owned keys (D-492)
        ///    pass at every scope.
        ///
        /// The other gates of route 5 are not read here: the result place of
        /// a key and the strong keys' argument rules (D-502, D-530, D-601)
        /// can change with the equality classes, and one strong catch per
        /// path (D-519, D-577) changes as induction scopes open. A key that
        /// route 5 accepts at the scope always passes this test, so a slot
        /// that no key passes is one that route 5 can never admit there.
        ///
        /// @param mb          Owning block (read only).
        /// @param constituent One constituent of the slot, in the expansion's
        ///                    spelling (`u_` arguments and temporary witness
        ///                    tokens allowed).
        /// @param scope       Registered scope of the split; 0 for an
        ///                    unregistered scope, which sees no key.
        /// @return True iff some visible key passes both checks.
        /// @invariant Pure: mints and allocates nothing. An `in3` constituent
        ///            and an `in3` key have four arguments (asserted).
        /// @see doubleMarkerPredicateVisible, isAdmittedIntegrationDouble,
        ///      DisintegrationProcessor::disintegrateExpr2.
static bool doubleMarkerKeyCanCatch(const Memory& mb, StrSpan constituent, NameId scope) {
            if (mb.overallHashMemory.admissionMapIntegrationDouble.empty() || scope == 0) return false;
            const auto bare = [](StrSpan argument) {
                return startsWithSpan(argument, "u_", 2) ? StrSpan(argument.ptr + 2, argument.len - 2) : argument;
            };
            // The operator place of `in3[a,b,c,f]` is its fourth argument.
            const bool operation = equalSpans(extractExpressionSpan(constituent), StrSpan("in3", 3));
            StrSpan operatorName;
            if (operation) {
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t n = getArgsSpans(constituent, args, ExecutionParameters::MAX_ARITY);
                assert(n == 4 && "doubleMarkerKeyCanCatch: an in3 constituent has four arguments");
                (void)n;
                operatorName = bare(args[3]);
            }
            // Read once, and only when an induction key is met.
            int32_t inductionForbidden = -1;
            return forEachVisibleDoubleMarkerKey(mb, constituent, scope, [&](int64_t packed, StrSpan text) {
                if (packed == mb.inductionDoubleKey || packed == mb.inductionProductKey) {
                    if (inductionForbidden < 0)
                        inductionForbidden = gl::ScopeSyntax::inductionScopeForbiddenAt(mb.nameMap, scope,
                            mb.stepHeadContradictionScope) ? 1 : 0;
                    if (inductionForbidden == 1) return false;
                }
                if (!operation) return true;
                StrSpan keyArgs[ExecutionParameters::MAX_ARITY];
                const int32_t keyN = getArgsSpans(text, keyArgs, ExecutionParameters::MAX_ARITY);
                assert(keyN == 4 && "doubleMarkerKeyCanCatch: an in3 key has four arguments");
                (void)keyN;
                const StrSpan keyOperator = keyArgs[3];
                return equalSpans(keyOperator, StrSpan("marker1", 7)) || equalSpans(keyOperator, StrSpan("marker2", 7))
                    || equalSpans(bare(keyOperator), operatorName);
            });
        }

/// @brief Whether an integration key filed in a block carries the wildcard
        ///        `pi_` (D-586).
        ///
        /// @details
        /// The two-marker start keys a part that holds both open arguments of
        /// its goal once per path: the path's argument becomes `marker`, and
        /// the other open argument is spelled `pi_`, which matches any value.
        /// Key filing sets `HashMemory::hasWildcardIntegrationKey` when any
        /// filed key carries `pi_`. The wildcard
        /// variants of a query are probed only then, so blocks without such a
        /// key pay nothing.
        ///
        /// @param mb Owning block (read only).
        /// @return True iff an integration key filed in @p mb carries `pi_`.
        /// @invariant Pure: mints nothing.
        /// @see makeWildcardQueryScratch,
        ///      IntegrationProcessor::prepareIntegrationCore2.
static bool integrationWildcardFiled(const Memory& mb) {
            return mb.overallHashMemory.hasWildcardIntegrationKey;
        }

/// @brief Build the wildcard variant of a marked integration query at one
        ///        argument position (D-586).
        ///
        /// @details
        /// The argument at @p position becomes `pi_`, the spelling of a
        /// wildcard key's other open argument; every other byte is copied
        /// unchanged. A query matches a wildcard key exactly when one of its
        /// variants equals the key, so the callers probe the variant of each
        /// non-marker position in turn, after the query itself.
        ///
        /// @param query    Marked query, `marker` at the admitted value and `u_`
        ///                 on every other argument.
        /// @param position Argument position to replace; a non-marker argument
        ///                 (asserted).
        /// @param arena    String-tier scratch arena receiving the variant.
        /// @return The variant on @p arena.
        /// @invariant Pure: mints nothing; allocates only on @p arena.
        /// @see integrationWildcardFiled, integrationDemandVisible,
        ///      matchingVisibleIntegrationDemands, updateAdmissionMapIntegration.
static ScratchString makeWildcardQueryScratch(StrSpan query, int32_t position,
            ScratchArena& arena) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(query, args, ExecutionParameters::MAX_ARITY);
            assert(position >= 0 && position < n && !equalSpans(args[position], StrSpan("marker", 6))
                && "makeWildcardQueryScratch: the position is a non-marker argument");
            const int32_t before = static_cast<int32_t>(args[position].ptr - query.ptr);
            const int32_t after = before + args[position].len;
            assert(before > 0 && after < query.len
                && "makeWildcardQueryScratch: the argument lies inside the query");
            return concatScratch(arena, { StrSpan(query.ptr, before), StrSpan("pi_", 3),
                StrSpan(query.ptr + after, query.len - after) });
        }

/// @brief Route-5 admission probe: whether a single-marker constituent
        ///        matches a double-marker key at its scope or a strict ancestor
        ///        (D-492).
        ///
        /// @details
        /// The constituent must carry exactly one `marker` (the witness has
        /// one open argument) and a predicate with visible double-marker keys.
        /// Every other argument position in turn stands for the key's second
        /// open argument: the probe template
        /// (`makeDoubleMarkerQueryScratch`) is matched class-aware against
        /// `admissionMapIntegrationDouble` at @p validityName and at each strict
        /// ancestor, compared at @p validityName. A hit admits an ordinary
        /// `int_` witness; the map records nothing (the key's value carries
        /// no information, in particular no consumed witnesses).
        ///
        /// The block's induction demands (`Memory::inductionDoubleKey` and
        /// `Memory::inductionProductKey`, the strong step's keys) are gated:
        /// they count only when @p inductionAllowed, otherwise the probe looks
        /// for another matching key (D-502,
        /// D-566). Goal-owned keys count either
        /// way.
        ///
        /// @param mb               Owning block.
        /// @param markedExpr       Bare single-marker constituent.
        /// @param validityName     Scope of the admission (interned or not).
        /// @param inductionAllowed Whether the induction demand may admit:
        ///                         false when the original expression being
        ///                         disintegrated (or the parked source of a
        ///                         replay) has an argument that is not a
        ///                         number or is a refused lemma digit
        ///                         (`hasOnlyInductionDigits` over
        ///                         `Memory::inductionParameterDigits`).
        /// The strong demands also admit at most one catch per path: inside an
        /// induction scope that either chain (`Memory::inductionDoubleChainId`,
        /// `Memory::inductionProductChainId`) names, neither key counts
        /// (D-519,
        /// D-577).
        ///
        /// @param hit              Receives the accepted key and the two
        ///                         argument positions that stood for its
        ///                         markers; untouched on a miss.
        /// @return True iff some combination matches a visible key that may
        ///         admit.
        /// @invariant Adds no admission record; may extend the derived
        ///            class-aware template index only.
        /// @see makeDoubleMarkerQueryScratch, doubleMarkerPredicateVisible,
        ///      DisintegrationProcessor::disintegrateExpr2,
        ///      CanonicalTemplateMatcher::canonicalTemplatePresentIf.
bool isAdmittedIntegrationDouble(Memory& mb, StrSpan markedExpr,
            StrSpan validityName, bool inductionAllowed = true, DoubleMarkerHit* hit = nullptr) {
            if (mb.overallHashMemory.admissionMapIntegrationDouble.empty()) return false;
            const NameId target = mb.nameMap.lookup(validityName);
            if (target == 0) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(markedExpr, args, ExecutionParameters::MAX_ARITY);
            int32_t markerAt = -1;
            int32_t markers = 0;
            for (int32_t i = 0; i < n; ++i) {
                if (!equalSpans(args[i], StrSpan("marker", 6))) continue;
                markerAt = i;
                ++markers;
            }
            if (markers != 1 || n < 2) return false;
            if (!doubleMarkerPredicateVisible(mb, markedExpr, target)) return false;

            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // Owned copies: the class-aware match mints templates, never the
            // caller's arena, but the copies keep this probe self-contained.
            const ScratchString expression = copySpanScratch(strings, markedExpr);
            const ScratchString scope = copySpanScratch(strings, validityName);
            StrSpan ancestors[ExecutionParameters::MAX_SCOPE_DEPTH];
            const int32_t ancestorN = gl::ScopeSyntax::copyStrictAncestorSpans(mb, StrSpan(scope), ancestors, strings);
            // A packed key is never 0, so 0 rejects nothing. One strong catch
            // per path: inside an induction scope that either demand (sum or
            // product, D-566) opened, both demands
            // are refused like a dirty original, so a catch never repeats the
            // case analysis of another catch's tree with fresh witnesses
            // (D-577). And one order per path:
            // where the hypothesis already ate another slot, both demands are
            // refused there too (D-519), and so
            // they are in a settled tree (D-520).
            const bool strongRefused = !inductionAllowed
                || gl::ScopeSyntax::inductionScopeForbiddenAt(mb.nameMap, target, mb.stepHeadContradictionScope)
                || ((mb.inductionDoubleKey != 0 || mb.inductionProductKey != 0)
                    && (!mb.inductionSlotOpen(target, Memory::kStrongInductionSlot)
                        || mb.inductionTreeSettled(target)));
            const bool belowInduction = gl::ScopeSyntax::atOrBelowInductionScope(mb.nameMap, target);
            const auto chainOnPath = [&](int64_t key, NameId chainId) -> bool {
                if (key == 0) return false;
                assert(chainId != 0
                    && "isAdmittedIntegrationDouble: an induction demand inside the tree has its chain");
                const StrSpan chainView = mb.nameMap.decodeView(chainId);
                const StrSpan chain(copySpanScratch(strings, chainView));
                return gl::ScopeSyntax::inductionChainOnPath(mb.nameMap, target, &chain, 1);
            };
            const bool strongCatchOnPath = !strongRefused && belowInduction
                && (chainOnPath(mb.inductionDoubleKey, mb.inductionDoubleChainId)
                    || chainOnPath(mb.inductionProductKey, mb.inductionProductChainId));
            const auto refusedKey = [&](int64_t key) -> int64_t {
                if (key == 0) return 0;
                return strongRefused || strongCatchOnPath ? key : 0;
            };
            const int64_t rejectedSum = refusedKey(mb.inductionDoubleKey);
            const int64_t rejectedProduct = refusedKey(mb.inductionProductKey);
            int64_t accepted = 0;
            const auto accept = [rejectedSum, rejectedProduct, &accepted](int64_t key) {
                if (key == rejectedSum || key == rejectedProduct) return false;
                accepted = key;
                return true;
            };
            const auto recordHit = [&](int32_t other) {
                if (hit == nullptr) return;
                assert(accepted != 0 && "isAdmittedIntegrationDouble: a hit names its key");
                hit->key = accepted;
                hit->markerAt = markerAt;
                hit->otherAt = other;
            };
            for (int32_t other = 0; other < n; ++other) {
                if (other == markerAt) continue;
                ScratchScope comboFrame(strings);
                const ScratchString query = makeDoubleMarkerQueryScratch(StrSpan(expression), markerAt, other, strings);
                if (canonicalTemplates.canonicalTemplatePresentIf(mb, mb.overallHashMemory.admissionMapIntegrationDouble,
                        mb.lbMemory.canonicalUses.integrationDoubleMatches, StrSpan(query), StrSpan(scope), target, accept)) {
                    recordHit(other);
                    return true;
                }
                for (int32_t a = 0; a < ancestorN; ++a)
                    if (canonicalTemplates.canonicalTemplatePresentIf(mb, mb.overallHashMemory.admissionMapIntegrationDouble,
                            mb.lbMemory.canonicalUses.integrationDoubleMatches, StrSpan(query), ancestors[a], target, accept)) {
                        recordHit(other);
                        return true;
                    }
            }
            return false;
        }

/// @brief Whether @p original satisfies the strong-step demand argument
///        admission filter (D-502, D-601, extended with depth-0 lemma-input
///        counterexample witnesses).
///
/// @details
/// Fast path when `mb.lbMemory.lemmaCounterexampleWitnesses` is empty:
/// requires every argument of @p original to be a decimal lemma input digit
/// outside `mb.inductionParameterDigits`, and every configured input slot of
/// `original` (when `mb.inductionDoubleKey != 0`) to belong to
/// `mb.inductionVariableDigits`. When depth-0 lemma-input counterexample
/// witnesses are recorded, a recorded `lemmaCounterexampleWitnesses` member
/// may appear in place of a decimal argument, provided that when
/// `mb.inductionDoubleKey != 0` at least one argument is still an induction
/// variable digit from `mb.inductionVariableDigits` and all decimal arguments
/// remain valid (non-refused digits; input slots hold induction variable digits).
///
/// @param mb       Strong step block (or its complement-reductio child).
/// @param original Non-repeated candidate original expression.
/// @return True iff @p original may trigger a route-5 strong induction demand.
/// @invariant Pure read; allocates and mints nothing.
/// @see originalInductionGates, hasOnlyInductionDigits,
///      AdmissionPolicy::inductionInputsAllowed.
bool strongDemandOriginalAllowed(const Memory& mb, StrSpan original) const {
            if (mb.lbMemory.lemmaCounterexampleWitnesses.empty()) {
                return hasOnlyInductionDigits(original, mb.inductionParameterDigits, mb.inductionParameterDigitCount)
                    && (mb.inductionDoubleKey == 0
                        || admissionPolicy.inductionInputsAllowed(original, mb.inductionVariableDigits,
                            mb.inductionVariableDigitCount));
            }
            const uint64_t inputs = (mb.inductionDoubleKey == 0)
                ? uint64_t{0}
                : admissionPolicy.inputSlotMask(extractExpressionUniversalSpan(original));
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(original, args, ExecutionParameters::MAX_ARITY);
            bool hasInductionVar = false;
            bool usedCounterexample = false;
            for (int32_t i = 0; i < argsN; ++i) {
                const StrSpan arg = stripUPrefixSpan(args[i]);
                int value = 0;
                if (parseDigitRunToInt(arg.ptr, arg.len, value)) {
                    for (int32_t r = 0; r < mb.inductionParameterDigitCount; ++r) {
                        if (mb.inductionParameterDigits[r] == value) return false;
                    }
                    bool isIndVar = false;
                    for (int32_t k = 0; k < mb.inductionVariableDigitCount; ++k) {
                        if (mb.inductionVariableDigits[k] == value) {
                            isIndVar = true;
                            hasInductionVar = true;
                            break;
                        }
                    }
                    if (((inputs >> i) & 1u) != 0 && !isIndVar) return false;
                } else {
                    const int32_t vid = mb.valueInterner.lookup(arg);
                    if (vid == 0 || mb.lbMemory.lemmaCounterexampleWitnesses.lookup(vid) == 0) {
                        return false;
                    }
                    usedCounterexample = true;
                }
            }
            if (usedCounterexample && mb.inductionDoubleKey != 0 && !hasInductionVar) return false;
            return true;
        }

/// @brief The gates an original sets on the induction admissions of the
///        witnesses its split offers at a scope.
///
/// @details
/// One decision for the split and for the replay check of a parked source
/// (D-726): the split reads it for the expression
/// it takes apart, the replay check for the parked source, which is the
/// original of the replayed split. Recursion-owned admission values serve
/// only an original whose arguments are all numbers (decimal tokens, `rec`,
/// `rec2`) and repeat none (I-285, D-530). The strong step block's two
/// induction demands catch for an original whose arguments are non-refused
/// lemma input values (D-502, D-601) — or combine a depth-0 lemma-input
/// counterexample witness (`LbMemory::lemmaCounterexampleWitnesses`) with an
/// induction variable digit — none repeated (D-530), and never at or below
/// an `_if_` scope or positive-product contradiction scope (D-723,
/// D-991).
///
/// @param mb       Owning block (its induction digits and name map).
/// @param original The expression being split, or the parked source.
/// @param scopeId  The scope of the split or of the replay target; 0 for an
///                 unregistered scope, which lies under no restricted parent.
/// @return Both gates.
/// @invariant Pure: allocates and mints nothing. A strong step block records
///            its induction variables (asserted).
/// @see slotConstituentRoute, isAdmittedIncludingAncestors,
///      isAdmittedIntegrationDouble, strongDemandOriginalAllowed.
OriginalInductionGates originalInductionGates(const Memory& mb, StrSpan original,
            NameId scopeId) const {
            assert((mb.inductionDoubleKey == 0 || mb.inductionVariableDigitCount > 0)
                && "originalInductionGates: a strong step block records the lemma's induction variables");
            const bool repeats = hasRepeatedArgument(original);
            const bool inductionForbidden = scopeId != 0
                && gl::ScopeSyntax::inductionScopeForbiddenAt(mb.nameMap, scopeId, mb.stepHeadContradictionScope);
            OriginalInductionGates gates;
            gates.recursionValues = hasOnlyNumberArguments(original) && !repeats;
            gates.original = original;
            gates.strongDemands = !inductionForbidden && !repeats && strongDemandOriginalAllowed(mb, original);
            return gates;
        }

/// @brief Whether a function name is the successor function of the block's
///        induction: the one function route 7 never takes
///        (D-887).
///
/// @details
/// The successor function names the next index, not the value of a sequence
/// at an index: route 7 reads functions at the two indices the step has, k
/// and s(k), and with s itself as the function it would make a third index,
/// s(s(k)). Every place that decides whether route 7 applies to a
/// constituent or a slot asks this one predicate: `stepFunctionValueAdmits`
/// (and through it the split's probe, the trial gate, the parked-source
/// prefilter and the replay check), the narrow route set of the I-268
/// exception in `DisintegrationProcessor::disintegrateExpr2` (from which the
/// park flag `kRejectedFlagStepValueOnly` follows) and the wake
/// `wakeStepFunctionValues`. A constituent with the successor function is
/// thus treated as in a batch without marked single-valued slots.
///
/// The comparison is by name, after the `u_` spelling of a fixed argument:
/// in a weak step block with the third argument of the recursion hypothesis
/// `(in2[rec,k,s])`, in an induction's zero block with the recorded
/// successor (`Memory::inductionSuccessorId`). Another name the block's
/// classes give the successor function is not read.
///
/// @param mb       Owning block: a weak step block or a zero block.
/// @param function The function argument of an `in2` constituent, with or
///                 without the `u_` prefix.
/// @return True iff @p function is the induction's successor function.
/// @invariant Pure: mints and allocates nothing. The block is a weak step
///            block or a zero block, and a weak step block holds its
///            recursion hypothesis `(in2[rec,k,s])` (asserted).
/// @see stepFunctionValueAdmits, wakeStepFunctionValues,
///      DisintegrationProcessor::disintegrateExpr2.
static bool isInductionSuccessorFunction(const Memory& mb, StrSpan function) {
            const bool zeroBlock = mb.inductionSuccessorId != 0;
            assert((mb.weakStepBlock || zeroBlock)
                && "isInductionSuccessorFunction: only a weak step block or a zero block has an induction successor");
            if (startsWithSpan(function, "u_", 2)) function = StrSpan(function.ptr + 2, function.len - 2);
            if (zeroBlock) return equalSpans(function, mb.nameMap.decodeView(mb.inductionSuccessorId));
            assert(mb.recursionHypothesisId != 0
                && "isInductionSuccessorFunction: a weak step block holds its recursion hypothesis");
            StrSpan hypothesis[ExecutionParameters::MAX_ARITY];
            const int32_t hypothesisN = getArgsSpans(mb.nameMap.decodeView(mb.recursionHypothesisId),
                hypothesis, ExecutionParameters::MAX_ARITY);
            assert(hypothesisN == 3 && equalSpans(hypothesis[0], StrSpan("rec", 3))
                && "isInductionSuccessorFunction: the recursion hypothesis is (in2[rec,<variable>,<successor>])");
            (void)hypothesisN;
            return equalSpans(function, hypothesis[2]);
        }

/// @brief Whether a name is a function at a scope: a row known at the scope
///        or above holds it at a slot the uniqueness probe marked
///        single-valued (D-887, D-1039).
///
/// @details
/// The one definition of "F is a function there". Route 7
/// (`stepFunctionValueAdmits`) asks it for the function whose value at the
/// induction variable or its successor it admits; the named-value recorder
/// (`IntegrationProcessor::recordNamedValue`) asks it for the function whose
/// value at a named index a statement `(in2[i,x,F])` at `main` reads; the
/// goal class of the function value demand (`goalStatesFunctionValue`,
/// D-1052) asks it for the function of a
/// goal `(in2[i,b,F])` at the goal's scope; the demand of a rule's atomic
/// value question (`fileGoalRuleValueDemand`,
/// D-1114) asks it for the relation
/// of an `in2` question at the goal's scope. For
/// every slot the uniqueness probe marked
/// (`CompiledDefinitionRegistry::singleValuedSlotList`, pairs of a definition
/// and a zero-based slot) the open element `(D[pi_1,...,F,...,pi_n])` holds
/// @p function at the marked slot and an open `pi_` variable at every other
/// slot; it is asked at @p scopeId with
/// `EquivalenceQueries::openElementKnownAtOrAbove` (a definition of arity one
/// gives a ground element, asked with
/// `EquivalenceQueries::elementKnownAtOrAbove`). Both compare up to the
/// complete classes of @p scopeId, and a row known only below @p scopeId
/// does not count. A batch whose probe marked no slot has no function: the
/// answer is false, a defined result.
///
/// @param mb       Owning block: its known rows and its classes.
/// @param function The function's clean name (no `u_` prefix, no `marker`,
///                 no `pi_` variable), on caller-owned storage that outlives
///                 the queries (a scratch copy, not a name map view). Route 7
///                 strips the `u_` of a fixed argument; the recorder passes
///                 a name of a statement row at `main`, which carries no
///                 `u_` spelling; the goal class passes a scratch copy of
///                 the goal's third argument, the rule question one of its
///                 relation argument.
/// @param scopeId  The scope the function is needed at (registered).
/// @return True iff a row known at @p scopeId or an ancestor holds
///         @p function at a marked slot, up to the classes of @p scopeId.
/// @invariant Writes no proof container and mints nothing into the name map;
///            may extend derived class-aware comparison indexes and the
///            scope's class view only; 0% heap (the worker's string scratch,
///            released on return). The scope is registered and the function
///            is a clean fixed name (asserted).
/// @see stepFunctionValueAdmits, IntegrationProcessor::recordNamedValue,
///      goalStatesFunctionValue, fileGoalRuleValueDemand,
///      CompiledDefinitionRegistry::singleValuedSlotList.
bool functionKnownAtOrAbove(Memory& mb, StrSpan function, NameId scopeId) {
            assert(scopeId != 0 && "functionKnownAtOrAbove: the scope is registered");
            assert(function.len > 0 && !startsWithSpan(function, "u_", 2)
                && !equalSpans(function, StrSpan("marker", 6)) && !startsWithSpan(function, "pi_", 3)
                && "functionKnownAtOrAbove: the function is a clean fixed name");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            for (const StaticSingleValuedSlot& mark : this->definitions.staticImage().singleValuedSlots()) {
                const StaticCoreConfig* config = this->definitions.staticImage().coreConfig(mark.name);
                assert(config != nullptr && mark.slot >= 0 && mark.slot < config->arity
                    && config->arity <= ExecutionParameters::MAX_ARITY
                    && "functionKnownAtOrAbove: a marked slot lies within its definition");
                ScratchScope markFrame(strings);
                char names[ExecutionParameters::MAX_ARITY][16];
                StrSpan openArgs[ExecutionParameters::MAX_ARITY];
                for (int32_t a = 0; a < config->arity; ++a) {
                    if (a == mark.slot) {
                        openArgs[a] = function;
                        continue;
                    }
                    const int32_t nameLength = std::snprintf(names[a], sizeof(names[a]), "pi_%d", a + 1);
                    openArgs[a] = StrSpan(names[a], nameLength);
                }
                const ScratchString prefix = concatScratch(strings, { StrSpan("(", 1), mark.name, StrSpan("[", 1) });
                const ScratchString openStr = buildAtomWithArgsScratch(
                    strings, StrSpan(prefix), openArgs, config->arity, StrSpan("])", 2));
                const StrSpan open(openStr);
                const bool known = config->arity == 1
                    ? equivalenceQueries.elementKnownAtOrAbove(open, scopeId, mb)
                    : equivalenceQueries.openElementKnownAtOrAbove(open, scopeId, mb);
                if (known) return true;
            }
            return false;
        }

/// @brief Whether the value of a single-valued function at the weak step's
///        induction variable or at its successor is admitted: route 7
///        (D-887).
///
/// @details
/// The constituent is `(in2[i,v,F])` with the slot's name v at the value
/// position, in a weak step block or in an induction's zero block
/// (`Memory::inductionSuccessorId` set, D-889);
/// the slot is an integration slot, so the
/// value is named by an `int_` witness, which the request gates do not count
/// as a secondary variable. F is never the induction's successor function
/// (`isInductionSuccessorFunction`): the successor of an index is an index,
/// and route 7 names no third one. It is admitted when all three hold:
/// - i is the block's induction variable k (the second argument of a weak
///   step block's recursion hypothesis `(in2[rec,k,s])`; the first of a zero
///   block's `(=[k,zero])`, where k is the zero) or k's successor: i is k,
///   in a zero block also the zero's own name, or
///   `(=[i,k])` or `(in2[k,i,s])` is known at the scope or above, up to the
///   scope's classes (`EquivalenceQueries::elementKnownAtOrAbove`);
/// - F is a function there: a row known at the scope or above holds F at a
///   slot the uniqueness probe marked single-valued
///   (`CompiledDefinitionRegistry::singleValuedSlotList`), found with every
///   other argument open (`EquivalenceQueries::openElementKnownAtOrAbove`);
///   the one definition of this test is `functionKnownAtOrAbove`, which the
///   named-value recorder shares;
/// - no value of F at i is named at the scope or above yet (the open
///   element `(in2[i,pi_1,F])` is not known): the first name is the value,
///   a second one adds nothing, so a source that says F has a value at i
///   once F(i) is named stays parked.
/// The integration depth bounds the witness as for every integration slot;
/// route 7 adds no budget of its own: at most one name per function and
/// index, and the index is k or s(k).
/// F then has one value at i, so the witness names that value and no
/// alternative: the full-adder cell rule at k reads the values of its words
/// at k and of the carry at s(k). Read-only: nothing is admitted or recorded.
///
/// @param mb           Owning block.
/// @param candidate    The constituent with the slot's name, or the park key
///                     with `marker` there.
/// @param variable     The slot's name in @p candidate (`marker` for a key).
/// @param validityName The scope of the split or of the replay target.
/// @return True iff route 7 admits the slot.
/// @invariant Writes no proof container; may extend derived class-aware
///            comparison indexes and the scope's class view only. A weak step
///            block and a zero block hold their recursion hypothesis (asserted).
/// @see slotConstituentRoute, stepKeyConnected, wakeStepFunctionValues,
///      functionKnownAtOrAbove.
bool stepFunctionValueAdmits(Memory& mb, StrSpan candidate, StrSpan variable,
            StrSpan validityName) {
            const bool zeroBlock = mb.inductionSuccessorId != 0;
            if (!mb.weakStepBlock && !zeroBlock) return false;
            const StaticSpan<StaticSingleValuedSlot> marks = this->definitions.staticImage().singleValuedSlots();
            if (marks.empty()) return false;
            if (!startsWithSpan(candidate, "(in2[", 5)) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(candidate, args, ExecutionParameters::MAX_ARITY);
            assert(argN == 3 && "stepFunctionValueAdmits: in2 has three arguments");
            (void)argN;
            if (!equalSpans(args[1], variable)) return false;
            // The index and the function without the u_ spelling of a fixed
            // argument.
            for (const int32_t a : { 0, 2 })
                if (startsWithSpan(args[a], "u_", 2)) args[a] = StrSpan(args[a].ptr + 2, args[a].len - 2);
            if (equalSpans(args[0], variable) || equalSpans(args[2], variable)) return false;
            if (isInductionSuccessorFunction(mb, args[2])) return false;
            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0 && "stepFunctionValueAdmits: the scope is registered");
            assert(mb.recursionHypothesisId != 0
                && "stepFunctionValueAdmits: a step or zero block holds its recursion hypothesis");

            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            StrSpan k;
            StrSpan zero;
            StrSpan s;
            decodeStepHypothesis(mb, zeroBlock, strings, k, zero, s);
            const StrSpan index(copySpanScratch(strings, args[0]));
            const StrSpan function(copySpanScratch(strings, args[2]));
            assert(!equalSpans(function, StrSpan("marker", 6)) && !startsWithSpan(function, "pi_", 3)
                && "stepFunctionValueAdmits: the function is a fixed argument");

            bool atStepIndex = equalSpans(index, k) || (zeroBlock && equalSpans(index, zero));
            if (!atStepIndex) {
                const ScratchString equal = concatScratch(strings, { StrSpan("(=[", 3), index, StrSpan(",", 1), k, StrSpan("])", 2) });
                atStepIndex = equivalenceQueries.elementKnownAtOrAbove(StrSpan(equal), scopeId, mb);
            }
            if (!atStepIndex) {
                const ScratchString successorFact = in2AtomScratch(strings, k, index, s);
                atStepIndex = equivalenceQueries.elementKnownAtOrAbove(StrSpan(successorFact), scopeId, mb);
            }
            if (!atStepIndex) return false;

            const ScratchString named = in2AtomScratch(strings, index, StrSpan("pi_1", 4), function);
            if (equivalenceQueries.openElementKnownAtOrAbove(StrSpan(named), scopeId, mb)) return false;

            // The function: a known row holds it at a marked slot.
            return functionKnownAtOrAbove(mb, function, scopeId);
        }

/// @brief Wake every parked value witness of a weak step block or of an
///        induction's zero block that route 7 admits now
///        (D-887, D-889).
///
/// @details
/// Route 7 reads facts, not demands: the function's statement and the
/// successor fact may arrive after the existence was parked under
/// `(in2[i,marker,F])`. At the end of every phase-2 finalize of a weak step
/// block or a zero block, after the admission drains, each live integration
/// park of that shape whose index i is k or the second argument of a literal
/// row `(in2[k,i,s])` known at its scope or above (in a zero block the
/// zero's own name counts like k, as an index and in the literal row), and which
/// `stepFunctionValueAdmits` admits at its scope, is revisited there
/// (`RejectedSourceReplay::revisitRejectedIntegration2`), in park order. An
/// index equal to k only up to classes is decided by the split, not woken
/// here. A park whose function F is the induction's successor function
/// (`isInductionSuccessorFunction`) is passed over before the index is read:
/// route 7 never takes that function.
///
/// @param mb Owning block.
/// @return Nothing.
/// @invariant Only parks that route 7 admits are revisited; a batch without
///            single-valued slots and a block that is neither a weak step
///            block nor a zero block do
///            nothing.
/// @see stepFunctionValueAdmits, isInductionSuccessorFunction,
///      RejectedSourceReplay::revisitRejectedIntegration2.
void wakeStepFunctionValues(Memory& mb);

/// @brief The admission route of one constituent of a witness slot at a scope,
///        or 0: the one decision the split's probe and the parked-source
///        replay check share.
///
/// @details
/// An algebra slot is admitted through an operator fact only: route 1 (an
/// admission-map template at the scope or a strict ancestor, recursion-owned
/// values only under `gates.recursionValues`), then route 2 (the single-input
/// operator gate). A slot that only route 5 may admit asks the double-marker
/// demands alone, a slot that only route 7 may admit asks route 7 alone, a
/// slot of both exceptions route 5, then route 7. Any other integration slot
/// asks route 3 (an integration instruction under a matching visible key),
/// route 4 (the exact-scope integration admission set), route 5, route 6 (a
/// marked premise group the slot's source existence holds, D-740) and route 7
/// (the value of a single-valued function at the weak step's induction
/// variable or its successor, `stepFunctionValueAdmits`,
/// D-887), in that order; the strong step
/// block's induction demands count under `gates.strongDemands`. Route 3 is
/// decided by the instructions' own gates through the split's linked
/// arguments and arriving expression, or, in the replay check, by the
/// refusal marks of the parked source (`integrationDemandOpen`), which the
/// split wrote on the instructions that refused the route it parked
/// (`markWitnessLinkRefusals`) and on every instruction under the keys of a
/// slot left blocked by an enclosing slot not admitted
/// (`markBlockedSlotRefusals`, D-482). Every probe
/// is read-only: nothing is admitted or recorded.
///
/// The split calls it from `probeRoute` with the candidate constituent, the
/// slot's temporary or permanent name and the marked constituent; the replay
/// check from `RejectedSourceReplay::queueParkedExistence` with the park key
/// for both texts and `marker` as the name. Since the park records the slot's
/// route set (`kRejectedFlagDoubleMarkerOnly`, `kRejectedFlagStepValueOnly`)
/// and both sides read the gates from `originalInductionGates`, a parked
/// source is replayed exactly when the replayed split finds a route for the
/// parked constituent (D-726).
///
/// @param mb           Owning block.
/// @param routes       The slot's route set.
/// @param gates        The original's induction gates at the scope.
/// @param candidate    The constituent with the slot's name.
/// @param variable     The slot's name in @p candidate.
/// @param marker       The constituent with the slot written as `marker`.
/// @param validityName The scope of the split or of the replay target.
/// @param metrics      The slot's generation and secondary-witness budgets
///                     (algebra routes).
/// @param hit          Receives the accepted key of a route-5 answer, or null.
/// @param instructions The route-3 instruction gate: the split's or the
///                     replay check's form (asserted to be exactly one).
/// @return 1 to 7 for the first admitting route, 0 for none.
/// @invariant Admits and records nothing; may extend derived class-aware
///            template indexes only.
/// @see originalInductionGates, isAdmittedIncludingAncestors,
///      AdmissionPolicy::isAllowedAsOperatorInput, isAdmittedIntegration,
///      integrationDemandOpen, isAdmittedIntegrationDouble, markedGroupAdmits,
///      stepFunctionValueAdmits.
int slotConstituentRoute(Memory& mb, SlotRoutes routes, const OriginalInductionGates& gates,
            StrSpan candidate, StrSpan variable, StrSpan marker, StrSpan validityName,
            const WitnessAdmissionMetrics* metrics, DoubleMarkerHit* hit,
            const InstructionRoutesGate& instructions) {
            const bool fromPark = instructions.parkedSource != nullptr;
            assert((!fromPark || (instructions.linked == nullptr && instructions.linkedCount == 0
                    && instructions.arriving == nullptr))
                && "slotConstituentRoute: route 3 is decided by the split's gates or by the park's marks, not both");
            if (routes == SlotRoutes::algebra) {
                const StrSpan core = extractExpressionSpan(candidate);
                if (!this->definitions.staticImage().isOperator(core)) return 0;
                if (probeAdmittedIncludingAncestors(mb, candidate, variable, marker, validityName, metrics,
                        gates.recursionValues, gates.original)) return 1;
                const NameId scope = mb.nameMap.lookup(validityName);
                assert(scope != 0 && "slotConstituentRoute: the split's or the replay's scope is minted");
                if (admissionPolicy.isAllowedAsOperatorInput(mb, candidate, variable, scope, metrics)) return 2;
                return 0;
            }
            if (routes == SlotRoutes::doubleMarkerOnly)
                return isAdmittedIntegrationDouble(mb, marker, validityName, gates.strongDemands, hit) ? 5 : 0;
            // Route 7: the value of a single-valued function at the weak
            // step's induction variable or its successor
            // (D-887).
            if (routes == SlotRoutes::stepValueOnly)
                return stepFunctionValueAdmits(mb, candidate, variable, validityName) ? 7 : 0;
            if (routes == SlotRoutes::doubleMarkerOrStepValue) {
                if (isAdmittedIntegrationDouble(mb, marker, validityName, gates.strongDemands, hit)) return 5;
                return stepFunctionValueAdmits(mb, candidate, variable, validityName) ? 7 : 0;
            }
            assert(routes == SlotRoutes::integration && "slotConstituentRoute: a route set of five");
            const bool instruction = fromPark
                ? integrationDemandOpen(mb, marker, validityName, *instructions.parkedSource)
                : probeAdmittedIntegration(mb, candidate, variable, marker, validityName, 0,
                    instructions.linked, instructions.linkedCount, instructions.arriving);
            if (instruction) return 3;
            if (admissionSetIntegrationAdmits(mb, marker, validityName)) return 4;
            if (isAdmittedIntegrationDouble(mb, marker, validityName, gates.strongDemands, hit)) return 5;
            // Route 6: a marked premise group the slot's source existence
            // holds (D-740).
            const StrSpan* source = fromPark ? instructions.parkedSource : instructions.arriving;
            if (source != nullptr && markedGroupAdmits(mb, *source, marker, validityName)) return 6;
            if (stepFunctionValueAdmits(mb, candidate, variable, validityName)) return 7;
            return 0;
        }

/// @brief The scope that owns the key through which a route admits a
///        constituent of a witness slot at a scope.
///
/// @details
/// `slotConstituentRoute` answers which route admits; this answers whose
/// demand the admission answers, for disable code 9 of
/// `DisintegrationProcessor::disintegrateExpr2`: a delivery that answers a
/// demand of a scope above, whose unfolding is complete there, unfolds
/// nothing (D-1042).
/// - Route 1 (an admission-map template): the scope whose template admits
///   first in `isAdmittedIncludingAncestors`' order, the scope itself before
///   its strict ancestors.
/// - Route 3 (an integration instruction): the scope itself when an
///   instruction under a key owned there admits, otherwise the owner of the
///   first admitting key, the scope whose demands an OR case, an induction
///   scope or an `_if_` scope reads (`ancestorDemandOwner`, D-572, I-334).
///   The keys and their order are `matchingVisibleIntegrationDemands`', each
///   probed through `isAdmittedIntegration` with that key selected.
/// - Route 5 (a double-marker demand): the scope of the key @p hit accepted.
/// - Routes 2 (the single-input operator gate), 4 (the scope's own
///   integration admission set), 6 (a marked premise group) and 7 (a step
///   function value) read no key of another scope: the scope itself.
/// Every probe is read-only, as in `slotConstituentRoute`, and must find the
/// route that call returned for the same arguments (asserted).
///
/// @param mb           Owning block.
/// @param route        The route `slotConstituentRoute` returned, 1 to 7.
/// @param gates        The original's induction gates at the scope.
/// @param candidate    The constituent with the slot's name.
/// @param variable     The slot's name in @p candidate.
/// @param marker       The constituent with the slot written as `marker`.
/// @param validityName The scope of the split.
/// @param metrics      The slot's budgets (route 1).
/// @param hit          The key a route-5 answer accepted.
/// @param instructions The split's route-3 instruction gate (never a park's).
/// @return The validity id of the owning scope: @p validityName's own id or
///         a strict ancestor's.
/// @invariant Admits and records nothing; may extend derived class-aware
///            template indexes only, as the route probes do.
/// @see slotConstituentRoute, isAdmittedIncludingAncestors,
///      matchingVisibleIntegrationDemands, ancestorDemandOwner.
NameId admittingKeyOwner(Memory& mb, int route, const OriginalInductionGates& gates,
            StrSpan candidate, StrSpan variable, StrSpan marker, StrSpan validityName,
            const WitnessAdmissionMetrics* metrics, const DoubleMarkerHit& hit,
            const InstructionRoutesGate& instructions) {
            assert(route >= 1 && route <= 7 && "admittingKeyOwner: a route that admitted");
            assert(instructions.parkedSource == nullptr
                && "admittingKeyOwner: asked for a split, never for a park");
            const NameId scope = mb.nameMap.lookup(validityName);
            assert(scope != 0 && "admittingKeyOwner: the split's scope is minted");
            if (route == 1) {
                NameId owner = 0;
                const bool admitted = probeAdmittedIncludingAncestors(mb, candidate, variable, marker, validityName,
                    metrics, gates.recursionValues, gates.original, &owner);
                assert(admitted && owner != 0 && "admittingKeyOwner: a route-1 admission has an admitting scope");
                (void)admitted;
                return owner;
            }
            if (route == 5) {
                assert(hit.key != 0 && "admittingKeyOwner: a route-5 admission names its key");
                return Codec<StatementKey>::decode(hit.key).validity;
            }
            if (route != 3) return scope;
            ScratchArena& strings = workerStringScratch();
            ScratchArena& arena = workerGenScratch();
            ScratchScope stringFrame(strings), arenaFrame(arena);
            // Owned copies before any probe: the class-aware match mints templates.
            const ScratchString scopeName = copySpanScratch(strings, validityName);
            const ScratchString renamed = gl::DefinitionExpansion::prefixNonMarkerArgumentsWithUScratch(strings, marker);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            matchingVisibleIntegrationDemands(mb, StrSpan(renamed), StrSpan(scopeName), scope, matches, arena);
            NameId other = 0;
            for (int32_t i = 0; i < matches.size(); ++i) {
                const NameId owner = Codec<StatementKey>::decode(matches[i]).validity;
                if (owner != scope && other != 0) continue;
                if (!probeAdmittedIntegration(mb, candidate, variable, marker, StrSpan(scopeName), matches[i],
                        instructions.linked, instructions.linkedCount, instructions.arriving)) continue;
                if (owner == scope) return scope;
                other = owner;
            }
            assert(other != 0 && "admittingKeyOwner: a route-3 admission has an admitting key");
            return other;
        }

/// @brief Check whether a marked integration constituent is admitted through
///        Route 4 (`admissionSetIntegration`), blocking duplicate mints of
///        already-settled uniquely-definable objects.
///
/// @details
/// Returns `false` when `mb.overallHashMemory.admissionSetIntegration` is empty
/// or contains no class-aware match for `(marker, validityName)` at exact scope
/// (using `scopeHint` when non-zero). Entries remain in
/// `admissionSetIntegration` (`I-22`), so when the matched marker is a
/// positive compound (`AdmissionPolicy::isPositiveCompoundCore`) carrying
/// `"marker"` at a configured `uniquely_definable` slot
/// (`MarkedPremiseGroups::markerAtUniquelyDefinable`), this helper extracts all
/// non-`"marker"` arguments; if none is empty or prefixed with `"repl_"` or
/// `"u_"`, it sorts and deduplicates them and returns `false` once
/// `IntegrationProcessor::knownVersionSettlesMarkedPremise` confirms a known
/// statement at `validityName` or an ancestor already names the object.
/// Atomic predicates, non-uniquely-definable predicates, and `"repl_"` / `"u_"`
/// templates pass through unchanged.
///
/// @param mb           Owning logical block.
/// @param marker       Marked integration constituent (bare names, single `marker`).
/// @param validityName Target validity scope spelling (registered in `mb.nameMap`).
/// @param scopeHint    Optional pre-resolved `NameId` of @p validityName (0 to look up).
/// @return True iff Route 4 admits @p marker at @p validityName.
/// @invariant Pure read on admission state (`I-22`); allocates nothing on the
///            heap; synchronizes only derived canonical template indexes.
/// @see MarkedPremiseGroups::markerAtUniquelyDefinable,
///      IntegrationProcessor::knownVersionSettlesMarkedPremise,
///      slotConstituentRoute, DisintegrationProcessor::disintegrateExpr2,
///      RejectedSourceReplay::hasPotentialParkedDemand,
///      RejectedSourceReplay::queueParkedExistence.
bool admissionSetIntegrationAdmits(Memory& mb, StrSpan marker, StrSpan validityName,
    NameId scopeHint = 0);

/// @brief File the marked premise groups of the block's integration keys
///        whose marker stands at a uniquely definable position
///        (D-740).
///
/// @details
/// For every key of `admissionMapIntegration` that is a trigger
/// (`MarkedPremiseGroups::markerAtUniquelyDefinable`), every rule chain
/// whose head has the key's predicate and is visible at the key's scope
/// (`IntegrationProcessor::forEachVisibleHeadChain`: the block's chains and
/// its received theorem-store chains) is bound to the key
/// (`MarkedPremiseGroups::bindRule`, the block's anchor arguments for the
/// rule's anchor premise). A qualifying rule's group is filed once in
/// `LbMemory::markedPremiseGroups` under its text and the key's scope. Run
/// once per burst at the end of the algebra admission drain, so a rule that
/// arrives later is bound to the keys already there.
///
/// @param mb The owning LB (single-threaded seam).
/// @return Nothing.
/// @invariant Mints only `lbStateInterner` texts and the group set; 0% heap.
/// @see RejectedSourceReplay::recheckMarkedPremiseGroups, markedGroupAdmits.
void fileMarkedPremiseGroups(Memory& mb);

/// @brief Whether every premise of a group without the marker is known at a
///        scope or above (D-740).
///
/// @details
/// The group's rule concludes its uniquely definable value only when all of
/// its premises hold: the marked ones come from the existence whose witness
/// is admitted, these from the scope's knowledge.
///
/// @param mb      The owning LB.
/// @param group   The group.
/// @param scopeId The scope (an existing NameMap id).
/// @return True when every other premise is known there.
/// @invariant Pure; mints nothing.
/// @see EquivalenceQueries::elementKnownAtOrAbove.
bool markedGroupOthersKnown(Memory& mb, const MarkedGroupView& group, NameId scopeId) {
            for (int32_t i = 0; i < group.otherN; ++i)
                if (!equivalenceQueries.elementKnownAtOrAbove(group.other[i], scopeId, mb)) return false;
            return true;
        }

/// @brief Route 6: whether a slot of an existence is admitted through a
///        marked premise group (D-740).
///
/// @details
/// The slot's constituent must belong to the existence's own witness and one
/// of the existence's one-level or flat variants must hold exactly the
/// marked premises of a group filed at @p validityName or a strict ancestor
/// (`MarkedPremiseGroups::coversGroup`), and every other premise of that
/// group must be known at @p validityName or above. The value is then
/// unique: the group's rule concludes the trigger's uniquely definable
/// value from it.
///
/// @param mb           The owning LB.
/// @param source       The slot's source existence, bare names.
/// @param constituent  The slot's constituent with the slot written
///                     `marker`.
/// @param validityName The scope of the split or of the replay target.
/// @param visitCache   Optional per-visit cache of checked route-6 variants and premises.
/// @return True when a group admits the slot.
/// @invariant Admits and records nothing; mints nothing.
/// @see slotConstituentRoute, MarkedPremiseGroups::coversGroup.
bool markedGroupAdmits(Memory& mb, StrSpan source, StrSpan constituent,
            StrSpan validityName, MarkedGroupVisitCache* visitCache = nullptr) {
            const int32_t groupN = mb.lbMemory.markedPremiseGroups.count();
            if (groupN == 0) return false;
            if (visitCache != nullptr && visitCache->readyCount == 0) return false;
            const NameId scope = mb.nameMap.lookup(validityName);
            assert(scope != 0 && "markedGroupAdmits: the slot's scope is minted");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            MarkedVariant variants[kMarkedVariantCap];
            int32_t variantN = 0;
            bool variantsReady = false;
            const auto prepareVariants = [&]() -> bool {
                if (variantsReady) return true;
                variantN = MarkedPremiseGroups::markedVariants(
                    definitions, source, strings, variants, kMarkedVariantCap);
                bool topWitness = false;
                for (int32_t v = 0; v < variantN && !topWitness; ++v) {
                    if (variants[v].kind != IntegrationRuleKind::OneLevel) continue;
                    for (int32_t a = 0; a < variants[v].atomN && !topWitness; ++a)
                        topWitness = equalSpans(variants[v].atoms[a], constituent);
                }
                if (!topWitness) return false;
                variantsReady = true;
                return true;
            };
            const auto checkGroupTextId = [&](int32_t textId, bool othersKnown) -> bool {
                MarkedGroupView group;
                MarkedPremiseGroups::parseGroupText(mb.lbStateInterner.decodeView(textId), group);
                bool covers = false;
                for (int32_t v = 0; v < variantN && !covers; ++v)
                    covers = MarkedPremiseGroups::sameAtomSet(
                        variants[v].atoms, variants[v].atomN, group.marked, group.markedN);
                if (!covers) return false;
                return othersKnown || markedGroupOthersKnown(mb, group, scope);
            };
            if (visitCache != nullptr) {
                if (visitCache->readyCount == -1) {
                    int32_t count = 0;
                    bool overflow = false;
                    for (int32_t id = 1; id <= groupN; ++id) {
                        const int64_t entry = mb.lbMemory.markedPremiseGroups.keyAt(id);
                        const NameId groupScope = static_cast<NameId>(entry);
                        if (groupScope != scope && !mb.nameMap.isStrictAncestor(groupScope, scope)) continue;
                        const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(entry) >> 32);
                        MarkedGroupView group;
                        MarkedPremiseGroups::parseGroupText(mb.lbStateInterner.decodeView(textId), group);
                        if (!markedGroupOthersKnown(mb, group, scope)) continue;
                        if (count < MarkedGroupVisitCache::kInlineReadyCap) {
                            visitCache->readyTextIds[count++] = textId;
                        } else {
                            overflow = true;
                            break;
                        }
                    }
                    visitCache->readyCount = overflow ? -2 : count;
                    if (visitCache->readyCount == 0) return false;
                }
                if (visitCache->readyCount >= 0) {
                    if (!prepareVariants()) return false;
                    for (int32_t i = 0; i < visitCache->readyCount; ++i)
                        if (checkGroupTextId(visitCache->readyTextIds[i], true)) return true;
                    return false;
                }
            }
            for (int32_t id = 1; id <= groupN; ++id) {
                const int64_t entry = mb.lbMemory.markedPremiseGroups.keyAt(id);
                const NameId groupScope = static_cast<NameId>(entry);
                if (groupScope != scope && !mb.nameMap.isStrictAncestor(groupScope, scope)) continue;
                if (!prepareVariants()) return false;
                const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(entry) >> 32);
                if (checkGroupTextId(textId, false)) return true;
            }
            return false;
        }

/// @brief File the double-marker demand of one OR disjunct of a flattened
        ///        root integration goal (D-492), or of the one condition of a
        ///        flat variant that holds both of its open witnesses
        ///        (D-725).
        ///
        /// @details
        /// Three sources file through it: the disjunct an OR introduction of
        /// a root goal concludes from and the one condition of a root goal's
        /// flat variant that `singleTwoOpenFlatPremise` selects (both in
        /// `IntegrationProcessor::installRootIntegrationFamily`), and the
        /// strong step block's induction demands. An expression of the wrong
        /// shape (`makeDoubleMarkerKeyScratch` false), one whose predicate may
        /// not key an integration instruction
        /// (`isIntegrationInstructionKeyEligible`) or is not configured files
        /// nothing — the same eligibility the single-marker keys of
        /// `prepareIntegrationCore2` Case C use. A new key wakes the parked
        /// integration sources at its scope and below that it now admits; a
        /// key already filed changes nothing. The key's value carries no
        /// information (always 0).
        ///
        /// An induction demand (a bound premise of the strong step block's
        /// hypotheses) also records its new key: the sum demand as
        /// `Memory::inductionDoubleKey`, the product demand as
        /// `Memory::inductionProductKey`; route 5 through either serves only an
        /// original of lemma input values, sets and operators (D-502,
        /// D-566). The block files each once, so
        /// the key is new and none was recorded before (asserted).
        ///
        /// @param mb              Owning block (single-threaded seam).
        /// @param disjunct        The OR disjunct, the flat variant's condition
        ///                        or the induction demand, in `u_`-prefixed
        ///                        instruction form.
        /// @param validityName    The scope the key is filed at.
        /// @param inductionDemand Which induction demand of the strong step
        ///                        block the key is, or `none`.
        /// @return True iff a new key was filed.
        /// @see makeDoubleMarkerKeyScratch, singleTwoOpenFlatPremise,
        ///      RejectedSourceReplay::revisitRejectedIntegrationDouble,
        ///      IntegrationProcessor::installRootIntegrationFamily,
        ///      isAdmittedIntegrationDouble.
bool updateAdmissionMapIntegrationDouble(Memory& mb, StrSpan disjunct, StrSpan validityName,
            InductionDemand inductionDemand = InductionDemand::none);
private:
/// @brief Replay the deferred ancestor admissions of the open page set and
///        close it — the core of both drains.
///
/// @details
/// Gathers the records, sorts them under `deferredAncestorAdmissionLess`
/// (grant and timing order must not reach proof output, I-107), skips a
/// `dischargedForever` ancestor (I-102, I-112), applies each record with the
/// inline `updateAdmissionMap` and marks the ancestor `hasWork`; then seals,
/// frees and resets the page set. With @p throughSteward the ancestor is loaded
/// and claimed through the steward's seam door around the write
/// (`proveKernel`'s drain); without it the caller is the grid build, where no
/// steward exists and every block with a child is resident.
///
/// @param throughSteward Whether the replay loads and claims each ancestor
///        through the steward (asserted to exist exactly then).
/// @param held A woken step's records; null for the regular batch drain.
/// @return Nothing.
/// @invariant The page set is open on entry and closed afterwards.
/// @see drainDeferredAncestorAdmissions, drainGridBuildAncestorAdmissions.
void replayDeferredAncestorAdmissions(bool throughSteward, SealedPageSet* held = nullptr);

public:
/// @brief Visit @p renamedMarked and its wildcard `pi_` query variants when wildcards are filed.
/// @details Invokes @p visit first on @p renamedMarked, then (iff `integrationWildcardFiled(mb)` holds) on each single-position `pi_` replacement constructed on @p strings across non-marker arguments until @p visit returns true (`D-586`).
/// @tparam Visit Callable `bool(StrSpan queryVariant)`.
/// @param mb            Owning block.
/// @param renamedMarked Marked template in `u_`-prefixed key spelling.
/// @param strings       String-tier scratch arena for variant buffers.
/// @param visit         Visitor returning true to stop iteration early.
/// @return True iff @p visit returned true for @p renamedMarked or a wildcard variant.
/// @invariant Adds no admission or proof record; allocates wildcard buffers only inside per-position scratch scopes on @p strings.
/// @see integrationWildcardFiled, makeWildcardQueryScratch, integrationDemandVisible, collectIntegrationDemandMatches.
template <typename Visit>
bool forEachIntegrationQueryVariant(const Memory& mb, StrSpan renamedMarked,
            ScratchArena& strings, Visit&& visit) const {
            if (visit(renamedMarked)) return true;
            if (!integrationWildcardFiled(mb)) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(renamedMarked, args, ExecutionParameters::MAX_ARITY);
            for (int32_t i = 0; i < n; ++i) {
                if (equalSpans(args[i], StrSpan("marker", 6))) continue;
                ScratchScope variantFrame(strings);
                if (visit(StrSpan(makeWildcardQueryScratch(renamedMarked, i, strings)))) return true;
            }
            return false;
        }

/// @brief Collect route-3 keys under @p renamedMarked (and wildcards) at @p scopeId and optional @p owner.
/// @details Iterates exact and `pi_` wildcard query variants through `forEachIntegrationQueryVariant`, appending `canonicalTemplates.matchingCanonicalTemplates` hits at @p scopeId and (when non-zero) @p owner in deterministic order.
/// @param mb            Owning block.
/// @param renamedMarked Marked template in `u_`-prefixed key spelling.
/// @param scopeId       Primary comparison and key-owning scope id.
/// @param owner         Optional ancestor demand owner scope id, or 0.
/// @param out           Output vector appended with packed keys.
/// @param arena         General-tier scratch arena for matching vectors.
/// @return Nothing.
/// @invariant Adds no admission record; may extend derived canonical template index projections in `mb.templateInterner`.
/// @see forEachIntegrationQueryVariant, integrationDemandVisible, matchingVisibleIntegrationDemands, updateAdmissionMapIntegration.
void collectIntegrationDemandMatches(Memory& mb, StrSpan renamedMarked, NameId scopeId,
            NameId owner, PagedVector<int64_t>& out, ScratchArena& arena) {
            const auto& demands = mb.overallHashMemory.admissionMapIntegration;
            ScratchArena& strings = workerStringScratch();
            forEachIntegrationQueryVariant(mb, renamedMarked, strings, [&](StrSpan query) {
                DirtyState dirty = DirtyState::Clean;
                PagedVector<int64_t> found(&arena, &dirty);
                canonicalTemplates.matchingCanonicalTemplates(mb, demands, mb.lbMemory.canonicalUses.integrationMatches,
                    query, scopeId, scopeId, found, arena);
                for (int32_t k = 0; k < found.size(); ++k) out.push_back(found[k]);
                if (owner != 0) {
                    PagedVector<int64_t> owned(&arena, &dirty);
                    canonicalTemplates.matchingCanonicalTemplates(mb, demands, mb.lbMemory.canonicalUses.integrationMatches,
                        query, owner, scopeId, owned, arena);
                    for (int32_t k = 0; k < owned.size(); ++k) out.push_back(owned[k]);
                }
                return false;
            });
        }

/// @brief Iterate admitting route-3 instructions matching @p markedExpr at @p validityName after gate filters.
/// @details Resolves visible integration demand keys, copies each key onto string scratch across catch-gate checks, loads sorted instructions, filters through `route3BaseGatesRefuse` (the dead-goal reason of a retired hypothesis, `premiseCopyRefuses`, `witnessLinkRefuses`, the served gate `instructionGoalServed`) and `hypothesisCatchRefuses`, asserts entity cap, and invokes @p visit.
/// @tparam Visit Callable `bool(NameId scopeId, StrSpan copiedKey, WorkInstruction& wi, ScratchArena& strings)`.
/// @param mb           Owning block.
/// @param markedExpr   Bare marked constituent.
/// @param validityName Registered scope name.
/// @param linked       Route linked arguments, or null when @p linkedCount is 0.
/// @param linkedCount  Count of @p linked.
/// @param arriving     Optional arriving expression for premise-copy and catch gates.
/// @param visit        Visitor returning false to stop iterating instructions immediately.
/// @return Nothing.
/// @invariant Adds no admission record; may extend derived canonical template index projections in `mb.templateInterner`.
/// @see integrationTrialGates, integrationEnclosingFill.
template <typename Visit>
void forEachAdmittingRouteInstruction(Memory& mb, StrSpan markedExpr, StrSpan validityName,
            const StrSpan* linked, int32_t linkedCount, const StrSpan* arriving, Visit&& visit) {
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena);
            ScratchScope stringFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            const NameId scopeId = resolveVisibleIntegrationDemands(mb, markedExpr, validityName,
                /*checkEligible=*/false, /*assertRegistered=*/true, matches, arena);
            for (int32_t m = 0; m < matches.size(); ++m) {
                const int64_t pk = matches[m];
                ScratchScope keyStrFrame(strings);
                const ScratchString key = copyTemplateKeyScratch(mb, pk, strings);
                ScratchScope matchArenaFrame(arena);
                ArenaIntegrationMap entries(&arena, &mb.valueInterner);
                entries.buildFromCold(mb.overallHashMemory.admissionMapIntegration, pk);
                int32_t instructionN = 0;
                const int32_t* order = entries.sortedIndexArray(instructionN);
                for (int32_t k = 0; k < instructionN; ++k) {
                    ScratchScope instrFrame(arena);
                    WorkInstruction wi(&arena);
                    entries.loadInstructionInto(order[k], wi, mb.valueInterner);
                    if (route3BaseGatesRefuse(mb, scopeId, wi.forbidden, wi.goal(), wi.pathVariables(),
                            arriving != nullptr, /*checkShared=*/false, linked, linkedCount, arriving,
                            wi.markedGoal())) continue;
                    if (arriving != nullptr && hypothesisCatchRefuses(mb, scopeId, StrSpan(key), wi, *arriving)) continue;
                    assert(wi.entityCount() <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
                        && "forEachAdmittingRouteInstruction: entity count exceeds the walk table");
                    if (!visit(scopeId, StrSpan(key), wi, strings)) return;
                }
            }
        }

/// @brief Resolve visible route-3 integration demand keys for bare @p markedExpr at @p validityName.
/// @details Optionally checks key eligibility, resolves @p scopeId (using @p knownScope when non-negative), prefixes non-marker arguments with `u_`, and appends matching visible demands into @p out.
/// @param mb               Owning block.
/// @param markedExpr       Bare marked constituent.
/// @param validityName     Target validity scope name.
/// @param checkEligible    Whether to precheck `isIntegrationDemandLookupEligibleForBlock`.
/// @param assertRegistered Whether to assert that the resolved scope identifier is non-zero.
/// @param out              Empty caller vector receiving matched packed integration demand keys.
/// @param arena            General-tier scratch arena for matching vectors.
/// @param knownScope       Pre-resolved scope identifier, or `-1` to look up @p validityName.
/// @return Resolved non-zero `NameId`, or `0` on ineligibility or missing scope.
/// @invariant Adds no admission record; may extend derived canonical template index projections.
/// @see matchingVisibleIntegrationDemands, forEachAdmittingRouteInstruction, markWitnessLinkRefusals, integrationDemandOpen.
inline NameId resolveVisibleIntegrationDemands(Memory& mb, StrSpan markedExpr, StrSpan validityName,
        bool checkEligible, bool assertRegistered, PagedVector<int64_t>& out,
        ScratchArena& arena, NameId knownScope = -1) {
    if (checkEligible && !admissionPolicy.isIntegrationDemandLookupEligibleForBlock(
            markedExpr, mb, anchorInfo.nameSpan())) {
        return 0;
    }
    const NameId scopeId = knownScope >= 0 ? knownScope : mb.nameMap.lookup(validityName);
    if (assertRegistered) {
        assert(scopeId != 0 && "resolveVisibleIntegrationDemands: expected a registered scope");
    }
    if (scopeId == 0) return 0;
    ScratchArena& strings = workerStringScratch();
    ScratchScope stringFrame(strings);
    const ScratchString renamed =
        gl::DefinitionExpansion::prefixNonMarkerArgumentsWithUScratch(strings, markedExpr);
    matchingVisibleIntegrationDemands(mb, StrSpan(renamed), validityName, scopeId, out, arena);
    return scopeId;
}

/// @brief Whether an integration instruction's marked goal is already served
///        at a scope, so the instruction takes no new fill.
///
/// @details
/// The marked goal G is the goal the instruction integrates, its open argument
/// written `marker`. G is served at @p scopeId when it has exactly one open
/// argument (`marker`; `marker1` and `marker2` count as open too, so a
/// two-marker goal is never served), at a position the core declares uniquely
/// definable, and a statement known at @p scopeId or at an ancestor of it has
/// G's core and, at every other position, an argument equal to G's by
/// equivalence class at @p scopeId: `IntegrationProcessor::knownVersionSettlesMarkedPremise`
/// (the reader of D-568). That statement already names the value the
/// instruction would build, so a further candidate could only rebuild it.
///
/// Nothing is recorded: a later route asks again. A marked goal without a
/// marker (a root goal, as a subproof park files it) has no open argument and
/// is never served, nor is an empty text. Nothing is derived from the answer:
/// a key whose every instruction is served is no demand, so it takes no fill,
/// replays no parked source and opens no demand-built rule instance.
///
/// @param mb         The owning block.
/// @param markedGoal The instruction's marked goal (any lifetime; copied
///                   before the check).
/// @param scopeId    The scope the fill would land at (registered).
/// @return True iff the marked goal is served at @p scopeId.
/// @invariant Mints nothing into the name map; reads the statement index and
///            the class view as `knownVersionSettlesMarkedPremise` does.
/// @see route3BaseGatesRefuse, updateAdmissionMapIntegration,
///      IntegrationProcessor::knownVersionSettlesMarkedPremise.
bool instructionGoalServed(Memory& mb, StrSpan markedGoal, NameId scopeId);

/// @brief Evaluate base non-catch route-3 instruction gates (retired hypothesis goal, cross copy, shared input, witness link, served goal).
/// @details Checks in fixed order: in a block whose hypothesis was retired, an instruction whose original goal is one of the hypothesis's own goals refuses every route (`CanonicalTemplateMatcher::retiredHypothesisGoal` on @p goalView); then the enabled gates `premiseCopyRefuses`, `sharedInputRefuses`, `witnessLinkRefuses`; then the served gate `instructionGoalServed` on @p markedGoal. The dead-goal reason comes first: it is a flag test outside a retired block and a permanent refusal inside one. The served gate comes last: it reads the statement index and the classes, the most costly reason, and a later route asks it again. Either refusal is final for the call, so the order changes no answer. The cross, shared and witness gates refuse nothing when their switches are off (`witnessLinkRefuses` refuses only in an induction step block with linked arguments), so a caller may read the gates for every key; the dead-goal and the served gates apply in every block.
/// @param mb          Owning block.
/// @param scopeId     Registered admission scope identifier.
/// @param forbidden   Instruction forbidden metadata sets.
/// @param goalView    Instruction original goal text (needed when @p checkShared is true or the block's hypothesis is retired; asserted then).
/// @param pathVars    Instruction path variable list text.
/// @param checkCross  Whether to evaluate `premiseCopyRefuses` using @p arriving.
/// @param checkShared Whether to evaluate `sharedInputRefuses` using @p goalView and @p arriving.
/// @param linked      Route linked arguments, or null when @p linkedCount is zero.
/// @param linkedCount Count of @p linked.
/// @param arriving    Optional arriving expression required by cross and shared gates.
/// @param markedGoal  The instruction's marked goal (any lifetime: the gates before the served gate mint nothing into the value interner, and `instructionGoalServed` copies it before its reader runs), or empty: the served gate is then off.
/// @return True iff at least one enabled gate refuses the route.
/// @invariant Adds no admission or proof record.
/// @see route3ColdRunAdmits, isAdmittedIntegration, forEachAdmittingRouteInstruction, markWitnessLinkRefusals, instructionGoalServed.
inline bool route3BaseGatesRefuse(Memory& mb, NameId scopeId,
        const IntegrationForbiddenSets& forbidden, StrSpan goalView, StrSpan pathVars,
        bool checkCross, bool checkShared, const StrSpan* linked, int32_t linkedCount,
        const StrSpan* arriving, StrSpan markedGoal = StrSpan()) {
    assert(((!checkCross && !checkShared) || arriving != nullptr)
        && "route3BaseGatesRefuse: arriving expression required by cross/shared gates");
    if (mb.hypothesisRetired) {
        assert(goalView.len > 0 && "route3BaseGatesRefuse: a retired hypothesis needs the instruction's goal");
        if (canonicalTemplates.retiredHypothesisGoal(mb, goalView, scopeId)) return true;
    }
    if (checkCross && premiseCopyRefuses(mb, scopeId, forbidden, *arriving)) return true;
    if (checkShared && sharedInputRefuses(mb, goalView, *arriving, scopeId, forbidden.premiseLevel)) return true;
    if (witnessLinkRefuses(mb, pathVars, linked, linkedCount, scopeId)) return true;
    return !markedGoal.empty() && instructionGoalServed(mb, markedGoal, scopeId);
}

/// @brief Return whether any cold instruction entry under route-3 key @p pk passes enabled gates.
/// @details Looks up @p pk in `admissionMapIntegration`, copies key text when @p checkCatch is true, skips entries carrying non-zero @p markId, evaluates `route3BaseGatesRefuse` (the served gate included, on each entry's marked goal), and evaluates `hypothesisCatchRefusesChecked` when @p checkCatch applies. A key whose run is empty admits as @p emptyRunAdmits says.
/// @param mb          Owning block.
/// @param pk          Packed route-3 `(template, owner)` key.
/// @param scopeId     Registered target admission scope identifier.
/// @param markId      Optional value interner mark identifier to skip, or `0`.
/// @param checkCross  Whether to evaluate `premiseCopyRefuses`.
/// @param checkShared Whether to evaluate `sharedInputRefuses`.
/// @param checkCatch  Whether to evaluate `hypothesisCatchApplies` and `hypothesisCatchRefusesChecked`.
/// @param linked      Route linked arguments, or null when @p linkedCount is zero.
/// @param linkedCount Count of @p linked.
/// @param arriving    Arriving expression pointer required by cross, shared, or catch gates.
/// @param emptyRunAdmits The answer for a key whose run holds no instruction (true for an ungated caller, false otherwise).
/// @return True iff some stored instruction under @p pk is not refused, or the run is empty and @p emptyRunAdmits.
/// @invariant Adds no admission or proof record.
/// @see route3BaseGatesRefuse, isAdmittedIntegration, integrationDemandOpen, instructionGoalServed.
inline bool route3ColdRunAdmits(Memory& mb, int64_t pk, NameId scopeId, int32_t markId,
        bool checkCross, bool checkShared, bool checkCatch, const StrSpan* linked,
        int32_t linkedCount, const StrSpan* arriving, bool emptyRunAdmits = false) {
    assert(((!checkCross && !checkShared && !checkCatch) || arriving != nullptr)
        && "route3ColdRunAdmits: arriving expression required by cross/shared/catch gates");
    const auto& coldMap = mb.overallHashMemory.admissionMapIntegration;
    const int32_t runId = coldMap.lookup(pk);
    if (runId == 0) return false;
    const int32_t rl = coldMap.runLen(runId);
    if (rl == 0) return emptyRunAdmits;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope strFrame(strings);
    ScratchString catchKeyCopy;
    if (checkCatch) catchKeyCopy = copyTemplateKeyScratch(mb, pk, strings);
    const StrSpan catchKey = checkCatch ? StrSpan(catchKeyCopy) : StrSpan();
    for (int32_t i = 0; i < rl; ++i) {
        ScratchScope blobFrame(arena);
        int32_t blobLen = 0;
        const char* blobBytes = coldMap.peekRecordBytes(runId, i, blobLen, arena);
        int32_t goalId = 0;
        int32_t pathVarsId = 0;
        IntegrationForbiddenSets forbidden;
        bool hasMark = false;
        ArenaIntegrationMap::peekColdEntryHeaderAndHasValue(
            blobBytes, blobLen, goalId, pathVarsId, forbidden, markId, hasMark);
        if (markId != 0 && hasMark) continue;
        assert(goalId != 0 && "route3ColdRunAdmits: every filed instruction carries its original goal");
        const StrSpan goalView = (checkShared || checkCatch || mb.hypothesisRetired)
            ? mb.valueInterner.decodeView(goalId) : StrSpan();
        const StrSpan list = (linkedCount > 0 && pathVarsId != 0) ? mb.valueInterner.decodeView(pathVarsId) : StrSpan();
        const int32_t markedGoalId = ArenaIntegrationMap::peekColdEntryMarkedGoal(blobBytes, blobLen);
        assert(markedGoalId != 0 && "route3ColdRunAdmits: every filed instruction carries its marked goal");
        // A view into the value interner: the gates before the served gate
        // mint nothing into it, and the served gate copies it before its
        // reader runs.
        if (route3BaseGatesRefuse(mb, scopeId, forbidden, goalView, list,
                checkCross, checkShared, linked, linkedCount, arriving,
                mb.valueInterner.decodeView(markedGoalId))) continue;
        if (checkCatch && hypothesisCatchApplies(mb, scopeId, catchKey, goalView, *arriving)) {
            WorkInstruction catchWi(&arena);
            ArenaIntegrationMap::loadColdBlobInto(blobBytes, blobLen, catchWi, mb.valueInterner);
            if (hypothesisCatchRefusesChecked(mb, scopeId, catchKey, catchWi, *arriving)) continue;
        }
        return true;
    }
    return false;
}

/// @brief Visit each fully bound, `ordis2KeyEligible` chain element of @p elements.
/// @details Iterates @p elements checking `fullyBoundElement` against sorted @p fixedSorted and `ordis2KeyEligible`, asserts `mb.recursionAuxyImplId != 0`, and invokes @p visit(element).
/// @tparam Visit      Callable `void(StrSpan element)`.
/// @param mb          Owning block.
/// @param elements    Chain elements after replacement.
/// @param elementN    Count of @p elements.
/// @param fixedSorted Sorted fixed argument spans.
/// @param fixedN      Count of @p fixedSorted.
/// @param visit       Visitor invoked for each eligible fully bound element.
/// @return Nothing.
/// @invariant Pure walk; allocates and mints nothing.
/// @see isAdmitted, updateAdmissionMapRecursion, fileHypothesisOrDemand.
template <typename Visit>
inline void forEachBoundHypothesisDemand(const Memory& mb, const StrSpan* elements, int32_t elementN,
        const StrSpan* fixedSorted, int32_t fixedN, Visit&& visit) const {
    for (int32_t k = 0; k < elementN; ++k) {
        if (!fullyBoundElement(elements[k], fixedSorted, fixedN)
            || !admissionPolicy.ordis2KeyEligible(elements[k])) continue;
        assert(mb.recursionAuxyImplId != 0
            && "forEachBoundHypothesisDemand: a hypothesis chain lives in a step block");
        visit(elements[k]);
    }
}

/// @brief Whether an integration key names one object: its one `marker`
///        stands at a uniquely definable slot of its predicate and every
///        other argument is fixed
///        (D-1036).
///
/// @details
/// The marker test is the trigger test of the marked premise keys
/// (`MarkedPremiseGroups::markerAtUniquelyDefinable`): a positive key whose
/// one argument `marker` stands at a position its predicate lists in
/// `uniquely_definable`. The fixed test is the notion of a filed key's fixed
/// arguments that `catchKeyFixedArguments` reads (D-880): every
/// argument other than the marker is spelled `u_<name>`. A key with a second
/// open argument, such as a wildcard's `pi_` (D-586), and a
/// negated key are no such key.
///
/// The value of such a key is determined by its fixed arguments, so two
/// values an instruction under it takes name one object once the block
/// knows the predicate's uniqueness at that slot.
///
/// @param definitions The compiled definitions of the batch.
/// @param key         A filed integration key in its `u_` spelling (an
///                    expression of at least three characters).
/// @return True iff @p key holds one `marker`, at a uniquely definable slot,
///         and no other open argument.
/// @invariant Pure; allocates and mints nothing.
/// @see oneValueHeldAtScope, continueIntegrationInstruction,
///      MarkedPremiseGroups::markerAtUniquelyDefinable, catchKeyFixedArguments.
static bool oneValueKey(const CompiledDefinitionRegistry& definitions, StrSpan key) {
            if (!MarkedPremiseGroups::markerAtUniquelyDefinable(definitions, key)) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(key, args, ExecutionParameters::MAX_ARITY);
            StrSpan fixed[ExecutionParameters::MAX_ARITY];
            return catchKeyFixedArguments(key, fixed, ExecutionParameters::MAX_ARITY) == argN - 1;
        }

/// @brief Whether an instruction under a one-value key already holds a value
///        known at a scope or above it, so that the continuation of a further
///        value would repeat the held value's continuation under another name
///        (D-1036).
///
/// @details
/// The key is read from @p keyPk itself, not from the arriving query, which
/// can match a wildcard key whose second open argument takes many values; a
/// key that is no one-value key (`oneValueKey`) answers false.
///
/// The values of an instruction carry no scope: the instruction lives under
/// a key owned at one scope, and a commit in a scope that key serves (an
/// induction scope, an `_if_` scope or an OR case, D-572)
/// writes its witness into the owner's instruction. A held value therefore
/// counts only when the key's statement with that value at the marker, the
/// `u_` spellings removed, is known at @p scopeId or an ancestor of it,
/// literally or up to the classes of @p scopeId
/// (`EquivalenceQueries::elementKnownAtOrAbove`), the known version of
/// D-568. A value whose statement is known only at a
/// descendant or in another branch of the scope tree, or nowhere yet, does
/// not count. A refusal mark (`refusalMarkScratch`, D-529)
/// shares the value list and is no value: an entry spelled with
/// `kRefusalMarkPrefix` is passed over.
///
/// @param mb      The owning block.
/// @param keyPk   The packed `(template, owning scope)` key of the
///                instruction.
/// @param entries The key's arena snapshot.
/// @param entry   The instruction's row in @p entries.
/// @param scopeId The fill or commit scope (registered, nonzero).
/// @param strings String-tier scratch arena; every allocation on it is
///                released before the return.
/// @return True iff the key is a one-value key and a value the instruction
///         holds, refusal marks aside, is known at @p scopeId or above.
/// @invariant Mints no proof row and nothing into the name map or the value
///            interner; may update the derived comparison indexes the known
///            probe reads; allocates on @p strings only, inside its own frame.
/// @see oneValueKey, continueIntegrationInstruction,
///      CanonicalTemplateMatcher::integrationValueSeenAtScope,
///      IntegrationProcessor::knownVersionSettlesMarkedPremise.
bool oneValueHeldAtScope(Memory& mb, int64_t keyPk, const ArenaIntegrationMap& entries,
            int32_t entry, NameId scopeId, ScratchArena& strings) {
            assert(scopeId != 0 && "oneValueHeldAtScope: a registered scope");
            if (entries.entries[entry].valHead < 0) return false;
            ScratchScope frame(strings);
            // The key copied: the known probe may mint into the template
            // interner the view would alias (I-3).
            const ScratchString key = copyTemplateKeyScratch(mb, keyPk, strings);
            if (!oneValueKey(definitions, StrSpan(key))) return false;
            const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(key));
            for (int32_t node = entries.entries[entry].valHead; node >= 0; node = entries.valNodes[node].prev) {
                const StrSpan held = mb.valueInterner.decodeView(entries.valNodes[node].valueId);
                if (startsWithSpan(held, kRefusalMarkPrefix, static_cast<std::size_t>(kRefusalMarkPrefixLength))) continue;
                ScratchScope probeFrame(strings);
                const StrReplacement value[1] = { { StrSpan("marker", 6), held } };
                const ScratchString probe = replaceKeysScratch(strings, StrSpan(clean), value, 1);
                if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(probe), scopeId, mb)) return true;
            }
            return false;
        }

/// @brief Record @p fillValue into an accepting route-3 instruction and fire its continuation.
/// @details Shared commit tail of `isAdmittedIntegration` and `updateAdmissionMapIntegration`: reloads `ArenaIntegrationMap`, deduplicates via `integrationValueSeenAtScope`, opens an int scope when `premiseLevel != 0` outside int scopes, writes the updated entry (`writeToCold`), updates witness/size/compound tracking according to @p fromStatementFill, extends path variables, and invokes `prepareIntegrationCore2`. The continuation alone is left out for an unbound instruction that continues outside every int scope when it already holds a value of a one-value key known at the scope or above (`oneValueHeldAtScope`, D-1036); the value is still written and every record still made.
/// @param mb                Owning block.
/// @param keyPk             Packed `(template, owning scope)` key being updated.
/// @param wiSrc             Accepted instruction snapshot from outer loop.
/// @param fillValue         Admitted witness name or filled canonical statement argument.
/// @param cleanedMarkedExpr Marked key expression cleaned for continuation (`renamedMarkedExpr` or `replacedCopy`).
/// @param validityName      Target admission/fill scope name.
/// @param scopeId           Interned id of @p validityName.
/// @param insideIntScope    Whether @p scopeId is an int scope (`fromStatementFill`) or at/below one (`!fromStatementFill`).
/// @param fromStatementFill True when called from statement fill (`updateAdmissionMapIntegration`), false from witness admission (`isAdmittedIntegration`).
/// @param markerReplacement Single-pair `"marker" -> "u_<fillValue>"` replacement array.
/// @param genArena          Worker general-tier scratch arena.
/// @param strArena          Worker string-tier scratch arena.
/// @param intScopes         Optional int-scope collector (required when `!fromStatementFill` and opening an int scope).
/// @return Nothing.
/// @invariant 0% heap; caller holds @p cleanedMarkedExpr and @p markerReplacement outside @p strArena child frames.
/// @see isAdmittedIntegration, updateAdmissionMapIntegration.
inline void continueIntegrationInstruction(Memory& mb, int64_t keyPk, const WorkInstruction& wiSrc,
            StrSpan fillValue, StrSpan cleanedMarkedExpr, StrSpan validityName, NameId scopeId,
            bool insideIntScope, bool fromStatementFill, const StrReplacement* markerReplacement,
            ScratchArena& genArena, ScratchArena& strArena, InductionScopeSink* intScopes);

/// @brief Tier-2 inner twin of @ref continueIntegrationInstruction sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Records @p fillValue into an accepting route-3 instruction and synchronously invokes `IntegrationProcessor::prepareIntegrationCore2NoDrain` without creating a top-level work queue.
/// @param mb                Owning LB.
/// @param keyPk             Template key of the instruction group being filled.
/// @param wiSrc             Matching stored work instruction (uncleaned).
/// @param fillValue         Concrete term substituting for `"marker"`.
/// @param cleanedMarkedExpr Marker-filled expression string with `u_` stripped.
/// @param validityName      Original admission scope name.
/// @param scopeId           Resolved `NameId` of @p validityName.
/// @param insideIntScope    Whether @p scopeId is an int scope (`fromStatementFill`) or at/below one.
/// @param fromStatementFill True when called from statement fill, false from witness admission.
/// @param markerReplacement Single-pair `"marker" -> "u_<fillValue>"` replacement array.
/// @param genArena          Worker general-tier scratch arena.
/// @param strArena          Worker string-tier scratch arena.
/// @param intScopes         Optional int-scope collector.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`; 0% heap.
/// @see continueIntegrationInstruction, IntegrationProcessor::prepareIntegrationCore2NoDrain.
inline void continueIntegrationInstructionNoDrain(Memory& mb, int64_t keyPk, const WorkInstruction& wiSrc,
            StrSpan fillValue, StrSpan cleanedMarkedExpr, StrSpan validityName, NameId scopeId,
            bool insideIntScope, bool fromStatementFill, const StrReplacement* markerReplacement,
            ScratchArena& genArena, ScratchArena& strArena, InductionScopeSink* intScopes);

/// @brief File a `(in2[<first>,marker,<second>])` demand against @p chainElement and wake matching parks.
/// @details Orders @p first and @p second into sorted fixed arguments, calls `updateAdmissionMap` on @p chainElement, and calls `revisitRejected2` on the constructed marker demand.
/// @param mb              Owning block.
/// @param first           First fixed argument (caller-owned span surviving `updateAdmissionMap`).
/// @param second          Second fixed argument (caller-owned span surviving `updateAdmissionMap`).
/// @param chainElement    One-element `in2` chain containing a free digit at the marker slot.
/// @param scope           Target admission scope name (owned string copy).
/// @param recursionStatus Passed as `recursionStatus` to `updateAdmissionMap`.
/// @return Nothing.
/// @invariant Mints `admissionMap` keys at @p scope and wakes parked algebra existences.
/// @see in2AtomScratch, fileForcedSuccessorDemand, fileTwinValueDemands.
void fileIn2Demand(Memory& mb, StrSpan first, StrSpan second, StrSpan chainElement,
            StrSpan scope, bool recursionStatus);

/// @brief Tier-2 inner twin of @ref fileIn2Demand sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Orders @p first and @p second, calls `updateAdmissionMapNoDrain`, and wakes parked existences via `revisitRejected2` without creating a top-level work queue.
/// @param mb              Owning block.
/// @param first           First fixed argument.
/// @param second          Second fixed argument.
/// @param chainElement    One-element `in2` chain containing a free digit at the marker slot.
/// @param scope           Target admission scope name.
/// @param recursionStatus Passed to `updateAdmissionMapNoDrain`.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see fileIn2Demand, updateAdmissionMapNoDrain, StatementMemory::drainWorkQueue.
void fileIn2DemandNoDrain(Memory& mb, StrSpan first, StrSpan second, StrSpan chainElement,
            StrSpan scope, bool recursionStatus);

/// @brief Return whether @p opSpan names a commutative anchor operation declared on @p mb.
///
/// @details Resolves anchor arguments via `ScopeSyntax::anchorArgumentSpans` and checks whether
///          any 1-based position in `ProverParameters::commutativeAnchorPositions` matches
///          @p opSpan (`D-681`).
///
/// @param mb     Owning logical block.
/// @param opSpan Operation argument token span (bare name without `u_`).
/// @return `true` iff @p opSpan equals a declared commutative anchor operation of @p mb.
/// @invariant Pure read; allocates and mints nothing.
/// @see commutedDemandAtomScratch, fileTwoInputOpDemand, IntegrationProcessor::demandGoalDecomposedOperands.
bool isDeclaredCommutativeOperation(const Memory& mb, StrSpan opSpan) const;

/// @brief File an output-marker algebra demand `(<core>[<arg0>,<arg1>,marker,<op>])` and wake parked existences.
///
/// @details Builds the output-marked demand template and a matching 1-element chain whose output
///          slot holds a fresh free digit not in `{arg0, arg1, op}`, files the demand via
///          `updateAdmissionMap`, and invokes `RejectedSourceReplay::revisitRejected2` on the
///          marked template (never filing a commutative twin for an output demand, `D-681`).
///
/// @param mb              Owning logical block (single-threaded per block / worker claim).
/// @param core            Two-input configured atomic operator predicate name (arity 4).
/// @param arg0            First input operand span (`inputIndices[0]`).
/// @param arg1            Second input operand span (`inputIndices[1]`).
/// @param op              Operation slot argument span (`operationSlot`).
/// @param scope           Target admission validity scope name.
/// @param recursionStatus Passed as `recursionStatus` to `updateAdmissionMap`.
/// @return `true` iff filing or waking mutated `admissionMap` or internal mail counts.
/// @invariant Zero heap; copies all input spans before interner mutations (`I-3`).
/// @see fileIn2Demand, updateAdmissionMap, IntegrationProcessor::demandGoalDecomposedOperands.
bool fileTwoInputOpDemand(Memory& mb, StrSpan core, StrSpan arg0, StrSpan arg1, StrSpan op,
            StrSpan scope, bool recursionStatus = false);

/// @brief File a two-input operator algebra demand marking slot @p markedSlot and wake parked existences.
///
/// @details Generalizes `fileTwoInputOpDemand` to any of the operator's three
///          value slots (`inputIndices[0]`, `inputIndices[1]`, or `outputIndices[0]`):
///          builds the demand atom placing `marker` at @p markedSlot and a
///          1-element chain placing a fresh free digit there, files it via
///          `updateAdmissionMap`, and invokes `RejectedSourceReplay::revisitRejected2`
///          only when `admissionMap` added or extended an entry (avoiding quiescent
///          wake loops on sources that stay rejected under the existing cap).
///          When @p markedSlot is an input slot under a declared commutative
///          operation (`isDeclaredCommutativeOperation`), also files the
///          `in0`/`in1`-commuted demand twin. Output-marked demands never file
///          a commutative twin (`D-681`).
///
/// @param mb              Owning logical block (single-threaded per block / worker claim).
/// @param core            Two-input configured atomic operator predicate name (arity 4).
/// @param args            Caller-supplied 4-slot argument array; slots other than
///                        @p markedSlot must be non-empty (`args[markedSlot]` is ignored).
/// @param markedSlot      Argument slot index in `{in0, in1, outIdx}` to mark.
/// @param scope           Target admission validity scope name.
/// @param recursionStatus Passed as `recursionStatus` to `updateAdmissionMap`.
/// @return `true` iff filing or waking mutated `admissionMap` or internal mail counts.
/// @invariant Zero heap; copies all input spans onto `workerStringScratch()` before
///            any interner mutation (`I-3`).
/// @see fileTwoInputOpDemand, isDeclaredCommutativeOperation,
///      IntegrationProcessor::demandGoalBridgeOperands.
bool fileTwoInputOpSlotDemand(Memory& mb, StrSpan core, const StrSpan args[4],
            int32_t markedSlot, StrSpan scope, bool recursionStatus = false);

private:
AdmissionPolicy& admissionPolicy;
const ce::AnchorInfo& anchorInfo;
CanonicalTemplateMatcher& canonicalTemplates;
std::mutex& deferredAncestorAdmissionsMutex;
std::optional<SealedPageSet>& deferredAncestorPages;
const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
ScopeTypeResolver& scopeTypes;
std::unique_ptr<MemorySteward>& steward;
IntegrationProcessor& integrationProcessor;
RejectedSourceReplay& rejectedSourceReplay;
EquivalenceQueries& equivalenceQueries;
GoalBacktrack& goalBacktrack;
};
}
#include "../logical_block/integration_processor.hpp"
#include "../logical_block/rejected_source_replay.hpp"
namespace gl {

/// @brief Whether an integration instruction's marked goal is already served
///        at a scope, so the instruction takes no new fill.
///
/// @details
/// The marked goal G is the goal the instruction integrates, its open argument
/// written `marker`. G is served at @p scopeId when it has exactly one open
/// argument (`marker`; `marker1` and `marker2` count as open too, so a
/// two-marker goal is never served), at a position the core declares uniquely
/// definable, and a statement known at @p scopeId or at an ancestor of it has
/// G's core and, at every other position, an argument equal to G's by
/// equivalence class at @p scopeId: `IntegrationProcessor::knownVersionSettlesMarkedPremise`
/// (the reader of D-568). That statement already names the value the
/// instruction would build, so a further candidate could only rebuild it.
///
/// Nothing is recorded: a later route asks again. A marked goal without a
/// marker (a root goal, as a subproof park files it) has no open argument and
/// is never served, nor is an empty text. Nothing is derived from the answer:
/// a key whose every instruction is served is no demand, so it takes no fill,
/// replays no parked source and opens no demand-built rule instance.
///
/// @param mb         The owning block.
/// @param markedGoal The instruction's marked goal (any lifetime; copied
///                   before the check).
/// @param scopeId    The scope the fill would land at (registered).
/// @return True iff the marked goal is served at @p scopeId.
/// @invariant Mints nothing into the name map; reads the statement index and
///            the class view as `knownVersionSettlesMarkedPremise` does.
/// @see route3BaseGatesRefuse, updateAdmissionMapIntegration,
///      IntegrationProcessor::knownVersionSettlesMarkedPremise.
inline bool AdmissionMemory::instructionGoalServed(Memory& mb, StrSpan markedGoal, NameId scopeId) {
            RT_SCOPE_HERE("SERVED_GOAL_GATE");
            assert(scopeId != 0 && "instructionGoalServed: the fill scope is registered");
            if (markedGoal.empty()) return false;
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // Copies: the class view and the statement index the check reads
            // may mint into the interners the caller's views alias (I-3).
            const ScratchString goal = copySpanScratch(strings, markedGoal);
            const ScratchString scope = copyNameIdScratch(mb.nameMap, scopeId, strings);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(StrSpan(goal), args, ExecutionParameters::MAX_ARITY);
            StrSpan fixed[ExecutionParameters::MAX_ARITY];
            int32_t fixedN = 0;
            for (int32_t i = 0; i < argN; ++i) {
                if (equalSpans(args[i], StrSpan("marker", 6)) || equalSpans(args[i], StrSpan("marker1", 7))
                    || equalSpans(args[i], StrSpan("marker2", 7))) continue;
                insertSortedUniqueSpan(fixed, fixedN, ExecutionParameters::MAX_ARITY, args[i],
                    "instructionGoalServed: fixed argument count exceeds MAX_ARITY");
            }
            return integrationProcessor.knownVersionSettlesMarkedPremise(StrSpan(goal), fixed, fixedN, mb,
                StrSpan(scope));
        }

/// @brief Record @p fillValue into an accepting route-3 instruction and fire its continuation.
/// @details Shared commit tail of `isAdmittedIntegration` and `updateAdmissionMapIntegration`: reloads `ArenaIntegrationMap`, deduplicates via `integrationValueSeenAtScope`, opens an int scope when `premiseLevel != 0` outside int scopes, writes the updated entry (`writeToCold`), updates witness/size/compound tracking according to @p fromStatementFill, extends path variables, and invokes `prepareIntegrationCore2`. The continuation alone is left out for an unbound instruction that continues outside every int scope when it already holds a value of a one-value key known at the scope or above (`oneValueHeldAtScope`, D-1036); the value is still written and every record still made.
/// @param mb                Owning block.
/// @param keyPk             Packed `(template, owning scope)` key being updated.
/// @param wiSrc             Accepted instruction snapshot from outer loop.
/// @param fillValue         Admitted witness name or filled canonical statement argument.
/// @param cleanedMarkedExpr Marked key expression cleaned for continuation (`renamedMarkedExpr` or `replacedCopy`).
/// @param validityName      Target admission/fill scope name.
/// @param scopeId           Interned id of @p validityName.
/// @param insideIntScope    Whether @p scopeId is an int scope (`fromStatementFill`) or at/below one (`!fromStatementFill`).
/// @param fromStatementFill True when called from statement fill (`updateAdmissionMapIntegration`), false from witness admission (`isAdmittedIntegration`).
/// @param markerReplacement Single-pair `"marker" -> "u_<fillValue>"` replacement array.
/// @param genArena          Worker general-tier scratch arena.
/// @param strArena          Worker string-tier scratch arena.
/// @param intScopes         Optional int-scope collector (required when `!fromStatementFill` and opening an int scope).
/// @return Nothing.
/// @invariant 0% heap; caller holds @p cleanedMarkedExpr and @p markerReplacement outside @p strArena child frames.
/// @see isAdmittedIntegration, updateAdmissionMapIntegration.
inline void AdmissionMemory::continueIntegrationInstruction(Memory& mb, int64_t keyPk,
            const WorkInstruction& wiSrc, StrSpan fillValue, StrSpan cleanedMarkedExpr, StrSpan validityName,
            NameId scopeId, bool insideIntScope, bool fromStatementFill,
            const StrReplacement* markerReplacement, ScratchArena& genArena, ScratchArena& strArena,
            InductionScopeSink* intScopes) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            continueIntegrationInstructionNoDrain(mb, keyPk, wiSrc, fillValue, cleanedMarkedExpr,
                validityName, scopeId, insideIntScope, fromStatementFill, markerReplacement,
                genArena, strArena, intScopes);
            drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref continueIntegrationInstruction sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Records @p fillValue into an accepting route-3 instruction and synchronously invokes `IntegrationProcessor::prepareIntegrationCore2NoDrain` without creating a top-level work queue.
/// @param mb                Owning LB.
/// @param keyPk             Template key of the instruction group being filled.
/// @param wiSrc             Matching stored work instruction (uncleaned).
/// @param fillValue         Concrete term substituting for `"marker"`.
/// @param cleanedMarkedExpr Marker-filled expression string with `u_` stripped.
/// @param validityName      Original admission scope name.
/// @param scopeId           Resolved `NameId` of @p validityName.
/// @param insideIntScope    Whether @p scopeId is an int scope (`fromStatementFill`) or at/below one.
/// @param fromStatementFill True when called from statement fill, false from witness admission.
/// @param markerReplacement Single-pair `"marker" -> "u_<fillValue>"` replacement array.
/// @param genArena          Worker general-tier scratch arena.
/// @param strArena          Worker string-tier scratch arena.
/// @param intScopes         Optional int-scope collector.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`; 0% heap.
/// @see continueIntegrationInstruction, IntegrationProcessor::prepareIntegrationCore2NoDrain.
inline void AdmissionMemory::continueIntegrationInstructionNoDrain(Memory& mb, int64_t keyPk,
            const WorkInstruction& wiSrc, StrSpan fillValue, StrSpan cleanedMarkedExpr, StrSpan validityName,
            NameId scopeId, bool insideIntScope, bool fromStatementFill,
            const StrReplacement* markerReplacement, ScratchArena& genArena, ScratchArena& strArena,
            InductionScopeSink* intScopes) {
            ArenaIntegrationMap current(&genArena, &mb.valueInterner);
            {
                RT_SCOPE_HERE("UAI_BUILD");
                current.buildFromCold(mb.overallHashMemory.admissionMapIntegration, keyPk);
            }
            const int32_t currentCount = current.entries.size();
            const int32_t currentEntry = current.findOrEmplaceWork(wiSrc, mb.valueInterner);
            assert(current.entries.size() == currentCount
                && "continueIntegrationInstruction: original instruction lost");
            const bool seen = [&] {
                RT_SCOPE_HERE("UAI_SEEN");
                return canonicalTemplates.integrationValueSeenAtScope(mb, current, currentEntry, fillValue, scopeId);
            }();
            if (seen) return;
            // A further name of a one-value key whose value the instruction
            // already holds at the scope or above: an unbound instruction that
            // continues where it is written records the name as any value but
            // does not continue it (D-1036).
            // Read before the write, which adds the new name to the list.
            const bool continuationRepeats = wiSrc.forbidden.premiseLevel == 0 && !insideIntScope
                && oneValueHeldAtScope(mb, keyPk, current, currentEntry, scopeId, strArena);

            NameId intScope = 0;
            if (wiSrc.forbidden.premiseLevel != 0 && !insideIntScope) {
                assert((fromStatementFill || intScopes != nullptr)
                    && "isAdmittedIntegration: a commit that opens an int scope reports it");
                intScope = openIntScope(mb, scopeId, wiSrc, fillValue);
                if (intScope == 0) return;
            } else if (!fromStatementFill && intScopes != nullptr) {
                intScopes->publishedHere = true;
            }

            {
                RT_SCOPE_HERE("UAI_WRITE");
                current.insertValue(currentEntry, mb.valueInterner.encode(fillValue));
                current.writeToCold(mb.overallHashMemory.admissionMapIntegration, keyPk);
                mb.lbMemory.canonicalUses.integrationDemands.changed(keyPk);
            }
            if (!fromStatementFill) recordOneWayWitness(mb, fillValue);
            if (fromStatementFill && (mb.weakStepBlock || mb.strongStepBlock)) {
                if (admittingKeyConnected(mb, keyPk)) recordSizeMarker(mb, fillValue);
            } else if (!mb.weakStepBlock && !mb.strongStepBlock
                    && admittingKeyConnectedToGoal(mb, keyPk, wiSrc.markedGoal())) {
                recordSizeMarker(mb, fillValue);
            }
            if (!fromStatementFill && admissionPolicy.marksCompoundOutput(wiSrc.markedGoal())) {
                assert(wiSrc.entityCount() > 0
                    && "isAdmittedIntegration: a compound operator's instruction holds its root entity");
                const StrSpan rootSignature = wiSrc.signature(0);
                const StrSpan rootCore = extractExpressionUniversalSpan(rootSignature);
                assert(equalSpans(rootCore, extractExpressionUniversalSpan(wiSrc.markedGoal()))
                    && "isAdmittedIntegration: the first entity is the marked goal's root");
                const StaticCoreConfig* rootConfig = this->definitions.staticImage().coreConfig(rootCore);
                StrSpan rootArgs[ExecutionParameters::MAX_ARITY];
                const int32_t rootArgN = getArgsSpans(rootSignature, rootArgs, ExecutionParameters::MAX_ARITY);
                assert(rootConfig != nullptr && rootConfig->outputIndices.size() == 1
                    && rootConfig->outputIndices[0] < rootArgN
                    && "isAdmittedIntegration: a compound operator's root has one output slot");
                if (!equalSpans(rootArgs[rootConfig->outputIndices[0]], StrSpan("marker", 6)))
                    recordCompoundInternalWitness(mb, fillValue);
            }

            WorkInstruction wiCopy(&genArena);
            cleanInstructionWork(wiSrc, wiCopy, cleanedMarkedExpr);
            ScratchScope contStrScope(strArena);
            if (mb.recursionAuxyImplId != 0) {
                bool anchor = false;
                if (fromStatementFill) {
                    StrSpan anchors[ExecutionParameters::MAX_ARITY];
                    const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb,
                        anchorInfo.nameSpan(), anchors, ExecutionParameters::MAX_ARITY);
                    for (int32_t k = 0; k < anchorN && !anchor; ++k)
                        anchor = equalSpans(anchors[k], fillValue);
                }
                if (!anchor) {
                    ScratchScope listScope(strArena);
                    wiCopy.setPathVariables(StrSpan(extendPathListScratch(strArena, wiCopy.pathVariables(), fillValue)));
                }
            }
            ScratchString intScopeName;
            StrSpan continuationScope = validityName;
            if (intScope != 0) {
                const StrSpan intScopeView = mb.nameMap.decodeView(intScope);
                intScopeName = copySpanScratch(strArena, intScopeView);
                continuationScope = StrSpan(intScopeName);
                if (intScopes != nullptr) intScopes->add(intScope);
            }
            if (!continuationRepeats) {
                RT_SCOPE_HERE("UAI_CONTINUE");
                integrationProcessor.prepareIntegrationCore2NoDrain(wiCopy, markerReplacement, 1, mb, continuationScope,
                    StrSpan("", 0), /*continuation=*/true);
            }
        }

/// @brief Seed the LB's admission map from a renamed key chain —
        ///        span-run-native, zero-heap interior.
        ///
        /// @details
        /// Renames the key chain via `renamingChainScratch`, and for each
        /// operator element with exactly one distinct non-remaining argument —
        /// and, in a recursion-owned chain, each positive compound element so
        /// placed that is not a two-input relation
        /// (D-413) — integrates the
        /// marker-substituted form and records the admission entry. Every
        /// string arrives as a `StrSpan` run over stable caller
        /// input; `key`/`remainingArgs` are sorted-unique runs (the former
        /// `std::vector` / `std::set` iteration orders) and `remainingArgs`
        /// MUST be sorted-unique — the frozen sequence, the `withoutRemaining`
        /// set-difference membership, and `prepareIntegration`'s sorted
        /// `unchangeableArgsSorted` all depend on it.
        ///
        /// Every single-marker key to which the call adds a demand value (its
        /// first write, or a value the key did not hold) replays the sources
        /// parked under it at the key's scope, at that scope or at an ancestor
        /// (`RejectedSourceReplay::revisitRejected2`): the demand side of the
        /// D-243 rendezvous, as the algebra drain does for the keys a firing
        /// stages. A source parked before an install wrote its key is thereby
        /// woken at the install (I-416,
        /// D-1043). A value the key already
        /// holds wakes nothing, except for a hypothesis chain filed in an
        /// induction scope, which wakes on every call (D-519).
        ///
        /// A single-marker element whose marked form is a compound operator
        /// with the marker at its uniquely definable output files its
        /// admission entry but prepares no integration when a statement known
        /// at the scope or an ancestor already names its value, or when a
        /// source is parked under its key at the scope or an ancestor
        /// (`IntegrationProcessor::markedCompoundPremiseConstruction`); a
        /// parked source that stands in for the construction is woken in the
        /// same call even when the call adds no demand value
        /// (D-1041).
        ///
        /// Where that test answers that the construction is needed, and the
        /// compound's definition is a recipe of function values whose values
        /// statements known at the scope or an ancestor already name, the
        /// ground instance with its output named is prepared beside it, as a
        /// fully bound premise is
        /// (`IntegrationProcessor::prepareEvaluatedCompoundPremise`,
        /// D-1048).
        ///
        /// @param key               The admission key chain, as spans — the
        ///                          rule's PREMISES only, never its head: a
        ///                          premise-completion demand asks for a
        ///                          missing premise instance; the head is
        ///                          the product the rule derives and can
        ///                          never be demanded (a head marker such as
        ///                          `!(in3[q,d,t,marker])` on the `×` slot is
        ///                          the D-379 bug).
        /// @param keyN              Element count of `key`.
        /// @param remainingArgs     Sorted-unique remaining-argument run.
        /// @param remN              Element count of `remainingArgs`.
        /// @param maxAdmissionDepth Recursion admission depth cap.
        /// @param maxSecondaryNumber Recursion secondary-iteration cap.
        /// @param admissionFlags    The seeded entry's flag byte:
        ///                          `kAdmissionRecursionFlag` marks it
        ///                          recursion-owned, with
        ///                          `kAdmissionInductionHypothesisFlag` it is the
        ///                          induction hypothesis's chain (0, 1 or 3). A
        ///                          hypothesis chain filed in an induction scope
        ///                          wakes the parked sources its demands can eat
        ///                          on every call, also when the value is under
        ///                          the key already (D-519); every other
        ///                          written demand wakes them once (see
        ///                          @details).
        /// @param validityName      Validity scope name for the packed key.
        /// @param recursionStatus   Files each written key's status as
        ///                          recursion although the value stays
        ///                          ordinary (`admissionFlags == 0`): a witness
        ///                          admitted through the key becomes a product
        ///                          of recursion, pure for the marker gate,
        ///                          while the value keeps the ordinary
        ///                          admission gate, which admits for originals
        ///                          with witness arguments too (I-285 reads the
        ///                          value's flag only). The forced successor
        ///                          demand's setting
        ///                          (D-571).
        /// @param weakHypothesisInstall True only when a weak step block
        ///                          installs its induction hypothesis's chain:
        ///                          if no element of the chain has an ordinary
        ///                          demand (the hypothesis cannot start
        ///                          eating), every element with exactly two
        ///                          unbound arguments demands an integration
        ///                          with the two markers `marker1` and
        ///                          `marker2`
        ///                          (D-586).
        /// @invariant The interner-touch sequence per admitted element is
        ///            FROZEN, in this order: (non-atomic only)
        ///            `nameMap.encode(removed)`; `valueInterner.encode` per
        ///            remainingArg in SET order (remIds); `valueInterner.encode`
        ///            per renamedKey element in CHAIN order (keyIds);
        ///            `mintTemplateKey(removed, validityName)`;
        ///            `templateInterner.encode` per non-`"marker"` arg of
        ///            `removed` in getArgs order. The remainingArgs-before-key
        ///            order (remIds before keyIds) is load-bearing — pinned by
        ///            `admission_value_ctor_mint_order_frozen`. This span
        ///            conversion swaps argument TYPES at existing calls, never
        ///            the call order (`renamingChainScratch` mints nothing).
        /// @see renamingChainScratch, prepareIntegration, mintTemplateKey,
        ///      insertAdmissionIdsBlob, classifyChainElement,
        ///      RejectedSourceReplay::revisitRejected2, drainAdmissionKeysAlgebra,
        ///      IntegrationProcessor::markedCompoundPremiseConstruction.
inline void AdmissionMemory::updateAdmissionMap(Memory& mb,
            const StrSpan* key, int32_t keyN,
            const StrSpan* remainingArgs, int32_t remN,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            StrSpan validityName,
            bool recursionStatus,
            bool weakHypothesisInstall) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            updateAdmissionMapNoDrain(mb, key, keyN, remainingArgs, remN, maxAdmissionDepth,
                maxSecondaryNumber, admissionFlags, validityName, recursionStatus, weakHypothesisInstall);
            drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref updateAdmissionMap sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Synchronously invokes `prepareHypothesisPremiseNoDrain` and `prepareIntegrationNoDrain` and records admission entries without creating a top-level work queue.
/// @param mb                    Owning LB.
/// @param key                   Admission key chain premise spans.
/// @param keyN                  Number of premises in @p key.
/// @param remainingArgs         Sorted-unique remaining argument spans.
/// @param remN                  Length of @p remainingArgs.
/// @param maxAdmissionDepth     Recursion admission depth cap.
/// @param maxSecondaryNumber    Recursion secondary-iteration cap.
/// @param admissionFlags        Seeded entry flag byte (`0`, `1`, or `3`).
/// @param validityName          Target validity scope spelling.
/// @param recursionStatus       Whether to file keys with `kAdmissionRecursionStatusFlag`.
/// @param weakHypothesisInstall Weak step block induction hypothesis flag.
/// @return Nothing.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see updateAdmissionMap, IntegrationProcessor::prepareHypothesisPremiseNoDrain, IntegrationProcessor::prepareIntegrationNoDrain.
inline void AdmissionMemory::updateAdmissionMapNoDrain(Memory& mb,
            const StrSpan* key, int32_t keyN,
            const StrSpan* remainingArgs, int32_t remN,
            int maxAdmissionDepth,
            int maxSecondaryNumber,
            uint8_t admissionFlags,
            StrSpan validityName,
            bool recursionStatus,
            bool weakHypothesisInstall) {
            assert(isValidAdmissionFlagByte(admissionFlags)
                && "updateAdmissionMap: malformed flag byte");
            assert((admissionFlags & kAdmissionRecursionStatusFlag) == 0
                && "updateAdmissionMap: pass recursionStatus bool instead of bit 2");
            assert((!recursionStatus || admissionFlags == 0)
                && "updateAdmissionMap: a recursion status beside a recursion-owned value is its flag already");
            const bool partOfRecursion = (admissionFlags & kAdmissionRecursionFlag) != 0;
            const uint8_t storedFlags = recursionStatus
                ? kAdmissionRecursionStatusFlag
                : admissionFlags;

            // One ScratchScope for the whole call: the renamed chain and every
            // per-element `removed` byte-bump forward on `sArena` and reclaim
            // together at function exit (never rewound inside the loop, 09c
            // Section 4 point 4). renamingChainScratch mints nothing, so the
            // frozen interner-touch sequence below is untouched.
            ScratchArena& sArena = workerStringScratch();
            ScratchScope sc(sArena);
            const NameId canonicalScope = mb.nameMap.encode(validityName);
            if (!partOfRecursion && !weakHypothesisInstall) {
                canonicalTemplates.initializeCanonicalScope(mb, canonicalScope);
                if (!chainMayHaveSingleMarkerDemand(key, keyN, remainingArgs, remN)) return;
            }
            const bool hypothesisInInductionScope =
                (admissionFlags & kAdmissionInductionHypothesisFlag) != 0
                && gl::ScopeSyntax::isInductionScope(mb.nameMap, canonicalScope);
            StrSpan renamedKey[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            StrSpan canonicalRemaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            bool excludedAnchor = false;
            remN = canonicalTemplates.canonicalAdmissionChain(mb, key, keyN, remainingArgs, remN,
                canonicalScope, sArena, renamedKey, canonicalRemaining, excludedAnchor);
            remainingArgs = canonicalRemaining;
            const int32_t renamedN = keyN;

            // The weak hypothesis's two-marker start
            // (D-586): when a weak step block
            // installs its hypothesis's chain and no element of it has an
            // ordinary demand (a fully bound premise or one unbound argument),
            // the hypothesis cannot start eating; only then does every element
            // with exactly two unbound arguments demand an integration with
            // both of them marked.
            bool twoMarkerStart = false;
            if (weakHypothesisInstall) {
                assert(admissionFlags == (kAdmissionRecursionFlag | kAdmissionInductionHypothesisFlag)
                    && "updateAdmissionMap: a weak hypothesis install carries the hypothesis flags");
                twoMarkerStart = true;
                for (int32_t i = 0; i < renamedN && twoMarkerStart; ++i) {
                    StrSpan probeUnbound[ExecutionParameters::MAX_ARITY];
                    int32_t probeUnboundN = 0;
                    const ChainElementDemand probe = classifyChainElement(renamedKey[i],
                        remainingArgs, remN, partOfRecursion, probeUnbound, probeUnboundN);
                    if (probe == ChainElementDemand::fullyBoundPremise
                        || probe == ChainElementDemand::singleMarker)
                        twoMarkerStart = false;
                }
            }

            // The twin partner's case experiment
            // (D-588): the hypothesis cannot
            // start eating, and one of two twin elements holds a free argument
            // where the other holds `rec`, so that premise's integration waits
            // for a predecessor of the twin partner. The block then releases
            // the successor case of the partner's zero-or-successor OR first,
            // where that predecessor arises, and the zero case after it.
            int32_t twinRecElement = -1;
            int32_t twinFreeElement = -1;
            if (twoMarkerStart && mb.twinPartnerId != 0) {
                const auto isFixed = [&](StrSpan argument) {
                    for (int32_t r = 0; r < remN; ++r)
                        if (equalSpans(remainingArgs[r], argument)) return true;
                    return false;
                };
                bool freeAgainstRec = false;
                for (int32_t i = 0; i < renamedN && !freeAgainstRec; ++i) {
                    StrSpan argsI[ExecutionParameters::MAX_ARITY];
                    const int32_t argIN = getArgsSpans(renamedKey[i], argsI, ExecutionParameters::MAX_ARITY);
                    for (int32_t j = 0; j < renamedN && !freeAgainstRec; ++j) {
                        if (j == i || !equalSpans(extractExpressionUniversalSpan(renamedKey[i]),
                                extractExpressionUniversalSpan(renamedKey[j]))) continue;
                        StrSpan argsJ[ExecutionParameters::MAX_ARITY];
                        const int32_t argJN = getArgsSpans(renamedKey[j], argsJ, ExecutionParameters::MAX_ARITY);
                        assert(argIN == argJN && "updateAdmissionMap: twin elements of one predicate differ in arity");
                        for (int32_t t = 0; t < argIN && !freeAgainstRec; ++t)
                            freeAgainstRec = equalSpans(argsI[t], StrSpan("rec", 3)) && !isFixed(argsJ[t]);
                        if (freeAgainstRec) {
                            twinRecElement = i;
                            twinFreeElement = j;
                        }
                    }
                }
                if (freeAgainstRec) mb.twinExperiment = TwinExperiment::successorThenZero;
            }

            // The integration goal a chain element demands: its two unbound
            // arguments as `marker1` and `marker2` in argument order (the
            // two-marker start), or its one unbound argument as `marker`.
            const auto twoMarkerGoal = [&](StrSpan element, const StrSpan* unbound) {
                StrSpan elemArgs[ExecutionParameters::MAX_ARITY];
                const int32_t elemArgN = getArgsSpans(element, elemArgs,
                                                      ExecutionParameters::MAX_ARITY);
                StrReplacement rm2[2];
                int32_t rm2N = 0;
                for (int32_t a = 0; a < elemArgN && rm2N < 2; ++a) {
                    const bool open = equalSpans(elemArgs[a], unbound[0])
                        || equalSpans(elemArgs[a], unbound[1]);
                    if (!open || (rm2N == 1 && equalSpans(elemArgs[a], rm2[0].key))) continue;
                    rm2[rm2N].key = elemArgs[a];
                    rm2[rm2N].value = rm2N == 0 ? StrSpan("marker1", 7) : StrSpan("marker2", 7);
                    ++rm2N;
                }
                assert(rm2N == 2 && "updateAdmissionMap: a two-unbound element names both unbound arguments");
                return replaceKeysScratch(sArena, element, rm2, 2);
            };

            // Identical integration goals of a weak hypothesis install
            // (D-579): elements whose
            // demanded goals have the same text prepare one integration, and
            // its instructions are filed once per element, each copy bound
            // to the original premise its element came from, the ancestor
            // logic block at level k + 1 for chain element k. installGoal[k]
            // is element k's demanded goal, empty when it demands none. The
            // other elements of a group still call `prepareIntegration`
            // unsplit and stop at its prepared-marker probe, as before.
            StrSpan installGoal[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            if (weakHypothesisInstall) {
                assert(renamedN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "updateAdmissionMap: chain longer than MAX_ADMISSION_KEY_ELEMENTS");
                for (int32_t k = 0; k < renamedN; ++k) {
                    StrSpan unbound[ExecutionParameters::MAX_ARITY];
                    int32_t unboundN = 0;
                    const ChainElementDemand kind = classifyChainElement(renamedKey[k],
                        remainingArgs, remN, partOfRecursion, unbound, unboundN);
                    if (kind == ChainElementDemand::twoUnbound && twoMarkerStart)
                        installGoal[k] = StrSpan(twoMarkerGoal(renamedKey[k], unbound));
                    else if (kind == ChainElementDemand::singleMarker)
                        installGoal[k] = StrSpan(markArgScratch(sArena, renamedKey[k], unbound[0]));
                }
            }
            // The forbidden sets of the group chain element k leads, one per
            // member in chain order, written to `sets`; the member count, or
            // 0 when k leads no group of two or more.
            const auto identicalGoalSplit = [&](int32_t k, IntegrationForbiddenSets* sets) -> int32_t {
                if (!weakHypothesisInstall || installGoal[k].len == 0) return 0;
                int32_t members[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t memberN = 0;
                for (int32_t j = 0; j < renamedN; ++j) {
                    if (!equalSpans(installGoal[j], installGoal[k])) continue;
                    if (j < k) return 0;
                    members[memberN++] = j;
                }
                if (memberN < 2) return 0;
                StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t levels[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                for (int32_t m = 0; m < memberN; ++m) {
                    const int32_t level = members[m] + 1;
                    premises[m] = ancestorPremiseKeyView(mb, level);
                    levels[m] = level;
                    assert(equalSpans(extractExpressionUniversalSpan(premises[m]),
                               extractExpressionUniversalSpan(renamedKey[members[m]]))
                        && "updateAdmissionMap: an identical goal's original premise has another core expression");
                }
                // Each copy also carries its own premise's level: the premise
                // of the int scope its first fill opens
                // (D-578).
                for (int32_t m = 0; m < memberN; ++m) {
                    premiseForbiddenSets(premises, levels, memberN, m, sets[m].variables, sets[m].levels);
                    sets[m].premiseLevel = levels[m];
                }
                return memberN;
            };

            for (int32_t i = 0; i < renamedN; ++i) {
                const StrSpan element = renamedKey[i];
                // withoutRemaining = the DISTINCT arguments of `element` NOT
                // present in remainingArgs; the demand kind follows from them
                // and from the element's configuration (classifyChainElement:
                // operators, config-backed compound relations, D-257, D-413).
                StrSpan withoutRemaining[ExecutionParameters::MAX_ARITY];
                int32_t wrN = 0;
                const ChainElementDemand demand = classifyChainElement(element,
                    remainingArgs, remN, partOfRecursion, withoutRemaining, wrN);

                // Fully-bound compound-relation premise of a RECURSION-owned
                // rule (the induction-hypothesis chain): every arg is a
                // remaining arg, so there is nothing to marker-ize — the
                // demand is concrete at install time. Formulate the
                // integration goal immediately: prepareIntegration commits
                // the (possibly negated) template and Case A mints the
                // subproof scope now; the burst engine closes it when the
                // ambient facts arrive (I-164 inherited-fact scan).
                // partOfRecursion-scoped deliberately: general rule installs
                // (e.g. the per-witness or0-expansion rules) would mint one
                // subproof per witness variable per burst — unbounded churn.
                // A negated premise's reductio waits for the chain's positive
                // premises (prepareHypothesisPremise).
                if (demand == ChainElementDemand::fullyBoundPremise) {
                    RT_SCOPE_HERE("UAM_PREPARE_INTEGRATION");
                    integrationProcessor.prepareHypothesisPremiseNoDrain(element, renamedKey, renamedN,
                        remainingArgs, remN, mb, validityName);
                    continue;
                }

                // Two unbound arguments: only the weak hypothesis's two-marker
                // start demands such an element. Its two unbound arguments
                // become `marker1` and `marker2` in argument order, and the
                // integration is prepared with both changeable (the
                // one-changeable gate lifted for this demand only). No
                // algebra admission entry is filed: the route-1 eat reads
                // single-marker keys only.
                if (demand == ChainElementDemand::twoUnbound) {
                    if (!twoMarkerStart) continue;
                    const ScratchString twoMarkerS = twoMarkerGoal(element, withoutRemaining);
                    IntegrationForbiddenSets split[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    int32_t splitN = identicalGoalSplit(i, split);
                    // The first twin premise's goal is filed as the copy bound
                    // to its premise, alone in its group until the second twin
                    // premise's goal follows at the partner's predecessor
                    // (AdmissionMemory::fileTwinSecondGoal,
                    // D-589). The installer calls this once per hypothesis
                    // rule install.
                    if (i == twinRecElement && mb.twinFirstGoalId == 0) {
                        assert(splitN == 0
                            && "updateAdmissionMap: a twin premise's goal is in no identical-goal group");
                        mb.twinFirstLevel = twinRecElement + 1;
                        mb.twinSecondLevel = twinFreeElement + 1;
                        mb.twinFirstGoalId = mb.nameMap.encode(StrSpan(twoMarkerS));
                        twinPremiseForbiddenSets(mb, mb.twinFirstLevel, mb.twinSecondLevel, 0, split[0]);
                        splitN = 1;
                    }
                    if (splitN > 0) mb.premiseSplitFiled = true;
                    RT_SCOPE_HERE("UAM_PREPARE_INTEGRATION");
                    integrationProcessor.prepareIntegrationNoDrain(StrSpan(twoMarkerS), remainingArgs, remN,
                        mb, validityName, StrSpan(), false, true, splitN > 0 ? split : nullptr, splitN);
                    continue;
                }

                if (demand == ChainElementDemand::singleMarker) {
                    const StrSpan onlyArg = withoutRemaining[0];

                    const ScratchString removedS = markArgScratch(sArena, element, onlyArg);
                    const StrSpan removed(removedS);
                    // True when this call added a demand value under the key:
                    // the key's first write, or a value the key did not hold.
                    bool demandAdded = false;

                    // A compound operator's value that a statement known at
                    // the scope or an ancestor already names, that is a held
                    // part inside the definition of a computed compound
                    // (D-1045), or that
                    // a law parked under this key offers, starts no
                    // construction; the admission entry stays, and the
                    // offering law is woken below even when this call adds no
                    // demand value
                    // (D-1041).
                    bool offeredByParkedSource = false;
                    {
                        RT_SCOPE_HERE("UAM_PREPARE_INTEGRATION");
                        const IntegrationProcessor::MarkedPremiseConstruction construction =
                            integrationProcessor.markedCompoundPremiseConstruction(mb, removed, validityName);
                        offeredByParkedSource = construction
                            == IntegrationProcessor::MarkedPremiseConstruction::offeredByParkedSource;
                        if (construction == IntegrationProcessor::MarkedPremiseConstruction::needed) {
                            IntegrationForbiddenSets split[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            const int32_t splitN = identicalGoalSplit(i, split);
                            if (splitN > 0) mb.premiseSplitFiled = true;
                            integrationProcessor.prepareIntegrationNoDrain(removed, remainingArgs, remN, mb, validityName,
                                StrSpan(), false, false, splitN > 0 ? split : nullptr, splitN);
                            // A recipe compound whose parts the block knows:
                            // its ground instance is prepared beside the
                            // marked premise
                            // (D-1048).
                            integrationProcessor.prepareEvaluatedCompoundPremiseNoDrain(mb, removed, validityName,
                                /*constructionNeeded=*/true);
                        }
                    }

                    {
                    RT_SCOPE_HERE("UAM_ADMISSION_BLOB");
                    const StaticLogicalEntity* le = this->definitions.staticImage().compiledEntity(extractExpressionSpan(removed));
                    assert(le && "updateAdmissionMap: removed core expression must be compiled");

                    // Mint the two value runs in MSVC's ctor-arg evaluation
                    // order (right-to-left): the former
                    // AdmissionMapValue(encodeValueVector(renamedKey),
                    // encodeValueSetSorted(remainingArgs), ...) evaluated the
                    // remainingArgs (arg2) encode BEFORE the renamedKey (arg1)
                    // encode. Frozen by the pinning test
                    // admission_value_ctor_mint_order_frozen. The mints fire even
                    // when the consumed-skip continue fires (as the ctor args did),
                    // only the arena runs are reclaimed.
                    ScratchArena& uamArena = workerGenScratch();
                    const ArenaOffset uamMark = uamArena.cursor();

                    const int32_t remCount = remN;
                    int32_t* remIds = (remCount > 0)
                        ? reinterpret_cast<int32_t*>(uamArena.resolve(
                              uamArena.alloc(remCount * sizeof(int32_t), alignof(int32_t))))
                        : nullptr;
                    for (int32_t r = 0; r < remCount; ++r)
                        remIds[r] = mb.valueInterner.encode(remainingArgs[r]);
                    const int32_t keyCount = renamedN;
                    int32_t* keyIds = (keyCount > 0)
                        ? reinterpret_cast<int32_t*>(uamArena.resolve(
                              uamArena.alloc(keyCount * sizeof(int32_t), alignof(int32_t))))
                        : nullptr;
                    for (int32_t ki = 0; ki < keyCount; ++ki)
                        keyIds[ki] = mb.valueInterner.encode(renamedKey[ki]);

                    // Write site — mint the packed key once, reuse below.
                    const int64_t removedPk = mintTemplateKey(mb.templateInterner,
                        mb.nameMap, removed, validityName);

                    // Cold RMW insert: `storedFlags` embeds bit 2
                    // (`kAdmissionRecursionStatusFlag`) directly when
                    // `recursionStatus` is set, replacing `admissionStatusMap`.
                    // The splice scratch rides this worker's gen-scratch slot
                    // (the helper's own mark/popTo frame).
                    demandAdded = insertAdmissionBlobAndTrack(mb, removedPk,
                        maxAdmissionDepth, maxSecondaryNumber, storedFlags,
                        keyIds, keyCount, remIds, remCount, uamArena);
                    uamArena.popTo(uamMark);
                    } // RT_SCOPE UAM_ADMISSION_BLOB
                    // The demand side of the D-243 rendezvous: a source parked
                    // under this key before the key or this value was written
                    // (at this scope or at an ancestor) replays into this
                    // scope now. A source that parks later is woken by the
                    // park side. An identical value already under the key
                    // wakes nothing
                    // (I-416,
                    // D-1043), except for
                    // a hypothesis chain filed in an induction scope, which
                    // wakes on every call: the source of its next slot may
                    // have parked at an ancestor since the value was written
                    // (D-519). A law parked under the key that stood in for
                    // the construction above is woken in any case
                    // (D-1041).
                    if (demandAdded || hypothesisInInductionScope || offeredByParkedSource) {
                        RT_SCOPE_HERE("UAM_REVISIT_PARKED");
                        rejectedSourceReplay.revisitRejected2(removed, mb, validityName);
                    }
                }
            }
        }

/// @brief File the second twin premise's integration goal at the twin
        ///        partner's predecessor.
        ///
        /// @details
        /// In a weak step block whose hypothesis install filed the first twin
        /// premise's goal (`Memory::twinFirstGoalId`), the registration of
        /// `(in2[q,l,s])` at `main` or in the released successor case of the
        /// partner's zero-or-successor OR (`Memory::twinCaseScopeId`), l the
        /// twin partner and s the anchor's successor, names a predecessor q
        /// of the partner. The scope of that registration receives the copy
        /// `(=[q,rec2])` on internal mail (inside an absorb on its output
        /// channel, `Memory::replayMailDuringAbsorb`, since the drained input
        /// is cleared), origin `variable copy`: `rec2`
        /// names the partner's predecessor as `rec` names the induction
        /// variable's (D-581). The second twin
        /// premise's goal is the first goal with `rec2` in place of `rec`:
        /// exchanging the twins maps the one premise onto the other, and the
        /// partner stands where the first premise holds `rec`. It is prepared
        /// at that scope with both markers changeable and every other
        /// argument fixed, as the copy bound to the second premise
        /// (`twinPremiseForbiddenSets`: its premise level, the first premise's
        /// own variables and level forbidden); its int scopes join the first
        /// goal's group, so the two integrations are promoted together, each
        /// into its own parent scope (D-589). `rec2` is
        /// recorded (`Memory::twinPredecessorId`) and takes `rec`'s role for
        /// that copy (`inductionRolesOf`); the goal is filed once.
        ///
        /// @param mb          The weak step block (single-threaded seam).
        /// @param predecessor The NameMap id of q.
        /// @param scopeId     The registration's scope: `main` or the twin
        ///                    successor case (asserted).
        /// @return Void.
        /// @invariant Mints the copy's staging and the goal's preparation
        ///            only.
        /// @see updateAdmissionMap, inductionRolesOf, openIntScope,
        ///      StatementMemory::addStatement.
inline void AdmissionMemory::fileTwinSecondGoal(Memory& mb, NameId predecessor, NameId scopeId) {
            assert(mb.weakStepBlock && mb.twinFirstGoalId != 0 && mb.twinPredecessorId == 0 && predecessor != 0
                && "fileTwinSecondGoal: a twin weak step block files its second goal once");
            assert((scopeId == NameMap::MAIN_ID || (mb.twinCaseScopeId != 0 && scopeId == mb.twinCaseScopeId))
                && "fileTwinSecondGoal: the second goal is filed at main or in the twin successor case");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // Owned copies: the staging and the preparation mint the NameMap
            // (I-3).
            const ScratchString scope = copyNameIdScratch(mb.nameMap, scopeId, strings);
            const StrSpan predecessorView = mb.nameMap.decodeView(predecessor);
            const StrSpan alias("rec2", 4);
            const ScratchString copy = concatScratch(strings, { StrSpan("(=[", 3), predecessorView,
                StrSpan(",", 1), alias, StrSpan("])", 2) });
            const int copyLevels[] = { mb.level };
            // The trigger runs inside an absorb, whose drained input channel is
            // cleared afterwards: there the copy rides the absorb's output
            // channel, as a source replay does.
            ColdMail& copyMail = mb.replayMailDuringAbsorb != nullptr
                ? *mb.replayMailDuringAbsorb : mb.sameIterationInternalMail;
            insertInternalStatement(copyMail, mb.nameMap, StrSpan(copy), StrSpan(scope), copyLevels, 1);
            if (parameters.trackHistory) {
                const int cap = parameters.compressor_mode ? parameters.compressor_max_origins_per_expr
                                                           : parameters.max_origin_per_expr;
                addInternalMailOrigin(copyMail, mb.originInterner, StrSpan(copy), StrSpan(scope),
                    OriginTag::variableCopy, nullptr, 0, cap);
            }
            mb.mutatedThisBurst = true;
            mb.hasWork = true;
            mb.twinPredecessorId = mb.nameMap.encode(alias);
            const StrReplacement recToAlias{ StrSpan("rec", 3), alias };
            const ScratchString goal = replaceKeysScratch(strings, mb.nameMap.decodeView(mb.twinFirstGoalId),
                                                          &recToAlias, 1);
            // Every argument but the two markers is fixed, sorted unique.
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(StrSpan(goal), args, ExecutionParameters::MAX_ARITY);
            StrSpan fixed[ExecutionParameters::MAX_ARITY];
            int32_t fixedN = 0;
            for (int32_t a = 0; a < argN; ++a) {
                if (equalSpans(args[a], StrSpan("marker1", 7)) || equalSpans(args[a], StrSpan("marker2", 7))) continue;
                insertSortedUniqueSpan(fixed, fixedN, ExecutionParameters::MAX_ARITY, args[a],
                    "fileTwinSecondGoal: fixed-arg count exceeds MAX_ARITY");
            }
            assert(argN - fixedN >= 2 && "fileTwinSecondGoal: the first goal holds both markers");
            IntegrationForbiddenSets binding;
            twinPremiseForbiddenSets(mb, mb.twinFirstLevel, mb.twinSecondLevel, 1, binding);
            RT_SCOPE_HERE("UAM_PREPARE_INTEGRATION");
            integrationProcessor.prepareIntegrationNoDrain(StrSpan(goal), fixed, fixedN, mb, StrSpan(scope),
                StrSpan(), false, true, &binding, 1);
        }

/// @brief File the double-marker demand of one OR disjunct of a flattened
        ///        root integration goal (D-492), or of the one condition of a
        ///        flat variant that holds both of its open witnesses
        ///        (D-725).
        ///
        /// @details
        /// Three sources file through it: the disjunct an OR introduction of
        /// a root goal concludes from and the one condition of a root goal's
        /// flat variant that `singleTwoOpenFlatPremise` selects (both in
        /// `IntegrationProcessor::installRootIntegrationFamily`), and the
        /// strong step block's induction demands. An expression of the wrong
        /// shape (`makeDoubleMarkerKeyScratch` false), one whose predicate may
        /// not key an integration instruction
        /// (`isIntegrationInstructionKeyEligible`) or is not configured files
        /// nothing — the same eligibility the single-marker keys of
        /// `prepareIntegrationCore2` Case C use. A new key wakes the parked
        /// integration sources at its scope and below that it now admits; a
        /// key already filed changes nothing. The key's value carries no
        /// information (always 0).
        ///
        /// An induction demand (a bound premise of the strong step block's
        /// hypotheses) also records its new key: the sum demand as
        /// `Memory::inductionDoubleKey`, the product demand as
        /// `Memory::inductionProductKey`; route 5 through either serves only an
        /// original of lemma input values, sets and operators (D-502,
        /// D-566). The block files each once, so
        /// the key is new and none was recorded before (asserted).
        ///
        /// @param mb              Owning block (single-threaded seam).
        /// @param disjunct        The OR disjunct, the flat variant's condition
        ///                        or the induction demand, in `u_`-prefixed
        ///                        instruction form.
        /// @param validityName    The scope the key is filed at.
        /// @param inductionDemand Which induction demand of the strong step
        ///                        block the key is, or `none`.
        /// @return True iff a new key was filed.
        /// @see makeDoubleMarkerKeyScratch, singleTwoOpenFlatPremise,
        ///      RejectedSourceReplay::revisitRejectedIntegrationDouble,
        ///      IntegrationProcessor::installRootIntegrationFamily,
        ///      isAdmittedIntegrationDouble.
inline bool AdmissionMemory::updateAdmissionMapIntegrationDouble(Memory& mb, StrSpan disjunct,
            StrSpan validityName, InductionDemand inductionDemand) {
            if (!admissionPolicy.isIntegrationInstructionKeyEligibleForBlock(
                    disjunct, mb, anchorInfo.nameSpan())) return false;
            const StrSpan core = extractExpressionUniversalSpan(disjunct);
            if (!this->definitions.staticImage().isConfigured(core)) return false;
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            ScratchString keyText;
            if (!makeDoubleMarkerKeyScratch(disjunct, strings, keyText)) return false;
            const ScratchString scope = copySpanScratch(strings, validityName);
            const int64_t key = mintTemplateKey(mb.templateInterner, mb.nameMap, StrSpan(keyText), StrSpan(scope));
            TypedColdMap<int64_t, int64_t>& keys = mb.overallHashMemory.admissionMapIntegrationDouble;
            if (keys.find(key) != nullptr) {
                assert(inductionDemand == InductionDemand::none
                    && "updateAdmissionMapIntegrationDouble: an induction demand files a new key");
                return false;
            }
            keys.insert(key, int64_t{0});
            // Recorded before the wake, so the revived sources meet the gate.
            if (inductionDemand == InductionDemand::sum) {
                assert(mb.inductionDoubleKey == 0
                    && "updateAdmissionMapIntegrationDouble: a block files one sum demand");
                mb.inductionDoubleKey = key;
            } else if (inductionDemand == InductionDemand::product) {
                assert(mb.inductionProductKey == 0
                    && "updateAdmissionMapIntegrationDouble: a block files one product demand");
                mb.inductionProductKey = key;
            }
            rejectedSourceReplay.revisitRejectedIntegrationDouble(mb, StrSpan(keyText), StrSpan(scope));
            return true;
        }

}
