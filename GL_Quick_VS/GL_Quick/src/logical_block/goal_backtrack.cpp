/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "goal_backtrack.hpp"
#include "integration_processor.hpp"
#include "admission_marker_builder.hpp"
#include "canonicalizer.hpp"
#include "canonical_template_matcher.hpp"
#include "rejected_source_replay.hpp"
#include "statement_knowledge.hpp"
#include "theorem_store.hpp"
#include "phase3_rule_scan_helpers.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../compiler/implication_builder.hpp"
#include <algorithm>
#include <cstring>
#include <string_view>

namespace gl {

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
bool GoalBacktrack::isAnchorText(StrSpan text) {
    return text.len >= 7 && equalSpans(StrSpan(text.ptr, 7), StrSpan("(Anchor", 7));
}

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
bool GoalBacktrack::isEqualityText(StrSpan text) {
    const StrSpan name = extractExpressionSpan(text);
    return name.len == 1 && name.ptr[0] == '=';
}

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
ScratchString GoalBacktrack::markSlotScratch(ScratchArena& arena, StrSpan premise, int32_t slot,
        StrSpan replacement) {
    const StrSpan name = extractExpressionSpan(premise);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
    assert(slot >= 0 && slot < argN && "markSlotScratch: a slot inside the arity");
    int32_t len = 1 + name.len + 1 + 2 + (argN > 0 ? argN - 1 : 0);
    for (int32_t i = 0; i < argN; ++i) len += (i == slot ? replacement.len : args[i].len);
    char* out = arena.allocBytes(len);
    int32_t at = 0;
    const auto put = [&](StrSpan part) {
        std::memcpy(out + at, part.ptr, static_cast<std::size_t>(part.len));
        at += part.len;
    };
    out[at++] = '(';
    put(name);
    out[at++] = '[';
    for (int32_t i = 0; i < argN; ++i) {
        if (i > 0) out[at++] = ',';
        put(i == slot ? replacement : args[i]);
    }
    out[at++] = ']';
    out[at++] = ')';
    assert(at == len && "markSlotScratch: fill diverged from the computed length");
    return ScratchString::wrap(arena, out, len);
}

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
ScratchString GoalBacktrack::equalityScratch(ScratchArena& arena, StrSpan a, StrSpan b) {
    const int32_t len = 3 + a.len + 1 + b.len + 2;
    char* out = arena.allocBytes(len);
    int32_t at = 0;
    std::memcpy(out + at, "(=[", 3);
    at += 3;
    std::memcpy(out + at, a.ptr, static_cast<std::size_t>(a.len));
    at += a.len;
    out[at++] = ',';
    std::memcpy(out + at, b.ptr, static_cast<std::size_t>(b.len));
    at += b.len;
    out[at++] = ']';
    out[at++] = ')';
    assert(at == len && "equalityScratch: fill diverged from the computed length");
    return ScratchString::wrap(arena, out, len);
}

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
bool GoalBacktrack::enabled(const Memory& mb) const {
    return mb.isActive && (mb.intToBeProved.count() > 0 || mb.primedForContradiction)
        && !mb.contradictionRegistered()
        && !parameters.ban_disintegration && !markersLost(parameters);
}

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
bool GoalBacktrack::wantedShape(StrSpan text) {
    if (text.len < 4 || text.ptr[0] != '(' || text.ptr[text.len - 1] != ')' || text.ptr[text.len - 2] != ']')
        return false;
    if (isAnchorText(text)) return false;
    int32_t parens = 0;
    int32_t brackets = 0;
    for (int32_t i = 0; i < text.len; ++i) {
        if (text.ptr[i] == '(') ++parens;
        else if (text.ptr[i] == '[') ++brackets;
    }
    return parens == 1 && brackets == 1;
}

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
bool GoalBacktrack::catcherPremiseQualifies(const StrSpan* bound, int32_t premiseN, int32_t index,
        int32_t& outSlot) const {
    assert(index >= 0 && index < premiseN && "catcherPremiseQualifies: a premise of the rule");
    const StrSpan premise = bound[index];
    if (premise.len < 2 || premise.ptr[0] != '(' || isAnchorText(premise)) return false;
    const StrSpan opName = extractExpressionSpan(premise);
    if (!definitions.staticImage().isOperator(opName)) return false;
    const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(opName);
    assert(cfg != nullptr && "catcherPremiseQualifies: a configured operator has its configuration");
    if (cfg->outputIndices.size() != 1) return false;
    const int32_t slot = cfg->outputIndices[0];
    bool isUnique = false;
    for (const int32_t idx : cfg->uniquelyDefinableIndices)
        if (idx == slot) { isUnique = true; break; }
    if (!isUnique) return false;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
    assert(slot >= 0 && slot < argN && "catcherPremiseQualifies: an output slot inside the operator's arity");
    for (int32_t a = 0; a < argN; ++a) {
        if (startsWithSpan(args[a], "u_", 2)) continue;
        bool named = false;
        for (int32_t k = 0; k < premiseN && !named; ++k)
            if (k != index) named = exprHasExactArg(bound[k], args[a]);
        if (!named) return false;
    }
    bool otherBesideAnchor = false;
    for (int32_t k = 0; k < premiseN && !otherBesideAnchor; ++k)
        if (k != index && !isAnchorText(bound[k])) otherBesideAnchor = true;
    if (!otherBesideAnchor) return false;
    // A positive premise of the same operator with the same inputs names the
    // value this premise would ask for: the rule only says the value is unique.
    for (int32_t k = 0; k < premiseN; ++k) {
        if (k == index) continue;
        const StrSpan other = bound[k];
        if (other.len < 2 || other.ptr[0] != '(') continue;
        if (!equalSpans(extractExpressionSpan(other), opName)) continue;
        StrSpan otherArgs[ExecutionParameters::MAX_ARITY];
        const int32_t otherN = getArgsSpans(other, otherArgs, ExecutionParameters::MAX_ARITY);
        assert(otherN == argN && "catcherPremiseQualifies: one operator has one arity");
        bool sameInputs = true;
        for (int32_t a = 0; a < argN && sameInputs; ++a)
            if (a != slot) sameInputs = equalSpans(args[a], otherArgs[a]);
        if (sameInputs) return false;
    }
    outSlot = slot;
    return true;
}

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
ScratchString GoalBacktrack::canonicalStatement(Memory& mb, StrSpan statement, NameId scope,
        ScratchArena& strArena) {
    assert(scope != 0 && "canonicalStatement: a registered scope");
    assert(statement.len > 0 && statement.ptr[0] == '(' && "canonicalStatement: a positive statement");
    canonicalizer.initializeCanonicalScope(mb, scope);
    const StrSpan name = extractExpressionSpan(statement);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(statement, args, ExecutionParameters::MAX_ARITY);
    StrSpan canon[ExecutionParameters::MAX_ARITY];
    for (int32_t i = 0; i < argN; ++i)
        canon[i] = canonicalTemplates.canonicalArgumentAtScope(mb, args[i], scope);
    if (isEqualityText(statement) && argN == 2 && compareSpans(canon[1], canon[0]) < 0)
        std::swap(canon[0], canon[1]);
    // The canonical spans alias the name map; the build below mints nothing.
    int32_t len = 1 + name.len + 1 + 2 + (argN > 0 ? argN - 1 : 0);
    for (int32_t i = 0; i < argN; ++i) len += canon[i].len;
    char* out = strArena.allocBytes(len);
    int32_t at = 0;
    out[at++] = '(';
    std::memcpy(out + at, name.ptr, static_cast<std::size_t>(name.len));
    at += name.len;
    out[at++] = '[';
    for (int32_t i = 0; i < argN; ++i) {
        if (i > 0) out[at++] = ',';
        std::memcpy(out + at, canon[i].ptr, static_cast<std::size_t>(canon[i].len));
        at += canon[i].len;
    }
    out[at++] = ']';
    out[at++] = ')';
    assert(at == len && "canonicalStatement: fill diverged from the computed length");
    return ScratchString::wrap(strArena, out, len);
}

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
int64_t GoalBacktrack::wantStatement(Memory& mb, StrSpan canonical, NameId scope, int32_t step, bool& created) {
    assert(scope != 0 && "wantStatement: a registered scope");
    assert(step >= 0 && "wantStatement: a step is not negative");
    const int64_t key = packInt32Pair(mb.valueInterner.encode(canonical), static_cast<int32_t>(scope));
    created = mb.lbMemory.goalBacktrackWanted.lookup(key) == 0;
    if (!created) return key;
    GoalBacktrackWanted record;
    record.step = step;
    record.ownErasedAtMark = mb.overallHashMemory.originalsErasedChains;
    record.storeRefillsAtMark = mb.theoremStoreRefills;
    mb.lbMemory.goalBacktrackWanted.insert(key, record);
    return key;
}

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
int32_t GoalBacktrack::searchWanted(Memory& mb, int64_t wantedKey, bool& marked) {
    marked = false;
    auto& wanted = mb.lbMemory.goalBacktrackWanted;
    const int32_t id = wanted.lookup(wantedKey);
    assert(id != 0 && "searchWanted: a recorded wanted statement");
    GoalBacktrackWanted record = wanted.valueAt(id);
    if (record.retired != 0 || record.step >= ExecutionParameters::kGoalBacktrackMaxSteps) return 0;
    const HashMemory& hm = mb.overallHashMemory;
    const int32_t ownCount = hm.originals.count();
    const int32_t erasedSince = hm.originalsErasedChains - record.ownErasedAtMark;
    assert(erasedSince >= 0 && "searchWanted: the erased-chain count only grows");
    const int32_t ownSeen = std::max(0, record.ownChainMark - erasedSince);
    assert(ownSeen <= ownCount && "searchWanted: the own-chain floor is above the chain count");
    const bool readsStore = theoremStoreMode() == 1 && mb.theoremStore != nullptr;
    const int32_t storeEnd = readsStore
        ? mb.theoremStore->chainEndOfSegment(*mb.theoremStoreStream, mb.theoremStoreCursor) : 0;
    const int32_t storeSeen = record.storeRefillsAtMark == mb.theoremStoreRefills ? record.storeChainMark : 0;
    assert(storeSeen <= storeEnd && "searchWanted: the store floor is above the store's chains");
    if (ownSeen >= ownCount && storeSeen >= storeEnd) return 0;

    const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(wantedKey)));
    const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(wantedKey) >> 32);
    ScratchArena& strArena = workerStringScratch();
    ScratchArena& genArena = workerGenScratch();
    ScratchScope frame(strArena);
    // Copies: the installs mint into the interners the views alias (I-3).
    const StrSpan textView = mb.valueInterner.decodeView(textId);
    const ScratchString text = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
    const StrSpan scopeView = mb.nameMap.decodeView(scope);
    const ScratchString scopeText = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
    StrSpan wantedArgs[ExecutionParameters::MAX_ARITY];
    const int32_t wantedN = getArgsSpans(StrSpan(text), wantedArgs, ExecutionParameters::MAX_ARITY);
    const bool equality = isEqualityText(StrSpan(text));
    const int32_t orientations = (equality && wantedN == 2 && !equalSpans(wantedArgs[0], wantedArgs[1])) ? 2 : 1;

    integrationProcessor.ensureOriginalsHeadIndexBuilt(mb);
    int32_t installs = 0;
    integrationProcessor.forEachVisibleHeadChain(mb, extractExpressionSpan(StrSpan(text)), scope, strArena, genArena,
        [&](const StrSpan* elems, int32_t count) {
            if (count < 2) return;
            const StrSpan head = elems[count - 1];
            if (head.ptr[0] == '!') return;
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
            assert(headArgN == wantedN
                && "searchWanted: a head of the statement's predicate with another arity");
            const int32_t premiseN = count - 1;
            assert(premiseN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                && "searchWanted: a rule holds at most the storage cap of premises");
            for (int32_t o = 0; o < orientations; ++o) {
                StrSpan target[ExecutionParameters::MAX_ARITY];
                for (int32_t i = 0; i < wantedN; ++i) target[i] = wantedArgs[i];
                if (o == 1) std::swap(target[0], target[1]);
                StrReplacement bind[ExecutionParameters::MAX_ARITY];
                int32_t bindN = 0;
                StrSpan openVar;
                if (!IntegrationProcessor::bindRuleHeadToTarget(headArgs, headArgN, target, wantedN, -1,
                        /*targetUPrefixed=*/false, strArena, bind, bindN, openVar))
                    continue;
                StrSpan bound[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                for (int32_t k = 0; k < premiseN; ++k)
                    bound[k] = StrSpan(replaceKeysScratch(strArena, elems[k], bind, bindN));
                for (int32_t index = 0; index < premiseN; ++index) {
                    int32_t outSlot = -1;
                    if (!catcherPremiseQualifies(bound, premiseN, index, outSlot)) continue;
                    StrSpan key[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
                    int32_t keyN = 0;
                    for (int32_t k = 0; k < premiseN; ++k)
                        if (k != index) key[keyN++] = bound[k];
                    key[keyN++] = bound[index];
                    ScratchScope variantFrame(strArena);
                    const ScratchString identity = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                        strArena, key, keyN - 1, bound[index]);
                    if (installCatcher(mb, key, keyN, StrSpan(identity), scope, StrSpan(scopeText), wantedKey))
                        ++installs;
                }
            }
        }, ownSeen + 1, storeSeen + 1);

    record.ownChainMark = ownCount;
    record.ownErasedAtMark = hm.originalsErasedChains;
    record.storeChainMark = storeEnd;
    record.storeRefillsAtMark = mb.theoremStoreRefills;
    assert(wanted.lookup(wantedKey) == id && "searchWanted: the wanted record kept its id");
    wanted.setValueAt(id, record);
    marked = true;
    return installs;
}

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
bool GoalBacktrack::parkedPremiseMarkerSlot(const StrSpan* bound, int32_t premiseN, int32_t index,
        const PagedVector<char>& shapeBuf, const void* shapesPtr, const int32_t* shapeIndices,
        int32_t shapeN, bool compoundOnly, int32_t& outSlot, bool allowUniqDef) {
    assert(index >= 0 && index < premiseN && "parkedPremiseMarkerSlot: premise index out of range");
    if (premiseN < 1 || shapeN <= 0) return false;
    const StrSpan premise = bound[index];
    if (premise.len < 2 || premise.ptr[0] != '(' || isAnchorText(premise) || !phase3IsFlatAtom(premise)) {
        return false;
    }
    const StrSpan pred = extractExpressionSpan(premise);
    if (pred.empty()) return false;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t arity = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
    if (arity <= 0) return false;
    if (arity == 2 && equalSpans(pred, StrSpan("in", 2))) return false;
    int32_t markerSlot = -1;
    bool allOtherArgsGround = true;
    for (int32_t a = 0; a < arity; ++a) {
        if (startsWithSpan(args[a], "u_", 2)) {
            if (startsWithSpan(args[a], "u_pi_", 5)) return false;
            continue;
        }
        bool named = false;
        for (int32_t k = 0; k < premiseN && !named; ++k) {
            if (k != index) named = exprHasExactArg(bound[k], args[a]);
        }
        if (named) {
            allOtherArgsGround = false;
            continue;
        }
        if (markerSlot >= 0) return false;
        markerSlot = a;
    }
    if (markerSlot < 0) return false;
    bool nonAnchorChecked = false;
    bool nonAnchorGround = false;
    const auto checkOtherNonAnchorsGround = [&]() -> bool {
        if (nonAnchorChecked) return nonAnchorGround;
        nonAnchorChecked = true;
        nonAnchorGround = true;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == index || isAnchorText(bound[k])) continue;
            StrSpan oArgs[ExecutionParameters::MAX_ARITY];
            const int32_t oArity = getArgsSpans(bound[k], oArgs, ExecutionParameters::MAX_ARITY);
            if (oArity <= 0) {
                nonAnchorGround = false;
                break;
            }
            for (int32_t a = 0; a < oArity; ++a) {
                if (!startsWithSpan(oArgs[a], "u_", 2)) {
                    nonAnchorGround = false;
                    break;
                }
            }
            if (!nonAnchorGround) break;
        }
        return nonAnchorGround;
    };
    const auto* shapes = static_cast<const IntegrationProcessor::ParkedIntegrationShape*>(shapesPtr);
    for (int32_t i = 0; i < shapeN; ++i) {
        const auto& sh = shapes[shapeIndices[i]];
        if (compoundOnly && !sh.isCompound) continue;
        if (sh.isUniqDef) {
            if (!compoundOnly || !allowUniqDef || !allOtherArgsGround || !checkOtherNonAnchorsGround()) {
                continue;
            }
        }
        if (sh.arity != arity || sh.markerSlot != markerSlot) continue;
        if (phase3CompareSliceToSpan(shapeBuf, PagedCharSlice{ sh.predOff, sh.predLen }, pred) == 0) {
            outSlot = markerSlot;
            return true;
        }
    }
    return false;
}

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
/// `record.value == 0` waiting entry when not yet served or settled), and for each positive flat
/// compound premise retaining a bound non-anchor `u_` argument scans visible
/// helper rules concluding that premise to install Tier-2 catchers against
/// compound parked shapes only. For `isUniqDef` shapes, enforces `D-1254`'s
/// outer-rule gate: unanchored outer rules without a reflexive disequality
/// permit them, single-anchored outer rules permit them only when every
/// non-anchor sibling is signed flat, no sibling is a reflexive disequality,
/// every ground sibling holds at or above @p wantedKey's scope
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
int32_t GoalBacktrack::searchParkedCatchers(Memory& mb, int64_t wantedKey,
        const PagedVector<char>& shapeBuf, const void* shapesPtr, int32_t shapeN) {
    if (shapeN <= 0) return 0;
    const auto& wanted = mb.lbMemory.goalBacktrackWanted;
    const int32_t id = wanted.lookup(wantedKey);
    assert(id != 0 && "searchParkedCatchers: a recorded wanted statement");
    const GoalBacktrackWanted record = wanted.valueAt(id);
    if (record.retired != 0 || record.step != 0) return 0;

    const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(wantedKey)));
    if (phase3ScopeClosedOrIgnored(mb, scope) || phase3IsInsideContradictionScope(mb, scope)) {
        return 0;
    }

    const auto* shapes = static_cast<const IntegrationProcessor::ParkedIntegrationShape*>(shapesPtr);
    ScratchArena& genArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(genArena);
    ScratchScope sFrame(strArena);
    int32_t* visibleIndices = allocScratchArray<int32_t>(genArena, shapeN);
    int32_t visibleN = 0;
    bool hasAnyCompound = false;
    for (int32_t i = 0; i < shapeN; ++i) {
        if (!phase3IsRowVisibleAt(mb, shapes[i].scopeId, scope)) continue;
        visibleIndices[visibleN++] = i;
        if (shapes[i].isCompound) hasAnyCompound = true;
    }
    if (visibleN == 0) return 0;

    const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(wantedKey) >> 32);
    const StrSpan textView = mb.valueInterner.decodeView(textId);
    const ScratchString text = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
    if (!integrationProcessor.isPositiveCompoundGoalCore(StrSpan(text))
        || containsSpan(StrSpan(text), StrSpan("marker", 6))
        || containsSpan(StrSpan(text), StrSpan("_subproof_", 10))) {
        return 0;
    }
    const StrSpan scopeView = mb.nameMap.decodeView(scope);
    const ScratchString scopeText = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
    StrSpan wantedArgs[ExecutionParameters::MAX_ARITY];
    const int32_t wantedN = getArgsSpans(StrSpan(text), wantedArgs, ExecutionParameters::MAX_ARITY);
    const StrSpan uMarker("u_marker", 8);

    struct Tier2Query {
        PagedCharSlice text;
        bool allowUniqDef;
    };
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> queryBuf(&genArena, &dirty);
    PagedVector<Tier2Query> tier2Queries(&genArena, &dirty);
    ColdHashMap<BytesKeyStore, int32_t> seenQueries(&genArena, &dirty);

    const auto installMarkedCatchers = [&](const StrSpan* bound, int32_t premiseN,
            bool compoundOnly, bool allowUniqDef, int32_t& installsOut) {
        for (int32_t index = 0; index < premiseN; ++index) {
            int32_t markerSlot = -1;
            if (!parkedPremiseMarkerSlot(bound, premiseN, index, shapeBuf, shapesPtr,
                    visibleIndices, visibleN, compoundOnly, markerSlot, allowUniqDef)) {
                continue;
            }
            if (premiseN == 1) {
                ScratchScope variantFrame(strArena);
                const ScratchString markedPrem = markSlotScratch(strArena, bound[0], markerSlot, StrSpan("marker", 6));
                const ScratchString stripped = gl::DefinitionExpansion::removeUPrefixScratch(strArena, StrSpan(markedPrem));
                const ScratchString canonicalMarked = canonicalStatement(mb, StrSpan(stripped), scope, strArena);
                bool pNeg = false;
                int32_t pArity = 0;
                int32_t pMarkerSlot = -1;
                StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                if (!phase3ParseSingleMarkerAtom(StrSpan(canonicalMarked), /*allowNegated=*/false,
                        /*rejectPiAndU=*/true, pNeg, pArity, pMarkerSlot, pArgs)
                    || pMarkerSlot != markerSlot) {
                    continue;
                }
                (void)pNeg;
                (void)pArity;
                bool settled = false;
                if (integrationProcessor.tryServeParkedIntegrationWitness(
                        mb, StrSpan(canonicalMarked), scope, StrSpan(scopeText), markerSlot, settled)) {
                    ++installsOut;
                    continue;
                }
                if (settled) continue;
                const int64_t waitKey = waitingKey(mb, StrSpan(canonicalMarked), wantedKey);
                auto& waiting = mb.lbMemory.goalBacktrackWaiting;
                if (waiting.lookup(waitKey) != 0) continue;
                const int32_t markedId = mb.valueInterner.encode(StrSpan(canonicalMarked));
                GoalBacktrackWaiting waitRec;
                waitRec.wanted = wantedKey;
                waitRec.premise = markedId;
                waitRec.markedKey = markedId;
                waitRec.value = 0;
                waitRec.step = record.step;
                waitRec.filed = 0;
                waiting.insert(waitKey, waitRec);
                ++installsOut;
                continue;
            }
            StrSpan key[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1];
            int32_t keyN = 0;
            for (int32_t k = 0; k < premiseN; ++k) {
                if (k != index) key[keyN++] = bound[k];
            }
            ScratchScope variantFrame(strArena);
            const ScratchString markedPrem = markSlotScratch(strArena, bound[index], markerSlot, uMarker);
            key[keyN++] = StrSpan(markedPrem);
            const ScratchString identity = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                strArena, key, keyN - 1, StrSpan(markedPrem));
            if (installCatcher(mb, key, keyN, StrSpan(identity), scope, StrSpan(scopeText), wantedKey)) {
                ++installsOut;
            }
        }
    };

    integrationProcessor.ensureOriginalsHeadIndexBuilt(mb);
    int32_t installs = 0;
    integrationProcessor.forEachVisibleHeadChain(mb, extractExpressionSpan(StrSpan(text)), scope, strArena, genArena,
        [&](const StrSpan* elems, int32_t count) {
            if (count < 2 || count > ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1) return;
            const StrSpan head = elems[count - 1];
            if (head.ptr[0] == '!') return;
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
            assert(headArgN == wantedN
                && "searchParkedCatchers: head arity mismatch with goal");
            ScratchScope ruleFrame(strArena);
            StrReplacement bind[ExecutionParameters::MAX_ARITY];
            int32_t bindN = 0;
            StrSpan openVar;
            if (!IntegrationProcessor::bindRuleHeadToTarget(headArgs, headArgN, wantedArgs, wantedN, -1,
                    /*targetUPrefixed=*/false, strArena, bind, bindN, openVar)) {
                return;
            }
            const int32_t premiseN = count - 1;
            StrSpan bound[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            for (int32_t k = 0; k < premiseN; ++k) {
                bound[k] = StrSpan(replaceKeysScratch(strArena, elems[k], bind, bindN));
            }
            if (count <= 21) {
                installMarkedCatchers(bound, premiseN, /*compoundOnly=*/false, /*allowUniqDef=*/false, installs);
            }
            if (!hasAnyCompound) return;
            // Pre-evaluate D-1254's outer-rule gate for uniquely definable Tier-2 parked shapes.
            int32_t anchorCount = 0;
            bool hasReflDiseq = false;
            for (int32_t ak = 0; ak < premiseN; ++ak) {
                const StrSpan b = bound[ak];
                if (isAnchorText(b)) {
                    ++anchorCount;
                    continue;
                }
                if (b.len >= 5 && b.ptr[0] == '!'
                    && equalSpans(extractExpressionSpan(b), StrSpan("=", 1))) {
                    StrSpan eqArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t eqArgN = getArgsSpans(b, eqArgs, ExecutionParameters::MAX_ARITY);
                    if (eqArgN == 2 && equalSpans(eqArgs[0], eqArgs[1])) {
                        hasReflDiseq = true;
                    }
                }
            }
            int32_t uniqDefSoleOpenIdx = -1;
            if (anchorCount == 1 && !hasReflDiseq) {
                StrSpan typingOpenVars[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
                int32_t typingVarN = 0;
                int32_t openNonTypingCount = 0;
                int32_t soleOpenIdx = -1;
                bool soleOpenIsNeg = false;
                StrSpan soleOpenArgs[ExecutionParameters::MAX_ARITY];
                int32_t soleOpenArgN = 0;
                bool gateOk = true;
                for (int32_t ak = 0; ak < premiseN; ++ak) {
                    const StrSpan b = bound[ak];
                    if (isAnchorText(b)) continue;
                    const bool isNeg = b.len > 0 && b.ptr[0] == '!';
                    const StrSpan atomBody = isNeg ? StrSpan(b.ptr + 1, b.len - 1) : b;
                    if (!phase3IsFlatAtom(atomBody)) {
                        gateOk = false;
                        break;
                    }
                    StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t pArgN = getArgsSpans(atomBody, pArgs, ExecutionParameters::MAX_ARITY);
                    if (pArgN <= 0) {
                        gateOk = false;
                        break;
                    }
                    bool hasOpen = false;
                    for (int32_t a = 0; a < pArgN; ++a) {
                        if (!startsWithSpan(pArgs[a], "u_", 2)) {
                            hasOpen = true;
                            break;
                        }
                    }
                    if (!hasOpen) {
                        ScratchScope groundFrame(strArena);
                        const ScratchString clean =
                            gl::DefinitionExpansion::removeUPrefixScratch(strArena, b);
                        if (!integrationProcessor.elementKnownAtOrAbove(StrSpan(clean), scope, mb)) {
                            gateOk = false;
                            break;
                        }
                        continue;
                    }
                    if (!isNeg && pArgN == 2
                        && equalSpans(extractExpressionSpan(atomBody), StrSpan("in", 2))
                        && !startsWithSpan(pArgs[0], "u_", 2)
                        && startsWithSpan(pArgs[1], "u_", 2)) {
                        assert(typingVarN < ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
                            && "searchParkedCatchers: typing variable buffer overflow");
                        typingOpenVars[typingVarN++] = pArgs[0];
                        continue;
                    }
                    ++openNonTypingCount;
                    if (openNonTypingCount > 1) {
                        gateOk = false;
                        break;
                    }
                    soleOpenIdx = ak;
                    soleOpenIsNeg = isNeg;
                    soleOpenArgN = pArgN;
                    for (int32_t a = 0; a < pArgN; ++a) soleOpenArgs[a] = pArgs[a];
                }
                if (gateOk && openNonTypingCount == 1 && !soleOpenIsNeg) {
                    bool allCovered = true;
                    for (int32_t t = 0; t < typingVarN; ++t) {
                        bool covered = false;
                        for (int32_t a = 0; a < soleOpenArgN; ++a) {
                            if (!startsWithSpan(soleOpenArgs[a], "u_", 2)
                                && equalSpans(soleOpenArgs[a], typingOpenVars[t])) {
                                covered = true;
                                break;
                            }
                        }
                        if (!covered) {
                            allCovered = false;
                            break;
                        }
                    }
                    if (allCovered) uniqDefSoleOpenIdx = soleOpenIdx;
                }
            }
            for (int32_t k = 0; k < premiseN; ++k) {
                const StrSpan q = bound[k];
                if (isAnchorText(q) || !integrationProcessor.isPositiveCompoundGoalCore(q)
                    || containsSpan(q, StrSpan("marker", 6))) {
                    continue;
                }
                StrSpan qArgs[ExecutionParameters::MAX_ARITY];
                const int32_t qArgN = getArgsSpans(q, qArgs, ExecutionParameters::MAX_ARITY);
                bool hasBareVar = false;
                bool hasBoundNonAnchor = false;
                for (int32_t a = 0; a < qArgN; ++a) {
                    if (!startsWithSpan(qArgs[a], "u_", 2)) {
                        hasBareVar = true;
                        continue;
                    }
                    const StrSpan bare = stripUPrefixSpan(qArgs[a]);
                    bool isAnchorArg = false;
                    for (int32_t ak = 0; ak < premiseN && !isAnchorArg; ++ak) {
                        if (!isAnchorText(bound[ak])) continue;
                        isAnchorArg = exprHasExactArg(bound[ak], bare) || exprHasExactArg(bound[ak], qArgs[a]);
                    }
                    if (!isAnchorArg) hasBoundNonAnchor = true;
                }
                if (!hasBareVar || !hasBoundNonAnchor) continue;
                const bool qAllowUniqDef = (anchorCount == 0)
                    ? !hasReflDiseq
                    : (anchorCount == 1 && k == uniqDefSoleOpenIdx);
                const int32_t* existingIdx = seenQueries.find(q);
                if (existingIdx != nullptr) {
                    if (qAllowUniqDef) {
                        Tier2Query updated = tier2Queries[*existingIdx];
                        updated.allowUniqDef = true;
                        tier2Queries.setAt(*existingIdx, updated);
                    }
                } else {
                    const int32_t idx = tier2Queries.size();
                    seenQueries.insert(q, idx);
                    tier2Queries.push_back(Tier2Query{ phase3AppendSlice(queryBuf, q), qAllowUniqDef });
                }
            }
        }, /*minOwnChain=*/1, /*minStoreChain=*/1);

    for (int32_t qi = 0; qi < tier2Queries.size(); ++qi) {
        ScratchScope qFrame(strArena);
        const ScratchString qCopy = phase3CopySliceToScratch(strArena, queryBuf, tier2Queries[qi].text);
        const bool qAllowUniqDef = tier2Queries[qi].allowUniqDef;
        const StrSpan qSpan(qCopy);
        const StrSpan qPred = extractExpressionSpan(qSpan);
        StrSpan qArgs[ExecutionParameters::MAX_ARITY];
        const int32_t qArgN = getArgsSpans(qSpan, qArgs, ExecutionParameters::MAX_ARITY);
        integrationProcessor.forEachVisibleHeadChain(mb, qPred, scope, strArena, genArena,
            [&](const StrSpan* hElems, int32_t hCount) {
                if (hCount < 2 || hCount > 21) return;
                const StrSpan hHead = hElems[hCount - 1];
                if (hHead.ptr[0] == '!') return;
                StrSpan hArgs[ExecutionParameters::MAX_ARITY];
                const int32_t hArgN = getArgsSpans(hHead, hArgs, ExecutionParameters::MAX_ARITY);
                assert(hArgN == qArgN
                    && "searchParkedCatchers: Tier-2 helper head arity mismatch");
                StrReplacement hBind[ExecutionParameters::MAX_ARITY];
                int32_t hBindN = 0;
                for (int32_t a = 0; a < hArgN; ++a) {
                    if (!startsWithSpan(qArgs[a], "u_", 2)) continue;
                    if (startsWithSpan(hArgs[a], "u_", 2)) {
                        if (!equalSpans(hArgs[a], qArgs[a])) return;
                        continue;
                    }
                    int32_t prior = -1;
                    for (int32_t b = 0; b < hBindN; ++b) {
                        if (equalSpans(hBind[b].key, hArgs[a])) { prior = b; break; }
                    }
                    if (prior >= 0) {
                        if (!equalSpans(hBind[prior].value, qArgs[a])) return;
                    } else {
                        hBind[hBindN++] = StrReplacement{ hArgs[a], qArgs[a] };
                    }
                }
                ScratchScope hFrame(strArena);
                const int32_t hPremN = hCount - 1;
                StrSpan hBound[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                for (int32_t k = 0; k < hPremN; ++k) {
                    hBound[k] = StrSpan(replaceKeysScratch(strArena, hElems[k], hBind, hBindN));
                }
                installMarkedCatchers(hBound, hPremN, /*compoundOnly=*/true, qAllowUniqDef, installs);
            }, /*minOwnChain=*/1, /*minStoreChain=*/1);
    }
    return installs;
}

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
bool GoalBacktrack::installCatcher(Memory& mb, const StrSpan* key, int32_t keyN, StrSpan identity, NameId scope,
        StrSpan scopeText, int64_t wantedKey) {
    const RuleOwner owner = HashRuleInstaller::goalBacktrackCatcherOwner(mb, identity, scope);
    if (mb.lbMemory.goalBacktrackCatchers.lookup(owner) != 0) return false;
    const RuleOwner installed = hashRuleInstaller.installGoalBacktrackCatcher(mb, key, keyN, identity, scopeText);
    assert(installed == owner && "installCatcher: the install owns its records under the catcher's key");
    (void)installed;
    GoalBacktrackCatcher record;
    record.wanted = wantedKey;
    mb.lbMemory.goalBacktrackCatchers.insert(owner, record);
    return true;
}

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
bool GoalBacktrack::wantedKnown(Memory& mb, int64_t wantedKey) {
    const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(wantedKey)));
    const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(wantedKey) >> 32);
    ScratchArena& strArena = workerStringScratch();
    ScratchScope frame(strArena);
    const StrSpan textView = mb.valueInterner.decodeView(textId);
    const ScratchString text = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
    const auto known = [&](StrSpan statement) {
        const NameId statementId = mb.nameMap.lookup(statement);
        return statementId != 0 && StatementKnowledge::ancestorKnown(mb, statementId, scope, true);
    };
    if (!isEqualityText(StrSpan(text))) return known(StrSpan(text));
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(StrSpan(text), args, ExecutionParameters::MAX_ARITY);
    assert(argN == 2 && "wantedKnown: an equality has two sides");
    canonicalizer.initializeCanonicalScope(mb, scope);
    if (equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, args[0], scope),
            canonicalTemplates.canonicalArgumentAtScope(mb, args[1], scope)))
        return true;
    if (known(StrSpan(text))) return true;
    const ScratchString reversed = equalityScratch(strArena, args[1], args[0]);
    return known(StrSpan(reversed));
}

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
void GoalBacktrack::retireWanted(Memory& mb, int64_t wantedKey) {
    auto& wanted = mb.lbMemory.goalBacktrackWanted;
    const int32_t id = wanted.lookup(wantedKey);
    assert(id != 0 && "retireWanted: a recorded wanted statement");
    GoalBacktrackWanted record = wanted.valueAt(id);
    assert(record.retired == 0 && "retireWanted: a statement retires once");
    record.retired = 1;
    wanted.setValueAt(id, record);
    ScratchArena& genArena = workerGenScratch();
    ScratchScope frame(genArena);
    DirtyState dirty = DirtyState::Clean;
    // The catchers to spend, collected first: spending rewrites the records.
    // Persistent `u_marker` parked catchers hand off ownership to the smallest
    // remaining open step-0 positive compound goal at the same scope.
    PagedVector<int64_t> catchers(&genArena, &dirty);
    bool openGoalsSorted = false;
    int32_t openWantedN = 0;
    const int64_t* openWanted = nullptr;
    auto& catcherMap = mb.lbMemory.goalBacktrackCatchers;
    for (int32_t c = 1; c <= catcherMap.count(); ++c) {
        GoalBacktrackCatcher catcher = catcherMap.valueAt(c);
        if (catcher.wanted != wantedKey || catcher.spent != 0) continue;
        const int64_t catcherKey = catcherMap.keyAt(c);
        const int32_t ownerTextId = static_cast<int32_t>(static_cast<uint64_t>(catcherKey) >> 32);
        const NameId catcherScope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(catcherKey)));
        if (containsSpan(mb.ruleInterner.decodeView(ownerTextId), StrSpan("u_marker", 8))) {
            if (!openGoalsSorted) {
                openWanted = sortedKeys(wanted, mb.valueInterner, mb, genArena, openWantedN,
                    [&](int32_t wid) {
                        const GoalBacktrackWanted& wr = wanted.valueAt(wid);
                        return wr.retired == 0 && wr.step == 0;
                    });
                openGoalsSorted = true;
            }
            int64_t replacement = 0;
            for (int32_t ow = 0; ow < openWantedN; ++ow) {
                const NameId wScope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(openWanted[ow])));
                if (wScope != catcherScope) continue;
                const int32_t wTextId = static_cast<int32_t>(static_cast<uint64_t>(openWanted[ow]) >> 32);
                const StrSpan wText = mb.valueInterner.decodeView(wTextId);
                if (!integrationProcessor.isPositiveCompoundGoalCore(wText)
                    || containsSpan(wText, StrSpan("marker", 6))
                    || containsSpan(wText, StrSpan("_subproof_", 10))) {
                    continue;
                }
                replacement = openWanted[ow];
                break;
            }
            if (replacement != 0) {
                catcher.wanted = replacement;
                catcherMap.setValueAt(c, catcher);
                continue;
            }
        }
        catchers.push_back(catcherKey);
    }
    for (int32_t i = 0; i < catchers.size(); ++i) spendCatcher(mb, catchers[i]);
    ColdHashSet<PodKeyStore<int64_t>> dropped(&genArena, &dirty);
    // The filed keys of the dropped premises, (marked key, scope), released
    // once the premises are gone.
    ColdHashSet<PodKeyStore<int64_t>> filedKeys(&genArena, &dirty);
    auto& waiting = mb.lbMemory.goalBacktrackWaiting;
    for (int32_t w = 1; w <= waiting.count(); ++w) {
        const GoalBacktrackWaiting& record = waiting.valueAt(w);
        if (record.wanted != wantedKey) continue;
        dropped.mint(waiting.keyAt(w));
        if (record.filed != 0)
            filedKeys.mint(packInt32Pair(record.markedKey,
                static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(waiting.keyAt(w))))));
    }
    if (dropped.count() == 0) return;
    waiting.eraseIf([&](int64_t key) { return dropped.lookup(key) != 0; });
    for (int32_t f = 1; f <= filedKeys.count(); ++f) {
        const int64_t filed = filedKeys.keyAt(f);
        releaseAdmission(mb, static_cast<int32_t>(static_cast<uint64_t>(filed) >> 32),
            static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(filed))));
    }
}

/// @brief Spend a catcher: remove its rules from the join store and mark it
///        done, so it is never installed again.
///
/// @param mb        The block (single-threaded seam).
/// @param catcherKey The catcher's key (its rule owner; recorded and not
///                  spent, asserted).
/// @return Nothing.
/// @invariant Touches only the catcher's join records and its record.
/// @see HashRuleInstaller::removeGoalBacktrackCatcher.
void GoalBacktrack::spendCatcher(Memory& mb, int64_t catcherKey) {
    auto& catchers = mb.lbMemory.goalBacktrackCatchers;
    const int32_t id = catchers.lookup(catcherKey);
    assert(id != 0 && "spendCatcher: a recorded catcher");
    GoalBacktrackCatcher record = catchers.valueAt(id);
    assert(record.spent == 0 && "spendCatcher: a catcher is spent once");
    hashRuleInstaller.removeGoalBacktrackCatcher(mb, catcherKey);
    record.spent = 1;
    catchers.setValueAt(id, record);
}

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
bool GoalBacktrack::raiseEquality(Memory& mb, StrSpan a, StrSpan b, NameId scope, int32_t step) {
    ScratchArena& strArena = workerStringScratch();
    ScratchScope frame(strArena);
    const ScratchString raw = equalityScratch(strArena, a, b);
    const ScratchString canonical = canonicalStatement(mb, StrSpan(raw), scope, strArena);
    bool created = false;
    const int64_t key = wantStatement(mb, StrSpan(canonical), scope, step, created);
    if (created && step < ExecutionParameters::kGoalBacktrackMaxSteps) {
        bool marked = false;
        searchWanted(mb, key, marked);
    }
    return created;
}

/// @brief The first source parked under exactly a key at a scope.
///
/// @param mb        The block.
/// @param markedKey The key (P with `marker` at its output).
/// @param scopeText The scope's text.
/// @return The `valueInterner` id of the first parked source, or 0 when no
///         source is parked under the key at the scope.
/// @invariant Mints nothing.
/// @see fileAdmission.
int32_t GoalBacktrack::parkedSourceUnder(Memory& mb, StrSpan markedKey, StrSpan scopeText) {
    int64_t pk = 0;
    if (!lookupTemplateKey(mb.templateInterner, mb.nameMap, markedKey, scopeText, pk)) return 0;
    const auto& parks = mb.overallHashMemory.rejectedMap;
    const int32_t id = parks.lookup(pk);
    if (id == 0 || parks.runLen(id) == 0) return 0;
    ScratchArena& genArena = workerGenScratch();
    ScratchScope frame(genArena);
    int32_t length = 0;
    const char* bytes = parks.peekRecordBytes(id, 0, length, genArena);
    return RejectedValueBlobView(bytes, length).sourceExpressionId();
}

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
void GoalBacktrack::fileAdmission(Memory& mb, StrSpan markedKey, StrSpan scopeText) {
    ScratchArena& genArena = workerGenScratch();
    const int64_t pk = mintTemplateKey(mb.templateInterner, mb.nameMap, markedKey, scopeText);
    {
        const ArenaOffset mark = genArena.cursor();
        const StrSpan blob = serializeAdmissionIdsToArena(parameters.maxIterationNumberVariable,
            parameters.standardMaxSecondaryNumber, kAdmissionGoalBacktrackFlag, nullptr, 0, nullptr, 0, genArena);
        if (!admissionRunContainsBlob(mb.overallHashMemory.admissionMap, pk, blob.ptr, blob.len,
                mb.valueInterner, genArena)) {
            insertAdmissionBlobSorted(mb.overallHashMemory.admissionMap, pk, blob.ptr, blob.len,
                mb.valueInterner, genArena);
            mb.lbMemory.canonicalUses.algebraDemands.changed(pk);
        }
        genArena.popTo(mark);
    }
    rejectedSourceReplay.replayFirstParkedSource(mb, markedKey, scopeText);
}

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
bool GoalBacktrack::serveMissingPremise(Memory& mb, StrSpan premise, NameId scope, int64_t wantedKey,
        int32_t step) {
    assert(scope != 0 && "serveMissingPremise: a registered scope");
    assert(static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(wantedKey))) == scope
        && "serveMissingPremise: a premise waits at its wanted statement's scope");
    const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(premise));
    assert(cfg != nullptr && cfg->outputIndices.size() == 1
        && "serveMissingPremise: a missing premise is an operator with one output slot");
    const int32_t slot = cfg->outputIndices[0];
    ScratchArena& strArena = workerStringScratch();
    ScratchScope frame(strArena);
    const StrSpan scopeView = mb.nameMap.decodeView(scope);
    const ScratchString scopeText = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY);
    assert(slot < argN && "serveMissingPremise: an output slot inside the arity");
    const ScratchString value = ScratchString::copyFrom(strArena, args[slot].ptr, args[slot].len);
    const ScratchString marked = markSlotScratch(strArena, premise, slot);

    const NameId premiseId = mb.nameMap.lookup(premise);
    if (premiseId != 0 && StatementKnowledge::ancestorKnown(mb, premiseId, scope, true)) return false;
    ScratchString named;
    if (integrationProcessor.knownValueAtOutput(premise, slot, mb, scope, strArena, named)) {
        canonicalizer.initializeCanonicalScope(mb, scope);
        if (equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, StrSpan(named), scope),
                canonicalTemplates.canonicalArgumentAtScope(mb, StrSpan(value), scope)))
            return false;
        return raiseEquality(mb, StrSpan(named), StrSpan(value), scope, step + 1);
    }
    const int64_t waitKey = waitingKey(mb, premise, wantedKey);
    auto& waiting = mb.lbMemory.goalBacktrackWaiting;
    const int32_t waitId = waiting.lookup(waitKey);
    // A premise already waiting, filed, for this wanted statement: its key's
    // admission is in place and its one source was replayed.
    if (waitId != 0 && waiting.valueAt(waitId).filed != 0) return false;
    const int32_t source = parkedSourceUnder(mb, StrSpan(marked), StrSpan(scopeText));
    if (source != 0) fileAdmission(mb, StrSpan(marked), StrSpan(scopeText));
    if (waitId == 0) {
        GoalBacktrackWaiting record;
        record.wanted = wantedKey;
        record.premise = mb.valueInterner.encode(premise);
        record.markedKey = mb.valueInterner.encode(StrSpan(marked));
        record.value = mb.valueInterner.encode(StrSpan(value));
        record.step = step;
        record.filed = source != 0 ? 1 : 0;
        waiting.insert(waitKey, record);
        return true;
    }
    if (source == 0) return false;
    GoalBacktrackWaiting record = waiting.valueAt(waitId);
    record.filed = 1;
    waiting.setValueAt(waitId, record);
    return true;
}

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
bool GoalBacktrack::reviewAtPhase3End(Memory& mb) {
    auto& wanted = mb.lbMemory.goalBacktrackWanted;
    auto& waiting = mb.lbMemory.goalBacktrackWaiting;
    if (wanted.count() == 0 && waiting.count() == 0) return false;
    bool changed = false;
    const CatcherInstallWindow window(mb);
    ScratchArena& genArena = workerGenScratch();
    ScratchScope genFrame(genArena);
    int32_t wantedN = 0;
    const int64_t* wantedKeys = sortedKeys(wanted, mb.valueInterner, mb, genArena, wantedN,
        [&](int32_t id) { return wanted.valueAt(id).retired == 0; });
    for (int32_t i = 0; i < wantedN; ++i) {
        const int32_t id = wanted.lookup(wantedKeys[i]);
        assert(id != 0 && wanted.valueAt(id).retired == 0
            && "reviewAtPhase3End: an open wanted record stays open until this walk reaches it");
        (void)id;
        if (!wantedKnown(mb, wantedKeys[i]) && !wantedFormChanged(mb, wantedKeys[i])) continue;
        retireWanted(mb, wantedKeys[i]);
        changed = true;
    }
    int32_t waitingN = 0;
    const int64_t* waitingKeys = sortedKeys(waiting, mb.valueInterner, mb, genArena, waitingN,
        [](int32_t) { return true; });
    ScratchArena& strArena = workerStringScratch();
    for (int32_t i = 0; i < waitingN; ++i) {
        const int32_t id = waiting.lookup(waitingKeys[i]);
        assert(id != 0 && "reviewAtPhase3End: a waiting premise stays until this walk reaches it");
        const GoalBacktrackWaiting record = waiting.valueAt(id);
        const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(waitingKeys[i])));
        ScratchScope frame(strArena);
        const StrSpan markedView = mb.valueInterner.decodeView(record.markedKey);
        const ScratchString marked = ScratchString::copyFrom(strArena, markedView.ptr, markedView.len);
        const StrSpan scopeView = mb.nameMap.decodeView(scope);
        const ScratchString scopeText = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
        if (record.value == 0) {
            bool pNeg = false;
            int32_t pArity = 0;
            int32_t pMarkerSlot = -1;
            StrSpan pArgs[ExecutionParameters::MAX_ARITY];
            const bool parsed = phase3ParseSingleMarkerAtom(StrSpan(marked),
                /*allowNegated=*/false, /*rejectPiAndU=*/true,
                pNeg, pArity, pMarkerSlot, pArgs);
            assert(parsed
                && "reviewAtPhase3End: parked waiting record must be a positive single-marker atom");
            (void)parsed;
            (void)pNeg;
            (void)pArity;
            bool settled = false;
            const bool served = integrationProcessor.tryServeParkedIntegrationWitness(
                mb, StrSpan(marked), scope, StrSpan(scopeText), pMarkerSlot, settled);
            if (served || settled) {
                const bool erased = waiting.erase(waitingKeys[i]);
                assert(erased && "reviewAtPhase3End: parked waiting record is still recorded");
                (void)erased;
                if (served) changed = true;
            }
            continue;
        }
        const StrSpan premiseView = mb.valueInterner.decodeView(record.premise);
        const ScratchString premise = ScratchString::copyFrom(strArena, premiseView.ptr, premiseView.len);
        const StrSpan valueView = mb.valueInterner.decodeView(record.value);
        const ScratchString value = ScratchString::copyFrom(strArena, valueView.ptr, valueView.len);
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(extractExpressionSpan(StrSpan(premise)));
        assert(cfg != nullptr && cfg->outputIndices.size() == 1
            && "reviewAtPhase3End: a waiting premise is an operator with one output slot");
        ScratchString named;
        if (integrationProcessor.knownValueAtOutput(StrSpan(premise), cfg->outputIndices[0], mb, scope,
                strArena, named)) {
            canonicalizer.initializeCanonicalScope(mb, scope);
            const bool sameClass = equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, StrSpan(named), scope),
                canonicalTemplates.canonicalArgumentAtScope(mb, StrSpan(value), scope));
            if (!sameClass) raiseEquality(mb, StrSpan(named), StrSpan(value), scope, record.step + 1);
            const bool erased = waiting.erase(waitingKeys[i]);
            assert(erased && "reviewAtPhase3End: the waiting premise is still recorded");
            (void)erased;
            if (record.filed != 0) releaseAdmission(mb, record.markedKey, scope);
            changed = true;
            continue;
        }
        if (record.filed != 0) continue;
        const int32_t source = parkedSourceUnder(mb, StrSpan(marked), StrSpan(scopeText));
        if (source == 0) continue;
        fileAdmission(mb, StrSpan(marked), StrSpan(scopeText));
        const int32_t filedId = waiting.lookup(waitingKeys[i]);
        assert(filedId != 0 && "reviewAtPhase3End: the waiting premise is still recorded");
        GoalBacktrackWaiting filed = waiting.valueAt(filedId);
        filed.filed = 1;
        waiting.setValueAt(filedId, filed);
        changed = true;
    }
    return changed;
}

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
bool GoalBacktrack::seedAndSearch(Memory& mb) {
    bool changed = false;
    const CatcherInstallWindow window(mb);
    ScratchArena& genArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope genFrame(genArena);
    int32_t goalN = 0;
    const int64_t* goals = sortToBeProvedKeys(mb.intToBeProved, mb.nameMap, genArena, goalN);
    for (int32_t i = 0; i < goalN; ++i) {
        const NameId statementId = Codec<StatementKey>::decode(goals[i]).orig;
        const NameId scope = Codec<StatementKey>::decode(goals[i]).validity;
        ScratchScope frame(strArena);
        const StrSpan view = mb.nameMap.decodeView(statementId);
        const ScratchString goal = ScratchString::copyFrom(strArena, view.ptr, view.len);
        if (!wantedShape(StrSpan(goal))) continue;
        const ScratchString canonical = canonicalStatement(mb, StrSpan(goal), scope, strArena);
        bool created = false;
        wantStatement(mb, StrSpan(canonical), scope, 0, created);
        if (created) changed = true;
    }
    if (mb.primedForContradiction) {
        const StrSpan blkKey = mb.exprKeyView();
        static const char kContraNegPfx[] = "__contradiction__!";
        constexpr int32_t kContraNegPfxLen = 18;
        if (startsWithSpan(blkKey, kContraNegPfx, kContraNegPfxLen)) {
            ScratchScope frame(strArena);
            const ScratchString goal = ScratchString::copyFrom(
                strArena, blkKey.ptr + kContraNegPfxLen, blkKey.len - kContraNegPfxLen);
            if (wantedShape(StrSpan(goal))) {
                const ScratchString canonical = canonicalStatement(mb, StrSpan(goal), NameMap::MAIN_ID, strArena);
                bool created = false;
                wantStatement(mb, StrSpan(canonical), NameMap::MAIN_ID, 0, created);
                if (created) changed = true;
            }
        }
    }
    const auto& wanted = mb.lbMemory.goalBacktrackWanted;
    int32_t wantedN = 0;
    const int64_t* wantedKeys = sortedKeys(wanted, mb.valueInterner, mb, genArena, wantedN,
        [&](int32_t id) { return wanted.valueAt(id).retired == 0; });
    for (int32_t i = 0; i < wantedN; ++i) {
        bool marked = false;
        if (searchWanted(mb, wantedKeys[i], marked) > 0) changed = true;
    }
    if (wantedN > 0 && !mb.overallHashMemory.rejectedMapIntegration.empty()) {
        DirtyState dirty = DirtyState::Clean;
        PagedVector<char> shapeBuf(&genArena, &dirty);
        PagedVector<IntegrationProcessor::ParkedIntegrationShape> shapesPaged(&genArena, &dirty);
        integrationProcessor.collectOrdinaryParkedIntegrationShapes(mb, shapeBuf, shapesPaged);
        const int32_t shapeN = shapesPaged.size();
        if (shapeN > 0) {
            auto* shapeArr = allocScratchArray<IntegrationProcessor::ParkedIntegrationShape>(genArena, shapeN);
            for (int32_t s = 0; s < shapeN; ++s) shapeArr[s] = shapesPaged[s];
            for (int32_t i = 0; i < wantedN; ++i) {
                if (searchParkedCatchers(mb, wantedKeys[i], shapeBuf, shapeArr, shapeN) > 0) {
                    changed = true;
                }
            }
        }
    }
    return changed;
}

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
void GoalBacktrack::drainCatcherFirings(Memory& mb) {
    bool any = false;
    for (const Ordis2DemandRecord& rec : mb.admissionKeysOrdis2)
        if (rec.goalBacktrack) { any = true; break; }
    if (!any) return;
    ScratchArena& genArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope genFrame(genArena);
    DirtyState dirty = DirtyState::Clean;
    // Per normal catcher, in first appearance: its first canonical premise and
    // whether its records at its scope disagree. Parked-witness (`marker`)
    // catchers keep every unique (owner, text) pair without disagreement dropping.
    ColdHashSet<PodKeyStore<int64_t>> owners(&genArena, &dirty);
    ColdHashSet<BytesKeyStore> texts(&genArena, &dirty);
    PagedVector<int32_t> firstText(&genArena, &dirty);
    PagedVector<int32_t> disagrees(&genArena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> parkedOwners(&genArena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> parkedPairs(&genArena, &dirty);
    for (const Ordis2DemandRecord& rec : mb.admissionKeysOrdis2) {
        if (!rec.goalBacktrack) continue;
        ScratchScope frame(strArena);
        // Copy before the owner text is minted into the rule interner (I-3).
        const StrSpan identityView = mb.ruleInterner.decodeView(rec.sourceImplId);
        const ScratchString identity = ScratchString::copyFrom(strArena, identityView.ptr, identityView.len);
        const RuleOwner owner = HashRuleInstaller::goalBacktrackCatcherOwner(mb, StrSpan(identity), rec.catcherScope);
        const GoalBacktrackCatcher* catcher = mb.lbMemory.goalBacktrackCatchers.find(owner);
        assert(catcher != nullptr && catcher->spent == 0
            && "drainCatcherFirings: a firing catcher is recorded and its rules were live");
        (void)catcher;
        assert(mb.nameMap.lookup(StrSpan(rec.validityName)) == rec.catcherScope
            && "drainCatcherFirings: a catcher's record is staged at the catcher's scope only");
        const ScratchString canonical = canonicalStatement(mb, StrSpan(rec.expression), rec.catcherScope, strArena);
        const int32_t text = texts.mint(StrSpan(canonical));
        bool pNeg = false;
        int32_t pArity = 0;
        int32_t pMarkerSlot = -1;
        StrSpan pArgs[ExecutionParameters::MAX_ARITY];
        if (phase3ParseSingleMarkerAtom(StrSpan(canonical), /*allowNegated=*/false,
                /*rejectPiAndU=*/false, pNeg, pArity, pMarkerSlot, pArgs)) {
            const int32_t po = parkedOwners.mint(owner);
            parkedPairs.mint(packInt32Pair(po, text));
            continue;
        }
        (void)pNeg;
        (void)pArity;
        (void)pMarkerSlot;
        const int32_t before = owners.count();
        const int32_t o = owners.mint(owner);
        if (o > before) {
            firstText.push_back(text);
            disagrees.push_back(0);
        } else if (firstText[o - 1] != text) {
            disagrees.setAt(o - 1, 1);
        }
    }
    const bool openGoal = mb.intToBeProved.count() > 0 || mb.primedForContradiction;
    const CatcherInstallWindow window(mb);
    for (int32_t o = 1; o <= owners.count(); ++o) {
        const int64_t owner = owners.decode(o);
        const GoalBacktrackCatcher catcher = *mb.lbMemory.goalBacktrackCatchers.find(owner);
        const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(owner)));
        ScratchScope frame(strArena);
        const StrSpan textView = texts.decode(firstText[o - 1]);
        const ScratchString premise = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
        spendCatcher(mb, owner);
        const GoalBacktrackWanted* wantedRecord = mb.lbMemory.goalBacktrackWanted.find(catcher.wanted);
        assert(wantedRecord != nullptr && wantedRecord->retired == 0
            && "drainCatcherFirings: a live catcher's wanted statement is recorded and open");
        if (disagrees[o - 1] != 0 || !openGoal) continue;
        // A raised equality installs catchers that the next join must meet,
        // and a waiting premise is looked at at the end of phase 3: the block
        // stays awake (I-153).
        if (serveMissingPremise(mb, StrSpan(premise), scope, catcher.wanted, wantedRecord->step))
            mb.mutatedThisBurst = true;
    }
    if (!openGoal) return;
    for (int32_t p = 1; p <= parkedPairs.count(); ++p) {
        const int64_t pair = parkedPairs.keyAt(p);
        const int32_t po = static_cast<int32_t>(static_cast<uint64_t>(pair) >> 32);
        const int32_t textId = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(pair)));
        const int64_t owner = parkedOwners.decode(po);
        const GoalBacktrackCatcher catcher = *mb.lbMemory.goalBacktrackCatchers.find(owner);
        const GoalBacktrackWanted* wantedRecord = mb.lbMemory.goalBacktrackWanted.find(catcher.wanted);
        assert(wantedRecord != nullptr && wantedRecord->retired == 0
            && "drainCatcherFirings: a live parked catcher's wanted statement is recorded and open");
        const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(owner)));
        ScratchScope frame(strArena);
        const StrSpan textView = texts.decode(textId);
        const ScratchString marked = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
        bool pNeg = false;
        int32_t pArity = 0;
        int32_t pMarkerSlot = -1;
        StrSpan pArgs[ExecutionParameters::MAX_ARITY];
        if (!phase3ParseSingleMarkerAtom(StrSpan(marked), /*allowNegated=*/false,
                /*rejectPiAndU=*/true, pNeg, pArity, pMarkerSlot, pArgs)) {
            continue;
        }
        (void)pNeg;
        (void)pArity;
        const StrSpan scopeView = mb.nameMap.decodeView(scope);
        const ScratchString scopeText = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
        bool settled = false;
        if (integrationProcessor.tryServeParkedIntegrationWitness(
                mb, StrSpan(marked), scope, StrSpan(scopeText), pMarkerSlot, settled)) {
            mb.mutatedThisBurst = true;
            continue;
        }
        if (settled) continue;
        const int64_t waitKey = waitingKey(mb, StrSpan(marked), catcher.wanted);
        auto& waiting = mb.lbMemory.goalBacktrackWaiting;
        if (waiting.lookup(waitKey) != 0) continue;
        const int32_t markedId = mb.valueInterner.encode(StrSpan(marked));
        GoalBacktrackWaiting waitRec;
        waitRec.wanted = catcher.wanted;
        waitRec.premise = markedId;
        waitRec.markedKey = markedId;
        waitRec.value = 0;
        waitRec.step = wantedRecord->step;
        waitRec.filed = 0;
        waiting.insert(waitKey, waitRec);
    }
}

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
bool GoalBacktrack::retireWithoutGoal(Memory& mb) {
    const auto& wanted = mb.lbMemory.goalBacktrackWanted;
    if (mb.intToBeProved.count() > 0 || mb.primedForContradiction || wanted.count() == 0) return false;
    ScratchArena& genArena = workerGenScratch();
    ScratchScope genFrame(genArena);
    int32_t openN = 0;
    const int64_t* open = sortedKeys(wanted, mb.valueInterner, mb, genArena, openN,
        [&](int32_t id) { return wanted.valueAt(id).retired == 0; });
    for (int32_t i = 0; i < openN; ++i) retireWanted(mb, open[i]);
    return openN > 0;
}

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
int32_t GoalBacktrack::releaseAdmission(Memory& mb, int32_t markedKeyId, NameId scope) {
    assert(scope != 0 && "releaseAdmission: a registered scope");
    ScratchArena& strArena = workerStringScratch();
    ScratchArena& genArena = workerGenScratch();
    ScratchScope frame(strArena);
    const StrSpan storedView = mb.valueInterner.decodeView(markedKeyId);
    const ScratchString stored = ScratchString::copyFrom(strArena, storedView.ptr, storedView.len);
    const ScratchString canonical = canonicalStatement(mb, StrSpan(stored), scope, strArena);
    const auto& waiting = mb.lbMemory.goalBacktrackWaiting;
    for (int32_t w = 1; w <= waiting.count(); ++w) {
        const GoalBacktrackWaiting& record = waiting.valueAt(w);
        if (record.filed == 0) continue;
        if (static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(waiting.keyAt(w)))) != scope) continue;
        if (record.markedKey == markedKeyId) return 0;
        ScratchScope otherFrame(strArena);
        const StrSpan otherView = mb.valueInterner.decodeView(record.markedKey);
        const ScratchString other = ScratchString::copyFrom(strArena, otherView.ptr, otherView.len);
        if (equalSpans(StrSpan(canonicalStatement(mb, StrSpan(other), scope, strArena)), StrSpan(canonical)))
            return 0;
    }
    const StrSpan scopeView = mb.nameMap.decodeView(scope);
    const ScratchString scopeText = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
    int32_t removed = 0;
    const StrSpan spellings[2] = { StrSpan(stored), StrSpan(canonical) };
    const int32_t spellingN = equalSpans(spellings[0], spellings[1]) ? 1 : 2;
    for (int32_t k = 0; k < spellingN; ++k) {
        int64_t pk = 0;
        if (!lookupTemplateKey(mb.templateInterner, mb.nameMap, spellings[k], StrSpan(scopeText), pk)) continue;
        const int32_t erased = eraseGoalBacktrackAdmissionValues(mb.overallHashMemory.admissionMap, pk, genArena);
        if (erased == 0) continue;
        mb.lbMemory.canonicalUses.algebraDemands.changed(pk);
        removed += erased;
    }
    return removed;
}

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
int64_t GoalBacktrack::waitingKey(Memory& mb, StrSpan premise, int64_t wantedKey) {
    const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(wantedKey)));
    const StrSpan wantedText = mb.valueInterner.decodeView(static_cast<int32_t>(static_cast<uint64_t>(wantedKey) >> 32));
    ScratchArena& strArena = workerStringScratch();
    ScratchScope frame(strArena);
    const int32_t len = premise.len + 1 + wantedText.len;
    char* text = strArena.allocBytes(len);
    std::memcpy(text, premise.ptr, static_cast<std::size_t>(premise.len));
    text[premise.len] = ' ';
    std::memcpy(text + premise.len + 1, wantedText.ptr, static_cast<std::size_t>(wantedText.len));
    return packInt32Pair(mb.valueInterner.encode(StrSpan(text, len)), static_cast<int32_t>(scope));
}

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
bool GoalBacktrack::wantedFormChanged(Memory& mb, int64_t wantedKey) {
    const NameId scope = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(wantedKey)));
    ScratchArena& strArena = workerStringScratch();
    ScratchScope frame(strArena);
    const StrSpan textView = mb.valueInterner.decodeView(static_cast<int32_t>(static_cast<uint64_t>(wantedKey) >> 32));
    const ScratchString text = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
    return !equalSpans(StrSpan(canonicalStatement(mb, StrSpan(text), scope, strArena)), StrSpan(text));
}

/// @brief Open the window: raise the block's staging depth and note how many
///        catchers the block holds.
///
/// @details
/// Every catcher install of the pass nests inside: its own open and close
/// only move the depth counter while this window is open.
///
/// @param block The block (single-threaded seam).
/// @see HashRuleInstaller::installGoalBacktrackCatcher.
GoalBacktrack::CatcherInstallWindow::CatcherInstallWindow(Memory& block)
    : mb(block), catchersAtOpen(block.lbMemory.goalBacktrackCatchers.count()) {
    ++mb.ruleStagingArmDepth;
}

/// @brief Close the window: lower the depth; at depth 0 close the staging
///        once if the pass installed a catcher.
///
/// @details
/// The catcher map only grows during a pass, so a larger count means an
/// install staged rule-index writes; the close flushes them
/// (`HashRuleIndex::closeRuleIndexStaging`). Without an install nothing was
/// staged for the block (asserted) and nothing is closed.
///
/// @see HashRuleIndex::closeRuleIndexStaging.
GoalBacktrack::CatcherInstallWindow::~CatcherInstallWindow() {
    assert(mb.ruleStagingArmDepth > 0 && "CatcherInstallWindow: the depth this window raised is still raised");
    --mb.ruleStagingArmDepth;
    if (mb.ruleStagingArmDepth != 0) return;
    if (mb.lbMemory.goalBacktrackCatchers.count() != catchersAtOpen) {
        gl::HashRuleIndex::closeRuleIndexStaging(mb);
        return;
    }
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    const RuleIndexStaging* staged = ruleStagings().boundTo(slot, &mb.overallHashMemory);
    assert((staged == nullptr || staged->empty())
        && "CatcherInstallWindow: a pass without a catcher install stages no rule-index write");
    (void)staged;
}

}
