/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/statement_registry_operations.hpp"
#include "../logical_block/shared_fact_store.hpp"
#include "equivalence_processor.hpp"
namespace gl {
namespace {

/// @brief Predicate-shape grouping key shared by unary contraposition scans.
///
/// @details Identifies an exact `(nameId, arity, negation)` slice across
///          premise and negated-head scratch arrays.
struct UnaryContraPredKey {
    NameId nameId;
    int32_t arity;
    int32_t negation;
};

/// @brief Hash every argument slot except @p skipSlot for one-difference joins.
///
/// @details Uses a deterministic SplitMix-style avalanche over `args[0..arity)`
///          skipping @p skipSlot so both `deriveEqualityContrapositions` and
///          `deriveUnaryRuleContrapositions` share one identical masked-slot hash.
///
/// @param args     Argument `NameId` array of length at least @p arity.
/// @param arity    Total argument count.
/// @param skipSlot Slot excluded from the hash (`0 <= skipSlot < arity`).
/// @return 64-bit masked-slot hash value.
uint64_t hashMaskedArgIds(const NameId* args, int32_t arity, int32_t skipSlot) noexcept {
    assert(args != nullptr && arity > 0 && skipSlot >= 0 && skipSlot < arity
        && "hashMaskedArgIds: invalid argument bounds");
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int32_t k = 0; k < arity; ++k) {
        if (k == skipSlot) continue;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(args[k])) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
    }
    return h;
}

/// @brief Pack `(nameId, arity, neg)` into a sortable 64-bit key.
///
/// @details Orders identically to `(nameId, arity, negation)` lexicographic
///          comparison so two-pointer subset checks and binary search operate
///          directly on `int64_t` values inside `LbMemory::unaryContraIndexedHeadKeys`.
///
/// @param nameId Predicate `NameId` (`> 0`).
/// @param arity  Atom arity (`1..MAX_ARITY`).
/// @param neg    Atom negation bit (`0` or `1`).
/// @return Packed 64-bit predicate-shape key.
int64_t packUnaryContraPredKey(NameId nameId, int32_t arity, int32_t neg) noexcept {
    assert(nameId > 0 && arity > 0 && arity <= ExecutionParameters::MAX_ARITY
        && (neg == 0 || neg == 1)
        && "packUnaryContraPredKey: invalid key fields");
    return (static_cast<int64_t>(static_cast<uint32_t>(nameId)) << 16)
        | (static_cast<int64_t>(arity) << 1)
        | static_cast<int64_t>(neg);
}

/// @brief Compute a single-bit 64-bit Bloom mask for predicate identifier @p pred.
///
/// @details Maps `pred` into bit `[0, 63]` with a multiplicative Fibonacci mix so
///          statement scans reject unrelated predicates in two instructions.
///
/// @param pred Predicate `NameId`.
/// @return 64-bit mask with one bit set.
uint64_t predBloomBit(NameId pred) noexcept {
    return uint64_t{ 1 } << ((static_cast<uint64_t>(static_cast<uint32_t>(pred)) * 0x9e3779b97f4a7c15ULL) >> 58);
}

/// @brief Sort and deduplicate a scratch array of `UnaryContraPredKey` entries in place.
///
/// @details Compacts duplicate `(nameId, arity, negation)` keys so binary-search
///          membership checks run over the minimal distinct set.
///
/// @param keys     Mutable key array of length @p rawCount.
/// @param rawCount Number of populated entries.
/// @return Number of unique keys remaining at the front of @p keys.
int32_t dedupUnaryContraKeys(UnaryContraPredKey* keys, int32_t rawCount) noexcept {
    if (rawCount <= 0) return 0;
    std::sort(keys, keys + rawCount, [](const UnaryContraPredKey& a, const UnaryContraPredKey& b) {
        if (a.nameId != b.nameId) return a.nameId < b.nameId;
        if (a.arity != b.arity) return a.arity < b.arity;
        return a.negation < b.negation;
    });
    int32_t uniqueCount = 0;
    for (int32_t i = 0; i < rawCount; ++i) {
        if (i == 0
            || keys[i].nameId != keys[uniqueCount - 1].nameId
            || keys[i].arity != keys[uniqueCount - 1].arity
            || keys[i].negation != keys[uniqueCount - 1].negation) {
            keys[uniqueCount++] = keys[i];
        }
    }
    return uniqueCount;
}

/// @brief Test membership of `(pred, arity, neg)` in sorted unique @p keys.
///
/// @details Uses a linear scan for small sets (`<= 8`) and binary search otherwise.
///
/// @param keys     Sorted unique `UnaryContraPredKey` array.
/// @param keyCount Length of @p keys.
/// @param pred     Predicate `NameId`.
/// @param arity    Atom arity.
/// @param neg      Atom negation bit (`0` or `1`).
/// @return True when the exact key is present.
bool matchesUnaryContraKey(const UnaryContraPredKey* keys, int32_t keyCount,
                           NameId pred, int32_t arity, int32_t neg) noexcept {
    if (keyCount <= 8) {
        for (int32_t k = 0; k < keyCount; ++k) {
            if (keys[k].nameId == pred && keys[k].arity == arity && keys[k].negation == neg) {
                return true;
            }
        }
        return false;
    }
    int32_t lo = 0;
    int32_t hi = keyCount;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        const UnaryContraPredKey& m = keys[mid];
        if (m.nameId != pred ? m.nameId < pred
            : (m.arity != arity ? m.arity < arity : m.negation < neg)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < keyCount
        && keys[lo].nameId == pred
        && keys[lo].arity == arity
        && keys[lo].negation == neg;
}

/// @brief Total strict weak order for cached `UnaryContraKnownHead` entries.
///
/// @details Orders by `(nameId, arity, negation, argFullId[0..arity-1], originalId)`
///          so binary searches narrow directly onto a leading fixed head-argument
///          prefix and resolve premise-driven lookups in `O(log H)` integer comparisons.
///
/// @param a Left cached known-head record.
/// @param b Right cached known-head record.
/// @return True iff @p a strictly precedes @p b.
bool compareKnownHead(const UnaryContraKnownHead& a,
                      const UnaryContraKnownHead& b) noexcept {
    if (a.nameId != b.nameId) return a.nameId < b.nameId;
    if (a.arity != b.arity) return a.arity < b.arity;
    if (a.negation != b.negation) return a.negation < b.negation;
    assert(a.arity >= 0 && a.arity <= ExecutionParameters::MAX_ARITY
        && "compareKnownHead: invalid arity");
    for (int32_t k = 0; k < a.arity; ++k) {
        if (a.argFullId[k] != b.argFullId[k]) return a.argFullId[k] < b.argFullId[k];
    }
    return a.originalId < b.originalId;
}

/// @brief Locate the contiguous range in sorted @p heads matching predicate shape and leading fixed arguments.
///
/// @details Performs two binary searches (`lower_bound` and `upper_bound`) over
///          `heads` sorted by `compareKnownHead` to return the half-open slice
///          `[outStart, outEnd)` where `(nameId, arity, negation)` equals
///          `(pred, arity, neg)` and `argFullId[0..fixedPrefixLen)` equals
///          `fixedPrefixArgs[0..fixedPrefixLen)`.
///
/// @param heads           Sorted `UnaryContraKnownHead` cache vector.
/// @param pred            Head predicate `NameId`.
/// @param arity           Head arity (`1..MAX_ARITY`).
/// @param neg             Negated-head polarity (`0` or `1`).
/// @param fixedPrefixArgs Leading fixed head argument `NameId`s (may be null when @p fixedPrefixLen is `0`).
/// @param fixedPrefixLen  Number of leading fixed head arguments (`0..arity`).
/// @param outStart        Output inclusive start index.
/// @param outEnd          Output exclusive end index.
/// @return Nothing.
void narrowKnownHeadRange(const PagedVector<UnaryContraKnownHead>& heads,
                          NameId pred, int32_t arity, int32_t neg,
                          const NameId* fixedPrefixArgs, int32_t fixedPrefixLen,
                          int32_t& outStart, int32_t& outEnd) noexcept {
    assert(arity > 0 && arity <= ExecutionParameters::MAX_ARITY
        && (neg == 0 || neg == 1)
        && fixedPrefixLen >= 0 && fixedPrefixLen <= arity
        && (fixedPrefixLen == 0 || fixedPrefixArgs != nullptr)
        && "narrowKnownHeadRange: invalid arguments");
    const int32_t n = heads.size();
    const auto cmpToTarget = [&](const UnaryContraKnownHead& nh) -> int {
        if (nh.nameId != pred) return nh.nameId < pred ? -1 : 1;
        if (nh.arity != arity) return nh.arity < arity ? -1 : 1;
        if (nh.negation != neg) return nh.negation < neg ? -1 : 1;
        for (int32_t k = 0; k < fixedPrefixLen; ++k) {
            if (nh.argFullId[k] != fixedPrefixArgs[k]) {
                return nh.argFullId[k] < fixedPrefixArgs[k] ? -1 : 1;
            }
        }
        return 0;
    };
    int32_t lo = 0;
    int32_t hi = n;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (cmpToTarget(heads[mid]) < 0) lo = mid + 1;
        else hi = mid;
    }
    outStart = lo;
    hi = n;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (cmpToTarget(heads[mid]) <= 0) lo = mid + 1;
        else hi = mid;
    }
    outEnd = lo;
    assert(outStart <= outEnd && "narrowKnownHeadRange: inverted bounds");
}

/// @brief Classify and pre-parse a unary contraposition rule's head as a flat atom.
///
/// @details Accepts single flat positive or negated atoms `(!)?(<pred>[a0,...,a_{m-1}])`
///          with non-empty delimiter-free predicate and arguments whose non-`u_` slots
///          all appear in @p pBound. Populates `cr.headFlat = 1` and head slot offsets
///          on success; sets `cr.headFlat = 0` otherwise so callers use the generic
///          premise-driven fallback for compound heads.
///
/// @param origRule  Full original rule text owning all offsets.
/// @param headU     Rule head span sliced from @p origRule.
/// @param headArgs  Parsed head argument spans of length @p headArity.
/// @param headArity Number of arguments in @p headArgs (`> 0`).
/// @param pBound    Sorted unique bound-variable spans shared with the premise.
/// @param pBoundN   Length of @p pBound (`> 0`).
/// @param cr        Destination cached rule record updated in place.
/// @return Nothing.
void parseFlatUnaryContraHead(const StrSpan& origRule, const StrSpan& headU,
                              const StrSpan* headArgs, int32_t headArity,
                              const StrSpan* pBound, int32_t pBoundN,
                              UnaryContraCachedRule& cr) noexcept {
    assert(headArgs != nullptr && headArity > 0 && headArity <= ExecutionParameters::MAX_ARITY
        && "parseFlatUnaryContraHead: invalid headArgs");
    assert(pBound != nullptr && pBoundN > 0 && pBoundN <= ExecutionParameters::MAX_ARITY
        && "parseFlatUnaryContraHead: invalid pBound");
    cr.headFlat = 0;
    const bool headNeg = headU.len >= 2 && headU.ptr[0] == '!' && headU.ptr[1] == '(';
    const int32_t openIdx = headNeg ? 1 : 0;
    if (headU.len < openIdx + 4
        || headU.ptr[openIdx] != '('
        || headU.ptr[headU.len - 2] != ']'
        || headU.ptr[headU.len - 1] != ')') {
        return;
    }
    int32_t lbr = -1;
    for (int32_t i = openIdx + 1; i < headU.len - 2; ++i) {
        if (headU.ptr[i] == '[') { lbr = i; break; }
    }
    if (lbr <= openIdx + 1) return;
    for (int32_t i = lbr + 1; i < headU.len - 2; ++i) {
        if (headU.ptr[i] == ']') return;
    }
    const StrSpan headPred(headU.ptr + openIdx + 1, lbr - (openIdx + 1));
    for (int32_t i = 0; i < headPred.len; ++i) {
        const char ch = headPred.ptr[i];
        if (ch == '(' || ch == ')' || ch == '[' || ch == ']'
            || ch == '&' || ch == '>' || ch == '!' || ch == ',') {
            return;
        }
    }
    for (int32_t k = 0; k < headArity; ++k) {
        const StrSpan& arg = headArgs[k];
        if (arg.empty()) return;
        for (int32_t i = 0; i < arg.len; ++i) {
            const char ch = arg.ptr[i];
            if (ch == '(' || ch == ')' || ch == '[' || ch == ']'
                || ch == '&' || ch == '>' || ch == '!') {
                return;
            }
        }
        if (startsWithSpan(arg, "u_", 2)) {
            if (arg.len <= 2 || startsWithSpan(StrSpan(arg.ptr + 2, arg.len - 2), "u_", 2)) return;
            cr.headArgSlot[k] = -1;
            assert(arg.ptr + 2 >= origRule.ptr && arg.ptr + arg.len <= origRule.ptr + origRule.len);
            cr.headArgOff[k] = static_cast<int32_t>((arg.ptr + 2) - origRule.ptr);
            cr.headArgLen[k] = arg.len - 2;
        } else {
            int32_t bi = -1;
            for (int32_t b = 0; b < pBoundN; ++b) {
                if (equalSpans(pBound[b], arg)) { bi = b; break; }
            }
            assert(bi >= 0 && "parseFlatUnaryContraHead: head variable missing from pBound");
            cr.headArgSlot[k] = static_cast<int8_t>(bi);
            cr.headArgOff[k] = 0;
            cr.headArgLen[k] = 0;
        }
    }
    assert(headPred.ptr >= origRule.ptr && headPred.ptr + headPred.len <= origRule.ptr + origRule.len);
    cr.headFlat = 1;
    cr.headArity = headArity;
    cr.negHeadNegation = headNeg ? 0 : 1;
    cr.headPredOff = static_cast<int32_t>(headPred.ptr - origRule.ptr);
    cr.headPredLen = headPred.len;
}

} // namespace

/// @brief Bind inputs for equivalence processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param rejectedSources Borrowed RejectedSourceMemory interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param compactRuleProcessor Borrowed CompactRuleProcessor interface or state; must outlive this component.
/// @param equalityPropagation Borrowed EqualityPropagation interface or state; must outlive this component.
/// @param equivalenceAdmissionRewriter Borrowed EquivalenceAdmissionRewriter interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
EquivalenceProcessor::EquivalenceProcessor(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const ProverParameters& parameters, RejectedSourceMemory& rejectedSources, CaseLedger& caseLedger, CaseProcessor& caseProcessor, CompactRuleProcessor& compactRuleProcessor, EqualityPropagation& equalityPropagation, EquivalenceAdmissionRewriter& equivalenceAdmissionRewriter, RejectedSourceReplay& rejectedSourceReplay, WatchProcessor& watchProcessor) : canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), parameters(parameters), rejectedSources(rejectedSources), caseLedger(caseLedger), caseProcessor(caseProcessor), compactRuleProcessor(compactRuleProcessor), equalityPropagation(equalityPropagation), equivalenceAdmissionRewriter(equivalenceAdmissionRewriter), rejectedSourceReplay(rejectedSourceReplay), watchProcessor(watchProcessor) {}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)

/// @brief Install an equality `(=[a,b])` into an LB.
///
/// @details
/// - Registers the equality at its scope: its levels, its known-statement
///   key, its history line when history is tracked, and the statement
///   registry; a local deposit also enters the local registries and the
///   delta that `fillMailOut` mails. A statement already known at the
///   scope is left as it is.
/// - Registers the mirror `(=[args[1], args[0]])` the same way, with a
///   symmetry-of-equality history line citing the original, unless the
///   two sides are one name (I-9): `(=[a,a])` is its own mirror. A join
///   batch writes such an equality only as a reflexive witness
///   (`registerReflexiveWitness`, D-866).
/// - The equivalence classes are not touched here.
///
/// @param expr         Equality expression text.
/// @param memoryBlock  Owning LB.
/// @param local        True if the deposit is local-only (no propagation
///                     to the overall hash memory).
/// @param levels       Ascending-unique level run — LB levels at which the
///                     equality is admissible (caller-owned stack/arena
///                     memory, never a cold-column pointer).
/// @param levelCount   The level count (`>= 0`; 0 with null = empty).
/// @param ...          Routing parameters.
/// @invariant I-9 — mirror guard.
/// @invariant I-33 — class-merge cross-vN preconditions.
/// @see `addNegatedEquality` — negated counterpart.
void EquivalenceProcessor::addEquality(StrSpan expr,
    Memory& memoryBlock,
    bool local,
    const int* levels, int32_t levelCount,
    const TransientOrigin& origin,
    StrSpan validityName) {
    (void)addEqualityCommon(expr, memoryBlock, local, levels, levelCount, origin, validityName, false);
}

//#pragma optimize("", off)

/// @brief Install a negated equality `!(=[a,b])` into an LB.
///
/// @details
/// Per I-12, `!(=[a,b])` expands **one-sidedly** via equivalence classes
/// — never as a symmetric cross-product. The expansion picks the
/// deeper-scoped variable as the substitution target so the resulting
/// negated expression sits at the union scope of the original and the
/// class's scope.
///
/// Concrete: if `b` is in a class `C = {b, c}` at scope `S`, then
/// `!(=[a, b])` produces `!(=[a, c])` at the deeper of (current scope,
/// S). It does NOT also produce `!(=[c, a])` — that would be the
/// symmetric counterpart, which the one-sided rule forbids.
///
/// @param expr         Negated equality expression text.
/// @param memoryBlock  Owning LB.
/// @param local        True if the deposit is local-only (no propagation
///                     to the overall hash memory).
/// @param levels       Ascending-unique level run — LB levels at which the
///                     negated equality is admissible (caller-owned).
/// @param levelCount   The level count (`>= 0`; 0 with null = empty).
/// @param ...          Routing parameters.
/// @invariant I-12 — one-sided expansion via equivalence classes; no
///            symmetric cross-product.
/// @see `addEquality` — positive counterpart.
/// @see `applyEquivalenceClassToNegatedEquality` — class-driven sibling
///      rewrite.
void EquivalenceProcessor::addNegatedEquality(StrSpan expr,
    Memory& memoryBlock,
    bool local,
    const int* levels, int32_t levelCount,
    const TransientOrigin& origin,
    StrSpan validityName) {
    StrSpan reflexiveArg;
    if (addEqualityCommon(expr, memoryBlock, local, levels, levelCount, origin, validityName, true, &reflexiveArg)) {
        // In a join batch `!(=[x,x])` is false by reflexivity: write the row it contradicts (D-866).
        registerReflexiveWitness(memoryBlock, reflexiveArg);
    }
}

/// @brief Register `(=[x,x])` at `main` as the side that opposes a negated
///        equality of one name with itself, in a batch that runs the join
///        engine.
///
/// @details
/// In a join batch no statement states `x = x` (D-864):
/// reflexivity makes it true at every scope, the join reads it without a row
/// and the deposit door refuses it. A statement `!(=[x,x])` is therefore false
/// wherever it stands. Every contradiction test of the block looks for two
/// opposing rows, so the registration of `!(=[x,x])` writes the row
/// `(=[x,x])` it contradicts (D-866): at `main`, where
/// reflexivity holds, as a row no rule of this block derived (not local, the
/// non-derived level run `{-1}`), and without a history row, since a cited
/// `(=[x,x])` needs none. The sweep, the scope tests and the wake-ups of a new
/// known row then read an ordinary pair. The join skips the row
/// (`JoinFiring::buildRows`): it already reads the premise by reflexivity. A
/// row that is already known is left as it is (`addEquality`).
///
/// @param memoryBlock Owning block.
/// @param name        The name `x`; its bytes stay valid through the call
///                    (they are copied before any mint).
/// @return Nothing.
/// @invariant Called only in a batch that runs the join engine (asserted);
///            the only writer of a `(=[x,x])` row there outside a goal.
/// @see addNegatedEquality, StatementMemory::addExprToMemoryBlock — the
///      callers (a negated equality, a goal `x = x`).
void EquivalenceProcessor::registerReflexiveWitness(Memory& memoryBlock, StrSpan name) {
    assert(parameters.inference_engine == InferenceEngine::join
        && "registerReflexiveWitness: only a join batch reads x = x by reflexivity");
    assert(name.len > 0 && "registerReflexiveWitness: an equality over a name");
    ScratchArena& arena = workerStringScratch();
    ScratchScope scope(arena);
    const StrSpan reflexive = formatEqualityPairScratch(arena, name, name, false);
    static const int kNonDerivedRun[1] = { -1 };
    addEquality(reflexive, memoryBlock, /*local=*/false, kNonDerivedRun, 1,
                TransientOrigin{}, StrSpan("main", 4));
}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)
/// @brief Record every non-canonical special witness of an already-located
///        `MergeClassAccum` in `mb.intWeakVariables`.
///
/// @details
/// Direct-class twin of `updateWeakVariables`: avoids scanning every stored
/// class in `mb.equivalenceClassesMap` when the caller (`updateEquivalenceClasses`)
/// just built and appended the target class.
///
/// @param mb           Owning memory block.
/// @param validityName Target validity scope spelling.
/// @param ec           The freshly merged equivalence class accumulator.
/// @return Nothing.
/// @see updateWeakVariables, Canonicalizer::firstSpecialMemberId.
void EquivalenceProcessor::updateWeakVariablesForClass(
    Memory& mb, StrSpan validityName, const MergeClassAccum& ec) {
    const NameId canonicalId = canonicalizer.firstSpecialMemberId(ec, mb);
    if (canonicalId == 0) return;  // no special-tier members -> nothing weak
    const NameId weakValidityId = mb.nameMap.encode(validityName);
    for (int32_t k = 0; k < ec.members.size(); ++k) {
        const NameId id = ec.members[k];
        if (id == canonicalId) continue;
        const NameKind kind = mb.eqClassNameCaches.kindOf(id, mb.nameMap);
        if (kind == NameKind::Normal) continue;
        mb.intWeakVariables.mint(packStatementKey(id, weakValidityId));
    }
}

void EquivalenceProcessor::updateWeakVariables(Memory& mb, StrSpan validityName, StrSpan eqlty) {
    // 1. Identify variables involved in the equality (arity-bounded spans).
    StrSpan eqVarSpans[ExecutionParameters::MAX_ARITY];
    const int32_t eqVarN = getArgsSpans(eqlty, eqVarSpans,
                                        ExecutionParameters::MAX_ARITY);
    if (eqVarN == 0) return;
    // Non-minting id probes: a variable never interned cannot be a class
    // member (members are interned by rebuildIntMirror).
    NameId eqVarIds[ExecutionParameters::MAX_ARITY];
    for (int32_t i = 0; i < eqVarN; ++i)
        eqVarIds[i] = mb.nameMap.lookup(eqVarSpans[i]);

    // 2-4. Locate the target class at this validity via a zero-copy view walk
    // (no heap EquivalenceClass decode), then record its weak members inline.
    // Steps 3-4 mint only NameMap / intWeakVariables / the name-kind cache,
    // never equivalenceClassesMap, so the peeked blob stays valid across them.
    // The class blob is peeked onto the per-slot gen-scratch byte-bump tier via
    // the ScratchArena& peekBlobContiguous overload (contiguous -> pool pointer,
    // straddle -> fresh arena copy), each iteration reclaimed by its own
    // ScratchScope. This completes the equi-class page-straddle-buffer sweep
    // (the cleanUpExpressions / updateEquivalenceClasses /
    // applyEquivalenceClassToNegatedEquality siblings already retired their
    // std::vector<char> buffers via this overload).
    const NameId weakValId = mb.nameMap.lookup(validityName);
    const int32_t bucketId = mb.equivalenceClassesMap.lookup(weakValId);
    assert(weakValId != 0 && bucketId != 0
        && "updateWeakVariables: expected a bucket at this validity");
    const std::size_t classCount = static_cast<std::size_t>(
        mb.equivalenceClassesMap.runLen(bucketId));
    ScratchArena& wvArena = workerGenScratch();

    bool found = false;
    for (std::size_t ci = 0; ci < classCount && !found; ++ci) {
        ScratchScope clsScope(wvArena);
        int32_t clsLen = 0;
        const char* clsPtr = mb.equivalenceClassesMap.inner().peekBlobContiguous(
            bucketId, static_cast<int32_t>(ci), clsLen, wvArena);
        const EquivalenceClassView ec{ clsPtr, clsLen };

        // First class containing any equality variable is the target — same
        // selection as the former decoded-vector scan (blob-run order).
        if (!classViewOverlapsMembers(ec, eqVarIds, eqVarN)) continue;
        found = true;

        // 3. Preferred special member: forced, integration by numeric depth,
        // then algebraic, with decoded lexical ties.
        const NameId canonicalId = canonicalizer.firstSpecialMemberId(ec, mb);
        if (canonicalId == 0) return;  // no special-tier members -> nothing weak

        // 4. Weak = special witness AND not the preferred special member. Dual-write via the
        // packed twin (D-134). Write site, minting allowed.
        const NameId weakValidityId = mb.nameMap.encode(validityName);
        for (int32_t k = 0; k < ec.memberCount(); ++k) {
            const NameId id = ec.memberId(k);
            if (id == canonicalId) continue;
            const NameKind kind = mb.eqClassNameCaches.kindOf(id, mb.nameMap);
            if (kind == NameKind::Normal) continue;
            mb.intWeakVariables.mint(packStatementKey(id, weakValidityId));
        }
    }
    if (!found) assert(false);
}

/// @brief Compare two interned `NameId`s by decoded text without decoding equal IDs.
///
/// @details Fast-paths `left == right` to `0` and otherwise compares `nameMap.decodeView`
///          spans lexicographically.
///
/// @param nameMap Block name table used to decode distinct IDs.
/// @param left    First interned identifier.
/// @param right   Second interned identifier.
/// @return Negative if @p left < @p right, zero if equal, positive otherwise.
/// @invariant Pure read; zero heap allocation.
/// @see deriveEqualityContrapositions, deriveUnaryRuleContrapositions.
int EquivalenceProcessor::compareNameIdsDecoded(const NameMap& nameMap, NameId left, NameId right) {
    if (left == right) return 0;
    return compareSpans(nameMap.decodeView(left), nameMap.decodeView(right));
}

/// @brief Determine whether a known statement row is non-anchor at the block's level.
///
/// @details True when @p flags marks the row local, the block sits at level 0, or any
///          recorded level in `intStatementLevelsMap` is at least 1.
///
/// @param mb    Owning block holding level metadata.
/// @param row   Encoded statement row being tested.
/// @param flags Knowledge flags for `(row.originalId, row.validityId)`.
/// @return True if and only if @p row qualifies as a non-anchor fact.
/// @invariant Pure read; zero heap allocation.
/// @see collectContrapositionFacts, deriveEqualityContrapositions, deriveUnaryRuleContrapositions.
bool EquivalenceProcessor::isContrapositionRowNonAnchor(const Memory& mb, const IntEncodedExpr& row,
                                                        const StatementFlags& flags) {
    if (flags.local || mb.level == 0) return true;
    const int32_t lvId = mb.intStatementLevelsMap.lookup(
        packStatementKey(row.originalId, row.validityId));
    if (lvId == 0) return false;
    int lvRun[256];
    const int32_t lvN = coldIntRunAt(mb.intStatementLevelsMap, lvId, lvRun, 256);
    for (int32_t k = 0; k < lvN; ++k) {
        if (lvRun[k] >= 1) return true;
    }
    return false;
}

void EquivalenceProcessor::deriveEqualityContrapositions(Memory& mb, ColdMail& output) {
    if (!parameters.incubator_mode || !mb.primedForContradiction
        || !mb.isActive || mb.contradictionRegistered()) {
        return;
    }
    const int32_t stmtCount = mb.intEncodedStatements.size();
    if (stmtCount < 2) return;

    LbMemory& lm = mb.lbMemory;
    const ContrapositionEpochSnapshot snap = captureContrapositionEpochSnapshot(mb);
    const ContrapositionCleanFields cleanFields{
        lm.eqContraCleanValid, lm.eqContraHadIgnored, lm.eqContraStmtCount,
        lm.eqContraEraseEpoch, lm.eqContraKnownEpoch, lm.eqContraKnownCount,
        lm.eqContraLevelsEpoch, lm.eqContraLevelsCount, lm.eqContraLevelsVals,
        lm.eqContraFrozenCount, lm.eqContraFrozenEpoch, lm.eqContraLastLevel,
        lm.eqContraRawDirty
    };
    if (contrapositionCleanMatches(mb, snap, cleanFields)) return;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& strings = workerStringScratch();

    const NameId equalityId = mb.nameMap.lookup(StrSpan("=", 1));
    const bool anyFrozen = !mb.frozenOrBranches.empty();
    const int32_t knownCount = mb.intKnownStatements.count();

    ContrapositionFactEntry* entries = reinterpret_cast<ContrapositionFactEntry*>(gArena.resolve(
        gArena.alloc((stmtCount + 1) * static_cast<int32_t>(sizeof(ContrapositionFactEntry)),
                     static_cast<int32_t>(alignof(ContrapositionFactEntry)))));
    int32_t entryCount = 0;
    bool hadIgnored = false;
    collectContrapositionFacts(mb, equalityId, anyFrozen, /*onlyNonAnchor=*/false,
        [](NameId, int32_t, int32_t) { return true; }, entries, entryCount, hadIgnored);

    int32_t candCount = 0;
    if (entryCount >= 2) {
        std::sort(entries, entries + entryCount,
            [](const ContrapositionFactEntry& left, const ContrapositionFactEntry& right) {
                if (left.nameId != right.nameId) return left.nameId < right.nameId;
                if (left.arity != right.arity) return left.arity < right.arity;
                if (left.negation != right.negation) return left.negation < right.negation;
                return left.rowIndex < right.rowIndex;
            });

        struct ContrapositionCandidate {
            NameId a;
            NameId b;
            NameId minId;
            NameId maxId;
            NameId resultScope;
            int32_t posRowIndex;
            int32_t negRowIndex;
        };

        DirtyState candDirty = DirtyState::Clean;
        PagedVector<ContrapositionCandidate> candidates(&gArena, &candDirty);

        const auto recordPair = [&](int32_t posEntryIdx, int32_t negEntryIdx, int32_t diffPos) {
            if (!entries[posEntryIdx].nonAnchor && !entries[negEntryIdx].nonAnchor) return;
            const IntEncodedExpr& posRow = mb.intEncodedStatements[entries[posEntryIdx].rowIndex];
            const IntEncodedExpr& negRow = mb.intEncodedStatements[entries[negEntryIdx].rowIndex];
            const NameId resultScope = deeperComparableScopeId(
                mb.nameMap, posRow.validityId, negRow.validityId);
            if (resultScope == 0) return;

            const NameId a = posRow.argFullId[diffPos];
            const NameId b = negRow.argFullId[diffPos];
            assert(a != b);

            {
                ScratchScope probeScope(strings);
                const StrSpan ineqSpan = formatEqualityPairScratch(
                    strings, mb.nameMap.decodeView(a), mb.nameMap.decodeView(b), true);
                const NameId ineqId = mb.nameMap.lookup(ineqSpan);
                if (ineqId != 0
                    && gl::StatementKnowledge::ancestorKnown(mb, ineqId, resultScope, true)) {
                    return;
                }
            }

            const bool aLess = compareNameIdsDecoded(mb.nameMap, a, b) <= 0;
            candidates.push_back(ContrapositionCandidate{
                a, b, aLess ? a : b, aLess ? b : a, resultScope,
                entries[posEntryIdx].rowIndex, entries[negEntryIdx].rowIndex
            });
        };

        const auto matchPredicateGroup = [&](int32_t gStart, int32_t negStart, int32_t gEnd,
                                             int32_t curArity) {
            const int32_t posN = negStart - gStart;
            const int32_t negN = gEnd - negStart;
            if (posN == 0 || negN == 0) return;
            if (curArity == 1 || static_cast<int64_t>(posN) * static_cast<int64_t>(negN) <= 64) {
                for (int32_t pi = 0; pi < posN; ++pi) {
                    const int32_t posIdx = gStart + pi;
                    const IntEncodedExpr& posRow = mb.intEncodedStatements[entries[posIdx].rowIndex];
                    for (int32_t ni = 0; ni < negN; ++ni) {
                        const int32_t negIdx = negStart + ni;
                        if (!entries[posIdx].nonAnchor && !entries[negIdx].nonAnchor) continue;
                        const IntEncodedExpr& negRow = mb.intEncodedStatements[entries[negIdx].rowIndex];
                        int32_t diffPos = -1;
                        bool multiDiff = false;
                        for (int32_t k = 0; k < curArity; ++k) {
                            if (posRow.argFullId[k] != negRow.argFullId[k]) {
                                if (diffPos >= 0) { multiDiff = true; break; }
                                diffPos = k;
                            }
                        }
                        if (!multiDiff && diffPos >= 0) recordPair(posIdx, negIdx, diffPos);
                    }
                }
                return;
            }
            const ArenaOffset hashMark = gArena.cursor();
            const bool buildPos = posN <= negN;
            const int32_t buildStart = buildPos ? gStart : negStart;
            const int32_t buildN = buildPos ? posN : negN;
            const int32_t probeStart = buildPos ? negStart : gStart;
            const int32_t probeN = buildPos ? negN : posN;
            int32_t cap = 16;
            while (cap < buildN * 2) cap <<= 1;
            int32_t* heads = reinterpret_cast<int32_t*>(gArena.resolve(
                gArena.alloc(cap * static_cast<int32_t>(sizeof(int32_t)),
                             static_cast<int32_t>(alignof(int32_t)))));
            int32_t* next = reinterpret_cast<int32_t*>(gArena.resolve(
                gArena.alloc(buildN * static_cast<int32_t>(sizeof(int32_t)),
                             static_cast<int32_t>(alignof(int32_t)))));
            const uint64_t mask = static_cast<uint64_t>(cap - 1);

            for (int32_t diffSlot = 0; diffSlot < curArity; ++diffSlot) {
                std::memset(heads, 0xff, static_cast<std::size_t>(cap) * sizeof(int32_t));
                for (int32_t bi = 0; bi < buildN; ++bi) {
                    const IntEncodedExpr& brow = mb.intEncodedStatements[entries[buildStart + bi].rowIndex];
                    const int32_t bucket = static_cast<int32_t>(hashMaskedArgIds(brow.argFullId, curArity, diffSlot) & mask);
                    next[bi] = heads[bucket];
                    heads[bucket] = bi;
                }
                for (int32_t pi = 0; pi < probeN; ++pi) {
                    const int32_t probeIdx = probeStart + pi;
                    const IntEncodedExpr& prow = mb.intEncodedStatements[entries[probeIdx].rowIndex];
                    const int32_t bucket = static_cast<int32_t>(hashMaskedArgIds(prow.argFullId, curArity, diffSlot) & mask);
                    for (int32_t bi = heads[bucket]; bi >= 0; bi = next[bi]) {
                        const int32_t buildIdx = buildStart + bi;
                        const int32_t posIdx = buildPos ? buildIdx : probeIdx;
                        const int32_t negIdx = buildPos ? probeIdx : buildIdx;
                        if (!entries[posIdx].nonAnchor && !entries[negIdx].nonAnchor) continue;
                        const IntEncodedExpr& brow = mb.intEncodedStatements[entries[buildIdx].rowIndex];
                        if (prow.argFullId[diffSlot] == brow.argFullId[diffSlot]) continue;
                        bool prefixMatch = true;
                        for (int32_t k = 0; k < curArity; ++k) {
                            if (k != diffSlot && prow.argFullId[k] != brow.argFullId[k]) {
                                prefixMatch = false;
                                break;
                            }
                        }
                        if (prefixMatch) recordPair(posIdx, negIdx, diffSlot);
                    }
                }
            }
            gArena.popTo(hashMark);
        };

        int32_t gStart = 0;
        while (gStart < entryCount) {
            const NameId curPred = entries[gStart].nameId;
            const int32_t curArity = entries[gStart].arity;
            int32_t gEnd = gStart + 1;
            while (gEnd < entryCount && entries[gEnd].nameId == curPred
                   && entries[gEnd].arity == curArity) {
                ++gEnd;
            }
            int32_t negStart = gStart;
            while (negStart < gEnd && entries[negStart].negation == 0) ++negStart;
            if (negStart > gStart && negStart < gEnd)
                matchPredicateGroup(gStart, negStart, gEnd, curArity);
            gStart = gEnd;
        }

        candCount = candidates.size();
        if (candCount > 0) {
            int32_t* order = reinterpret_cast<int32_t*>(gArena.resolve(
                gArena.alloc(candCount * static_cast<int32_t>(sizeof(int32_t)),
                             static_cast<int32_t>(alignof(int32_t)))));
            for (int32_t i = 0; i < candCount; ++i) order[i] = i;
            std::sort(order, order + candCount, [&](int32_t li, int32_t ri) {
                const ContrapositionCandidate& L = candidates[li];
                const ContrapositionCandidate& R = candidates[ri];
                if (int c = compareNameIdsDecoded(mb.nameMap, L.minId, R.minId)) return c < 0;
                if (int c = compareNameIdsDecoded(mb.nameMap, L.maxId, R.maxId)) return c < 0;
                if (int c = compareNameIdsDecoded(mb.nameMap, L.resultScope, R.resultScope)) return c < 0;
                if (int c = compareNameIdsDecoded(mb.nameMap, L.a, R.a)) return c < 0;
                const IntEncodedExpr& Lpos = mb.intEncodedStatements[L.posRowIndex];
                const IntEncodedExpr& Rpos = mb.intEncodedStatements[R.posRowIndex];
                if (int c = compareNameIdsDecoded(mb.nameMap, Lpos.originalId, Rpos.originalId)) return c < 0;
                if (int c = compareNameIdsDecoded(mb.nameMap, Lpos.validityId, Rpos.validityId)) return c < 0;
                const IntEncodedExpr& Lneg = mb.intEncodedStatements[L.negRowIndex];
                const IntEncodedExpr& Rneg = mb.intEncodedStatements[R.negRowIndex];
                if (int c = compareNameIdsDecoded(mb.nameMap, Lneg.originalId, Rneg.originalId)) return c < 0;
                return compareNameIdsDecoded(mb.nameMap, Lneg.validityId, Rneg.validityId) < 0;
            });

            NameId prevMin = 0;
            NameId prevMax = 0;
            NameId prevScope = 0;
            const int historyCap = parameters.compressor_mode
                ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr;
            const auto copyName = [&](NameId id) {
                const StrSpan view = mb.nameMap.decodeView(id);
                return ScratchString::copyFrom(strings, view.ptr, view.len);
            };

            for (int32_t i = 0; i < candCount; ++i) {
                const ContrapositionCandidate& c = candidates[order[i]];
                if (c.minId == prevMin && c.maxId == prevMax && c.resultScope == prevScope)
                    continue;
                prevMin = c.minId;
                prevMax = c.maxId;
                prevScope = c.resultScope;

                const IntEncodedExpr posRow = mb.intEncodedStatements[c.posRowIndex];
                const IntEncodedExpr negRow = mb.intEncodedStatements[c.negRowIndex];

                int levels[256];
                int32_t levelCount = 0;
                appendPositiveStatementLevels(mb, posRow.originalId, posRow.validityId, levels, levelCount, 256);
                appendPositiveStatementLevels(mb, negRow.originalId, negRow.validityId, levels, levelCount, 256);
                finalizeNonDerivedLevels(levels, levelCount);

                ScratchScope emitScope(strings);
                const ScratchString aCopy = copyName(c.a);
                const ScratchString bCopy = copyName(c.b);
                const ScratchString resScopeCopy = copyName(c.resultScope);
                const StrSpan ineqSpan = formatEqualityPairScratch(
                    strings, StrSpan(aCopy), StrSpan(bCopy), true);

                if (parameters.trackHistory) {
                    const ScratchString posOrigCopy = copyName(posRow.originalId);
                    const ScratchString posScopeCopy = copyName(posRow.validityId);
                    const ScratchString negOrigCopy = copyName(negRow.originalId);
                    const ScratchString negScopeCopy = copyName(negRow.validityId);
                    const OriginDep deps[2] = {
                        { StrSpan(posOrigCopy), StrSpan(posScopeCopy) },
                        { StrSpan(negOrigCopy), StrSpan(negScopeCopy) }
                    };
                    addInternalMailOrigin(output, mb.originInterner, ineqSpan,
                        StrSpan(resScopeCopy), OriginTag::equalityContraposition,
                        deps, 2, historyCap);
                }
                insertInternalStatement(output, mb.nameMap, ineqSpan,
                    StrSpan(resScopeCopy), levels, levelCount);
                mb.mutatedThisBurst = true;
            }
        }
    }

    commitContrapositionCleanState(snap, !hadIgnored && candCount == 0,
        hadIgnored, false, cleanFields);

    gArena.popTo(gMark);
}

void EquivalenceProcessor::deriveUnaryRuleContrapositions(Memory& mb, ColdMail& output) {
    if (!parameters.incubator_mode || !mb.primedForContradiction
        || !mb.isActive || mb.contradictionRegistered()) {
        return;
    }
    const int32_t stmtCount = mb.intEncodedStatements.size();
    const int32_t ruleCount = mb.joinRules.rules.size();
    LbMemory& lm = mb.lbMemory;
    const uint64_t rulesEpoch = mb.joinRules.existingStateChangeEpoch;
    if (rulesEpoch != lm.unaryContraRulesEpoch || ruleCount < lm.unaryContraRulesSynced) {
        if (lm.unaryContraRules.size() > 0 || lm.unaryContraRulesSynced > 0 || lm.unaryContraCleanValid) {
            lm.unaryContraRawDirty = true;
        }
        lm.unaryContraRules.clear();
        lm.unaryContraRulesSynced = 0;
        lm.unaryContraCleanValid = false;
    }
    if (ruleCount == 0) {
        if (lm.unaryContraCleanValid || lm.unaryContraRulesEpoch != rulesEpoch) {
            lm.unaryContraRawDirty = true;
        }
        lm.unaryContraCleanValid = false;
        lm.unaryContraRulesEpoch = rulesEpoch;
        lm.unaryContraCheckedRuleCount = 0;
        lm.unaryContraCheckedRulesEpoch = rulesEpoch;
        return;
    }

    ScratchArena& strings = workerStringScratch();
    const NameId equalityId = mb.nameMap.lookup(StrSpan("=", 1));

    if (lm.unaryContraRulesSynced < ruleCount) {
        for (int32_t rIdx = lm.unaryContraRulesSynced; rIdx < ruleCount; ++rIdx) {
            const JoinRuleRecord rec = mb.joinRules.rules[rIdx];
            if (!mb.joinRules.inPool(rec, JoinRuleStore::kPoolAll)
                || rec.premiseCount != 1 || rec.dataLength <= 0 || rec.validityId == 0) {
                continue;
            }
            JoinAtom pat{};
            mb.joinRules.copyPremises(rec, &pat);
            if (pat.arity <= 0 || (equalityId != 0 && pat.nameId == equalityId))
                continue;

            int32_t origImplId = 0;
            {
                ScratchScope blobScope(strings);
                char* blobBuf = strings.allocBytes(rec.dataLength);
                mb.joinRules.copyData(rec, blobBuf);
                const LmvBlobView lmv(blobBuf, rec.dataLength);
                if (lmv.isMarker() || lmv.ordis2Demand()
                    || lmv.keyIdCount() != 0 || lmv.originalImplicationId() == 0) {
                    continue;
                }
                origImplId = lmv.originalImplicationId();
            }

            ScratchScope ruleStrScope(strings);
            const StrSpan origRule = mb.ruleInterner.decodeView(origImplId);
            StrSpan premiseU;
            StrSpan headU;
            int32_t premN = 0;
            ce::disintegrateImplicationSpans(origRule, headU,
                [&](StrSpan p, const StrSpan*, int32_t) {
                    if (premN == 0) premiseU = p;
                    ++premN;
                });
            if (premN != 1 || premiseU.empty() || headU.empty()) continue;
            if (containsSpan(premiseU, StrSpan(">", 1)) || containsSpan(headU, StrSpan(">", 1)))
                continue;
            const bool premNeg = premiseU.len >= 2 && premiseU.ptr[0] == '!' && premiseU.ptr[1] == '(';
            if ((premNeg ? 1 : 0) != pat.negation) continue;

            StrSpan premArgs[ExecutionParameters::MAX_ARITY];
            const int32_t premArity = getArgsSpans(premiseU, premArgs, ExecutionParameters::MAX_ARITY);
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArity = getArgsSpans(headU, headArgs, ExecutionParameters::MAX_ARITY);
            if (premArity != pat.arity || headArity <= 0)
                continue;

            const auto collectSortedBoundVars = [](const StrSpan* args, int32_t n, StrSpan* out) -> int32_t {
                int32_t rawN = 0;
                for (int32_t a = 0; a < n; ++a) {
                    if (!startsWithSpan(args[a], "u_", 2))
                        out[rawN++] = args[a];
                }
                std::sort(out, out + rawN, [](const StrSpan& a, const StrSpan& b) {
                    return compareSpans(a, b) < 0;
                });
                return static_cast<int32_t>(std::unique(out, out + rawN, [](const StrSpan& a, const StrSpan& b) {
                    return equalSpans(a, b);
                }) - out);
            };

            StrSpan pBound[ExecutionParameters::MAX_ARITY];
            StrSpan hBound[ExecutionParameters::MAX_ARITY];
            const int32_t pBoundN = collectSortedBoundVars(premArgs, premArity, pBound);
            const int32_t hBoundN = collectSortedBoundVars(headArgs, headArity, hBound);
            if (pBoundN <= 0 || pBoundN != hBoundN) continue;
            bool sameBound = true;
            for (int32_t b = 0; b < pBoundN && sameBound; ++b)
                sameBound = equalSpans(pBound[b], hBound[b]);
            if (!sameBound) continue;

            const ScratchString reconstructedOrig =
                gl::ImplicationBuilder::reconstructImplicationFullBindScratch(strings, &premiseU, 1, headU);
            if (!equalSpans(origRule, StrSpan(reconstructedOrig))) continue;

            UnaryContraCachedRule cr{};
            cr.ruleIndex = rIdx;
            cr.origImplId = origImplId;
            cr.patArity = pat.arity;
            cr.patNegation = pat.negation;
            cr.boundCount = pBoundN;
            assert(premiseU.ptr >= origRule.ptr && premiseU.ptr + premiseU.len <= origRule.ptr + origRule.len);
            assert(headU.ptr >= origRule.ptr && headU.ptr + headU.len <= origRule.ptr + origRule.len);
            cr.premOff = static_cast<int32_t>(premiseU.ptr - origRule.ptr);
            cr.premLen = premiseU.len;
            cr.headOff = static_cast<int32_t>(headU.ptr - origRule.ptr);
            cr.headLen = headU.len;
            cr.validityId = rec.validityId;
            cr.patNameId = pat.nameId;

            int32_t fixedCount = 0;
            bool argMapOk = true;
            for (int32_t k = 0; k < premArity; ++k) {
                if (startsWithSpan(premArgs[k], "u_", 2)) {
                    cr.argSlot[k] = -1;
                    assert(premArgs[k].ptr + 2 >= origRule.ptr
                        && premArgs[k].ptr + premArgs[k].len <= origRule.ptr + origRule.len);
                    cr.argOff[k] = static_cast<int32_t>((premArgs[k].ptr + 2) - origRule.ptr);
                    cr.argLen[k] = premArgs[k].len - 2;
                    ++fixedCount;
                } else {
                    int32_t bi = -1;
                    for (int32_t b = 0; b < pBoundN; ++b) {
                        if (equalSpans(pBound[b], premArgs[k])) { bi = b; break; }
                    }
                    if (bi < 0) { argMapOk = false; break; }
                    cr.argSlot[k] = static_cast<int8_t>(bi);
                }
            }
            if (!argMapOk || fixedCount == 0) continue;
            for (int32_t b = 0; b < pBoundN; ++b) {
                assert(pBound[b].ptr >= origRule.ptr && pBound[b].ptr + pBound[b].len <= origRule.ptr + origRule.len);
                cr.boundOff[b] = static_cast<int32_t>(pBound[b].ptr - origRule.ptr);
                cr.boundLen[b] = pBound[b].len;
            }
            parseFlatUnaryContraHead(origRule, headU, headArgs, headArity, pBound, pBoundN, cr);
            lm.unaryContraRules.push_back(cr);
        }
        lm.unaryContraRulesSynced = ruleCount;
        lm.unaryContraRulesEpoch = rulesEpoch;
        lm.unaryContraCleanValid = false;
        lm.unaryContraRawDirty = true;
    }

    if (stmtCount == 0 || lm.unaryContraRules.empty()) {
        if (lm.unaryContraCleanValid
            || lm.unaryContraCheckedRuleCount != ruleCount
            || lm.unaryContraCheckedRulesEpoch != rulesEpoch) {
            lm.unaryContraRawDirty = true;
        }
        lm.unaryContraCleanValid = false;
        lm.unaryContraCheckedRuleCount = ruleCount;
        lm.unaryContraCheckedRulesEpoch = rulesEpoch;
        return;
    }

    const ContrapositionEpochSnapshot snap = captureContrapositionEpochSnapshot(mb);
    const ContrapositionCleanFields cleanFields{
        lm.unaryContraCleanValid, lm.unaryContraHadIgnored, lm.unaryContraStmtCount,
        lm.unaryContraEraseEpoch, lm.unaryContraKnownEpoch, lm.unaryContraKnownCount,
        lm.unaryContraLevelsEpoch, lm.unaryContraLevelsCount, lm.unaryContraLevelsVals,
        lm.unaryContraFrozenCount, lm.unaryContraFrozenEpoch, lm.unaryContraLastLevel,
        lm.unaryContraRawDirty
    };
    if (contrapositionCleanMatches(mb, snap, cleanFields)
        && lm.unaryContraCheckedRuleCount == ruleCount
        && lm.unaryContraCheckedRulesEpoch == rulesEpoch) {
        return;
    }

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();

    const bool anyFrozen = !mb.frozenOrBranches.empty();
    const int32_t knownCount = mb.intKnownStatements.count();
    const auto commitUnaryCleanState = [&](bool newCleanValid, bool hadIgnoredFlag) {
        const bool extraChanged = ruleCount != lm.unaryContraCheckedRuleCount
            || rulesEpoch != lm.unaryContraCheckedRulesEpoch;
        commitContrapositionCleanState(snap, newCleanValid, hadIgnoredFlag, extraChanged, cleanFields);
        lm.unaryContraCheckedRuleCount = ruleCount;
        lm.unaryContraCheckedRulesEpoch = rulesEpoch;
    };

    struct FlatRuleInfo {
        int32_t cacheIdx;
        NameId patNameId;
        int32_t patArity;
        int32_t patNegation;
        NameId nhPred;
        int32_t headArity;
        int32_t negHeadNegation;
        int32_t fixedHeadPrefix;
        int32_t fStart;
        int32_t fEnd;
        uint64_t diffMask;
        NameId headFixedId[ExecutionParameters::MAX_ARITY];
        NameId premFixedId[ExecutionParameters::MAX_ARITY];
    };
    const int32_t cachedRuleCount = lm.unaryContraRules.size();
    FlatRuleInfo* flatRules = reinterpret_cast<FlatRuleInfo*>(gArena.resolve(
        gArena.alloc((cachedRuleCount + 1) * static_cast<int32_t>(sizeof(FlatRuleInfo)),
                     static_cast<int32_t>(alignof(FlatRuleInfo)))));
    int32_t* nonFlatRuleIdx = reinterpret_cast<int32_t*>(gArena.resolve(
        gArena.alloc((cachedRuleCount + 1) * static_cast<int32_t>(sizeof(int32_t)),
                     static_cast<int32_t>(alignof(int32_t)))));
    UnaryContraPredKey* activeHeadKeys = reinterpret_cast<UnaryContraPredKey*>(gArena.resolve(
        gArena.alloc((cachedRuleCount + 1) * static_cast<int32_t>(sizeof(UnaryContraPredKey)),
                     static_cast<int32_t>(alignof(UnaryContraPredKey)))));
    UnaryContraPredKey* allPremKeys = reinterpret_cast<UnaryContraPredKey*>(gArena.resolve(
        gArena.alloc((cachedRuleCount + 1) * static_cast<int32_t>(sizeof(UnaryContraPredKey)),
                     static_cast<int32_t>(alignof(UnaryContraPredKey)))));

    int32_t flatRuleCount = 0;
    int32_t nonFlatRuleCount = 0;
    int32_t activeHeadKeyCount = 0;
    int32_t allPremKeyCount = 0;
    uint64_t allPremBloom = 0;
    bool hadIgnored = false;
    const bool trackIgnoredPremises = (mb.phase3IgnoredOrRoots != nullptr);

    for (int32_t ui = 0; ui < cachedRuleCount; ++ui) {
        const UnaryContraCachedRule& cr = lm.unaryContraRules[ui];
        if (!mb.joinRules.inPool(mb.joinRules.rules[cr.ruleIndex], JoinRuleStore::kPoolAll)) continue;
        if (equalityId != 0 && cr.patNameId == equalityId) continue;
        if (mb.phase3IgnoresScope(cr.validityId)) {
            hadIgnored = true;
            continue;
        }
        if (isScopeFrozenInBlock(mb, anyFrozen, cr.validityId)) continue;

        allPremKeys[allPremKeyCount++] = UnaryContraPredKey{ cr.patNameId, cr.patArity, cr.patNegation };
        allPremBloom |= predBloomBit(cr.patNameId);

        if (cr.headFlat == 0) {
            nonFlatRuleIdx[nonFlatRuleCount++] = ui;
            continue;
        }

        const StrSpan origRule = mb.ruleInterner.decodeView(cr.origImplId);
        const NameId nhPred = mb.nameMap.lookup(StrSpan(origRule.ptr + cr.headPredOff, cr.headPredLen));
        if (nhPred == 0) continue;

        FlatRuleInfo info{};
        info.cacheIdx = ui;
        info.patNameId = cr.patNameId;
        info.patArity = cr.patArity;
        info.patNegation = cr.patNegation;
        info.nhPred = nhPred;
        info.headArity = cr.headArity;
        info.negHeadNegation = cr.negHeadNegation;
        bool headFixedOk = true;
        for (int32_t k = 0; k < cr.headArity; ++k) {
            if (cr.headArgSlot[k] < 0) {
                const NameId fid = mb.nameMap.lookup(
                    StrSpan(origRule.ptr + cr.headArgOff[k], cr.headArgLen[k]));
                if (fid == 0) { headFixedOk = false; break; }
                info.headFixedId[k] = fid;
            }
        }
        if (!headFixedOk) continue;

        int32_t fixedHeadPrefix = 0;
        while (fixedHeadPrefix < cr.headArity && cr.headArgSlot[fixedHeadPrefix] < 0) {
            ++fixedHeadPrefix;
        }
        info.fixedHeadPrefix = fixedHeadPrefix;

        int32_t missingPremFixed = 0;
        int32_t onlyMissingSlot = -1;
        uint64_t allFixedMask = 0;
        for (int32_t k = 0; k < cr.patArity; ++k) {
            if (cr.argSlot[k] < 0) {
                allFixedMask |= (uint64_t{ 1 } << k);
                const NameId fid = mb.nameMap.lookup(
                    StrSpan(origRule.ptr + cr.argOff[k], cr.argLen[k]));
                info.premFixedId[k] = fid;
                if (fid == 0) {
                    ++missingPremFixed;
                    onlyMissingSlot = k;
                }
            }
        }
        if (missingPremFixed >= 2) continue;
        info.diffMask = (missingPremFixed == 1) ? (uint64_t{ 1 } << onlyMissingSlot) : allFixedMask;
        assert(info.diffMask != 0 && "deriveUnaryRuleContrapositions: flat rule must have a fixed premise slot");

        flatRules[flatRuleCount++] = info;
    }

    if (allPremKeyCount > 0) {
        allPremKeyCount = dedupUnaryContraKeys(allPremKeys, allPremKeyCount);
    }

    const auto finalizeWatermarks = [&](int32_t candCount) {
        commitUnaryCleanState(!hadIgnored && candCount == 0, hadIgnored);
        gArena.popTo(gMark);
    };

    const auto scanIgnoredPremises = [&]() {
        if (!trackIgnoredPremises || hadIgnored || allPremKeyCount == 0) return;
        for (int32_t i = 0; i < stmtCount; ++i) {
            const IntEncodedExpr& s = mb.intEncodedStatements[i];
            if (s.isAnchor != 0 || s.arity <= 0 || (equalityId != 0 && s.nameId == equalityId))
                continue;
            if ((allPremBloom & predBloomBit(s.nameId)) == 0) continue;
            if (!matchesUnaryContraKey(allPremKeys, allPremKeyCount, s.nameId, s.arity, s.negation))
                continue;
            if (mb.phase3IgnoresScope(s.validityId)) {
                hadIgnored = true;
                break;
            }
        }
    };

    if (flatRuleCount == 0 && nonFlatRuleCount == 0) {
        scanIgnoredPremises();
        finalizeWatermarks(0);
        return;
    }

    const auto isKnownNonAnchorRow = [&](int32_t rowIndex) -> bool {
        const IntEncodedExpr& s = mb.intEncodedStatements[rowIndex];
        const StatementFlags* flags = mb.intKnownStatements.find(
            StatementKey{ s.originalId, s.validityId });
        if (flags == nullptr) return false;
        if (flags->local || mb.level == 0) return true;
        const int32_t lvId = mb.intStatementLevelsMap.lookup(
            packStatementKey(s.originalId, s.validityId));
        if (lvId == 0) return false;
        int lvRun[256];
        const int32_t lvN = coldIntRunAt(mb.intStatementLevelsMap, lvId, lvRun, 256);
        for (int32_t k = 0; k < lvN; ++k) {
            if (lvRun[k] >= 1) return true;
        }
        return false;
    };

    // Single linear pass collecting verified known non-anchor premise facts up front.
    struct FactEntry {
        NameId nameId;
        int32_t arity;
        int32_t negation;
        int32_t rowIndex;
    };
    FactEntry* facts = reinterpret_cast<FactEntry*>(gArena.resolve(
        gArena.alloc((stmtCount + 1) * static_cast<int32_t>(sizeof(FactEntry)),
                     static_cast<int32_t>(alignof(FactEntry)))));
    int32_t factCount = 0;
    for (int32_t i = 0; i < stmtCount; ++i) {
        const IntEncodedExpr& s = mb.intEncodedStatements[i];
        if (s.isAnchor != 0 || s.arity <= 0 || (equalityId != 0 && s.nameId == equalityId))
            continue;
        if ((allPremBloom & predBloomBit(s.nameId)) == 0) continue;
        if (!matchesUnaryContraKey(allPremKeys, allPremKeyCount, s.nameId, s.arity, s.negation))
            continue;
        if (mb.phase3IgnoresScope(s.validityId)) {
            hadIgnored = true;
            continue;
        }
        if (isScopeFrozenInBlock(mb, anyFrozen, s.validityId)) continue;
        if (!isKnownNonAnchorRow(i)) continue;
        facts[factCount++] = FactEntry{ s.nameId, s.arity, s.negation, i };
    }

    if (factCount == 0) {
        finalizeWatermarks(0);
        return;
    }

    std::sort(facts, facts + factCount,
        [](const FactEntry& left, const FactEntry& right) {
            if (left.nameId != right.nameId) return left.nameId < right.nameId;
            if (left.arity != right.arity) return left.arity < right.arity;
            if (left.negation != right.negation) return left.negation < right.negation;
            return left.rowIndex < right.rowIndex;
        });

    // Sort flat rules by premise key and prune rules with zero matching facts before cache sync.
    int32_t survivingFlatCount = 0;
    if (flatRuleCount > 0) {
        std::sort(flatRules, flatRules + flatRuleCount,
            [](const FlatRuleInfo& a, const FlatRuleInfo& b) {
                if (a.patNameId != b.patNameId) return a.patNameId < b.patNameId;
                if (a.patArity != b.patArity) return a.patArity < b.patArity;
                if (a.patNegation != b.patNegation) return a.patNegation < b.patNegation;
                return a.cacheIdx < b.cacheIdx;
            });
        int32_t fCursor = 0;
        int32_t rStart = 0;
        while (rStart < flatRuleCount) {
            const NameId gPred = flatRules[rStart].patNameId;
            const int32_t gArity = flatRules[rStart].patArity;
            const int32_t gNeg = flatRules[rStart].patNegation;
            int32_t rEnd = rStart + 1;
            while (rEnd < flatRuleCount
                   && flatRules[rEnd].patNameId == gPred
                   && flatRules[rEnd].patArity == gArity
                   && flatRules[rEnd].patNegation == gNeg) {
                ++rEnd;
            }
            while (fCursor < factCount
                   && (facts[fCursor].nameId != gPred ? facts[fCursor].nameId < gPred
                       : (facts[fCursor].arity != gArity ? facts[fCursor].arity < gArity
                                                         : facts[fCursor].negation < gNeg))) {
                ++fCursor;
            }
            int32_t fEnd = fCursor;
            while (fEnd < factCount
                   && facts[fEnd].nameId == gPred
                   && facts[fEnd].arity == gArity
                   && facts[fEnd].negation == gNeg) {
                ++fEnd;
            }
            if (fCursor < fEnd) {
                for (int32_t ri = rStart; ri < rEnd; ++ri) {
                    FlatRuleInfo info = flatRules[ri];
                    info.fStart = fCursor;
                    info.fEnd = fEnd;
                    flatRules[survivingFlatCount++] = info;
                    activeHeadKeys[activeHeadKeyCount++] =
                        UnaryContraPredKey{ info.nhPred, info.headArity, info.negHeadNegation };
                }
            }
            fCursor = fEnd;
            rStart = rEnd;
        }
    }

    if (survivingFlatCount == 0 && nonFlatRuleCount == 0) {
        finalizeWatermarks(0);
        return;
    }

    if (activeHeadKeyCount > 0) {
        activeHeadKeyCount = dedupUnaryContraKeys(activeHeadKeys, activeHeadKeyCount);
    }

    // Incremental O(delta) cache over mb.intKnownStatements with delta-union key additions
    // closing [I-58] without full rescans when new head keys arrive.
    if (survivingFlatCount > 0) {
        const auto scanKnownRange = [&](int32_t idStart, int32_t idEnd,
                                        const int64_t* keyArr, int32_t keyCount) {
            if (idStart > idEnd || keyCount <= 0) return;
            struct HeadPrefix {
                NameId predId;
                int32_t neg;
                StrSpan pred;
            };
            const ArenaOffset pfxMark = gArena.cursor();
            HeadPrefix* prefixes = reinterpret_cast<HeadPrefix*>(gArena.resolve(
                gArena.alloc((keyCount + 1) * static_cast<int32_t>(sizeof(HeadPrefix)),
                             static_cast<int32_t>(alignof(HeadPrefix)))));
            int32_t prefixCount = 0;
            bool wantPos = false;
            bool wantNeg = false;
            uint8_t firstByteMask[256]{};
            for (int32_t ki = 0; ki < keyCount; ++ki) {
                const int64_t pk = keyArr[ki];
                const NameId predId = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(pk) >> 16));
                const int32_t neg = static_cast<int32_t>(pk & 1);
                bool dup = false;
                for (int32_t pi = 0; pi < prefixCount; ++pi) {
                    if (prefixes[pi].predId == predId && prefixes[pi].neg == neg) { dup = true; break; }
                }
                if (dup) continue;
                const StrSpan predSpan = mb.nameMap.decodeView(predId);
                assert(!predSpan.empty() && "deriveUnaryRuleContrapositions: empty head predicate span");
                prefixes[prefixCount++] = HeadPrefix{ predId, neg, predSpan };
                if (neg != 0) wantNeg = true;
                else wantPos = true;
                firstByteMask[static_cast<uint8_t>(predSpan.ptr[0])] = 1;
            }
            const auto containsKey = [&](int64_t pk) -> bool {
                if (keyCount <= 8) {
                    for (int32_t ki = 0; ki < keyCount; ++ki) {
                        if (keyArr[ki] == pk) return true;
                    }
                    return false;
                }
                int32_t lo = 0;
                int32_t hi = keyCount;
                while (lo < hi) {
                    const int32_t mid = lo + (hi - lo) / 2;
                    if (keyArr[mid] < pk) lo = mid + 1;
                    else hi = mid;
                }
                return lo < keyCount && keyArr[lo] == pk;
            };

            for (int32_t id = idStart; id <= idEnd; ++id) {
                const StatementKey sk = mb.intKnownStatements.decodeKey(id);
                if (lm.unaryContraKnownHeadOrigs.lookup(sk.orig) != 0) continue;
                const StrSpan text = mb.nameMap.decodeView(sk.orig);
                if (text.len < 6 || text.ptr[text.len - 1] != ')' || text.ptr[text.len - 2] != ']')
                    continue;
                const int32_t neg = (text.ptr[0] == '!') ? 1 : 0;
                if (neg != 0 ? !wantNeg : !wantPos) continue;
                if (text.ptr[neg] != '(') continue;
                if (firstByteMask[static_cast<uint8_t>(text.ptr[neg + 1])] == 0) continue;

                NameId pPred = 0;
                for (int32_t pi = 0; pi < prefixCount; ++pi) {
                    const HeadPrefix& pfx = prefixes[pi];
                    if (pfx.neg != neg) continue;
                    const int32_t needLen = neg + 1 + pfx.pred.len + 3;
                    if (text.len < needLen) continue;
                    if (text.ptr[neg + 1 + pfx.pred.len] != '[') continue;
                    if (std::memcmp(text.ptr + neg + 1, pfx.pred.ptr, static_cast<std::size_t>(pfx.pred.len)) == 0) {
                        pPred = pfx.predId;
                        break;
                    }
                }
                if (pPred == 0) continue;

                int32_t pNeg = 0;
                int32_t pArity = 0;
                StrSpan pName;
                StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                if (!SharedFactStore::flatAtom(text, pNeg, pName, pArgs, pArity)) continue;
                assert(pNeg == neg && "deriveUnaryRuleContrapositions: prefix polarity mismatch");
                if (!containsKey(packUnaryContraPredKey(pPred, pArity, pNeg))) continue;

                bool hasU = false;
                for (int32_t a = 0; a < pArity; ++a) {
                    if (startsWithSpan(pArgs[a], "u_", 2)) { hasU = true; break; }
                }
                if (hasU) continue;

                UnaryContraKnownHead entry{};
                entry.nameId = pPred;
                entry.originalId = sk.orig;
                entry.arity = pArity;
                entry.negation = pNeg;
                bool argsOk = true;
                for (int32_t a = 0; a < pArity; ++a) {
                    const NameId aid = mb.nameMap.lookup(pArgs[a]);
                    if (aid == 0) {
                        lm.unaryContraKnownHeadsHasUnmintedArg = true;
                        argsOk = false;
                        break;
                    }
                    entry.argFullId[a] = aid;
                }
                if (!argsOk) continue;

                lm.unaryContraKnownHeadOrigs.mint(sk.orig);
                lm.unaryContraKnownHeads.push_back(entry);
                lm.unaryContraKnownHeadsSorted = false;
            }
            gArena.popTo(pfxMark);
        };

        const uint64_t knownEraseEpoch = mb.intKnownStatements.inner().eraseEpoch();
        const int32_t curNameCount = mb.nameMap.nameCount();
        const bool mustReset = (lm.unaryContraKnownHeadsEraseEpoch != knownEraseEpoch)
            || (knownCount < lm.unaryContraKnownHeadsSynced)
            || (lm.unaryContraKnownHeadsHasUnmintedArg && curNameCount != lm.unaryContraKnownHeadsNameCount);

        bool cacheTouched = false;
        if (mustReset) {
            const ArenaOffset keyMark = gArena.cursor();
            int64_t* newKeys = reinterpret_cast<int64_t*>(gArena.resolve(
                gArena.alloc((activeHeadKeyCount + 1) * static_cast<int32_t>(sizeof(int64_t)),
                             static_cast<int32_t>(alignof(int64_t)))));
            lm.unaryContraKnownHeads.clear();
            lm.unaryContraIndexedHeadKeys.clear();
            lm.unaryContraKnownHeadOrigs.resetToFresh();
            for (int32_t ai = 0; ai < activeHeadKeyCount; ++ai) {
                const int64_t pk = packUnaryContraPredKey(
                    activeHeadKeys[ai].nameId, activeHeadKeys[ai].arity, activeHeadKeys[ai].negation);
                newKeys[ai] = pk;
                lm.unaryContraIndexedHeadKeys.push_back(pk);
            }
            lm.unaryContraKnownHeadsSynced = 0;
            lm.unaryContraKnownHeadsEraseEpoch = knownEraseEpoch;
            lm.unaryContraKnownHeadsNameCount = curNameCount;
            lm.unaryContraKnownHeadsHasUnmintedArg = false;
            lm.unaryContraKnownHeadsSorted = true;
            if (knownCount > 0) {
                scanKnownRange(1, knownCount, newKeys, activeHeadKeyCount);
            }
            gArena.popTo(keyMark);
            cacheTouched = true;
        } else {
            const ArenaOffset keyMark = gArena.cursor();
            const int32_t indexedCountBefore = lm.unaryContraIndexedHeadKeys.size();
            int64_t* missingKeys = reinterpret_cast<int64_t*>(gArena.resolve(
                gArena.alloc((activeHeadKeyCount + 1) * static_cast<int32_t>(sizeof(int64_t)),
                             static_cast<int32_t>(alignof(int64_t)))));
            int32_t missingKeyCount = 0;
            int32_t ii = 0;
            for (int32_t ai = 0; ai < activeHeadKeyCount; ++ai) {
                const int64_t want = packUnaryContraPredKey(
                    activeHeadKeys[ai].nameId, activeHeadKeys[ai].arity, activeHeadKeys[ai].negation);
                while (ii < indexedCountBefore && lm.unaryContraIndexedHeadKeys[ii] < want) ++ii;
                if (ii >= indexedCountBefore || lm.unaryContraIndexedHeadKeys[ii] != want) {
                    missingKeys[missingKeyCount++] = want;
                } else {
                    ++ii;
                }
            }
            if (missingKeyCount > 0) {
                const int32_t unionCap = indexedCountBefore + missingKeyCount;
                int64_t* unionKeys = reinterpret_cast<int64_t*>(gArena.resolve(
                    gArena.alloc((unionCap + 1) * static_cast<int32_t>(sizeof(int64_t)),
                                 static_cast<int32_t>(alignof(int64_t)))));
                int32_t uCount = 0;
                int32_t bi = 0;
                int32_t mi = 0;
                while (bi < indexedCountBefore || mi < missingKeyCount) {
                    if (mi >= missingKeyCount
                        || (bi < indexedCountBefore && lm.unaryContraIndexedHeadKeys[bi] < missingKeys[mi])) {
                        unionKeys[uCount++] = lm.unaryContraIndexedHeadKeys[bi++];
                    } else if (bi >= indexedCountBefore || missingKeys[mi] < lm.unaryContraIndexedHeadKeys[bi]) {
                        unionKeys[uCount++] = missingKeys[mi++];
                    } else {
                        unionKeys[uCount++] = missingKeys[mi++];
                        ++bi;
                    }
                }
                lm.unaryContraIndexedHeadKeys.clear();
                for (int32_t ui = 0; ui < uCount; ++ui) {
                    lm.unaryContraIndexedHeadKeys.push_back(unionKeys[ui]);
                }
                if (lm.unaryContraKnownHeadsSynced > 0) {
                    scanKnownRange(1, lm.unaryContraKnownHeadsSynced, missingKeys, missingKeyCount);
                }
                cacheTouched = true;
            }
            if (lm.unaryContraKnownHeadsSynced < knownCount) {
                const int32_t allIdxCount = lm.unaryContraIndexedHeadKeys.size();
                int64_t* allIdxKeys = reinterpret_cast<int64_t*>(gArena.resolve(
                    gArena.alloc((allIdxCount + 1) * static_cast<int32_t>(sizeof(int64_t)),
                                 static_cast<int32_t>(alignof(int64_t)))));
                for (int32_t ki = 0; ki < allIdxCount; ++ki) {
                    allIdxKeys[ki] = lm.unaryContraIndexedHeadKeys[ki];
                }
                scanKnownRange(lm.unaryContraKnownHeadsSynced + 1, knownCount, allIdxKeys, allIdxCount);
                cacheTouched = true;
            }
            gArena.popTo(keyMark);
        }

        if (cacheTouched) {
            lm.unaryContraKnownHeadsSynced = knownCount;
            lm.unaryContraKnownHeadsEraseEpoch = knownEraseEpoch;
            lm.unaryContraKnownHeadsNameCount = curNameCount;
            lm.unaryContraRawDirty = true;
        }

        if (!lm.unaryContraKnownHeadsSorted) {
            const int32_t khCount = lm.unaryContraKnownHeads.size();
            if (khCount > 1) {
                const ArenaOffset sortMark = gArena.cursor();
                UnaryContraKnownHead* tmp = reinterpret_cast<UnaryContraKnownHead*>(gArena.resolve(
                    gArena.alloc(khCount * static_cast<int32_t>(sizeof(UnaryContraKnownHead)),
                                 static_cast<int32_t>(alignof(UnaryContraKnownHead)))));
                for (int32_t i = 0; i < khCount; ++i) tmp[i] = lm.unaryContraKnownHeads[i];
                std::sort(tmp, tmp + khCount, compareKnownHead);
                for (int32_t i = 1; i < khCount; ++i) {
                    assert(tmp[i - 1].originalId != tmp[i].originalId
                        && "deriveUnaryRuleContrapositions: duplicate originalId in unaryContraKnownHeads");
                }
                for (int32_t i = 0; i < khCount; ++i) lm.unaryContraKnownHeads.setAt(i, tmp[i]);
                gArena.popTo(sortMark);
                lm.unaryContraRawDirty = true;
            }
            lm.unaryContraKnownHeadsSorted = true;
        }
    }

    int32_t candCount = 0;
    {
        struct UnaryContraCandidate {
            int32_t negPremKeyId;
            NameId resultScope;
            int32_t ruleIndex;
            int32_t origImplId;
            NameId ruleScope;
            NameId negHeadOrigId;
            NameId negHeadScope;
        };

        DirtyState candDirty = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> negPremTexts(&gArena, &candDirty);
        PagedVector<UnaryContraCandidate> candidates(&gArena, &candDirty);

        const auto tryEmitMatch = [&](const UnaryContraCachedRule& cr, const IntEncodedExpr& F,
                                      int32_t diffPos, const NameId* boundVal,
                                      NameId negHeadId, NameId preScope1 = 0) {
            const NameId scope1 = (preScope1 != 0)
                ? preScope1 : deeperComparableScopeId(mb.nameMap, F.validityId, cr.validityId);
            if (scope1 == 0) return;

            NameId negHeadScope = 0;
            int32_t negHeadScopeLen = INT32_MAX;
            for (int32_t a = 0, ancN = mb.nameMap.ancLen(scope1); a < ancN; ++a) {
                const NameId anc = mb.nameMap.ancAt(scope1, a);
                if (mb.intKnownStatements.find(StatementKey{ negHeadId, anc }) != nullptr) {
                    const int32_t len = mb.nameMap.decodeView(anc).len;
                    if (len < negHeadScopeLen) {
                        negHeadScopeLen = len;
                        negHeadScope = anc;
                    }
                }
            }
            if (negHeadScope == 0) return;

            const NameId resultScope = deeperComparableScopeId(mb.nameMap, cr.validityId, negHeadScope);
            if (resultScope == 0) return;
            if (mb.phase3IgnoresScope(resultScope)) {
                hadIgnored = true;
                return;
            }
            if (isScopeFrozenInBlock(mb, anyFrozen, resultScope)) return;

            ScratchScope matchScope(strings);
            const StrSpan origRule = mb.ruleInterner.decodeView(cr.origImplId);
            const StrSpan premiseU(origRule.ptr + cr.premOff, cr.premLen);
            const StrSpan diffFactArg = mb.nameMap.decodeView(F.argFullId[diffPos]);
            const StrSpan diffRuleArg(origRule.ptr + cr.argOff[diffPos], cr.argLen[diffPos]);
            const auto ineqKnown = [&](const StrSpan& lhs, const StrSpan& rhs) -> bool {
                const int32_t ineqLen = 4 + lhs.len + 1 + rhs.len + 2;
                char* buf = strings.allocBytes(ineqLen);
                int32_t at = 0;
                buf[at++] = '!';
                buf[at++] = '(';
                buf[at++] = '=';
                buf[at++] = '[';
                std::memcpy(buf + at, lhs.ptr, static_cast<std::size_t>(lhs.len));
                at += lhs.len;
                buf[at++] = ',';
                std::memcpy(buf + at, rhs.ptr, static_cast<std::size_t>(rhs.len));
                at += rhs.len;
                buf[at++] = ']';
                buf[at++] = ')';
                assert(at == ineqLen);
                const NameId ineqId = mb.nameMap.lookup(StrSpan(buf, ineqLen));
                return ineqId != 0 && gl::StatementKnowledge::ancestorKnown(mb, ineqId, scope1, true);
            };
            if (ineqKnown(diffFactArg, diffRuleArg) || ineqKnown(diffRuleArg, diffFactArg))
                return;

            StrReplacement substPairs[ExecutionParameters::MAX_ARITY];
            for (int32_t b = 0; b < cr.boundCount; ++b) {
                assert(boundVal[b] != 0 && "deriveUnaryRuleContrapositions: unbound rule variable");
                substPairs[b] = StrReplacement{
                    StrSpan(origRule.ptr + cr.boundOff[b], cr.boundLen[b]),
                    mb.nameMap.decodeView(boundVal[b])
                };
            }
            const StrSpan negPremU = gl::DefinitionExpansion::negateScratch(strings, premiseU);
            const ScratchString negPremSubst =
                replaceKeysScratch(strings, negPremU, substPairs, cr.boundCount);
            const ScratchString negPremClean =
                gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(negPremSubst));
            const NameId negPremId = mb.nameMap.lookup(StrSpan(negPremClean));
            if (negPremId != 0 && gl::StatementKnowledge::ancestorKnown(mb, negPremId, resultScope, true))
                return;

            const int32_t keyId = negPremTexts.mint(StrSpan(negPremClean));
            candidates.push_back(UnaryContraCandidate{
                keyId, resultScope, cr.ruleIndex, cr.origImplId, cr.validityId, negHeadId, negHeadScope
            });
        };

        // Streaming adaptive per-group join over sorted flat rules and known heads (zero probe sort).
        if (survivingFlatCount > 0 && lm.unaryContraKnownHeads.size() > 0) {
            struct HeadDrivenRule {
                int32_t flatRuleIdx;
                int32_t hStart;
                int32_t hEnd;
            };
            HeadDrivenRule* headDriven = reinterpret_cast<HeadDrivenRule*>(gArena.resolve(
                gArena.alloc((survivingFlatCount + 1) * static_cast<int32_t>(sizeof(HeadDrivenRule)),
                             static_cast<int32_t>(alignof(HeadDrivenRule)))));
            const auto matchKnownHeadForRule = [&](const FlatRuleInfo& info,
                                                   const UnaryContraCachedRule& cr,
                                                   const UnaryContraKnownHead& nh,
                                                   NameId* boundVal,
                                                   NameId* targetArgs) -> bool {
                for (int32_t k = info.fixedHeadPrefix; k < cr.headArity; ++k) {
                    const int8_t slot = cr.headArgSlot[k];
                    if (slot < 0) {
                        if (nh.argFullId[k] != info.headFixedId[k]) return false;
                    } else if (boundVal[slot] == 0) {
                        boundVal[slot] = nh.argFullId[k];
                    } else if (boundVal[slot] != nh.argFullId[k]) {
                        return false;
                    }
                }
                for (int32_t b = 0; b < cr.boundCount; ++b) {
                    assert(boundVal[b] != 0
                        && "deriveUnaryRuleContrapositions: matched NH left bound variable unset");
                }
                for (int32_t k = 0; k < cr.patArity; ++k) {
                    targetArgs[k] = (cr.argSlot[k] < 0) ? info.premFixedId[k] : boundVal[cr.argSlot[k]];
                }
                return true;
            };

            int32_t rgStart = 0;
            while (rgStart < survivingFlatCount) {
                const NameId gPred = flatRules[rgStart].patNameId;
                const int32_t gArity = flatRules[rgStart].patArity;
                const int32_t gNeg = flatRules[rgStart].patNegation;
                const int32_t fStart = flatRules[rgStart].fStart;
                const int32_t fEnd = flatRules[rgStart].fEnd;
                const int32_t groupFactN = fEnd - fStart;
                assert(groupFactN > 0 && "deriveUnaryRuleContrapositions: pruned rule group has zero facts");
                int32_t rgEnd = rgStart + 1;
                while (rgEnd < survivingFlatCount
                       && flatRules[rgEnd].patNameId == gPred
                       && flatRules[rgEnd].patArity == gArity
                       && flatRules[rgEnd].patNegation == gNeg) {
                    ++rgEnd;
                }

                int32_t headDrivenCount = 0;
                uint64_t neededDiffSlots = 0;
                int64_t totalHeadSliceN = 0;

                for (int32_t fi = rgStart; fi < rgEnd; ++fi) {
                    const FlatRuleInfo& info = flatRules[fi];
                    const UnaryContraCachedRule& cr = lm.unaryContraRules[info.cacheIdx];
                    int32_t hStart = 0;
                    int32_t hEnd = 0;
                    narrowKnownHeadRange(lm.unaryContraKnownHeads, info.nhPred, cr.headArity,
                                         cr.negHeadNegation, info.headFixedId,
                                         info.fixedHeadPrefix, hStart, hEnd);
                    const int32_t headSliceN = hEnd - hStart;
                    if (headSliceN == 0) continue;

                    if (groupFactN <= headSliceN) {
                        // Strategy P: premise-driven integer binary search inside [hStart, hEnd).
                        for (int32_t fIdx = fStart; fIdx < fEnd; ++fIdx) {
                            const IntEncodedExpr& F = mb.intEncodedStatements[facts[fIdx].rowIndex];
                            const NameId scope1 = deeperComparableScopeId(mb.nameMap, F.validityId, cr.validityId);
                            if (scope1 == 0) continue;

                            NameId boundVal[ExecutionParameters::MAX_ARITY]{};
                            int32_t diffPos = -1;
                            bool matchOk = true;
                            for (int32_t k = 0; k < gArity; ++k) {
                                const int8_t slotIdx = cr.argSlot[k];
                                if (slotIdx < 0) {
                                    if (F.argFullId[k] != info.premFixedId[k]) {
                                        if (diffPos >= 0) {
                                            matchOk = false;
                                            break;
                                        }
                                        diffPos = k;
                                    }
                                } else if (boundVal[slotIdx] == 0) {
                                    boundVal[slotIdx] = F.argFullId[k];
                                } else if (boundVal[slotIdx] != F.argFullId[k]) {
                                    matchOk = false;
                                    break;
                                }
                            }
                            if (!matchOk || diffPos < 0) continue;
                            for (int32_t b = 0; b < cr.boundCount; ++b) {
                                assert(boundVal[b] != 0
                                    && "deriveUnaryRuleContrapositions: premise left bound variable unset");
                            }

                            NameId wantHeadArgs[ExecutionParameters::MAX_ARITY]{};
                            for (int32_t k = info.fixedHeadPrefix; k < cr.headArity; ++k) {
                                const int8_t slot = cr.headArgSlot[k];
                                wantHeadArgs[k] = (slot < 0) ? info.headFixedId[k] : boundVal[slot];
                            }

                            int32_t lo = hStart;
                            int32_t hi = hEnd;
                            while (lo < hi) {
                                const int32_t mid = lo + (hi - lo) / 2;
                                const UnaryContraKnownHead& nh = lm.unaryContraKnownHeads[mid];
                                int cmp = 0;
                                for (int32_t k = info.fixedHeadPrefix; k < cr.headArity; ++k) {
                                    if (nh.argFullId[k] != wantHeadArgs[k]) {
                                        cmp = nh.argFullId[k] < wantHeadArgs[k] ? -1 : 1;
                                        break;
                                    }
                                }
                                if (cmp < 0) lo = mid + 1;
                                else hi = mid;
                            }
                            if (lo < hEnd) {
                                const UnaryContraKnownHead& nh = lm.unaryContraKnownHeads[lo];
                                bool exact = true;
                                for (int32_t k = info.fixedHeadPrefix; k < cr.headArity; ++k) {
                                    if (nh.argFullId[k] != wantHeadArgs[k]) {
                                        exact = false;
                                        break;
                                    }
                                }
                                if (exact) {
                                    tryEmitMatch(cr, F, diffPos, boundVal, nh.originalId, scope1);
                                }
                            }
                        }
                    } else {
                        headDriven[headDrivenCount++] = HeadDrivenRule{ fi, hStart, hEnd };
                        neededDiffSlots |= info.diffMask;
                        totalHeadSliceN += headSliceN;
                    }
                }

                if (headDrivenCount > 0) {
                    if (totalHeadSliceN * static_cast<int64_t>(groupFactN) <= 64) {
                        for (int32_t hri = 0; hri < headDrivenCount; ++hri) {
                            const HeadDrivenRule hr = headDriven[hri];
                            const FlatRuleInfo& info = flatRules[hr.flatRuleIdx];
                            const UnaryContraCachedRule& cr = lm.unaryContraRules[info.cacheIdx];
                            for (int32_t ni = hr.hStart; ni < hr.hEnd; ++ni) {
                                const UnaryContraKnownHead& nh = lm.unaryContraKnownHeads[ni];
                                NameId boundVal[ExecutionParameters::MAX_ARITY]{};
                                NameId targetArgs[ExecutionParameters::MAX_ARITY]{};
                                if (!matchKnownHeadForRule(info, cr, nh, boundVal, targetArgs)) continue;
                                for (int32_t fIdx = fStart; fIdx < fEnd; ++fIdx) {
                                    const IntEncodedExpr& F = mb.intEncodedStatements[facts[fIdx].rowIndex];
                                    int32_t diffPos = -1;
                                    bool matchOk = true;
                                    for (int32_t k = 0; k < gArity; ++k) {
                                        if (F.argFullId[k] != targetArgs[k]) {
                                            if ((info.diffMask & (uint64_t{ 1 } << k)) == 0 || diffPos >= 0) {
                                                matchOk = false;
                                                break;
                                            }
                                            diffPos = k;
                                        }
                                    }
                                    if (matchOk && diffPos >= 0) {
                                        tryEmitMatch(cr, F, diffPos, boundVal, nh.originalId);
                                    }
                                }
                            }
                        }
                    } else {
                        // negPremTexts/candidates live on LbArena's page tier; heads/next use the byte tier.
                        const ArenaOffset hashMark = gArena.cursor();
                        int32_t cap = 16;
                        while (cap < groupFactN * 2) cap <<= 1;
                        int32_t* heads = reinterpret_cast<int32_t*>(gArena.resolve(
                            gArena.alloc(cap * static_cast<int32_t>(sizeof(int32_t)),
                                         static_cast<int32_t>(alignof(int32_t)))));
                        int32_t* next = reinterpret_cast<int32_t*>(gArena.resolve(
                            gArena.alloc(groupFactN * static_cast<int32_t>(sizeof(int32_t)),
                                         static_cast<int32_t>(alignof(int32_t)))));
                        const uint64_t mask = static_cast<uint64_t>(cap - 1);

                        for (int32_t diffSlot = 0; diffSlot < gArity; ++diffSlot) {
                            const uint64_t slotBit = uint64_t{ 1 } << diffSlot;
                            if ((neededDiffSlots & slotBit) == 0) continue;
                            std::memset(heads, 0xff, static_cast<std::size_t>(cap) * sizeof(int32_t));
                            for (int32_t bi = 0; bi < groupFactN; ++bi) {
                                const IntEncodedExpr& brow = mb.intEncodedStatements[facts[fStart + bi].rowIndex];
                                const int32_t bucket =
                                    static_cast<int32_t>(hashMaskedArgIds(brow.argFullId, gArity, diffSlot) & mask);
                                next[bi] = heads[bucket];
                                heads[bucket] = bi;
                            }
                            for (int32_t hri = 0; hri < headDrivenCount; ++hri) {
                                const HeadDrivenRule hr = headDriven[hri];
                                const FlatRuleInfo& info = flatRules[hr.flatRuleIdx];
                                if ((info.diffMask & slotBit) == 0) continue;
                                const UnaryContraCachedRule& cr = lm.unaryContraRules[info.cacheIdx];
                                for (int32_t ni = hr.hStart; ni < hr.hEnd; ++ni) {
                                    const UnaryContraKnownHead& nh = lm.unaryContraKnownHeads[ni];
                                    NameId boundVal[ExecutionParameters::MAX_ARITY]{};
                                    NameId targetArgs[ExecutionParameters::MAX_ARITY]{};
                                    if (!matchKnownHeadForRule(info, cr, nh, boundVal, targetArgs)) continue;
                                    const int32_t bucket =
                                        static_cast<int32_t>(hashMaskedArgIds(targetArgs, gArity, diffSlot) & mask);
                                    for (int32_t bi = heads[bucket]; bi >= 0; bi = next[bi]) {
                                        const IntEncodedExpr& F = mb.intEncodedStatements[facts[fStart + bi].rowIndex];
                                        if (F.argFullId[diffSlot] == targetArgs[diffSlot]) continue;
                                        bool prefixMatch = true;
                                        for (int32_t k = 0; k < gArity; ++k) {
                                            if (k != diffSlot && F.argFullId[k] != targetArgs[k]) {
                                                prefixMatch = false;
                                                break;
                                            }
                                        }
                                        if (prefixMatch) {
                                            tryEmitMatch(cr, F, diffSlot, boundVal, nh.originalId);
                                        }
                                    }
                                }
                            }
                        }
                        gArena.popTo(hashMark);
                    }
                }
                rgStart = rgEnd;
            }
        }

        // Generic premise-driven fallback for compound (non-flat) heads.
        for (int32_t ni = 0; ni < nonFlatRuleCount; ++ni) {
            const UnaryContraCachedRule cr = lm.unaryContraRules[nonFlatRuleIdx[ni]];
            const auto lowerBound = std::lower_bound(facts, facts + factCount, cr,
                [](const FactEntry& f, const UnaryContraCachedRule& c) {
                    if (f.nameId != c.patNameId) return f.nameId < c.patNameId;
                    if (f.arity != c.patArity) return f.arity < c.patArity;
                    return f.negation < c.patNegation;
                });
            if (lowerBound == facts + factCount
                || lowerBound->nameId != cr.patNameId
                || lowerBound->arity != cr.patArity
                || lowerBound->negation != cr.patNegation) {
                continue;
            }
            const int32_t fStart = static_cast<int32_t>(lowerBound - facts);
            int32_t fEnd = fStart + 1;
            while (fEnd < factCount
                   && facts[fEnd].nameId == cr.patNameId
                   && facts[fEnd].arity == cr.patArity
                   && facts[fEnd].negation == cr.patNegation) {
                ++fEnd;
            }

            ScratchScope ruleStrScope(strings);
            const StrSpan origRule = mb.ruleInterner.decodeView(cr.origImplId);
            const StrSpan headU(origRule.ptr + cr.headOff, cr.headLen);
            const StrSpan negHeadU = gl::DefinitionExpansion::negateScratch(strings, headU);

            for (int32_t fi = fStart; fi < fEnd; ++fi) {
                const IntEncodedExpr& F = mb.intEncodedStatements[facts[fi].rowIndex];
                const NameId scope1 = deeperComparableScopeId(mb.nameMap, F.validityId, cr.validityId);
                if (scope1 == 0) continue;

                NameId boundVal[ExecutionParameters::MAX_ARITY]{};
                int32_t diffPos = -1;
                bool matchOk = true;
                for (int32_t k = 0; k < cr.patArity; ++k) {
                    const int8_t slotIdx = cr.argSlot[k];
                    if (slotIdx < 0) {
                        const StrSpan fixedSpan(origRule.ptr + cr.argOff[k], cr.argLen[k]);
                        if (!equalSpans(mb.nameMap.decodeView(F.argFullId[k]), fixedSpan)) {
                            if (diffPos >= 0) {
                                matchOk = false;
                                break;
                            }
                            diffPos = k;
                        }
                    } else {
                        if (boundVal[slotIdx] == 0) boundVal[slotIdx] = F.argFullId[k];
                        else if (boundVal[slotIdx] != F.argFullId[k]) {
                            matchOk = false;
                            break;
                        }
                    }
                }
                if (!matchOk || diffPos < 0) continue;
                bool allBound = true;
                for (int32_t b = 0; b < cr.boundCount; ++b) {
                    if (boundVal[b] == 0) {
                        allBound = false;
                        break;
                    }
                }
                if (!allBound) continue;

                ScratchScope headScope(strings);
                StrReplacement substPairs[ExecutionParameters::MAX_ARITY];
                for (int32_t b = 0; b < cr.boundCount; ++b) {
                    substPairs[b] = StrReplacement{
                        StrSpan(origRule.ptr + cr.boundOff[b], cr.boundLen[b]),
                        mb.nameMap.decodeView(boundVal[b])
                    };
                }
                const ScratchString negHeadSubst =
                    replaceKeysScratch(strings, negHeadU, substPairs, cr.boundCount);
                const ScratchString negHeadClean =
                    gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(negHeadSubst));
                const NameId negHeadId = mb.nameMap.lookup(StrSpan(negHeadClean));
                if (negHeadId == 0) continue;

                tryEmitMatch(cr, F, diffPos, boundVal, negHeadId, scope1);
            }
        }

        candCount = candidates.size();
        if (candCount > 0) {
            int32_t* order = reinterpret_cast<int32_t*>(gArena.resolve(
                gArena.alloc(candCount * static_cast<int32_t>(sizeof(int32_t)),
                             static_cast<int32_t>(alignof(int32_t)))));
            for (int32_t i = 0; i < candCount; ++i) order[i] = i;

            std::sort(order, order + candCount, [&](int32_t li, int32_t ri) {
                const UnaryContraCandidate& L = candidates[li];
                const UnaryContraCandidate& R = candidates[ri];
                if (L.negPremKeyId != R.negPremKeyId) {
                    const int c = compareSpans(negPremTexts.keyAt(L.negPremKeyId),
                                               negPremTexts.keyAt(R.negPremKeyId));
                    if (c != 0) return c < 0;
                }
                if (int c = compareNameIdsDecoded(mb.nameMap, L.resultScope, R.resultScope)) return c < 0;
                if (L.origImplId != R.origImplId) {
                    const int c = compareSpans(mb.ruleInterner.decodeView(L.origImplId),
                                               mb.ruleInterner.decodeView(R.origImplId));
                    if (c != 0) return c < 0;
                }
                if (int c = compareNameIdsDecoded(mb.nameMap, L.ruleScope, R.ruleScope)) return c < 0;
                if (int c = compareNameIdsDecoded(mb.nameMap, L.negHeadOrigId, R.negHeadOrigId)) return c < 0;
                return compareNameIdsDecoded(mb.nameMap, L.negHeadScope, R.negHeadScope) < 0;
            });

            int32_t prevPremKeyId = 0;
            NameId prevResultScope = 0;
            const int historyCap = parameters.compressor_mode
                ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr;
            const auto copyName = [&](NameId id) {
                const StrSpan view = mb.nameMap.decodeView(id);
                return ScratchString::copyFrom(strings, view.ptr, view.len);
            };

            for (int32_t i = 0; i < candCount; ++i) {
                const UnaryContraCandidate& c = candidates[order[i]];
                if (c.negPremKeyId == prevPremKeyId && c.resultScope == prevResultScope)
                    continue;
                prevPremKeyId = c.negPremKeyId;
                prevResultScope = c.resultScope;

                const JoinRuleRecord& rec = mb.joinRules.rules[c.ruleIndex];
                int levels[256];
                int32_t levelCount = 0;
                {
                    ScratchScope blobScope(strings);
                    char* bBuf = strings.allocBytes(rec.dataLength);
                    mb.joinRules.copyData(rec, bBuf);
                    const LmvBlobView lmv(bBuf, rec.dataLength);
                    for (int32_t li = 0, lc = lmv.levelCount(); li < lc; ++li) {
                        const int lv = lmv.levelAt(li);
                        if (lv >= 0) levelCount = insertLevelSorted(levels, levelCount, lv, 256);
                    }
                }
                appendPositiveStatementLevels(mb, c.negHeadOrigId, c.negHeadScope, levels, levelCount, 256);
                finalizeNonDerivedLevels(levels, levelCount);

                ScratchScope emitScope(strings);
                const StrSpan negPremSpan = negPremTexts.keyAt(c.negPremKeyId);
                const ScratchString resScopeCopy = copyName(c.resultScope);

                if (parameters.trackHistory) {
                    const StrSpan origView = mb.ruleInterner.decodeView(c.origImplId);
                    StrSpan premiseU;
                    StrSpan headU;
                    int32_t premN = 0;
                    ce::disintegrateImplicationSpans(origView, headU,
                        [&](StrSpan p, const StrSpan*, int32_t) {
                            if (premN == 0) premiseU = p;
                            ++premN;
                        });
                    assert(premN == 1);
                    const ScratchString origCopy = ScratchString::copyFrom(strings, origView.ptr, origView.len);
                    const StrSpan negHeadRuleU = gl::DefinitionExpansion::negateScratch(strings, headU);
                    const StrSpan negPremRuleU = gl::DefinitionExpansion::negateScratch(strings, premiseU);
                    const ScratchString contraRule =
                        gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                            strings, &negHeadRuleU, 1, negPremRuleU);
                    const ScratchString ruleScopeCopy = copyName(c.ruleScope);
                    const ScratchString negHeadCopy = copyName(c.negHeadOrigId);
                    const ScratchString negHeadScopeCopy = copyName(c.negHeadScope);

                    const OriginDep contraDeps[1] = {
                        { StrSpan(origCopy), StrSpan(ruleScopeCopy) }
                    };
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner,
                        StrSpan(contraRule), StrSpan(ruleScopeCopy),
                        OriginTag::contraposition, contraDeps, 1, historyCap);
                    mb.addMailOutOrigin(StrSpan(contraRule), StrSpan(ruleScopeCopy),
                        OriginTag::contraposition, contraDeps, 1, historyCap);

                    const OriginDep impDeps[2] = {
                        { StrSpan(contraRule), StrSpan(ruleScopeCopy) },
                        { StrSpan(negHeadCopy), StrSpan(negHeadScopeCopy) }
                    };
                    addInternalMailOrigin(output, mb.originInterner, negPremSpan,
                        StrSpan(resScopeCopy), OriginTag::implication,
                        impDeps, 2, historyCap);
                }
                insertInternalStatement(output, mb.nameMap, negPremSpan,
                    StrSpan(resScopeCopy), levels, levelCount);
                mb.mutatedThisBurst = true;
            }
        }
    }

    finalizeWatermarks(candCount);
}
}
