/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "admission_policy.hpp"
#include "canonical_template_matcher.hpp"
#include "canonicalizer.hpp"
#include "equivalence_queries.hpp"
#include "scope_syntax.hpp"
#include "statement_knowledge.hpp"
#include "theorem_store.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>

namespace gl {

/// @brief Resolve an argument token to its canonical representative name at @p scope.
/// @details Initializes @p scope's canonical class view (`Canonicalizer::initializeCanonicalScope`,
///          asserting the view bucket exists). When the view contains equivalence classes, returns
///          the representative from `CanonicalTemplateMatcher::canonicalArgumentAtScope`; otherwise
///          returns @p argument unchanged.
/// @param mb                 Owning logical block.
/// @param canonicalizer      Canonicalizer building @p scope's class view when missing.
/// @param canonicalTemplates Template matcher supplying the class representative.
/// @param argument           Bare argument token span.
/// @param scope              Non-zero validity scope id.
/// @return Representative name span (aliasing the block's name map) or @p argument itself.
/// @invariant Mints nothing into `mb.nameMap`; zero heap allocation; asserts `scope != 0` and an
///            initialized class-view bucket.
/// @see phase3ArgsEquivalent, IntegrationProcessor::prepareWitnessedAtomicExistences.
StrSpan phase3CanonicalArgument(Memory& mb, Canonicalizer& canonicalizer,
    CanonicalTemplateMatcher& canonicalTemplates, StrSpan argument, NameId scope);

/// @brief Compact byte slice indexing into a temporary `PagedVector<char>` scratch buffer.
struct PagedCharSlice {
    int32_t off;
    int32_t len;
};

/// @brief Active cumulative theorem-store segment visible to a block.
struct Phase3StoreView {
    const Memory* storeBlock;
    int32_t storeEnd;
};

/// @brief Reference to one rule chain in either a block's own store or its theorem store.
struct Phase3ChainRef {
    bool fromStore;
    int32_t chainId;
};

/// @brief Owner-scope filter applied when checking local rule-chain visibility.
enum class Phase3OwnerFilter : uint8_t {
    ActiveNonHypo = 0,
    NotPhase3Ignored = 1,
    MainOnly = 2
};

/// @brief Deterministic ordering mode for collected open compound goals.
enum class Phase3GoalSortMode : uint8_t {
    ScopePredGoal = 0,
    ScopeGoal = 1,
    GoalScope = 2
};

/// @brief Open flat goal record backed by slices in a caller-owned `PagedVector<char>`.
struct Phase3OpenGoal {
    NameId scopeId;
    int32_t arity;
    PagedCharSlice scopeSlice;
    PagedCharSlice predSlice;
    PagedCharSlice goalSlice;
};

/// @brief Known positive `main`-scope anchor atom stored as block `NameId`s.
struct Phase3MainAnchorIds {
    NameId predId;
    int32_t arity;
    NameId args[ExecutionParameters::MAX_ARITY];
};

/// @brief Queued variable-copy equality candidate `(scope, baseName)` backed by paged slices.
struct Phase3VarCopyCandidate {
    NameId scopeId;
    PagedCharSlice scopeSlice;
    PagedCharSlice baseSlice;
};

/// @brief Head pointer and element count for one singly linked scratch posting list.
struct Phase3PostingHead {
    int32_t head;
    int32_t count;
};

/// @brief Node in a singly linked per-argument scratch posting list.
struct Phase3PostingNode {
    int32_t rowIdx;
    int32_t next;
};

/// @brief Queued two-input operator demand `(scope, core, d0, d1, op)` for Phase-D filing.
struct Phase3TwoInputOpCandidate {
    PagedCharSlice scope;
    PagedCharSlice core;
    PagedCharSlice d0;
    PagedCharSlice d1;
    PagedCharSlice op;
    NameId scopeId;
    int32_t in0;
    int32_t in1;
    int32_t opIdx;
    bool isComm;
};

/// @brief Queued single-marked-slot two-input operator demand for Phase-D filing.
struct Phase3TwoInputSlotCandidate {
    PagedCharSlice scope;
    PagedCharSlice core;
    NameId scopeId;
    int32_t markedSlot;
    int32_t in0;
    int32_t in1;
    int32_t outIdx;
    int32_t opIdx;
    bool isComm;
    PagedCharSlice args[4];
};

/// @brief Fixed-capacity integer term-binding stack supporting fast rollback.
struct Phase3IntBindState {
    static constexpr int32_t kCap = 64;
    int32_t boundTerm[kCap]{};
    int16_t bindStack[kCap]{};
    int32_t bindTop = 0;

    /// @brief Resolve a compiled argument slot (variable index or fixed term id).
    /// @details Returns @p fixedTermId when @p varSlot is negative, or the current binding
    ///          (possibly `0` when unbound) for variable slot @p varSlot.
    /// @param varSlot     Variable slot index (`< 0` for fixed constants).
    /// @param fixedTermId Pre-interned term id used when @p varSlot `< 0`.
    /// @return Resolved canonical term id, or `0` if @p varSlot is unbound.
    /// @invariant Pure read; asserts @p varSlot `< kCap`.
    int32_t resolveArg(int16_t varSlot, int32_t fixedTermId) const {
        assert(varSlot < kCap && "Phase3IntBindState::resolveArg: varSlot out of range");
        return (varSlot < 0) ? fixedTermId : boundTerm[varSlot];
    }

    /// @brief Match or bind one compiled argument slot against a ground term id.
    /// @details Checks equality when @p varSlot is fixed or already bound; otherwise records
    ///          the binding onto `bindStack` for later rollback via @ref unbindTo.
    /// @param varSlot     Variable slot index (`< 0` for fixed constants).
    /// @param fixedTermId Pre-interned term id used when @p varSlot `< 0`.
    /// @param groundTid   Ground canonical term id to unify with.
    /// @return `true` iff unification succeeded.
    /// @invariant Asserts stack capacity `kCap`.
    bool bindVarOrFixed(int16_t varSlot, int32_t fixedTermId, int32_t groundTid) {
        assert(varSlot < kCap && "Phase3IntBindState::bindVarOrFixed: varSlot out of range");
        if (varSlot < 0) return fixedTermId == groundTid;
        if (boundTerm[varSlot] != 0) return boundTerm[varSlot] == groundTid;
        assert(bindTop < kCap && "Phase3IntBindState::bindVarOrFixed: bind stack overflow");
        boundTerm[varSlot] = groundTid;
        bindStack[bindTop++] = varSlot;
        return true;
    }

    /// @brief Undo all bindings pushed after @p savedTop.
    /// @details Pops `bindStack` down to @p savedTop, clearing each popped variable slot to `0`.
    /// @param savedTop Previously saved `bindTop` value (`0 <= savedTop <= bindTop`).
    /// @return Nothing.
    /// @invariant Asserts `0 <= savedTop <= bindTop`.
    void unbindTo(int32_t savedTop) {
        assert(savedTop >= 0 && savedTop <= bindTop
            && "Phase3IntBindState::unbindTo: invalid savedTop");
        while (bindTop > savedTop) {
            boundTerm[bindStack[--bindTop]] = 0;
        }
    }
};

/// @brief Maximum anchor-premise depth supported by @ref phase3MatchMainAnchors.
inline constexpr int32_t kPhase3MaxAnchorDepth = 64;

/// @brief Append @p s bytes into paged character buffer @p buf and return its `PagedCharSlice`.
/// @details Appends bytes sequentially without heap allocation.
/// @param buf Target paged character buffer on worker scratch.
/// @param s   Source byte span to copy.
/// @return Offset and length slice inside @p buf.
/// @invariant Zero heap allocation.
inline PagedCharSlice phase3AppendSlice(PagedVector<char>& buf, StrSpan s) {
    const int32_t off = buf.size();
    for (int32_t i = 0; i < s.len; ++i) buf.push_back(s.ptr[i]);
    return PagedCharSlice{ off, s.len };
}

/// @brief Compare two `PagedCharSlice` spans in unsigned byte lexicographical order.
/// @details Compares byte by byte up to the shorter length, then compares lengths.
/// @param buf Owning paged character buffer.
/// @param a   First slice.
/// @param b   Second slice.
/// @return `-1`, `0`, or `1` (`a < b`, `a == b`, `a > b`).
/// @invariant Pure read; allocates nothing.
inline int phase3CompareSlices(const PagedVector<char>& buf, PagedCharSlice a, PagedCharSlice b) {
    const int32_t minLen = a.len < b.len ? a.len : b.len;
    for (int32_t i = 0; i < minLen; ++i) {
        const unsigned char ca = static_cast<unsigned char>(buf[a.off + i]);
        const unsigned char cb = static_cast<unsigned char>(buf[b.off + i]);
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    if (a.len != b.len) return a.len < b.len ? -1 : 1;
    return 0;
}

/// @brief Compare a `PagedCharSlice` in @p buf against a `StrSpan` for exact byte equality.
/// @details Checks equal length first, then compares byte contents directly.
/// @param buf Backing paged character buffer.
/// @param sl  Slice inside @p buf.
/// @param sp  Target byte span.
/// @return `true` iff both byte sequences have identical length and contents.
/// @invariant Pure read; allocates nothing.
inline bool phase3SliceEqualsSpan(const PagedVector<char>& buf, PagedCharSlice sl, StrSpan sp) {
    if (sl.len != sp.len) return false;
    for (int32_t k = 0; k < sl.len; ++k) {
        if (buf[sl.off + k] != sp.ptr[k]) return false;
    }
    return true;
}

/// @brief Return whether any slice in @p slices equals @p needle byte for byte.
/// @details Linear scan over @p slices calling @ref phase3SliceEqualsSpan.
/// @param buf    Backing paged character buffer.
/// @param slices Slice list inside @p buf.
/// @param needle Target byte span to search for.
/// @return `true` iff an equal slice exists in @p slices.
/// @invariant Pure read; allocates nothing.
inline bool phase3SliceListContainsSpan(const PagedVector<char>& buf,
        const PagedVector<PagedCharSlice>& slices, StrSpan needle) {
    for (int32_t i = 0; i < slices.size(); ++i) {
        if (phase3SliceEqualsSpan(buf, slices[i], needle)) return true;
    }
    return false;
}

/// @brief Materialize a `PagedCharSlice` from @p buf into @p strArena (`I-3`).
/// @details Allocates `sl.len` bytes on @p strArena and copies bytes verbatim.
/// @param strArena Target worker string scratch arena.
/// @param buf      Source paged character buffer.
/// @param sl       Slice to copy out.
/// @return Scratch-owned `ScratchString` holding an independent byte copy of @p sl.
/// @invariant Zero heap allocation.
inline ScratchString phase3CopySliceToScratch(ScratchArena& strArena, const PagedVector<char>& buf,
        PagedCharSlice sl) {
    char* dst = strArena.allocBytes(sl.len);
    for (int32_t i = 0; i < sl.len; ++i) dst[i] = buf[sl.off + i];
    return ScratchString::wrap(strArena, dst, sl.len);
}

/// @brief Pack `(predId, negation, arity)` into a collision-free 64-bit lookup key.
/// @details Packs @p predId into the high 32 bits and `(arity << 1) | negBit` into the low 32 bits.
/// @param predId Predicate identifier.
/// @param neg    Zero for positive, non-zero for negated.
/// @param arity  Predicate arity.
/// @return Packed 64-bit key.
/// @invariant Pure arithmetic; zero allocation.
inline int64_t phase3PackPredKey(int32_t predId, int32_t neg, int32_t arity) {
    return packInt32Pair(predId, (arity << 1) | (neg != 0 ? 1 : 0));
}

/// @brief Return whether @p scope is ignored by Phase-3 exclusion, restricted, or pending wipe/filter/freeze.
/// @details Walks @p scope and all ancestors up to root checking `phase3IgnoresScope`,
///          `ScopeSyntax::atOrBelowRestrictedScope`, `intValidityNamesToFilter`,
///          `pendingWipeScopes`, and `frozenOrBranches`.
/// @param mb    Owning logical block.
/// @param scope Validity scope id to inspect.
/// @return `true` iff @p scope or any ancestor is closed, ignored, restricted, or frozen.
/// @invariant Pure read; allocates nothing.
inline bool phase3ScopeClosedOrIgnored(const Memory& mb, NameId scope) {
    if (mb.phase3IgnoresScope(scope)
        || ScopeSyntax::atOrBelowRestrictedScope(mb.nameMap, scope)) {
        return true;
    }
    for (NameId s = scope; s != 0; s = mb.nameMap.parentOf(s)) {
        if (mb.intValidityNamesToFilter.lookup(s) != 0
            || mb.pendingWipeScopes.lookup(s) != 0
            || mb.frozenOrBranches.lookup(s) != 0) {
            return true;
        }
    }
    return false;
}

/// @brief Variant of @ref phase3ScopeClosedOrIgnored permitting live integration trial scopes.
/// @details Checks `phase3IgnoresScope`, `ScopeSyntax::atOrBelowUsefulnessScope`,
///          `intValidityNamesToFilter`, `pendingWipeScopes`, and `frozenOrBranches`.
/// @param mb    Owning logical block.
/// @param scope Validity scope id to inspect.
/// @return `true` iff @p scope or any ancestor is ignored, closed, usefulness-restricted, or frozen.
/// @invariant Pure read; allocates nothing.
inline bool phase3ScopeClosedIgnoringTrial(const Memory& mb, NameId scope) {
    if (mb.phase3IgnoresScope(scope)
        || ScopeSyntax::atOrBelowUsefulnessScope(mb.nameMap, scope)) {
        return true;
    }
    for (NameId s = scope; s != 0; s = mb.nameMap.parentOf(s)) {
        if (mb.intValidityNamesToFilter.lookup(s) != 0
            || mb.pendingWipeScopes.lookup(s) != 0
            || mb.frozenOrBranches.lookup(s) != 0) {
            return true;
        }
    }
    return false;
}

/// @brief Return whether @p s is a positive flat atom `(<pred>[...])`.
/// @details Checks enclosing parentheses, non-empty universal predicate span, and that
///          the closing `]` sits immediately before the final `)`.
/// @param s Candidate encoded expression span.
/// @return `true` iff @p s is a flat positive atom.
/// @invariant Pure read; allocates nothing.
inline bool phase3IsFlatAtom(StrSpan s) {
    if (s.len < 3 || s.ptr[0] != '(' || s.ptr[s.len - 1] != ')') return false;
    const StrSpan core = extractExpressionUniversalSpan(s);
    if (core.len == 0) return false;
    const int32_t openBracket = findSpanFrom(s, StrSpan("[", 1), 1);
    if (openBracket < 0) return false;
    const int32_t closeBracket = findSpanFrom(s, StrSpan("]", 1), openBracket + 1);
    return closeBracket == s.len - 2;
}

/// @brief Parse a possibly negated flat atom `(<pred>[...])` or `!(<pred>[...])`.
/// @details Splits any leading `!` into @p negatedOut and @p posOut, then validates
///          @p posOut with @ref phase3IsFlatAtom.
/// @param raw        Candidate signed encoded expression span.
/// @param negatedOut Receives `true` when @p raw starts with `!`.
/// @param posOut     Receives the positive atom slice without any leading `!`.
/// @return `true` iff @p raw is a valid positive or negated flat atom.
/// @invariant Pure read; allocates nothing.
inline bool phase3IsSignedFlatAtom(StrSpan raw, bool& negatedOut, StrSpan& posOut) {
    negatedOut = raw.len > 1 && raw.ptr[0] == '!';
    posOut = negatedOut ? StrSpan(raw.ptr + 1, raw.len - 1) : raw;
    return phase3IsFlatAtom(posOut);
}

/// @brief Return whether a fact owned at @p rowScope is visible at descendant or same @p scope.
/// @details Checks exact equality or strict ancestry in `mb.nameMap`.
/// @param mb       Owning logical block.
/// @param rowScope Scope owning the known row.
/// @param scope    Target visibility scope.
/// @return `true` iff `rowScope == scope` or @p rowScope is a strict ancestor of @p scope.
/// @invariant Pure read; allocates nothing.
inline bool phase3IsRowVisibleAt(const Memory& mb, NameId rowScope, NameId scope) {
    return rowScope == scope || mb.nameMap.isStrictAncestor(rowScope, scope);
}

/// @brief Verify that neither @p scope nor any ancestor scope is staged for OR-branch retirement.
/// @details Walks `mb.nameMap.parentOf(s)` upward from @p scope checking `pendingDeadOrBranches`.
/// @param mb    Owning logical block.
/// @param scope Scope identifier whose ancestor chain is inspected.
/// @return `true` iff no staged dead OR branch appears at or above @p scope.
/// @invariant Pure read; allocates nothing.
inline bool phase3NoStagedDeadOrBranchAtOrAbove(const Memory& mb, NameId scope) {
    for (NameId s = scope; s != 0; s = mb.nameMap.parentOf(s)) {
        if (mb.pendingDeadOrBranches.lookup(s) != 0) return false;
    }
    return true;
}

/// @brief Return whether @p scope lies at or below a contradiction scope before reaching @p stopAt.
/// @details Walks `mb.nameMap.parentOf(v)` upward from @p scope until `0` or @p stopAt.
/// @param mb     Owning logical block.
/// @param scope  Scope identifier to inspect.
/// @param stopAt Optional exclusive ancestor stop id (`0` walks all the way to root).
/// @return `true` iff any inspected scope satisfies `ScopeSyntax::isContradictionScope`.
/// @invariant Pure read; allocates nothing.
inline bool phase3IsInsideContradictionScope(const Memory& mb, NameId scope, NameId stopAt = 0) {
    for (NameId v = scope; v != 0 && v != stopAt; v = mb.nameMap.parentOf(v)) {
        if (ScopeSyntax::isContradictionScope(mb.nameMap, v)) return true;
    }
    return false;
}

/// @brief Return whether @p ownerScope is visible to at least one scope in @p targetScopes.
/// @details Linear scan calling @ref phase3IsRowVisibleAt.
/// @param mb           Owning logical block.
/// @param ownerScope   Candidate fact or rule owner scope.
/// @param targetScopes Active goal scopes.
/// @return `true` iff some target scope sees @p ownerScope.
/// @invariant Pure read; allocates nothing.
inline bool phase3VisibleToAnyScope(const Memory& mb, NameId ownerScope,
        const PagedVector<NameId>& targetScopes) {
    for (int32_t g = 0; g < targetScopes.size(); ++g) {
        if (phase3IsRowVisibleAt(mb, ownerScope, targetScopes[g])) return true;
    }
    return false;
}

/// @brief Return whether @p memberId is recorded as weak at @p scope or any ancestor of @p scope.
/// @details Walks the ancestor list of @p scope checking `mb.intWeakVariables`.
/// @param mb       Owning logical block.
/// @param memberId Name id of the class member.
/// @param scope    Target scope id.
/// @return `true` iff `(memberId, anc)` is present in `intWeakVariables` at or above @p scope.
/// @invariant Pure read; allocates nothing.
inline bool phase3IsWeakAtOrAbove(const Memory& mb, NameId memberId, NameId scope) {
    const int32_t ancN = mb.nameMap.ancLen(scope);
    for (int32_t ak = 0; ak < ancN; ++ak) {
        if (mb.intWeakVariables.contains(packStatementKey(memberId, mb.nameMap.ancAt(scope, ak)))) {
            return true;
        }
    }
    return false;
}

/// @brief Return the canonical representative `NameId` of @p rawId at @p scope.
/// @details Queries `canonicalizer.representativeAt`; falls back to @p rawId when no class contains it.
/// @param mb            Owning logical block.
/// @param canonicalizer Canonicalizer supplying representatives.
/// @param rawId         Non-zero name id to resolve.
/// @param scope         Non-zero validity scope id.
/// @param gArena        Worker general scratch arena.
/// @return Representative `NameId` (never `0`).
/// @invariant Zero heap allocation; asserts non-zero inputs.
inline NameId phase3CanonicalIdAt(Memory& mb, Canonicalizer& canonicalizer,
        NameId rawId, NameId scope, ScratchArena& gArena) {
    assert(rawId != 0 && scope != 0
        && "phase3CanonicalIdAt: requires non-zero id and scope");
    const NameId rep = canonicalizer.representativeAt(mb, rawId, scope, gArena);
    return rep != 0 ? rep : rawId;
}

/// @brief Return whether @p a and @p b are equivalent modulo canonical equivalence classes at @p scope.
/// @details Fast-paths exact span equality, then compares canonical arguments via @ref phase3CanonicalArgument.
/// @param mb                 Owning logical block.
/// @param canonicalizer      Canonicalizer helper for initializing equivalence scopes.
/// @param canonicalTemplates Canonical template matcher supplying argument representatives.
/// @param a                  First argument span.
/// @param b                  Second argument span.
/// @param scope              Validity scope id (`0` disables canonical class lookup).
/// @return `true` iff @p a and @p b denote the same term at @p scope.
/// @invariant Zero heap allocation; may populate @p mb canonical equivalence cache for @p scope.
inline bool phase3ArgsEquivalent(Memory& mb, Canonicalizer& canonicalizer,
        CanonicalTemplateMatcher& canonicalTemplates, StrSpan a, StrSpan b, NameId scope) {
    if (equalSpans(a, b)) return true;
    if (scope == 0) return false;
    return equalSpans(
        phase3CanonicalArgument(mb, canonicalizer, canonicalTemplates, a, scope),
        phase3CanonicalArgument(mb, canonicalizer, canonicalTemplates, b, scope));
}

/// @brief Build a flat positive atom `(<predName>[arg0,...])` or `(<predName>)` on scratch.
/// @details Formats arity-0 atoms directly and delegates arity `> 0` atoms to `buildAtomWithArgsScratch`.
/// @param strArena Worker string scratch arena receiving the built atom.
/// @param predName Predicate name span.
/// @param args     Argument spans when @p arity > 0 (ignored when @p arity == 0).
/// @param arity    Number of arguments (`>= 0`).
/// @return Owning `ScratchString` allocated in @p strArena.
/// @invariant Zero heap allocation; asserts `predName.len + 2 <= 260`.
inline ScratchString phase3BuildFlatAtom(ScratchArena& strArena, StrSpan predName,
        const StrSpan* args, int32_t arity) {
    if (arity == 0) {
        char* buf = strArena.allocBytes(predName.len + 2);
        buf[0] = '(';
        if (predName.len > 0) std::memcpy(buf + 1, predName.ptr, static_cast<size_t>(predName.len));
        buf[predName.len + 1] = ')';
        return ScratchString::wrap(strArena, buf, predName.len + 2);
    }
    char prefixBuf[260];
    assert(predName.len + 2 <= static_cast<int32_t>(sizeof(prefixBuf))
        && "phase3BuildFlatAtom: predicate name exceeds prefix buffer");
    prefixBuf[0] = '(';
    std::memcpy(prefixBuf + 1, predName.ptr, static_cast<size_t>(predName.len));
    prefixBuf[predName.len + 1] = '[';
    return buildAtomWithArgsScratch(strArena,
        StrSpan(prefixBuf, predName.len + 2), args, arity, StrSpan("])", 2));
}

/// @brief Build a signed flat atom `(<predName>[...])` or `!(<predName>[...])` on scratch.
/// @details Builds the positive form with @ref phase3BuildFlatAtom and prepends `"!"` when @p negated.
/// @param strArena Worker string scratch arena receiving the built atom.
/// @param negated  When true, prepends `"!"`.
/// @param predName Predicate name span.
/// @param args     Argument spans when @p arity > 0.
/// @param arity    Number of arguments (`>= 0`).
/// @return Owning `ScratchString` allocated in @p strArena.
/// @invariant Zero heap allocation.
inline ScratchString phase3BuildSignedFlatAtom(ScratchArena& strArena, bool negated,
        StrSpan predName, const StrSpan* args, int32_t arity) {
    const ScratchString posAtom = phase3BuildFlatAtom(strArena, predName, args, arity);
    if (!negated) return posAtom;
    return concatScratch(strArena, { StrSpan("!", 1), StrSpan(posAtom) });
}

/// @brief Allocate and sort an index permutation `[0, count)` on @p gArena.
/// @details Returns `nullptr` when @p count `== 0`; fills identity indices and calls `std::sort`
///          when @p count `> 1`.
/// @tparam Less Strict weak comparator over two `int32_t` indices.
/// @param gArena Worker general scratch arena owning the returned array.
/// @param count  Number of items (`>= 0`).
/// @param less   Strict weak ordering comparator `(int32_t a, int32_t b) -> bool`.
/// @return Scratch-owned index array of length @p count, or `nullptr` when @p count `== 0`.
/// @invariant Zero heap allocation; asserts @p count `>= 0`.
template <typename Less>
int32_t* phase3BuildSortedOrder(ScratchArena& gArena, int32_t count, Less&& less) {
    assert(count >= 0 && "phase3BuildSortedOrder: count must be non-negative");
    if (count == 0) return nullptr;
    int32_t* order = allocScratchArray<int32_t>(gArena, count);
    for (int32_t i = 0; i < count; ++i) order[i] = i;
    if (count > 1) std::sort(order, order + count, less);
    return order;
}

/// @brief Compact adjacent equivalent entries inside a sorted index array in place.
/// @details Keeps the first index of each equivalence run according to @p eq.
/// @tparam Equal Binary equivalence predicate over two `int32_t` indices.
/// @param order Sorted index array of length @p count (may be `nullptr` when @p count `== 0`).
/// @param count Number of elements in @p order.
/// @param eq    Equivalence predicate `(int32_t prevIdx, int32_t curIdx) -> bool`.
/// @return Number of unique entries retained in `order[0..return)`.
/// @invariant Zero allocation; preserves relative order of kept representatives.
template <typename Equal>
int32_t phase3CompactSortedUnique(int32_t* order, int32_t count, Equal&& eq) {
    assert(count >= 0 && "phase3CompactSortedUnique: count must be non-negative");
    int32_t uniqueN = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (uniqueN > 0 && eq(order[uniqueN - 1], order[i])) continue;
        order[uniqueN++] = order[i];
    }
    return uniqueN;
}

/// @brief Resolve the active cumulative theorem-store block and segment end for @p mb.
/// @details Returns `{nullptr, 0}` when `theoremStoreMode() != 1` or `mb.theoremStore` is null.
/// @param mb Owning logical block.
/// @return `Phase3StoreView` holding `(storeBlock, storeEnd)`.
/// @invariant Pure read; allocates nothing.
inline Phase3StoreView phase3ResolveTheoremStore(const Memory& mb) {
    if (theoremStoreMode() == 1 && mb.theoremStore != nullptr) {
        return Phase3StoreView{
            mb.theoremStore->storeBlock(*mb.theoremStoreStream),
            mb.theoremStore->chainEndOfSegment(*mb.theoremStoreStream, mb.theoremStoreCursor)
        };
    }
    return Phase3StoreView{ nullptr, 0 };
}

/// @brief Check whether a local rule chain has at least one owner satisfying @p filter and visibility.
/// @details When @p targetScope is `0`, tests whether any owner passes @p filter alone; otherwise
///          also requires `phase3IsRowVisibleAt(mb, ownerScope, targetScope)`.
/// @param mb          Owning logical block.
/// @param chainId     1-based chain identifier in `mb.overallHashMemory.originals`.
/// @param targetScope Target validity scope id, or `0` to ignore ancestry checks.
/// @param filter      Owner-scope eligibility filter.
/// @return `true` iff at least one owner passes.
/// @invariant Pure read; allocates nothing; asserts non-zero rule owner scopes.
inline bool phase3LocalChainVisible(const Memory& mb, int32_t chainId, NameId targetScope,
        Phase3OwnerFilter filter) {
    const auto& orig = mb.overallHashMemory.originals;
    const int32_t ownerN = orig.runLen(chainId);
    for (int32_t o = 0; o < ownerN; ++o) {
        const RuleOwner owner = readRuleOwnerAt(orig, chainId, o);
        const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
        assert(ownerScope != 0 && "phase3LocalChainVisible: rule owner scope must be non-zero");
        bool eligible = false;
        if (filter == Phase3OwnerFilter::ActiveNonHypo) {
            eligible = !phase3ScopeClosedOrIgnored(mb, ownerScope);
        } else if (filter == Phase3OwnerFilter::NotPhase3Ignored) {
            eligible = !mb.phase3IgnoresScope(ownerScope);
        } else {
            eligible = (ownerScope == NameMap::MAIN_ID);
        }
        if (!eligible) continue;
        if (targetScope == 0 || phase3IsRowVisibleAt(mb, ownerScope, targetScope)) return true;
    }
    return false;
}

/// @brief Check whether a cumulative theorem-store chain is allowed for @p mb.
/// @details Verifies `allowsOwners` on @p store's `originals` map; when @p requireAllowCopyAtMain
///          is true, also verifies at least one `main`-owned copy passes `allowsCopy`.
/// @param mb                     Owning logical block.
/// @param store                  Resolved theorem-store segment.
/// @param chainId                1-based store chain identifier.
/// @param requireAllowCopyAtMain When true, requires an unignored `main` owner passing `allowsCopy`.
/// @return `true` iff @p chainId is accessible to @p mb.
/// @invariant Pure read; asserts store chain owners live at `NameMap::MAIN_ID`.
inline bool phase3StoreChainAllowed(const Memory& mb, const Phase3StoreView& store,
        int32_t chainId, bool requireAllowCopyAtMain = false) {
    if (store.storeBlock == nullptr || chainId <= 0 || chainId > store.storeEnd) return false;
    const auto& orig = store.storeBlock->overallHashMemory.originals;
    if (!mb.theoremStore->cumulativeSide(mb).allowsOwners(orig, chainId)) return false;
    if (!requireAllowCopyAtMain) return true;
    const int32_t ownerN = orig.runLen(chainId);
    for (int32_t o = 0; o < ownerN; ++o) {
        const RuleOwner owner = readRuleOwnerAt(orig, chainId, o);
        const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
        assert(ownerScope != 0 && "phase3StoreChainAllowed: owner scope must be non-zero");
        assert(ownerScope == NameMap::MAIN_ID
            && "phase3StoreChainAllowed: store chain owned below main");
        if (mb.phase3IgnoresScope(ownerScope)) continue;
        const int32_t implId = static_cast<int32_t>(static_cast<uint64_t>(owner) >> 32);
        if (mb.theoremStore->cumulativeSide(mb).allowsCopy(StoreRuleId{ implId })) return true;
    }
    return false;
}

/// @brief Sort and deduplicate `Phase3ChainRef` entries by `(fromStore, chainId)`.
/// @details Local chains precede store chains; duplicates are removed in place via scratch index sort.
/// @param gArena Worker general scratch arena.
/// @param refs   Vector sorted and compacted in place.
/// @return Nothing.
/// @invariant Zero heap allocation.
inline void phase3SortDedupChainRefs(ScratchArena& gArena, PagedVector<Phase3ChainRef>& refs) {
    const int32_t n = refs.size();
    if (n <= 1) return;
    const ArenaOffset ordMark = gArena.cursor();
    int32_t* order = phase3BuildSortedOrder(gArena, n, [&](int32_t a, int32_t b) {
        if (refs[a].fromStore != refs[b].fromStore) return !refs[a].fromStore;
        return refs[a].chainId < refs[b].chainId;
    });
    const int32_t uniqueN = phase3CompactSortedUnique(order, n, [&](int32_t prev, int32_t cur) {
        return refs[prev].fromStore == refs[cur].fromStore
            && refs[prev].chainId == refs[cur].chainId;
    });
    Phase3ChainRef* dedup = allocScratchArray<Phase3ChainRef>(gArena, uniqueN);
    for (int32_t i = 0; i < uniqueN; ++i) dedup[i] = refs[order[i]];
    refs.clear();
    for (int32_t i = 0; i < uniqueN; ++i) refs.push_back(dedup[i]);
    gArena.popTo(ordMark);
}

/// @brief Gather head-indexed local and theorem-store rule chains into @p outRefs.
/// @details Queries `mb.overallHashMemory.originalsHeadIndex` and (when active)
///          `store.storeBlock->overallHashMemory.originalsHeadIndex` bounded by `store.storeEnd`,
///          filtering local/store owners as requested and optionally sorting/deduplicating.
/// @param mb                Owning logical block.
/// @param store             Resolved theorem-store segment.
/// @param headName          Head predicate span to look up.
/// @param targetScope       Target validity scope for local visibility (`0` checks any live owner).
/// @param localFilter       Owner filter for local chains.
/// @param filterLocalOwners When true, requires @ref phase3LocalChainVisible.
/// @param filterStoreOwners When true, requires @ref phase3StoreChainAllowed.
/// @param outRefs           Destination chain reference vector.
/// @param gArena            Worker general scratch arena.
/// @param clearOut          When true, clears @p outRefs before appending.
/// @param sortAndDedup      When true, calls @ref phase3SortDedupChainRefs on completion.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts both head indexes are built when queried.
inline void phase3GatherHeadChains(const Memory& mb, const Phase3StoreView& store,
        StrSpan headName, NameId targetScope, Phase3OwnerFilter localFilter,
        bool filterLocalOwners, bool filterStoreOwners,
        PagedVector<Phase3ChainRef>& outRefs, ScratchArena& gArena,
        bool clearOut = true, bool sortAndDedup = true) {
    if (clearOut) outRefs.clear();
    const auto& ownIndex = mb.overallHashMemory.originalsHeadIndex;
    assert(ownIndex.built() && "phase3GatherHeadChains: block head index must be built");
    ownIndex.chainsWithHead(headName, [&](int32_t id) {
        if (!filterLocalOwners || phase3LocalChainVisible(mb, id, targetScope, localFilter)) {
            outRefs.push_back(Phase3ChainRef{ false, id });
        }
    });
    if (store.storeBlock != nullptr && store.storeEnd > 0) {
        const OriginalsHeadIndex& storeIndex = store.storeBlock->overallHashMemory.originalsHeadIndex;
        assert(storeIndex.built() && "phase3GatherHeadChains: store head index must be built");
        storeIndex.chainsWithHead(headName, [&](int32_t id) {
            if (id <= store.storeEnd
                && (!filterStoreOwners || phase3StoreChainAllowed(mb, store, id))) {
                outRefs.push_back(Phase3ChainRef{ true, id });
            }
        });
    }
    if (sortAndDedup) phase3SortDedupChainRefs(gArena, outRefs);
}

/// @brief Visit every raw open goal in `mb.intToBeProved` and optionally the primed contradiction goal.
/// @details Asserts non-zero `(orig, validity)` keys in `intToBeProved`; when @p includePrimedContra
///          and `mb.primedForContradiction`, also invokes @p fn for the `"__contradiction__!"` block
///          goal at `NameMap::MAIN_ID`.
/// @tparam Fn Callback `(StrSpan rawGoal, NameId scopeId, StrSpan scopeRaw)`.
/// @param mb                  Owning logical block.
/// @param includePrimedContra When true, includes a primed contradiction block's negated key.
/// @param fn                  Callback receiving each raw goal.
/// @return Nothing.
/// @invariant Pure read; allocates nothing.
template <typename Fn>
void phase3ForEachRawOpenGoal(const Memory& mb, bool includePrimedContra, Fn&& fn) {
    for (int32_t i = 1; i <= mb.intToBeProved.count(); ++i) {
        const StatementKey sk = mb.intToBeProved.decodeKey(i);
        assert(sk.orig != 0 && sk.validity != 0
            && "phase3ForEachRawOpenGoal: intToBeProved entry must be non-zero");
        fn(mb.nameMap.decodeView(sk.orig), sk.validity, mb.nameMap.decodeView(sk.validity));
    }
    if (includePrimedContra && mb.primedForContradiction) {
        const StrSpan blkKey = mb.exprKeyView();
        static const char kContraNegPfx[] = "__contradiction__!";
        constexpr int32_t kContraNegPfxLen = 18;
        if (startsWithSpan(blkKey, kContraNegPfx, kContraNegPfxLen)) {
            const StrSpan rawGoal(blkKey.ptr + kContraNegPfxLen, blkKey.len - kContraNegPfxLen);
            fn(rawGoal, NameMap::MAIN_ID, StrSpan("main", 4));
        }
    }
}

/// @brief Collect, sort, and deduplicate active open positive flat compound goals.
/// @details Filters closed/ignored, optionally contradiction scopes, non-flat or
///          non-compound goals, `"marker"` / `"_subproof_"` goals, and already-known goals; sorts
///          by @p sortMode and compacts duplicate `(scopeId, goalSlice)` pairs in @p orderOut.
/// @param mb                  Owning logical block.
/// @param admissionPolicy     Policy classifying positive compound cores.
/// @param equivalenceQueries  Class-aware known check.
/// @param gArena              Worker general scratch arena owning @p orderOut.
/// @param strArena            Worker string scratch arena for copy-before-probe (`I-3`).
/// @param textBuf             Backing paged character buffer for goal slices.
/// @param includePrimedContra When true, includes a primed contradiction block goal at `main`.
/// @param excludeContraScopes When true, skips goals inside contradiction scopes.
/// @param sortMode            Deterministic sort ordering mode.
/// @param rawGoalsOut         Populated raw goal vector.
/// @param orderOut            Receives scratch-owned sorted index array.
/// @param uniqueCountOut      Receives unique compacted entry count in @p orderOut.
/// @return Nothing.
/// @invariant Zero heap allocation; `orderOut[0..uniqueCountOut)` indexes @p rawGoalsOut.
inline void phase3CollectOpenCompoundGoals(Memory& mb, const AdmissionPolicy& admissionPolicy,
        EquivalenceQueries& equivalenceQueries, ScratchArena& gArena, ScratchArena& strArena,
        PagedVector<char>& textBuf, bool includePrimedContra, bool excludeContraScopes,
        Phase3GoalSortMode sortMode, PagedVector<Phase3OpenGoal>& rawGoalsOut,
        int32_t*& orderOut, int32_t& uniqueCountOut) {
    orderOut = nullptr;
    uniqueCountOut = 0;
    phase3ForEachRawOpenGoal(mb, includePrimedContra,
        [&](StrSpan rawGoal, NameId scopeId, StrSpan scopeRaw) {
            if (phase3ScopeClosedOrIgnored(mb, scopeId)) return;
            if (excludeContraScopes && phase3IsInsideContradictionScope(mb, scopeId)) return;
            if (!phase3IsFlatAtom(rawGoal) || !admissionPolicy.isPositiveCompoundCore(rawGoal)) return;
            if (containsSpan(rawGoal, StrSpan("marker", 6))
                || containsSpan(rawGoal, StrSpan("_subproof_", 10))) {
                return;
            }
            ScratchScope checkFrame(strArena);
            const ScratchString goalCopy = ScratchString::copyFrom(strArena, rawGoal.ptr, rawGoal.len);
            const StrSpan goalSpan(goalCopy);
            if (equivalenceQueries.elementKnownAtOrAbove(goalSpan, scopeId, mb)) return;
            const StrSpan pred = extractExpressionSpan(goalSpan);
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t arity = getArgsSpans(goalSpan, args, ExecutionParameters::MAX_ARITY);
            if (pred.empty() || arity <= 0) return;
            rawGoalsOut.push_back(Phase3OpenGoal{
                scopeId,
                arity,
                phase3AppendSlice(textBuf, scopeRaw),
                phase3AppendSlice(textBuf, pred),
                phase3AppendSlice(textBuf, goalSpan)
            });
        });
    const int32_t rawGoalN = rawGoalsOut.size();
    if (rawGoalN == 0) return;
    orderOut = phase3BuildSortedOrder(gArena, rawGoalN, [&](int32_t a, int32_t b) {
        const Phase3OpenGoal& ga = rawGoalsOut[a];
        const Phase3OpenGoal& gb = rawGoalsOut[b];
        if (sortMode == Phase3GoalSortMode::GoalScope) {
            const int gc = phase3CompareSlices(textBuf, ga.goalSlice, gb.goalSlice);
            if (gc != 0) return gc < 0;
            return phase3CompareSlices(textBuf, ga.scopeSlice, gb.scopeSlice) < 0;
        }
        const int sc = phase3CompareSlices(textBuf, ga.scopeSlice, gb.scopeSlice);
        if (sc != 0) return sc < 0;
        if (sortMode == Phase3GoalSortMode::ScopePredGoal) {
            const int pc = phase3CompareSlices(textBuf, ga.predSlice, gb.predSlice);
            if (pc != 0) return pc < 0;
        }
        return phase3CompareSlices(textBuf, ga.goalSlice, gb.goalSlice) < 0;
    });
    uniqueCountOut = phase3CompactSortedUnique(orderOut, rawGoalN, [&](int32_t prev, int32_t cur) {
        return rawGoalsOut[prev].scopeId == rawGoalsOut[cur].scopeId
            && phase3CompareSlices(textBuf, rawGoalsOut[prev].goalSlice, rawGoalsOut[cur].goalSlice) == 0;
    });
}

/// @brief Collect unique active open goal scopes from `mb.intToBeProved`.
/// @details Excludes closed/ignored, and optionally contradiction or no-witness scopes.
/// @param mb                     Owning logical block.
/// @param gArena                 Worker general scratch arena.
/// @param excludeContraScopes    When true, skips scopes inside contradiction scopes.
/// @param excludeNoWitnessScopes When true, skips scopes where `ScopeSyntax::mintsNoWitness` holds.
/// @param scopesOut              Output vector of unique active goal scope ids.
/// @param seenOut                Optional caller-owned seen set to populate for follow-on inserts.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts non-zero `intToBeProved` keys.
inline void phase3CollectOpenGoalScopes(const Memory& mb, ScratchArena& gArena,
        bool excludeContraScopes, bool excludeNoWitnessScopes,
        PagedVector<NameId>& scopesOut,
        ColdHashSet<PodKeyStore<NameId>>* seenOut = nullptr) {
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<NameId>> localSeen(&gArena, &dirty);
    ColdHashSet<PodKeyStore<NameId>>& seen = (seenOut != nullptr) ? *seenOut : localSeen;
    for (int32_t i = 1; i <= mb.intToBeProved.count(); ++i) {
        const StatementKey sk = mb.intToBeProved.decodeKey(i);
        assert(sk.orig != 0 && sk.validity != 0
            && "phase3CollectOpenGoalScopes: intToBeProved entry must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, sk.validity)) {
            continue;
        }
        if (excludeContraScopes && phase3IsInsideContradictionScope(mb, sk.validity)) continue;
        if (excludeNoWitnessScopes
            && ScopeSyntax::mintsNoWitness(mb.nameMap, sk.validity, mb.stepHeadContradictionScope)) {
            continue;
        }
        const int32_t before = seen.count();
        seen.mint(sk.validity);
        if (seen.count() != before) scopesOut.push_back(sk.validity);
    }
}

/// @brief Collect known positive `main`-scope anchor atoms as block `NameId`s.
/// @details Scans `mb.intEncodedStatements` for live positive anchor rows at `NameMap::MAIN_ID`.
/// @param mb         Owning logical block.
/// @param outAnchors Destination vector appended in statement order.
/// @return Nothing.
/// @invariant Zero heap allocation; mints nothing.
inline void phase3CollectMainAnchorIds(const Memory& mb,
        PagedVector<Phase3MainAnchorIds>& outAnchors) {
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.isAnchor == 0 || row.negation != 0 || row.validityId != NameMap::MAIN_ID) continue;
        if (row.nameId == 0 || row.arity <= 0 || row.arity > ExecutionParameters::MAX_ARITY) continue;
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) {
            continue;
        }
        Phase3MainAnchorIds ma{ row.nameId, row.arity, {} };
        for (int32_t a = 0; a < row.arity; ++a) ma.args[a] = row.argFullId[a];
        outAnchors.push_back(ma);
    }
}

/// @brief Collect unique active scopes hosting positive known flat rows (and optional contradiction-view parents).
/// @details Scans `mb.intEncodedStatements` for live positive flat known rows outside closed or
///          ignored scopes, asserts no row lies beneath a staged dead OR branch, and appends
///          each unique `validityId` (plus parent scopes of `_if_` rows when @p includeContraParents
///          is true and the parent is `stepHeadContradictionScope` or fence-lifting).
/// @param mb                   Owning logical block.
/// @param includeContraParents When true, also records fence-lifting / step-head parent scopes of `_if_` rows.
/// @param gArena               Worker general scratch arena.
/// @param scopesOut            Output vector of unique live scope ids.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts no staged dead OR branch covers any live row.
inline void phase3CollectActiveFactScopes(const Memory& mb, bool includeContraParents,
        ScratchArena& gArena, PagedVector<NameId>& scopesOut) {
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<NameId>> seen(&gArena, &dirty);
    const auto addScope = [&](NameId sc) {
        if (sc == 0 || phase3ScopeClosedOrIgnored(mb, sc)) return;
        const int32_t before = seen.count();
        seen.mint(sc);
        if (seen.count() != before) scopesOut.push_back(sc);
    };
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.negation != 0 || phase3ScopeClosedOrIgnored(mb, row.validityId)) continue;
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) {
            continue;
        }
        const StrSpan raw = mb.nameMap.decodeView(row.originalId);
        if (!phase3IsFlatAtom(raw)) continue;
        assert(phase3NoStagedDeadOrBranchAtOrAbove(mb, row.validityId)
            && "phase3CollectActiveFactScopes: no row lies at or below an OR branch staged for retirement");
        addScope(row.validityId);
        if (includeContraParents && ScopeSyntax::isIfScope(mb.nameMap, row.validityId)) {
            const NameId parent = mb.nameMap.parentOf(row.validityId);
            if (parent != 0 && (parent == mb.stepHeadContradictionScope
                    || ScopeSyntax::isFenceLiftingNegatedContradictionScope(mb.nameMap, parent))) {
                addScope(parent);
            }
        }
    }
}

/// @brief Extend a bare (unprefixed value) substitution modulo canonical equivalence at @p scope.
/// @details Fixed `u_` rule tokens compare against @p groundArgs modulo @ref phase3ArgsEquivalent;
///          unbound rule variables bind directly to @p groundArgs[a] without allocating strings.
///          On mismatch, rolls @p bindN back to its entry value.
/// @param mb                 Owning logical block.
/// @param canonicalizer      Canonicalizer helper.
/// @param canonicalTemplates Canonical template matcher.
/// @param ruleArgs           Rule atom argument spans.
/// @param groundArgs         Ground atom argument spans.
/// @param argN               Number of parallel arguments.
/// @param scope              Validity scope id.
/// @param bind               Caller-supplied substitution buffer.
/// @param bindN              Current substitution length (updated on success, restored on failure).
/// @param bindCap            Capacity of @p bind (asserted when appending).
/// @return `true` iff all argument slots unify consistently at @p scope.
/// @invariant Zero heap allocation; rolls @p bindN back on failure.
inline bool phase3ExtendBareBindingAtScope(Memory& mb, Canonicalizer& canonicalizer,
        CanonicalTemplateMatcher& canonicalTemplates,
        const StrSpan* ruleArgs, const StrSpan* groundArgs,
        int32_t argN, NameId scope,
        StrReplacement* bind, int32_t& bindN, int32_t bindCap) {
    const int32_t origN = bindN;
    for (int32_t a = 0; a < argN; ++a) {
        const StrSpan rArg = ruleArgs[a];
        const StrSpan gArg = groundArgs[a];
        if (startsWithSpan(rArg, "u_", 2)) {
            if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                    StrSpan(rArg.ptr + 2, rArg.len - 2), gArg, scope)) {
                bindN = origN;
                return false;
            }
            continue;
        }
        int32_t prior = -1;
        for (int32_t b = 0; b < bindN; ++b) {
            if (equalSpans(bind[b].key, rArg)) {
                prior = b;
                break;
            }
        }
        if (prior >= 0) {
            if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                    bind[prior].value, gArg, scope)) {
                bindN = origN;
                return false;
            }
            continue;
        }
        assert(bindN < bindCap && "phase3ExtendBareBindingAtScope: binding capacity exceeded");
        bind[bindN++] = StrReplacement{ rArg, gArg };
    }
    return true;
}

/// @brief Resolve a rule argument to a bare token using @p bind (stripping any `u_` prefix).
/// @details Writes the resolved span to @p out and returns `true`, or returns `false` if unbound.
/// @param rArg  Rule argument token span.
/// @param bind  Current bare substitution array.
/// @param bindN Number of entries in @p bind.
/// @param out   Receives the resolved bare argument span on success.
/// @return `true` iff @p rArg is a `u_` constant or present in @p bind.
/// @invariant Pure read; allocates nothing.
inline bool phase3ResolveArgBare(StrSpan rArg, const StrReplacement* bind,
        int32_t bindN, StrSpan& out) {
    if (startsWithSpan(rArg, "u_", 2)) {
        out = StrSpan(rArg.ptr + 2, rArg.len - 2);
        return true;
    }
    for (int32_t b = 0; b < bindN; ++b) {
        if (equalSpans(bind[b].key, rArg)) {
            out = bind[b].value;
            return true;
        }
    }
    return false;
}

/// @brief Parse a flat atom carrying exactly one `"marker"` slot and no `"marker1"`/`"marker2"`.
/// @details Validates flat atom syntax, sign constraint @p allowNegated, optional exclusion of
///          `pi_` and `u_` tokens (@p rejectPiAndU), and uniqueness of the `"marker"` argument.
/// @param keyView      Candidate template key span.
/// @param allowNegated When false, rejects leading `!`.
/// @param rejectPiAndU When true, rejects non-marker arguments starting with `"pi_"` or `"u_"`.
/// @param negatedOut   Receives `true` if @p keyView is negated.
/// @param arityOut     Receives parsed arity.
/// @param markerSlotOut Receives zero-based slot index of `"marker"`.
/// @param argsOut      Caller array of size `ExecutionParameters::MAX_ARITY` receiving parsed args.
/// @return `true` iff @p keyView matches the requested single-marker shape.
/// @invariant Pure read; allocates nothing.
inline bool phase3ParseSingleMarkerAtom(StrSpan keyView, bool allowNegated, bool rejectPiAndU,
        bool& negatedOut, int32_t& arityOut, int32_t& markerSlotOut, StrSpan* argsOut) {
    negatedOut = keyView.len > 1 && keyView.ptr[0] == '!';
    if (negatedOut && !allowNegated) return false;
    const StrSpan posView = negatedOut ? StrSpan(keyView.ptr + 1, keyView.len - 1) : keyView;
    if (!phase3IsFlatAtom(posView)) return false;
    const int32_t arity = getArgsSpans(keyView, argsOut, ExecutionParameters::MAX_ARITY);
    if (arity <= 0) return false;
    int32_t markerSlot = -1;
    for (int32_t a = 0; a < arity; ++a) {
        if (equalSpans(argsOut[a], StrSpan("marker", 6))) {
            if (markerSlot >= 0) return false;
            markerSlot = a;
        } else if (equalSpans(argsOut[a], StrSpan("marker1", 7))
            || equalSpans(argsOut[a], StrSpan("marker2", 7))
            || (rejectPiAndU && (startsWithSpan(argsOut[a], "pi_", 3)
                || startsWithSpan(argsOut[a], "u_", 2)))) {
            return false;
        }
    }
    if (markerSlot < 0) return false;
    arityOut = arity;
    markerSlotOut = markerSlot;
    return true;
}

/// @brief Check whether a canonical template match for @p querySpan exists at @p scopeSpan or an ancestor.
/// @details Probes @p rejectedMap at @p scopeSpan and then each strict ancestor from
///          `ScopeSyntax::copyStrictAncestorSpans`.
/// @tparam MapType   Cold map type accepted by `canonicalTemplatePresent`.
/// @tparam CacheType Canonical-use cache type accepted by `canonicalTemplatePresent`.
/// @param mb                 Owning logical block.
/// @param canonicalTemplates Canonical template matcher.
/// @param rejectedMap        Target rejected/parked map.
/// @param matchCache         Canonical-use cache paired with @p rejectedMap.
/// @param querySpan          Canonicalized or raw demand template span.
/// @param scopeSpan          Target scope name span.
/// @param scopeId            Target scope id.
/// @param strArena           Worker string scratch arena for ancestor span copies.
/// @return `true` iff a match exists at @p scopeSpan or any strict ancestor.
/// @invariant Zero heap allocation.
template <typename MapType, typename CacheType>
bool phase3HasParkedTemplateAtOrAbove(Memory& mb, CanonicalTemplateMatcher& canonicalTemplates,
        const MapType& rejectedMap, CacheType& matchCache,
        StrSpan querySpan, StrSpan scopeSpan, NameId scopeId, ScratchArena& strArena) {
    if (canonicalTemplates.canonicalTemplatePresent(
            mb, rejectedMap, matchCache, querySpan, scopeSpan, scopeId)) {
        return true;
    }
    StrSpan ancestors[ExecutionParameters::MAX_SCOPE_DEPTH];
    const int32_t ancN = ScopeSyntax::copyStrictAncestorSpans(mb, scopeSpan, ancestors, strArena);
    for (int32_t ai = 0; ai < ancN; ++ai) {
        if (canonicalTemplates.canonicalTemplatePresent(
                mb, rejectedMap, matchCache, querySpan, ancestors[ai], scopeId)) {
            return true;
        }
    }
    return false;
}

/// @brief Check generation and secondary-variable witness budgets for @p expr at @p scope.
/// @details When @p expr contains `"it_"`, checks
///          `AdmissionPolicy::extractMaxIterationNumber(expr) + iterMargin <= parameters.maxIterationNumberVariable`
///          (so an `"it_"` token without `_lev_` yields `-1`); otherwise checks
///          `iterMargin - 1 <= parameters.maxIterationNumberVariable`. Then checks
///          `countPatternOccurrences(expr, mb, scope) + secondaryMargin <= parameters.maxNumberSecondaryVariables`.
/// @param admissionPolicy Policy providing pattern counting.
/// @param parameters      Execution witness budgets.
/// @param mb              Owning logical block.
/// @param expr            Candidate expression span.
/// @param scope           Target validity scope id.
/// @param iterMargin      Margin added to the maximum iteration number (`0` or `1`).
/// @param secondaryMargin Margin added to the secondary-variable count (`0` or `1`).
/// @return `true` iff both budgets pass.
/// @invariant Pure read; allocates nothing.
inline bool phase3WithinWitnessBudgets(const AdmissionPolicy& admissionPolicy,
        const ProverParameters& parameters, Memory& mb, StrSpan expr, NameId scope,
        int32_t iterMargin = 0, int32_t secondaryMargin = 0) {
    if (containsSpan(expr, StrSpan("it_", 3))) {
        if (AdmissionPolicy::extractMaxIterationNumber(expr) + iterMargin
            > parameters.maxIterationNumberVariable) {
            return false;
        }
    } else if (iterMargin - 1 > parameters.maxIterationNumberVariable) {
        return false;
    }
    return admissionPolicy.countPatternOccurrences(expr, mb, scope) + secondaryMargin
        <= parameters.maxNumberSecondaryVariables;
}

/// @brief Collect all anchor arguments forbidden from variable copying (`I-327`) and `_copy` names.
/// @details Scans known positive `main` anchor statements and the enclosing anchor-block key.
/// @param mb               Owning logical block.
/// @param textBuf          Backing paged character buffer for slices.
/// @param forbiddenCopyIds Output set of anchor argument name ids.
/// @param anchorCopySlices Output vector of existing anchor `_copy` names.
/// @return Nothing.
/// @invariant Zero heap allocation; mints nothing into `mb.nameMap`.
inline void phase3CollectForbiddenAnchorCopies(const Memory& mb, PagedVector<char>& textBuf,
        ColdHashSet<PodKeyStore<NameId>>& forbiddenCopyIds,
        PagedVector<PagedCharSlice>& anchorCopySlices) {
    const auto recordAnchor = [&](StrSpan ancText) {
        if (!phase3IsFlatAtom(ancText)) return;
        const StrSpan core = extractExpressionSpan(ancText);
        if (!startsWithSpan(core, "Anchor", 6)) return;
        StrSpan ancArgs[ExecutionParameters::MAX_ARITY];
        const int32_t ancArgN = getArgsSpans(ancText, ancArgs, ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < ancArgN; ++a) {
            const StrSpan arg = ancArgs[a];
            if (arg.len >= 5 && std::memcmp(arg.ptr + arg.len - 5, "_copy", 5) == 0) {
                anchorCopySlices.push_back(phase3AppendSlice(textBuf, arg));
            }
            const NameId argId = mb.nameMap.lookup(arg);
            if (argId != 0) forbiddenCopyIds.mint(argId);
        }
    };

    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.isAnchor == 0 || row.negation != 0 || row.validityId != NameMap::MAIN_ID) continue;
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) {
            continue;
        }
        recordAnchor(mb.nameMap.decodeView(row.originalId));
    }
    const Memory* top = &mb;
    while (top->parentMemory != nullptr && top->parentMemory->parentMemory != nullptr) {
        top = top->parentMemory;
    }
    const StrSpan topKey = top->exprKeyView();
    if (startsWithSpan(topKey, "(Anchor", 7)) {
        recordAnchor(topKey);
    }
}

/// @brief Sort, deduplicate, and deposit variable-copy equalities `(=[x, x_copy])` (`I-84`, `I-3`).
/// @details Orders @p candidates by `(scopeSlice, baseSlice)`, skips duplicates and equalities
///          already known at or above the candidate's scope, and delegates deposition to
///          @p disintegrationProcessor.depositVariableCopyEquality.
/// @tparam DisintegrationT Type providing `depositVariableCopyEquality`.
/// @param mb                      Owning logical block.
/// @param disintegrationProcessor Variable-copy depositor.
/// @param gArena                  Worker general scratch arena.
/// @param strArena                Worker string scratch arena.
/// @param textBuf                 Backing character buffer for candidate slices.
/// @param candidates              Collected variable-copy candidates.
/// @return Nothing.
/// @invariant Zero heap allocation; sets `mb.mutatedThisBurst = true` only when depositing.
template <typename DisintegrationT>
void phase3DepositVariableCopyCandidates(Memory& mb, DisintegrationT& disintegrationProcessor,
        ScratchArena& gArena, ScratchArena& strArena,
        const PagedVector<char>& textBuf,
        const PagedVector<Phase3VarCopyCandidate>& candidates) {
    const int32_t candN = candidates.size();
    if (candN == 0) return;
    ScratchScope sortFrame(gArena);
    int32_t* order = phase3BuildSortedOrder(gArena, candN, [&](int32_t a, int32_t b) {
        const int sc = phase3CompareSlices(textBuf, candidates[a].scopeSlice, candidates[b].scopeSlice);
        if (sc != 0) return sc < 0;
        return phase3CompareSlices(textBuf, candidates[a].baseSlice, candidates[b].baseSlice) < 0;
    });
    const int32_t uniqueN = phase3CompactSortedUnique(order, candN, [&](int32_t prev, int32_t cur) {
        return candidates[prev].scopeId == candidates[cur].scopeId
            && phase3CompareSlices(textBuf, candidates[prev].baseSlice, candidates[cur].baseSlice) == 0;
    });
    for (int32_t i = 0; i < uniqueN; ++i) {
        const Phase3VarCopyCandidate& rep = candidates[order[i]];
        ScratchScope depFrame(strArena);
        const ScratchString scopeCopy = phase3CopySliceToScratch(strArena, textBuf, rep.scopeSlice);
        const ScratchString baseCopy = phase3CopySliceToScratch(strArena, textBuf, rep.baseSlice);
        const StrSpan scopeSpan(scopeCopy);
        const StrSpan baseSpan(baseCopy);
        const ScratchString eqText = concatScratch(strArena, {
            StrSpan("(=[", 3), baseSpan, StrSpan(",", 1), baseSpan, StrSpan("_copy])", 7)
        });
        const NameId eqId = mb.nameMap.lookup(StrSpan(eqText));
        if (eqId != 0 && StatementKnowledge::ancestorKnown(mb, eqId, rep.scopeId, true)) {
            continue;
        }
        const int lvRun[1] = { mb.level };
        disintegrationProcessor.depositVariableCopyEquality(mb, baseSpan, scopeSpan, lvRun, 1);
        mb.mutatedThisBurst = true;
    }
}

/// @brief Build canonical equivalence-class size and forbidden-class maps at @p goalScope.
/// @details Scans the initialized canonical equivalence class bucket of @p goalScope, counting
///          either strong (non-weak) members when @p countStrongOnly is true or all members otherwise.
/// @param mb                Owning logical block.
/// @param goalScope         Target scope id whose class bucket is already initialized.
/// @param forbiddenCopyIds  Anchor argument ids that mark an entire class as forbidden.
/// @param countStrongOnly   When true, excludes weak members from class sizes.
/// @param gArena            Worker general scratch arena.
/// @param classKeysOut      Output set mapping member `NameId` to 1-based size slot.
/// @param classSizesOut     Output vector holding per-slot class sizes.
/// @param forbiddenCanonOut Optional output set marking every member of a forbidden class.
/// @return Nothing.
/// @invariant Zero heap allocation.
inline void phase3BuildClassSizeMap(const Memory& mb, NameId goalScope,
        const ColdHashSet<PodKeyStore<NameId>>& forbiddenCopyIds,
        bool countStrongOnly, ScratchArena& gArena,
        ColdHashSet<PodKeyStore<NameId>>& classKeysOut,
        PagedVector<int32_t>& classSizesOut,
        ColdHashSet<PodKeyStore<NameId>>* forbiddenCanonOut) {
    const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(goalScope);
    const int32_t runLen = (bucket != 0) ? mb.canonicalEquivalenceClassesMap.runLen(bucket) : 0;
    for (int32_t k = 0; k < runLen; ++k) {
        ScratchScope peekFrame(gArena);
        int32_t blen = 0;
        const char* bytes = mb.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, k, blen, gArena);
        const EquivalenceClassView view{ bytes, blen };
        const int32_t mCnt = view.memberCount();
        int32_t counted = 0;
        bool hasForb = false;
        for (int32_t m = 0; m < mCnt; ++m) {
            const NameId mid = view.memberId(m);
            if (!countStrongOnly || !phase3IsWeakAtOrAbove(mb, mid, goalScope)) ++counted;
            if (forbiddenCopyIds.contains(mid)) hasForb = true;
        }
        for (int32_t m = 0; m < mCnt; ++m) {
            const NameId mid = view.memberId(m);
            const int32_t cid = classKeysOut.mint(mid);
            if (cid > classSizesOut.size()) classSizesOut.push_back(counted);
            else classSizesOut.setAt(cid - 1, counted);
            if (hasForb && forbiddenCanonOut != nullptr) forbiddenCanonOut->mint(mid);
        }
    }
}

/// @brief Collect active leaf live `_ordis_` disintegration branch scopes.
/// @details Scans `mb.orLiveBranches` for active `OrScopeKind::Disintegration`
///          scopes (optionally excluding contradiction scopes) and keeps only those with no
///          surviving descendant sharing the same `innermostGoalScope`.
/// @param mb                  Owning logical block.
/// @param gArena              Worker general scratch arena.
/// @param excludeContraScopes When true, excludes branches inside contradiction scopes.
/// @param leafBranchesOut     Output vector of leaf branch scope ids.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts non-zero `orLiveBranches` entries.
inline void phase3CollectLeafDisintegrationBranches(const Memory& mb, ScratchArena& gArena,
        bool excludeContraScopes, PagedVector<NameId>& leafBranchesOut) {
    DirtyState dirty = DirtyState::Clean;
    PagedVector<NameId> liveBranches(&gArena, &dirty);
    const int32_t liveN = mb.orLiveBranches.count();
    for (int32_t li = 1; li <= liveN; ++li) {
        const NameId branchId = mb.orLiveBranches.decode(li);
        assert(branchId != 0
            && "phase3CollectLeafDisintegrationBranches: orLiveBranches entry must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, branchId)) continue;
        StrSpan orSig, branchBody;
        if (ScopeSyntax::classifyOrScopeView(mb.nameMap, branchId, orSig, branchBody)
            != OrScopeKind::Disintegration) {
            continue;
        }
        if (excludeContraScopes && phase3IsInsideContradictionScope(mb, branchId)) continue;
        liveBranches.push_back(branchId);
    }
    for (int32_t i = 0; i < liveBranches.size(); ++i) {
        const NameId branchId = liveBranches[i];
        const NameId branchGoal = StatementKnowledge::innermostGoalScope(mb, branchId);
        bool hasDesc = false;
        for (int32_t j = 0; j < liveBranches.size(); ++j) {
            if (i != j && mb.nameMap.isStrictAncestor(branchId, liveBranches[j])
                && StatementKnowledge::innermostGoalScope(mb, liveBranches[j]) == branchGoal) {
                hasDesc = true;
                break;
            }
        }
        if (!hasDesc) leafBranchesOut.push_back(branchId);
    }
}

/// @brief Build predicate-level and per-argument inverted posting lists over canonical rows.
/// @details Populates ascending-row-order linked lists using @p predKeySet / @p predLists /
///          @p predNext and @p argKeySet / @p argLists / @p argNodes.
/// @tparam RowAccessor Callable returning `(predId, neg, arity, args)` for row index `c`.
/// @param rowCount   Number of canonical rows (`[0, rowCount)`).
/// @param getRow     Accessor returning a row struct exposing `.predId`, `.neg`, `.arity`, `.args`.
/// @param predKeySet Output predicate-signature key set.
/// @param predLists  Output per-predicate list heads.
/// @param predNext   Output per-row next pointers (sized to @p rowCount).
/// @param argKeySet  Output `(predId, packedSlot, argId)` key set.
/// @param argLists   Output per-argument list heads.
/// @param argNodes   Output posting node pool.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts `arity < 128`.
template <typename RowAccessor>
void phase3BuildPostingLists(int32_t rowCount, RowAccessor&& getRow,
        ColdHashSet<PodKeyStore<int64_t>>& predKeySet,
        PagedVector<Phase3PostingHead>& predLists,
        PagedVector<int32_t>& predNext,
        ColdHashSet<BytesKeyStore>& argKeySet,
        PagedVector<Phase3PostingHead>& argLists,
        PagedVector<Phase3PostingNode>& argNodes) {
    for (int32_t c = 0; c < rowCount; ++c) predNext.push_back(-1);
    for (int32_t c = rowCount - 1; c >= 0; --c) {
        const auto& cr = getRow(c);
        assert(cr.arity < 128 && "phase3BuildPostingLists: arity exceeds posting key width");
        const int32_t pkid = predKeySet.mint(phase3PackPredKey(cr.predId, cr.neg, cr.arity));
        if (pkid > predLists.size()) {
            predLists.push_back(Phase3PostingHead{ c, 1 });
        } else {
            const Phase3PostingHead cur = predLists[pkid - 1];
            predNext.setAt(c, cur.head);
            predLists.setAt(pkid - 1, Phase3PostingHead{ c, cur.count + 1 });
        }
        for (int32_t a = 0; a < cr.arity; ++a) {
            const int32_t ak[3] = {
                static_cast<int32_t>(cr.predId),
                (cr.arity << 9) | (a << 1) | (cr.neg != 0 ? 1 : 0),
                static_cast<int32_t>(cr.args[a])
            };
            const StrSpan aSpan(reinterpret_cast<const char*>(ak), static_cast<int32_t>(sizeof(ak)));
            const int32_t aid = argKeySet.mint(aSpan);
            const int32_t nodeIdx = argNodes.size();
            if (aid > argLists.size()) {
                argNodes.push_back(Phase3PostingNode{ c, -1 });
                argLists.push_back(Phase3PostingHead{ nodeIdx, 1 });
            } else {
                const Phase3PostingHead cur = argLists[aid - 1];
                argNodes.push_back(Phase3PostingNode{ c, cur.head });
                argLists.setAt(aid - 1, Phase3PostingHead{ nodeIdx, cur.count + 1 });
            }
        }
    }
}

/// @brief Select the shortest matching posting list (predicate or bound-argument) for one atom.
/// @details Scans every argument slot; if a bound value has no posting list, returns empty count `0`.
/// @tparam ResolveFn Callable `(int32_t argSlot) -> int32_t` returning expected id or `0` if unbound.
/// @param predId       Predicate id.
/// @param neg          Negation flag (`0` or `1`).
/// @param arity        Predicate arity.
/// @param predBucketId 1-based bucket id inside @p predLists.
/// @param resolveSlot  Returns expected bound argument id or `0` when open.
/// @param predLists    Per-predicate posting heads.
/// @param argKeySet    Per-argument key set.
/// @param argLists     Per-argument posting heads.
/// @param listHeadOut  Receives winning list head index (or `-1` if empty).
/// @param listCountOut Receives winning list length (`0` if empty).
/// @param useArgNodesOut Receives `true` if @p listHeadOut indexes `argNodes`, `false` for `predNext`.
/// @return Nothing.
/// @invariant Pure read; allocates nothing.
template <typename ResolveFn>
void phase3SelectBestPostingList(int32_t predId, int32_t neg, int32_t arity, int32_t predBucketId,
        ResolveFn&& resolveSlot,
        const PagedVector<Phase3PostingHead>& predLists,
        const ColdHashSet<BytesKeyStore>& argKeySet,
        const PagedVector<Phase3PostingHead>& argLists,
        int32_t& listHeadOut, int32_t& listCountOut, bool& useArgNodesOut) {
    const Phase3PostingHead pl = predLists[predBucketId - 1];
    int32_t bestHead = pl.head;
    int32_t bestCount = pl.count;
    bool bestIsArg = false;
    for (int32_t a = 0; a < arity; ++a) {
        const int32_t expected = resolveSlot(a);
        if (expected == 0) continue;
        const int32_t ak[3] = {
            predId,
            (arity << 9) | (a << 1) | (neg != 0 ? 1 : 0),
            expected
        };
        const StrSpan aSpan(reinterpret_cast<const char*>(ak), static_cast<int32_t>(sizeof(ak)));
        const int32_t aid = argKeySet.lookup(aSpan);
        if (aid == 0) {
            listHeadOut = -1;
            listCountOut = 0;
            useArgNodesOut = true;
            return;
        }
        const Phase3PostingHead al = argLists[aid - 1];
        if (al.count < bestCount) {
            bestCount = al.count;
            bestHead = al.head;
            bestIsArg = true;
        }
    }
    listHeadOut = bestHead;
    listCountOut = bestCount;
    useArgNodesOut = bestIsArg;
}

/// @brief Strict three-way comparator for `Phase3TwoInputOpCandidate` by `(scope, core, d0, d1, op)`.
/// @details Compares backing slices in unsigned byte order for deterministic `I-84` filing.
/// @param chars Backing paged character buffer.
/// @param a     First candidate.
/// @param b     Second candidate.
/// @return `-1`, `0`, or `1`.
/// @invariant Pure read; allocates nothing.
inline int phase3CompareTwoInputOpCandidate(const PagedVector<char>& chars,
        const Phase3TwoInputOpCandidate& a, const Phase3TwoInputOpCandidate& b) {
    int c = phase3CompareSlices(chars, a.scope, b.scope);
    if (c != 0) return c;
    c = phase3CompareSlices(chars, a.core, b.core);
    if (c != 0) return c;
    c = phase3CompareSlices(chars, a.d0, b.d0);
    if (c != 0) return c;
    c = phase3CompareSlices(chars, a.d1, b.d1);
    if (c != 0) return c;
    return phase3CompareSlices(chars, a.op, b.op);
}

/// @brief Strict three-way comparator for `Phase3TwoInputSlotCandidate` by `(scope, core, markedSlot, args[0..3])`.
/// @details Compares slices in unsigned byte order for deterministic `I-84` filing.
/// @param chars Backing paged character buffer.
/// @param a     First candidate.
/// @param b     Second candidate.
/// @return `-1`, `0`, or `1`.
/// @invariant Pure read; allocates nothing.
inline int phase3CompareTwoInputSlotCandidate(const PagedVector<char>& chars,
        const Phase3TwoInputSlotCandidate& a, const Phase3TwoInputSlotCandidate& b) {
    int c = phase3CompareSlices(chars, a.scope, b.scope);
    if (c != 0) return c;
    c = phase3CompareSlices(chars, a.core, b.core);
    if (c != 0) return c;
    if (a.markedSlot != b.markedSlot) return a.markedSlot < b.markedSlot ? -1 : 1;
    for (int32_t s = 0; s < 4; ++s) {
        c = phase3CompareSlices(chars, a.args[s], b.args[s]);
        if (c != 0) return c;
    }
    return 0;
}

/// @brief Copy a `Phase3TwoInputOpCandidate` onto @p strArena and file it through @p admissionMemory.
/// @details Preserves `I-3` copy-before-mint discipline and raises `mb.mutatedThisBurst` on mutation.
/// @tparam AdmissionMemT Type providing `fileTwoInputOpDemand`.
/// @param mb              Owning logical block.
/// @param admissionMemory Admission-map writer.
/// @param strArena        Worker string scratch arena.
/// @param chars           Backing character buffer.
/// @param rep             Candidate to file.
/// @param recursionStatus Passed to `fileTwoInputOpDemand`.
/// @return `true` iff `fileTwoInputOpDemand` reported a mutation.
/// @invariant Zero heap allocation.
template <typename AdmissionMemT>
bool phase3FileTwoInputOpCandidate(Memory& mb, AdmissionMemT& admissionMemory,
        ScratchArena& strArena, const PagedVector<char>& chars,
        const Phase3TwoInputOpCandidate& rep, bool recursionStatus) {
    ScratchScope candFrame(strArena);
    const ScratchString scopeStr = phase3CopySliceToScratch(strArena, chars, rep.scope);
    const ScratchString coreStr = phase3CopySliceToScratch(strArena, chars, rep.core);
    const ScratchString d0Str = phase3CopySliceToScratch(strArena, chars, rep.d0);
    const ScratchString d1Str = phase3CopySliceToScratch(strArena, chars, rep.d1);
    const ScratchString opStr = phase3CopySliceToScratch(strArena, chars, rep.op);
    if (admissionMemory.fileTwoInputOpDemand(
            mb, StrSpan(coreStr), StrSpan(d0Str), StrSpan(d1Str), StrSpan(opStr),
            StrSpan(scopeStr), recursionStatus)) {
        mb.mutatedThisBurst = true;
        return true;
    }
    return false;
}

/// @brief Copy a `Phase3TwoInputSlotCandidate` onto @p strArena and file it through @p admissionMemory.
/// @details Copies non-marked slots onto @p strArena before calling `fileTwoInputOpSlotDemand`.
/// @tparam AdmissionMemT Type providing `fileTwoInputOpSlotDemand`.
/// @param mb              Owning logical block.
/// @param admissionMemory Admission-map writer.
/// @param strArena        Worker string scratch arena.
/// @param chars           Backing character buffer.
/// @param rep             Candidate to file.
/// @param recursionStatus Passed to `fileTwoInputOpSlotDemand`.
/// @return `true` iff `fileTwoInputOpSlotDemand` reported a mutation.
/// @invariant Zero heap allocation.
template <typename AdmissionMemT>
bool phase3FileTwoInputSlotCandidate(Memory& mb, AdmissionMemT& admissionMemory,
        ScratchArena& strArena, const PagedVector<char>& chars,
        const Phase3TwoInputSlotCandidate& rep, bool recursionStatus) {
    ScratchScope candFrame(strArena);
    const ScratchString scopeStr = phase3CopySliceToScratch(strArena, chars, rep.scope);
    const ScratchString coreStr = phase3CopySliceToScratch(strArena, chars, rep.core);
    ScratchString argCopies[4];
    StrSpan argSpans[4];
    for (int32_t s = 0; s < 4; ++s) {
        if (s == rep.markedSlot) continue;
        argCopies[s] = phase3CopySliceToScratch(strArena, chars, rep.args[s]);
        argSpans[s] = StrSpan(argCopies[s]);
    }
    if (admissionMemory.fileTwoInputOpSlotDemand(
            mb, StrSpan(coreStr), argSpans, rep.markedSlot,
            StrSpan(scopeStr), recursionStatus)) {
        mb.mutatedThisBurst = true;
        return true;
    }
    return false;
}

/// @brief Select the logical block owning a gathered @ref Phase3ChainRef.
/// @details Returns `*store.storeBlock` when `chainRef.fromStore` is true (asserting non-null) and @p mb otherwise.
/// @param mb       Active logical block.
/// @param store    Resolved shared theorem-store view.
/// @param chainRef Chain reference produced by @ref phase3GatherHeadChains.
/// @return Read-only reference to the owning logical block.
/// @invariant Pure read; allocates nothing.
/// @see phase3ChainKeyView, phase3DecodeChainViews, phase3CopyChainViews.
GL_FORCEINLINE const Memory& phase3ResolveChainSource(
    const Memory& mb, const Phase3StoreView& store, const Phase3ChainRef& chainRef) {
    assert((!chainRef.fromStore || store.storeBlock != nullptr)
        && "phase3ResolveChainSource: theorem-store chain requires non-null storeBlock");
    return chainRef.fromStore ? *store.storeBlock : mb;
}

/// @brief Read the `IdVecKeyView` for @p chainId from @p sourceBlock's originals table.
/// @details Wraps `viewIdVecKey(sourceBlock.overallHashMemory.originals.inner().keyAt(chainId))`.
/// @param sourceBlock Logical block owning @p chainId.
/// @param chainId     1-based key id in `sourceBlock.overallHashMemory.originals`.
/// @return Zero-copy `IdVecKeyView` over the rule chain's interner ids.
/// @invariant Pure read; allocates nothing.
/// @see phase3ResolveChainSource, phase3DecodeChainViews, phase3CopyChainViews.
GL_FORCEINLINE IdVecKeyView phase3ChainKeyView(const Memory& sourceBlock, int32_t chainId) {
    assert(chainId >= 1 && "phase3ChainKeyView: chainId must be 1-based");
    return viewIdVecKey(sourceBlock.overallHashMemory.originals.inner().keyAt(chainId));
}

/// @brief Decode all rule elements of @p keyView as zero-copy views from @p sourceBlock's `ruleInterner`.
/// @details Asserts `0 <= count <= maxSpans` before decoding each element into @p outSpans.
/// @param sourceBlock Logical block owning @p keyView.
/// @param keyView     Rule-chain interner-id view.
/// @param outSpans    Destination span array holding at least @p maxSpans slots.
/// @param maxSpans    Capacity of @p outSpans.
/// @return Number of decoded elements (`keyView.count()`).
/// @invariant Zero heap allocation; spans alias @p sourceBlock's read-only `ruleInterner`.
/// @see phase3CopyChainViews, phase3ChainKeyView.
GL_FORCEINLINE int32_t phase3DecodeChainViews(
    const Memory& sourceBlock, IdVecKeyView keyView, StrSpan* outSpans, int32_t maxSpans) {
    const int32_t elementCount = keyView.count();
    assert(elementCount >= 0 && elementCount <= maxSpans
        && "phase3DecodeChainViews: chain exceeds caller span capacity");
    assert((elementCount == 0 || outSpans != nullptr)
        && "phase3DecodeChainViews: destination buffer must not be null");
    for (int32_t elementIndex = 0; elementIndex < elementCount; ++elementIndex) {
        outSpans[elementIndex] = sourceBlock.ruleInterner.decodeView(keyView.idAt(elementIndex));
    }
    return elementCount;
}

/// @brief Decode and copy all rule elements of @p keyView onto @p stringArena (`I-3` safe).
/// @details Asserts `0 <= count <= maxSpans` before copying each element out of `ruleInterner`.
/// @param sourceBlock Logical block owning @p keyView.
/// @param keyView     Rule-chain interner-id view.
/// @param stringArena Scratch arena hosting the copied element bytes.
/// @param outSpans    Destination span array holding at least @p maxSpans slots.
/// @param maxSpans    Capacity of @p outSpans.
/// @return Number of copied elements (`keyView.count()`).
/// @invariant Zero heap allocation; copied spans survive subsequent interner mints (`I-3`).
/// @see phase3DecodeChainViews, phase3ChainKeyView.
GL_FORCEINLINE int32_t phase3CopyChainViews(
    const Memory& sourceBlock, IdVecKeyView keyView, ScratchArena& stringArena,
    StrSpan* outSpans, int32_t maxSpans) {
    const int32_t elementCount = keyView.count();
    assert(elementCount >= 0 && elementCount <= maxSpans
        && "phase3CopyChainViews: chain exceeds caller span capacity");
    assert((elementCount == 0 || outSpans != nullptr)
        && "phase3CopyChainViews: destination buffer must not be null");
    for (int32_t elementIndex = 0; elementIndex < elementCount; ++elementIndex) {
        const StrSpan decodedView = sourceBlock.ruleInterner.decodeView(keyView.idAt(elementIndex));
        outSpans[elementIndex] = StrSpan(ScratchString::copyFrom(
            stringArena, decodedView.ptr, decodedView.len));
    }
    return elementCount;
}

/// @brief Build a flat positive atom on a transient scratch frame and probe `elementKnownAtOrAbove`.
/// @details Rewinds @p stringArena before returning so callers never leak transient probe strings.
/// @param equivalenceQueries Equivalence query façade.
/// @param mb                 Owning logical block.
/// @param stringArena        Worker string scratch arena.
/// @param predName           Predicate name span.
/// @param arguments          Argument spans (`arity` entries).
/// @param arity              Number of arguments.
/// @param scope              Non-zero validity scope id.
/// @return `true` iff the formatted atom is known at or above @p scope.
/// @invariant Zero heap allocation; leaves @p stringArena at its entry cursor.
/// @see phase3SignedAtomKnownAtOrAbove, phase3BuildFlatAtom.
GL_FORCEINLINE bool phase3FlatAtomKnownAtOrAbove(
    EquivalenceQueries& equivalenceQueries, Memory& mb, ScratchArena& stringArena,
    StrSpan predName, const StrSpan* arguments, int32_t arity, NameId scope) {
    assert(scope != 0 && arity >= 0 && (arity == 0 || arguments != nullptr)
        && "phase3FlatAtomKnownAtOrAbove: valid scope, arity, and arguments required");
    ScratchScope probeFrame(stringArena);
    const ScratchString atomString = phase3BuildFlatAtom(stringArena, predName, arguments, arity);
    return equivalenceQueries.elementKnownAtOrAbove(StrSpan(atomString), scope, mb);
}

/// @brief Build a signed flat atom on a transient scratch frame and probe `elementKnownAtOrAbove`.
/// @details Rewinds @p stringArena before returning so callers never leak transient probe strings.
/// @param equivalenceQueries Equivalence query façade.
/// @param mb                 Owning logical block.
/// @param stringArena        Worker string scratch arena.
/// @param negated            Whether to prefix `!`.
/// @param predName           Predicate name span.
/// @param arguments          Argument spans (`arity` entries).
/// @param arity              Number of arguments.
/// @param scope              Non-zero validity scope id.
/// @return `true` iff the formatted signed atom is known at or above @p scope.
/// @invariant Zero heap allocation; leaves @p stringArena at its entry cursor.
/// @see phase3FlatAtomKnownAtOrAbove, phase3BuildSignedFlatAtom.
GL_FORCEINLINE bool phase3SignedAtomKnownAtOrAbove(
    EquivalenceQueries& equivalenceQueries, Memory& mb, ScratchArena& stringArena,
    bool negated, StrSpan predName, const StrSpan* arguments, int32_t arity, NameId scope) {
    assert(scope != 0 && arity >= 0 && (arity == 0 || arguments != nullptr)
        && "phase3SignedAtomKnownAtOrAbove: valid scope, arity, and arguments required");
    ScratchScope probeFrame(stringArena);
    const ScratchString atomString = phase3BuildSignedFlatAtom(
        stringArena, negated, predName, arguments, arity);
    return equivalenceQueries.elementKnownAtOrAbove(StrSpan(atomString), scope, mb);
}

/// @brief Locate the unique anchor premise inside `elements[0..premiseCount)`.
/// @details Scans sequentially via `AdmissionPolicy::isAnchorSpan`.
/// @param elements     Rule element spans (premises at indices `[0, premiseCount)`).
/// @param premiseCount Number of premises to inspect (`>= 0`).
/// @return `-1` when no anchor premise exists, the unique index in `[0, premiseCount)` when one exists,
///         or `-2` when two or more anchor premises exist.
/// @invariant Pure read; allocates nothing.
GL_FORCEINLINE int32_t phase3FindSingleAnchorIndex(const StrSpan* elements, int32_t premiseCount) {
    assert(premiseCount >= 0 && (premiseCount == 0 || elements != nullptr)
        && "phase3FindSingleAnchorIndex: premiseCount and pointer must agree");
    int32_t anchorIndex = -1;
    for (int32_t premiseIndex = 0; premiseIndex < premiseCount; ++premiseIndex) {
        if (!AdmissionPolicy::isAnchorSpan(elements[premiseIndex])) continue;
        if (anchorIndex >= 0) return -2;
        anchorIndex = premiseIndex;
    }
    return anchorIndex;
}

/// @brief Return whether @p rawSpan is a syntactically trivial negated equality `!(=[x,x])`.
/// @details Checks minimum length `5`, leading `!`, predicate `=`, binary arity, and identical argument spans.
/// @param rawSpan Premise span to inspect.
/// @return `true` iff @p rawSpan is `!(=[x,x])`.
/// @invariant Pure read; allocates nothing.
GL_FORCEINLINE bool phase3IsTrivialNegatedEqSpan(StrSpan rawSpan) {
    if (rawSpan.len < 5 || rawSpan.ptr[0] != '!'
        || !equalSpans(extractExpressionSpan(rawSpan), StrSpan("=", 1))) {
        return false;
    }
    StrSpan eqArguments[ExecutionParameters::MAX_ARITY];
    const int32_t eqArgCount = getArgsSpans(rawSpan, eqArguments, ExecutionParameters::MAX_ARITY);
    return eqArgCount == 2 && equalSpans(eqArguments[0], eqArguments[1]);
}

/// @brief Pack a @ref Phase3TwoInputSlotCandidate into @p outputChars.
/// @details Appends @p scopeSpan, @p core, and every non-marked argument span in `candidateArgs[0..3]`.
/// @param outputChars   Backing paged character buffer.
/// @param scopeSpan     Validity scope spelling.
/// @param core          Operator predicate core spelling.
/// @param scopeId       Validity scope id.
/// @param markedSlot    Index (`0..3`) holding the `marker` slot.
/// @param in0           First input slot index.
/// @param in1           Second input slot index.
/// @param outIdx        Output slot index.
/// @param opIdx         Operation selector slot index.
/// @param isComm        Whether the operation is declared commutative.
/// @param candidateArgs Four canonical argument spans.
/// @return Populated @ref Phase3TwoInputSlotCandidate.
/// @invariant Zero heap allocation.
GL_FORCEINLINE Phase3TwoInputSlotCandidate phase3MakeTwoInputSlotCandidate(
    PagedVector<char>& outputChars, StrSpan scopeSpan, StrSpan core, NameId scopeId,
    int32_t markedSlot, int32_t in0, int32_t in1, int32_t outIdx, int32_t opIdx,
    bool isComm, const StrSpan candidateArgs[4]) {
    assert(markedSlot >= 0 && markedSlot < 4
        && "phase3MakeTwoInputSlotCandidate: markedSlot must lie in [0, 4)");
    assert(candidateArgs != nullptr
        && "phase3MakeTwoInputSlotCandidate: candidateArgs must not be null");
    Phase3TwoInputSlotCandidate candidate{};
    candidate.scope = phase3AppendSlice(outputChars, scopeSpan);
    candidate.core = phase3AppendSlice(outputChars, core);
    candidate.scopeId = scopeId;
    candidate.markedSlot = markedSlot;
    candidate.in0 = in0;
    candidate.in1 = in1;
    candidate.outIdx = outIdx;
    candidate.opIdx = opIdx;
    candidate.isComm = isComm;
    for (int32_t slotIndex = 0; slotIndex < 4; ++slotIndex) {
        candidate.args[slotIndex] = (slotIndex == markedSlot)
            ? PagedCharSlice{ 0, 0 }
            : phase3AppendSlice(outputChars, candidateArgs[slotIndex]);
    }
    return candidate;
}

/// @brief Probe parked demand existence for @p demandSpan and, when commutative, its swapped-input twin.
/// @details Evaluates @p hasParked(@p demandSpan) first; only when it returns `false` and @p isComm is `true`
///          does it swap `(in0, in1)`, format the twin atom on @p stringArena, and probe @p hasParked again.
/// @tparam HasParkedFn Predicate `bool(StrSpan)`.
/// @param opCore        Operator predicate core span.
/// @param in0           First input slot index.
/// @param in1           Second input slot index.
/// @param candidateArgs Four argument spans matching @p demandSpan.
/// @param demandSpan    Pre-formatted direct demand atom span.
/// @param isComm        Whether `(in0, in1)` are commutative.
/// @param stringArena   Worker string scratch arena for formatting the twin atom.
/// @param hasParked     Callback probing whether a raw demand span is parked.
/// @return `true` iff the direct demand (or its commutative twin) is parked.
/// @invariant Zero heap allocation.
template <typename HasParkedFn>
GL_FORCEINLINE bool phase3HasParkedWithCommutativeTwin(
    StrSpan opCore, int32_t in0, int32_t in1, const StrSpan candidateArgs[4],
    StrSpan demandSpan, bool isComm, ScratchArena& stringArena, HasParkedFn&& hasParked) {
    assert(candidateArgs != nullptr && in0 >= 0 && in0 < 4 && in1 >= 0 && in1 < 4
        && "phase3HasParkedWithCommutativeTwin: valid candidateArgs and input slot indices required");
    if (hasParked(demandSpan)) return true;
    if (!isComm) return false;
    StrSpan twinArgs[4] = { candidateArgs[0], candidateArgs[1], candidateArgs[2], candidateArgs[3] };
    std::swap(twinArgs[in0], twinArgs[in1]);
    const ScratchString twinAtom = phase3BuildFlatAtom(stringArena, opCore, twinArgs, 4);
    return hasParked(StrSpan(twinAtom));
}

/// @brief Build a sorted, deduplicated index order using a single three-way comparator.
/// @details Calls @ref phase3BuildSortedOrder with `compare(a, b) < 0` and @ref phase3CompactSortedUnique
///          with `compare(prev, cur) == 0`. Use only when sorting and uniqueness share identical keys.
/// @tparam CompareFn Three-way comparator `int(int32_t, int32_t)`.
/// @param genArena       Container scratch arena owning the returned permutation.
/// @param count          Element count (`>= 0`).
/// @param uniqueCountOut Receives the compacted unique element count.
/// @param compare        Three-way strict-weak-ordering comparator.
/// @return Pointer to the compacted index array of length @p uniqueCountOut, or `nullptr` when `count == 0`.
/// @invariant Zero heap allocation.
/// @see phase3BuildSortedOrder, phase3CompactSortedUnique.
template <typename CompareFn>
GL_FORCEINLINE int32_t* phase3SortDedupByComparator(
    ScratchArena& genArena, int32_t count, int32_t& uniqueCountOut, CompareFn&& compare) {
    assert(count >= 0 && "phase3SortDedupByComparator: count must be non-negative");
    if (count == 0) {
        uniqueCountOut = 0;
        return nullptr;
    }
    int32_t* order = phase3BuildSortedOrder(genArena, count, [&](int32_t left, int32_t right) {
        return compare(left, right) < 0;
    });
    uniqueCountOut = phase3CompactSortedUnique(order, count, [&](int32_t previous, int32_t current) {
        return compare(previous, current) == 0;
    });
    return order;
}

/// @brief Return total queued statements across same-iteration, next-iteration, and replay internal mail.
/// @details Sums `sameIterationInternalMail`, `nextIterationInternalMail`, and optional `replayMailDuringAbsorb`.
/// @param mb Owning logical block.
/// @return Total statement count across internal mail channels.
/// @invariant Pure read; allocates nothing.
GL_FORCEINLINE int32_t phase3TotalInternalMailStatements(const Memory& mb) {
    int32_t totalCount = mb.sameIterationInternalMail.statements_.count()
        + mb.nextIterationInternalMail.statements_.count();
    if (mb.replayMailDuringAbsorb != nullptr) {
        totalCount += mb.replayMailDuringAbsorb->statements_.count();
    }
    return totalCount;
}

/// @brief Queued single-marker algebra demand candidate backed by slices in a caller-owned buffer.
/// @details Holds the canonicalized demand key, predicate slice, scope metadata, sign flag, arity,
///          and `marker` argument index enqueued by @ref phase3TryAppendSingleMarkerDemandCandidate
///          for sorted deduplication and replay at local quiescence.
struct Phase3SingleMarkerDemandCandidate {
    NameId scopeId;
    bool negated;
    int32_t arity;
    int32_t markerSlot;
    PagedCharSlice scopeText;
    PagedCharSlice pred;
    PagedCharSlice demandText;
};

/// @brief Admit and replay one parked integration demand when absent and backed by a parked template.
/// @details Checks `admissionSetIntegration` and `rejectedMapIntegration` at or above @p scopeId, mints
///          into `admissionSetIntegration`, invokes `revisitRejectedIntegration2`, and raises
///          `mb.mutatedThisBurst` unconditionally when @p requireMailGrowth is `false` or only when
///          @ref phase3TotalInternalMailStatements grows when `true`.
/// @tparam RejectedSourceReplayT Replay driver providing `revisitRejectedIntegration2`.
/// @param mb                   Owning logical block.
/// @param canonicalTemplates   Template matcher for canonical-set and park lookups.
/// @param rejectedSourceReplay Replay driver for `rejectedMapIntegration`.
/// @param strArena             Worker string scratch arena.
/// @param keySpan              Marked demand key span.
/// @param scopeSpan            Validity scope spelling.
/// @param scopeId              Non-zero validity scope id.
/// @param requireMailGrowth    When `true`, sets `mb.mutatedThisBurst` and returns `true` only if internal mail grew.
/// @return `true` iff the demand was filed (and, if @p requireMailGrowth, grew internal mail).
/// @invariant Zero heap allocation; asserts `scopeId != 0`.
/// @see phase3TotalInternalMailStatements, phase3HasParkedTemplateAtOrAbove.
template <typename RejectedSourceReplayT>
GL_FORCEINLINE bool phase3TryFileIntegrationDemand(
    Memory& mb, CanonicalTemplateMatcher& canonicalTemplates,
    RejectedSourceReplayT& rejectedSourceReplay, ScratchArena& strArena,
    StrSpan keySpan, StrSpan scopeSpan, NameId scopeId, bool requireMailGrowth) {
    assert(scopeId != 0 && "phase3TryFileIntegrationDemand: scopeId must be non-zero");
    if (canonicalTemplates.canonicalTemplatePresent(
            mb, mb.overallHashMemory.admissionSetIntegration,
            mb.lbMemory.canonicalUses.integrationSetMatches, keySpan, scopeSpan)) {
        return false;
    }
    if (!phase3HasParkedTemplateAtOrAbove(mb, canonicalTemplates,
            mb.overallHashMemory.rejectedMapIntegration,
            mb.lbMemory.canonicalUses.integrationParkMatches,
            keySpan, scopeSpan, scopeId, strArena)) {
        return false;
    }
    const int32_t beforeMailCount = requireMailGrowth ? phase3TotalInternalMailStatements(mb) : 0;
    const int64_t setKey = mintTemplateKey(mb.templateInterner, mb.nameMap, keySpan, scopeSpan);
    mb.overallHashMemory.admissionSetIntegration.mint(setKey);
    rejectedSourceReplay.revisitRejectedIntegration2(keySpan, mb, scopeSpan, /*demandKnown=*/true);
    if (!requireMailGrowth) {
        mb.mutatedThisBurst = true;
        return true;
    }
    if (phase3TotalInternalMailStatements(mb) > beforeMailCount) {
        mb.mutatedThisBurst = true;
        return true;
    }
    return false;
}

/// @brief Canonicalize a single-marker demand key at @p scopeId, enforce witness budgets, and enqueue it.
/// @details Builds the canonical admission text via `CanonicalTemplateMatcher::canonicalAdmissionText`,
///          checks @ref phase3WithinWitnessBudgets, and appends a @ref Phase3SingleMarkerDemandCandidate
///          into @p candidates backed by @p candChars.
/// @param mb                 Owning logical block.
/// @param admissionPolicy    Witness-budget policy evaluator.
/// @param canonicalizer      Canonicalizer initializing @p scopeId's class view.
/// @param canonicalTemplates Template matcher canonicalizing @p rawDemandKey.
/// @param parameters         Execution witness budgets.
/// @param strArena           Worker string scratch arena.
/// @param candChars          Backing character buffer for candidate slices.
/// @param scopeId            Non-zero minimal valid scope id for the demand.
/// @param negated            Whether the demand atom carries a leading `!`.
/// @param arity              Positive predicate arity.
/// @param markerSlot         Argument index in `[0, arity)` carrying `marker`.
/// @param predSlice          Predicate slice inside @p candChars.
/// @param rawDemandKey       Uncanonicalized single-marker demand span.
/// @param candidates         Destination candidate vector.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts `scopeId != 0`, `arity > 0`, and `0 <= markerSlot < arity`.
/// @see phase3WithinWitnessBudgets, Phase3SingleMarkerDemandCandidate.
GL_FORCEINLINE void phase3TryAppendSingleMarkerDemandCandidate(
    Memory& mb, const AdmissionPolicy& admissionPolicy, Canonicalizer& canonicalizer,
    CanonicalTemplateMatcher& canonicalTemplates, const ProverParameters& parameters,
    ScratchArena& strArena, PagedVector<char>& candChars, NameId scopeId, bool negated,
    int32_t arity, int32_t markerSlot, PagedCharSlice predSlice, StrSpan rawDemandKey,
    PagedVector<Phase3SingleMarkerDemandCandidate>& candidates) {
    assert(scopeId != 0 && arity > 0 && markerSlot >= 0 && markerSlot < arity
        && "phase3TryAppendSingleMarkerDemandCandidate: valid scopeId, arity, and markerSlot required");
    canonicalizer.initializeCanonicalScope(mb, scopeId);
    const ScratchString canonicalKey = canonicalTemplates.canonicalAdmissionText(
        mb, rawDemandKey, scopeId, strArena);
    const StrSpan canonicalKeySpan(canonicalKey);
    // The key is canonical at scopeId; its unknowns are counted there (D-1040).
    if (!phase3WithinWitnessBudgets(
            admissionPolicy, parameters, mb, canonicalKeySpan, scopeId, 0, 0)) {
        return;
    }
    Phase3SingleMarkerDemandCandidate candidate{};
    candidate.scopeId = scopeId;
    candidate.negated = negated;
    candidate.arity = arity;
    candidate.markerSlot = markerSlot;
    candidate.scopeText = phase3AppendSlice(candChars, mb.nameMap.decodeView(scopeId));
    candidate.pred = predSlice;
    candidate.demandText = phase3AppendSlice(candChars, canonicalKeySpan);
    candidates.push_back(candidate);
}

/// @brief Three-way unsigned byte comparison between a `PagedCharSlice` and a `StrSpan`.
/// @details Compares byte by byte up to the shorter length, then compares lengths.
/// @param buf Backing paged character buffer.
/// @param sl  Slice inside @p buf.
/// @param sp  Target byte span.
/// @return `-1`, `0`, or `1` (`sl < sp`, `sl == sp`, `sl > sp`).
/// @invariant Pure read; allocates nothing.
inline int phase3CompareSliceToSpan(const PagedVector<char>& buf, PagedCharSlice sl, StrSpan sp) {
    const int32_t minLen = sl.len < sp.len ? sl.len : sp.len;
    for (int32_t k = 0; k < minLen; ++k) {
        const unsigned char ca = static_cast<unsigned char>(buf[sl.off + k]);
        const unsigned char cb = static_cast<unsigned char>(sp.ptr[k]);
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    if (sl.len != sp.len) return sl.len < sp.len ? -1 : 1;
    return 0;
}

/// @brief Binary-search a sorted index array of `PagedCharSlice` entries for exact match @p needle.
/// @details Calls @ref phase3CompareSliceToSpan across `order[0..count)`.
/// @tparam SliceGetter Callable `PagedCharSlice(int32_t idx)`.
/// @param buf       Backing paged character buffer.
/// @param order     Sorted index permutation of length @p count.
/// @param count     Number of entries in @p order (`>= 0`).
/// @param getSlice  Returns the slice for record index `order[mid]`.
/// @param needle    Target byte span to locate.
/// @return `true` iff an entry equal to @p needle exists.
/// @invariant Pure read; allocates nothing; asserts non-negative @p count.
template <typename SliceGetter>
inline bool phase3BinarySearchSlice(const PagedVector<char>& buf, const int32_t* order,
        int32_t count, SliceGetter&& getSlice, StrSpan needle) {
    assert(count >= 0 && (count == 0 || order != nullptr)
        && "phase3BinarySearchSlice: valid count and order pointer required");
    int32_t lo = 0;
    int32_t hi = count;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        const int cmp = phase3CompareSliceToSpan(buf, getSlice(order[mid]), needle);
        if (cmp == 0) return true;
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    return false;
}

/// @brief Compact adjacent duplicate elements of a sorted raw array in place.
/// @details Retains the first element of each equivalence class defined by @p eq.
/// @tparam T  Trivially copyable or assignable element type.
/// @tparam Eq Equivalence predicate `bool(const T& prev, const T& cur)`.
/// @param arr   Sorted array pointer (may be null when @p count `== 0`).
/// @param count Number of elements (`>= 0`).
/// @param eq    Adjacent-equality predicate.
/// @return New compacted length in `[0, count]`.
/// @invariant Zero allocation; asserts non-negative @p count.
template <typename T, typename Eq>
inline int32_t phase3CompactSortedUniqueArray(T* arr, int32_t count, Eq&& eq) {
    assert(count >= 0 && (count == 0 || arr != nullptr)
        && "phase3CompactSortedUniqueArray: valid count and array pointer required");
    int32_t uniqueN = 0;
    for (int32_t k = 0; k < count; ++k) {
        if (uniqueN == 0 || !eq(arr[uniqueN - 1], arr[k])) {
            arr[uniqueN++] = arr[k];
        }
    }
    return uniqueN;
}

/// @brief Intern a variable token in a small linear array, asserting capacity on insertion.
/// @details Searches `varNames[0..varCount)` for exact span equality; appends when absent.
/// @param varNames Caller-owned array of length @p varCap.
/// @param varCount In/out count of interned variables.
/// @param varCap   Maximum capacity (`> 0`).
/// @param token    Variable token span to look up or intern.
/// @param ctxMsg   Assertion failure message on overflow.
/// @return Non-negative variable slot index in `[0, varCount)`.
/// @invariant Zero allocation; asserts `varCount < varCap` when minting.
inline int16_t phase3InternVar(StrSpan* varNames, int32_t& varCount, int32_t varCap,
        StrSpan token, const char* ctxMsg) {
    for (int32_t v = 0; v < varCount; ++v) {
        if (equalSpans(varNames[v], token)) return static_cast<int16_t>(v);
    }
    assert(varCount < varCap && ctxMsg);
    const int16_t slot = static_cast<int16_t>(varCount);
    varNames[varCount++] = token;
    return slot;
}

/// @brief Unpacked arity-4 configured two-input operator metadata and argument spans.
struct Phase3Arity4Op {
    StrSpan core;
    int32_t in0;
    int32_t in1;
    int32_t outIdx;
    int32_t opIdx;
    StrSpan args[4];
};

/// @brief Unpack an arity-4 configured two-input operator atom into @p out.
/// @details Asserts the entity has a `StaticCoreConfig` of arity `4` with `2` inputs and `1`
///          output, and that `getArgsSpans` extracts `4` arguments.
/// @param cfg    Static core configuration of the arity-4 operator (nullable; asserted non-null).
/// @param atom   Flat arity-4 operator atom span.
/// @param opIdx  Operation slot index supplied by caller qualification.
/// @param out    Receives unpacked metadata and argument spans.
/// @param ctxMsg Assertion failure message on malformed config or arity mismatch.
/// @return Nothing.
/// @invariant Zero allocation; asserts config and arity contract (Rule 19).
inline void phase3ExtractArity4Op(const StaticCoreConfig* cfg, StrSpan atom,
        int32_t opIdx, Phase3Arity4Op& out, const char* ctxMsg) {
    out.core = extractExpressionSpan(atom);
    assert(cfg != nullptr && cfg->arity == 4
        && cfg->inputIndices.size() == 2 && cfg->outputIndices.size() == 1 && ctxMsg);
    const int32_t argN = getArgsSpans(atom, out.args, 4);
    assert(argN == 4 && ctxMsg);
    (void)argN;
    out.in0 = cfg->inputIndices[0];
    out.in1 = cfg->inputIndices[1];
    out.outIdx = cfg->outputIndices[0];
    out.opIdx = opIdx;
}

/// @brief Check whether a known arity-4 operator row matches `(op, in0, in1)` modulo @p scope.
/// @details Verifies canonical equivalence on @p opIdx and both input slots (permitting swapped
///          inputs when @p isComm holds).
/// @param mb                 Owning logical block.
/// @param canonicalizer      Canonicalizer helper.
/// @param canonicalTemplates Canonical template matcher.
/// @param rowArgs            Four argument spans of the known row.
/// @param in0                First input slot index.
/// @param in1                Second input slot index.
/// @param opIdx              Operation selector slot index.
/// @param a0                 Expected first input span.
/// @param a1                 Expected second input span.
/// @param op                 Expected operation span.
/// @param isComm             When true, permits swapped `(a0, a1)` matching.
/// @param scope              Target visibility scope id.
/// @return `true` iff the row matches.
/// @invariant Zero heap allocation.
inline bool phase3Arity4OpRowMatches(Memory& mb, Canonicalizer& canonicalizer,
        CanonicalTemplateMatcher& canonicalTemplates, const StrSpan rowArgs[4],
        int32_t in0, int32_t in1, int32_t opIdx, StrSpan a0, StrSpan a1, StrSpan op,
        bool isComm, NameId scope) {
    if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, rowArgs[opIdx], op, scope)) {
        return false;
    }
    if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, rowArgs[in0], a0, scope)
        && phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, rowArgs[in1], a1, scope)) {
        return true;
    }
    return isComm
        && phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, rowArgs[in0], a1, scope)
        && phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, rowArgs[in1], a0, scope);
}

/// @brief Enforce witness budgets and append a `Phase3TwoInputOpCandidate` onto @p candidates.
/// @details Optionally swaps `(d0, d1)` into canonical byte order when @p commCanon && @p isComm,
///          formats the single-marker demand atom on @p strArena, checks
///          @ref phase3WithinWitnessBudgets, and appends slices into @p candChars.
/// @param mb              Owning logical block.
/// @param admissionPolicy Policy providing pattern counting.
/// @param parameters      Execution witness budgets.
/// @param strArena        Worker string scratch arena.
/// @param candChars       Backing character buffer for candidate slices.
/// @param candidates      Output candidate vector.
/// @param scope           Target visibility scope id.
/// @param core            Operator predicate core span.
/// @param in0             First input slot index.
/// @param in1             Second input slot index.
/// @param outIdx          Output slot index.
/// @param opIdx           Operation selector slot index.
/// @param d0              First input demand token.
/// @param d1              Second input demand token.
/// @param op              Operation demand token.
/// @param commCanon       When true and @p isComm, sorts `(d0, d1)` in byte order.
/// @param isComm          Whether the operation is commutative.
/// @param iterMargin      Iteration-budget margin (`0` or `1`).
/// @param secondaryMargin Secondary-variable-budget margin (`0` or `1`).
/// @return `true` iff the candidate passed witness budgets and was appended.
/// @invariant Zero heap allocation.
inline bool phase3QueueTwoInputOpDemand(Memory& mb, const AdmissionPolicy& admissionPolicy,
        const ProverParameters& parameters, ScratchArena& strArena,
        PagedVector<char>& candChars, PagedVector<Phase3TwoInputOpCandidate>& candidates,
        NameId scope, StrSpan core, int32_t in0, int32_t in1, int32_t outIdx, int32_t opIdx,
        StrSpan d0, StrSpan d1, StrSpan op, bool commCanon, bool isComm,
        int32_t iterMargin, int32_t secondaryMargin) {
    StrSpan arg0 = d0;
    StrSpan arg1 = d1;
    if (commCanon && isComm && compareSpans(arg1, arg0) < 0) std::swap(arg0, arg1);
    ScratchScope budgetFrame(strArena);
    StrSpan demandArgs[4];
    demandArgs[in0] = arg0;
    demandArgs[in1] = arg1;
    demandArgs[outIdx] = StrSpan("marker", 6);
    demandArgs[opIdx] = op;
    const ScratchString demandAtom = phase3BuildFlatAtom(strArena, core, demandArgs, 4);
    if (!phase3WithinWitnessBudgets(admissionPolicy, parameters, mb, StrSpan(demandAtom),
            scope, iterMargin, secondaryMargin)) {
        return false;
    }
    candidates.push_back(Phase3TwoInputOpCandidate{
        phase3AppendSlice(candChars, mb.nameMap.decodeView(scope)),
        phase3AppendSlice(candChars, core),
        phase3AppendSlice(candChars, arg0),
        phase3AppendSlice(candChars, arg1),
        phase3AppendSlice(candChars, op),
        scope, in0, in1, opIdx, isComm
    });
    return true;
}

/// @brief Probe whether `!(=[a,b])` or `!(=[b,a])` is known at or above @p scope.
/// @details Builds both orientations on a transient @p strArena frame and probes
///          `equivalenceQueries.elementKnownAtOrAbove`.
/// @param equivalenceQueries Equivalence query façade.
/// @param mb                 Owning logical block.
/// @param strArena           Worker string scratch arena.
/// @param a                  First argument span.
/// @param b                  Second argument span.
/// @param scope              Target validity scope id.
/// @return `true` iff either orientation of the negated equality is known at or above @p scope.
/// @invariant Zero heap allocation; restores @p strArena cursor.
inline bool phase3IsNegEqPairKnown(EquivalenceQueries& equivalenceQueries, Memory& mb,
        ScratchArena& strArena, StrSpan a, StrSpan b, NameId scope) {
    ScratchScope eqCheckFrame(strArena);
    const StrSpan eqPred("=", 1);
    const StrSpan p1[2] = { a, b };
    const StrSpan p2[2] = { b, a };
    const ScratchString neg1 = phase3BuildSignedFlatAtom(strArena, true, eqPred, p1, 2);
    const ScratchString neg2 = phase3BuildSignedFlatAtom(strArena, true, eqPred, p2, 2);
    return equivalenceQueries.elementKnownAtOrAbove(StrSpan(neg1), scope, mb)
        || equivalenceQueries.elementKnownAtOrAbove(StrSpan(neg2), scope, mb);
}

/// @brief Visit visible rule chains in both @p mb and its active cumulative theorem store.
/// @details Iterates local `originals` up to its count passing @ref phase3LocalChainVisible and,
///          when @p store is active, iterates store `originals` up to `store.storeEnd` passing
///          @ref phase3StoreChainAllowed.
/// @tparam Fn Callable `void(const Memory& src, int32_t chainId, bool fromStore, IdVecKeyView kv)`.
/// @param mb          Owning logical block.
/// @param store       Resolved theorem-store segment.
/// @param localFilter Owner filter for local chains (ignored when @p filterLocal is false).
/// @param filterLocal When true, requires @ref phase3LocalChainVisible with `targetScope = 0`.
/// @param fn          Callback invoked for each visible chain.
/// @return Nothing.
/// @invariant Pure read; allocates nothing.
template <typename Fn>
inline void phase3ForEachVisibleOriginalChain(const Memory& mb, const Phase3StoreView& store,
        Phase3OwnerFilter localFilter, bool filterLocal, Fn&& fn) {
    const auto scan = [&](const Memory& src, int32_t maxChain, bool fromStore) {
        const auto& orig = src.overallHashMemory.originals;
        for (int32_t chainId = 1; chainId <= maxChain; ++chainId) {
            if (fromStore) {
                if (!phase3StoreChainAllowed(mb, store, chainId)) continue;
            } else if (filterLocal && !phase3LocalChainVisible(mb, chainId, 0, localFilter)) {
                continue;
            }
            fn(src, chainId, fromStore, viewIdVecKey(orig.inner().keyAt(chainId)));
        }
    };
    scan(mb, mb.overallHashMemory.originals.count(), false);
    if (store.storeBlock != nullptr && store.storeEnd > 0) {
        scan(*store.storeBlock, store.storeEnd, true);
    }
}

/// @brief Integer-compiled flat rule atom (`argVar[a] < 0` marks fixed `argFixed[a]`).
struct Phase3CompiledAtom {
    int32_t predId;
    int32_t arity;
    bool negated;
    bool isTypingIn;
    bool isNegEq;
    int32_t predBucketId;
    int16_t argVar[ExecutionParameters::MAX_ARITY];
    int32_t argFixed[ExecutionParameters::MAX_ARITY];
};

/// @brief Compile a flat atom into a @ref Phase3CompiledAtom using caller intern callbacks.
/// @details Resolves the predicate via @p internPred, `u_` constants via @p internFixed
///          (returning `false` if @p internFixed returns `0`), and variable tokens via
///          `varNames[0..ruleVarN)` bounded by @p maxVars.
/// @tparam InternPredFn  Callable `int32_t(StrSpan)` (`0` aborts compilation).
/// @tparam InternFixedFn Callable `int32_t(StrSpan)` (`0` aborts compilation).
/// @param rawElem      Positive flat atom span (caller strips any leading `!`).
/// @param negated      Whether the original atom carried `!`.
/// @param varNames     Rule variable table.
/// @param ruleVarN     In/out variable count.
/// @param maxVars      Capacity of @p varNames.
/// @param internPred   Predicate interning/lookup callback.
/// @param internFixed  Fixed constant interning/lookup callback.
/// @param out          Destination compiled atom.
/// @return `true` iff compilation succeeded.
/// @invariant Zero heap allocation.
template <typename InternPredFn, typename InternFixedFn>
inline bool phase3CompileAtom(StrSpan rawElem, bool negated, StrSpan* varNames,
        int32_t& ruleVarN, int32_t maxVars, InternPredFn&& internPred,
        InternFixedFn&& internFixed, Phase3CompiledAtom& out) {
    const StrSpan pred = extractExpressionSpan(rawElem);
    if (pred.empty()) return false;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t arity = getArgsSpans(rawElem, args, ExecutionParameters::MAX_ARITY);
    if (arity <= 0 || arity >= 128) return false;
    const int32_t predId = internPred(pred);
    if (predId == 0) return false;
    out.predId = predId;
    out.arity = arity;
    out.negated = negated;
    out.isTypingIn = !negated && arity == 2 && equalSpans(pred, StrSpan("in", 2));
    out.isNegEq = negated && arity == 2 && equalSpans(pred, StrSpan("=", 1));
    out.predBucketId = 0;
    for (int32_t a = 0; a < arity; ++a) {
        const StrSpan tok = args[a];
        if (startsWithSpan(tok, "u_", 2)) {
            const int32_t fid = internFixed(stripUPrefixSpan(tok));
            if (fid == 0) return false;
            out.argVar[a] = -1;
            out.argFixed[a] = fid;
        } else {
            int16_t vi = -1;
            for (int32_t v = 0; v < ruleVarN; ++v) {
                if (equalSpans(varNames[v], tok)) {
                    vi = static_cast<int16_t>(v);
                    break;
                }
            }
            if (vi < 0) {
                if (ruleVarN >= maxVars) return false;
                vi = static_cast<int16_t>(ruleVarN);
                varNames[ruleVarN++] = tok;
            }
            out.argVar[a] = vi;
            out.argFixed[a] = 0;
        }
    }
    return true;
}

/// @brief Known positive `main` anchor atom backed by `PagedCharSlice` records.
struct Phase3MainAnchorSlice {
    int32_t arity;
    PagedCharSlice predSlice;
    PagedCharSlice textSlice;
    PagedCharSlice argSlices[ExecutionParameters::MAX_ARITY];
};

/// @brief Collect known positive flat `main` anchor atoms into @p outAnchors.
/// @details Optionally stores parsed argument slices when @p storeArgs is true.
/// @param mb         Owning logical block.
/// @param textBuf    Backing paged character buffer.
/// @param outAnchors Output vector of anchor entries.
/// @param storeArgs  When true, populates `argSlices[0..arity)`.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts encoded arity matches parsed arguments when @p storeArgs.
inline void phase3CollectMainAnchorSlices(const Memory& mb, PagedVector<char>& textBuf,
        PagedVector<Phase3MainAnchorSlice>& outAnchors, bool storeArgs) {
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.isAnchor == 0 || row.validityId != NameMap::MAIN_ID || row.negation != 0) continue;
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) {
            continue;
        }
        const StrSpan raw = mb.nameMap.decodeView(row.originalId);
        if (!phase3IsFlatAtom(raw)) continue;
        const StrSpan pred = extractExpressionSpan(raw);
        if (pred.empty()) continue;
        Phase3MainAnchorSlice ma{};
        ma.arity = row.arity;
        ma.predSlice = phase3AppendSlice(textBuf, pred);
        ma.textSlice = phase3AppendSlice(textBuf, raw);
        if (storeArgs) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(raw, args, ExecutionParameters::MAX_ARITY);
            assert(argN == row.arity && "phase3CollectMainAnchorSlices: anchor arity mismatch");
            (void)argN;
            for (int32_t a = 0; a < row.arity; ++a) {
                ma.argSlices[a] = phase3AppendSlice(textBuf, args[a]);
            }
        }
        outAnchors.push_back(ma);
    }
}

/// @brief Match a premise's arguments against @p rowArgs and optionally commit newly bound variables.
/// @details Validates fixed arguments (`argVar[a] < 0`), already-bound variables, and repeated
///          occurrences of newly bound variables within the same premise. When all arguments match
///          and @p boundVarsOut is non-null, writes newly bound variables into @p boundCanon and
///          records their indices in @p boundVarsOut / @p boundCountOut.
/// @param arity         Premise arity (`0 <= arity <= ExecutionParameters::MAX_ARITY`).
/// @param argVar        Variable index per slot, or `-1` for fixed constants.
/// @param argFixed      Canonical fixed argument id per slot when `argVar[a] < 0`.
/// @param rowArgs       Candidate row's canonical argument ids.
/// @param boundCanon    In-out variable-to-canonical-id array (`0` denotes unbound).
/// @param boundVarsOut  Optional output array capturing newly bound variable indices.
/// @param boundCountOut Optional output count corresponding to @p boundVarsOut.
/// @return True iff @p rowArgs satisfies all fixed, bound, and repeated-variable constraints.
/// @invariant Zero heap allocation; never mutates @p boundCanon on failure.
inline bool phase3MatchAndBindPremise(int32_t arity, const int16_t* argVar,
        const NameId* argFixed, const NameId* rowArgs, NameId* boundCanon,
        int16_t* boundVarsOut = nullptr, int32_t* boundCountOut = nullptr) {
    assert(arity >= 0 && arity <= ExecutionParameters::MAX_ARITY
        && "phase3MatchAndBindPremise: arity exceeds MAX_ARITY");
    assert((boundVarsOut == nullptr) == (boundCountOut == nullptr)
        && "phase3MatchAndBindPremise: boundVarsOut and boundCountOut must be paired");
    int16_t localVar[ExecutionParameters::MAX_ARITY];
    NameId localBound[ExecutionParameters::MAX_ARITY];
    int32_t localN = 0;
    for (int32_t a = 0; a < arity; ++a) {
        const NameId rowArg = rowArgs[a];
        const int16_t v = argVar[a];
        if (v < 0) {
            if (argFixed[a] != rowArg) return false;
        } else if (boundCanon[v] != 0) {
            if (boundCanon[v] != rowArg) return false;
        } else {
            bool matchedLocal = false;
            for (int32_t k = 0; k < localN; ++k) {
                if (localVar[k] == v) {
                    if (localBound[k] != rowArg) return false;
                    matchedLocal = true;
                    break;
                }
            }
            if (!matchedLocal) {
                localVar[localN] = v;
                localBound[localN] = rowArg;
                ++localN;
            }
        }
    }
    if (boundVarsOut != nullptr) {
        for (int32_t k = 0; k < localN; ++k) {
            boundCanon[localVar[k]] = localBound[k];
            boundVarsOut[k] = localVar[k];
        }
        *boundCountOut = localN;
    }
    return true;
}

/// @brief Per-canonical-id multiplicity tally of distinct variables and fixed constants.
struct Phase3SlotCount {
    NameId canonId;
    int32_t varCount;
    int32_t fixedCount;
};

/// @brief Tally one variable or fixed canonical argument occurrence into @p slots.
/// @details Increments the matching entry's `varCount` or `fixedCount`, or appends a new entry
///          when @p canonId has not been seen yet (asserting @p len < @p cap).
/// @param slots   Caller-owned tally array of capacity @p cap.
/// @param len     In-out count of populated entries in @p slots.
/// @param cap     Maximum capacity of @p slots.
/// @param canonId Non-zero canonical argument identifier.
/// @param isVar   True for a rule variable slot; false for a fixed constant slot.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts non-zero @p canonId and capacity bound.
inline void phase3AddSlotCount(Phase3SlotCount* slots, int32_t& len, int32_t cap,
        NameId canonId, bool isVar) {
    assert(canonId != 0 && "phase3AddSlotCount: canonId must be non-zero");
    for (int32_t i = 0; i < len; ++i) {
        if (slots[i].canonId == canonId) {
            if (isVar) ++slots[i].varCount;
            else ++slots[i].fixedCount;
            return;
        }
    }
    assert(len < cap && "phase3AddSlotCount: canonical slot count cap exceeded");
    slots[len++] = Phase3SlotCount{ canonId, isVar ? 1 : 0, isVar ? 0 : 1 };
}

/// @brief Deduplicated canonical flat row stored inside @ref Phase3CanonTable.
struct Phase3CanonRow {
    NameId predId;
    int32_t neg;
    int32_t arity;
    NameId scopeId;
    int32_t scopeAncLen;
    bool isNonMain;
    NameId args[ExecutionParameters::MAX_ARITY];
    NameId rawArgs[ExecutionParameters::MAX_ARITY];
};

/// @brief Pack `(predId, neg, arity, args[0..arity))` into @p buf as a binary hash key span.
/// @details Writes `(3 + arity)` 32-bit integers into caller-owned @p buf and returns a byte
///          span aliasing @p buf for `ColdHashSet<BytesKeyStore>` lookup or minting.
/// @param buf    Caller-owned buffer of length at least `3 + ExecutionParameters::MAX_ARITY`.
/// @param predId Predicate name identifier.
/// @param neg    Polarity (`0` positive, non-zero negated).
/// @param arity  Atom arity (`0 <= arity <= ExecutionParameters::MAX_ARITY`).
/// @param args   Canonical argument identifiers.
/// @return Byte span covering the packed key inside @p buf.
/// @invariant Pure; zero heap allocation; asserts arity bounds.
inline StrSpan phase3PackCanonRowKey(int32_t* buf, NameId predId, int32_t neg,
        int32_t arity, const NameId* args) {
    assert(arity >= 0 && arity <= ExecutionParameters::MAX_ARITY
        && "phase3PackCanonRowKey: arity exceeds MAX_ARITY");
    buf[0] = static_cast<int32_t>(predId);
    buf[1] = neg != 0 ? 1 : 0;
    buf[2] = arity;
    for (int32_t a = 0; a < arity; ++a) buf[3 + a] = static_cast<int32_t>(args[a]);
    return StrSpan(reinterpret_cast<const char*>(buf),
        (3 + arity) * static_cast<int32_t>(sizeof(int32_t)));
}

/// @brief Per-scope deduplicated canonical flat-fact table with O(1) exact lookup and
///        predicate/argument inverted posting lists.
///
/// @details Replaces duplicated per-sweep `VisRow` / `CanonRow` / `visFactSet` / posting
///          builders across Phase-3 quiescent sweeps (`eq-copy`, `reductio`, and rule-scan
///          demands). Retains the shallowest visible scope for each canonical tuple and marks
///          `isNonMain = false` whenever any visible copy lives at `NameMap::MAIN_ID`.
struct Phase3CanonTable {
    PagedVector<Phase3CanonRow> rows;
    ColdHashSet<BytesKeyStore> rowKeySet;
    ColdHashSet<PodKeyStore<int64_t>> predKeySet;
    PagedVector<Phase3PostingHead> predLists;
    PagedVector<int32_t> predNext;
    ColdHashSet<BytesKeyStore> argKeySet;
    PagedVector<Phase3PostingHead> argLists;
    PagedVector<Phase3PostingNode> argNodes;

    /// @brief Construct an empty canonical row table backed by worker scratch arena @p gArena.
    /// @details Initializes every paged container and hash set against @p gArena and @p dirty.
    /// @param gArena Worker general scratch arena outliving this table.
    /// @param dirty  Dirty-state flag pointer owned by the caller's scratch frame.
    /// @return Nothing.
    /// @invariant Zero heap allocation.
    Phase3CanonTable(ScratchArena& gArena, DirtyState* dirty)
        : rows(&gArena, dirty),
          rowKeySet(&gArena, dirty),
          predKeySet(&gArena, dirty),
          predLists(&gArena, dirty),
          predNext(&gArena, dirty),
          argKeySet(&gArena, dirty),
          argLists(&gArena, dirty),
          argNodes(&gArena, dirty) {}

    /// @brief Populate the table from known flat rows visible at @p scope.
    /// @details Initializes canonical equivalence classes at @p scope, filters rows from
    ///          `mb.intEncodedStatements` by polarity, anchor, contradiction-scope, iteration,
    ///          predicate-set, and visibility predicates, canonicalizes arguments via
    ///          @ref phase3CanonicalIdAt, deduplicates via @ref rowKeySet (keeping the shallowest
    ///          supporting scope and tracking `isNonMain`), and builds posting lists via
    ///          @ref phase3BuildPostingLists when @p buildPostings is true.
    /// @param mb                  Owning logical block.
    /// @param canonicalizer       Canonicalizer resolving representatives at @p scope.
    /// @param scope               Non-zero target validity scope id.
    /// @param gArena              Worker general scratch arena.
    /// @param includeNeg          When true, includes negated flat rows; otherwise positive only.
    /// @param skipAnchors         When true, skips anchor rows (`row.isAnchor != 0`).
    /// @param excludeContraScopes When true, skips rows inside contradiction scopes.
    /// @param maxIter             Maximum `row.maxIteration` allowed (`< 0` disables cap).
    /// @param wantedPreds         Optional set of packed `(predId, neg, arity)` keys to accept.
    /// @param skipClosedOrHypo    When true, skips rows at closed or ignored scopes.
    /// @param keepRawArgs         When true, copies uncanonicalized representative argument ids.
    /// @param buildPostings          When true, builds predicate and per-argument posting lists.
    /// @param allowContradictionView When true, includes rows visible through contradiction views.
    /// @param symmetrizeNegEq        When true and @p includeNeg, also indexes reversed `!(=[b,a])`.
    /// @return Nothing.
    /// @invariant Zero heap allocation; asserts `scope != 0`.
    void build(Memory& mb, Canonicalizer& canonicalizer, NameId scope, ScratchArena& gArena,
            bool includeNeg, bool skipAnchors, bool excludeContraScopes, int32_t maxIter,
            const ColdHashSet<PodKeyStore<int64_t>>* wantedPreds,
            bool skipClosedOrHypo = false, bool keepRawArgs = false,
            bool buildPostings = true, bool allowContradictionView = false,
            bool symmetrizeNegEq = false) {
        assert(scope != 0 && "Phase3CanonTable::build: scope must be non-zero");
        const bool isJoinParentScope = allowContradictionView
            && (scope == mb.stepHeadContradictionScope
                || ScopeSyntax::isFenceLiftingNegatedContradictionScope(mb.nameMap, scope));
        const NameId eqPredId = (includeNeg && symmetrizeNegEq)
            ? mb.nameMap.lookup(StrSpan("=", 1)) : NameId{ 0 };
        canonicalizer.initializeCanonicalScope(mb, scope);
        int32_t keyBuf[3 + ExecutionParameters::MAX_ARITY];
        const auto insertCanonRow = [&](NameId predId, int32_t neg, int32_t arity,
                const NameId* cArgs, const NameId* rArgs, bool rowIsAnc,
                NameId validityId, int32_t ancLen, bool rowNonMain) {
            const StrSpan keySpan = phase3PackCanonRowKey(keyBuf, predId, neg, arity, cArgs);
            const int32_t cid = rowKeySet.mint(keySpan);
            if (cid > rows.size()) {
                Phase3CanonRow cr{};
                cr.predId = predId;
                cr.neg = neg;
                cr.arity = arity;
                cr.scopeId = validityId;
                cr.scopeAncLen = ancLen;
                cr.isNonMain = rowNonMain;
                for (int32_t a = 0; a < arity; ++a) {
                    cr.args[a] = cArgs[a];
                    cr.rawArgs[a] = keepRawArgs ? rArgs[a] : NameId{ 0 };
                }
                rows.push_back(cr);
            } else {
                const Phase3CanonRow& prev = rows[cid - 1];
                const bool prevIsAnc = !allowContradictionView
                    || phase3IsRowVisibleAt(mb, prev.scopeId, scope);
                const bool takeNewScope = (rowIsAnc && !prevIsAnc)
                    || (rowIsAnc == prevIsAnc && ancLen < prev.scopeAncLen);
                const bool clearNonMain = !rowNonMain && prev.isNonMain;
                if (takeNewScope || clearNonMain) {
                    Phase3CanonRow updated = prev;
                    if (takeNewScope) {
                        updated.scopeId = validityId;
                        updated.scopeAncLen = ancLen;
                        if (keepRawArgs) {
                            for (int32_t a = 0; a < arity; ++a) updated.rawArgs[a] = rArgs[a];
                        }
                    }
                    if (clearNonMain) updated.isNonMain = false;
                    rows.setAt(cid - 1, updated);
                }
            }
        };
        for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
            const IntEncodedExpr& row = mb.intEncodedStatements[i];
            if (maxIter >= 0 && row.maxIteration > maxIter) continue;
            if (row.nameId == 0 || row.arity <= 0 || row.arity > ExecutionParameters::MAX_ARITY) {
                continue;
            }
            if (skipAnchors && row.isAnchor != 0) continue;
            if (!includeNeg && row.negation != 0) continue;
            if (skipClosedOrHypo && phase3ScopeClosedOrIgnored(mb, row.validityId)) continue;
            if (excludeContraScopes && phase3IsInsideContradictionScope(mb, row.validityId)) {
                continue;
            }
            const bool rowIsAnc = phase3IsRowVisibleAt(mb, row.validityId, scope);
            if (!rowIsAnc) {
                if (!allowContradictionView) continue;
                const bool seesViaContra = ScopeSyntax::contradictionViewSees(
                    mb.nameMap, scope, row.validityId, mb.stepHeadContradictionScope);
                const bool isDirectChildIf = isJoinParentScope
                    && ScopeSyntax::isIfScope(mb.nameMap, row.validityId)
                    && mb.nameMap.parentOf(row.validityId) == scope;
                if (!seesViaContra && !isDirectChildIf) continue;
            }
            const int32_t neg = row.negation != 0 ? 1 : 0;
            if (wantedPreds != nullptr
                && !wantedPreds->contains(phase3PackPredKey(row.nameId, neg, row.arity))) {
                continue;
            }
            if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) {
                continue;
            }
            const StrSpan raw = mb.nameMap.decodeView(row.originalId);
            bool parsedNeg = false;
            StrSpan posView;
            if (!phase3IsSignedFlatAtom(raw, parsedNeg, posView)) continue;
            (void)parsedNeg;
            (void)posView;

            NameId cArgs[ExecutionParameters::MAX_ARITY];
            for (int32_t a = 0; a < row.arity; ++a) {
                assert(row.argFullId[a] != 0
                    && "Phase3CanonTable::build: encoded row argument id must be non-zero");
                cArgs[a] = phase3CanonicalIdAt(mb, canonicalizer, row.argFullId[a], scope, gArena);
            }
            const int32_t ancLen = mb.nameMap.ancLen(row.validityId);
            const bool rowNonMain = (row.validityId != NameMap::MAIN_ID);
            insertCanonRow(row.nameId, neg, row.arity, cArgs, row.argFullId,
                rowIsAnc, row.validityId, ancLen, rowNonMain);
            if (symmetrizeNegEq && neg != 0 && row.arity == 2
                && eqPredId != 0 && row.nameId == eqPredId && cArgs[0] != cArgs[1]) {
                const NameId revC[2] = { cArgs[1], cArgs[0] };
                const NameId revR[2] = { row.argFullId[1], row.argFullId[0] };
                insertCanonRow(row.nameId, neg, 2, revC, revR,
                    rowIsAnc, row.validityId, ancLen, rowNonMain);
            }
        }
        if (buildPostings && !rows.empty()) {
            phase3BuildPostingLists(rows.size(),
                [&](int32_t idx) -> const Phase3CanonRow& { return rows[idx]; },
                predKeySet, predLists, predNext, argKeySet, argLists, argNodes);
        }
    }

    /// @brief Test in O(1) whether canonical fact `(predId, neg, arity, args)` exists.
    /// @details Probes @ref rowKeySet using @ref phase3PackCanonRowKey.
    /// @param predId Predicate name id (`0` returns `false`).
    /// @param neg    Polarity (`0` positive, non-zero negated).
    /// @param arity  Atom arity.
    /// @param args   Canonical argument ids.
    /// @return `true` iff the exact canonical tuple is present in this table.
    /// @invariant Pure read; zero heap allocation.
    bool hasFact(NameId predId, int32_t neg, int32_t arity, const NameId* args) const {
        if (predId == 0 || arity <= 0 || arity > ExecutionParameters::MAX_ARITY) return false;
        int32_t keyBuf[3 + ExecutionParameters::MAX_ARITY];
        return rowKeySet.lookup(phase3PackCanonRowKey(keyBuf, predId, neg, arity, args)) != 0;
    }

    /// @brief Return the 1-based predicate posting bucket id, or `0` when absent.
    /// @details Looks up `phase3PackPredKey(predId, neg, arity)` in @ref predKeySet.
    /// @param predId Predicate name id.
    /// @param neg    Polarity (`0` positive, non-zero negated).
    /// @param arity  Atom arity.
    /// @return 1-based bucket id into @ref predLists, or `0` if no rows exist.
    /// @invariant Pure read; zero heap allocation.
    int32_t lookupPredBucket(NameId predId, int32_t neg, int32_t arity) const {
        if (predId == 0) return 0;
        return predKeySet.lookup(phase3PackPredKey(predId, neg != 0 ? 1 : 0, arity));
    }
};

/// @brief Canonicalize fixed argument slots of @p atom at @p scope into @p fixedOut.
/// @details Resolves every slot with `atom.argVar[a] < 0` via @ref phase3CanonicalIdAt;
///          writes `0` into variable slots.
/// @param mb            Owning logical block.
/// @param canonicalizer Canonicalizer for @p scope.
/// @param scope         Non-zero target scope id.
/// @param atom          Compiled rule atom whose fixed ids are block `NameId`s.
/// @param fixedOut      Output canonical fixed-id array of length `ExecutionParameters::MAX_ARITY`.
/// @param gArena        Worker general scratch arena.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts `scope != 0` and non-zero fixed ids.
inline void phase3CanonicalizeAtomFixed(Memory& mb, Canonicalizer& canonicalizer,
        NameId scope, const Phase3CompiledAtom& atom, NameId* fixedOut, ScratchArena& gArena) {
    assert(scope != 0 && "phase3CanonicalizeAtomFixed: scope must be non-zero");
    for (int32_t a = 0; a < atom.arity; ++a) {
        if (atom.argVar[a] < 0) {
            assert(atom.argFixed[a] != 0
                && "phase3CanonicalizeAtomFixed: fixed argument id must be non-zero");
            fixedOut[a] = phase3CanonicalIdAt(mb, canonicalizer,
                static_cast<NameId>(atom.argFixed[a]), scope, gArena);
        } else {
            fixedOut[a] = 0;
        }
    }
}

/// @brief Resolve all argument slots of a compiled atom against @p boundCanon.
/// @details For each slot `a` in `[0, arity)`, reads `argFixed[a]` when `argVar[a] < 0`,
///          else `boundCanon[argVar[a]]`. Returns `false` if any slot resolves to `0`.
/// @param arity      Atom arity (`0 <= arity <= ExecutionParameters::MAX_ARITY`).
/// @param argVar     Variable index per slot (`< 0` for fixed constants).
/// @param argFixed   Fixed argument id per slot.
/// @param boundCanon Current variable bindings (`0` means unbound).
/// @param outArgs    Receives resolved non-zero argument ids on success.
/// @return `true` iff every slot resolved to a non-zero id.
/// @invariant Pure read; zero heap allocation.
inline bool phase3ResolveCompiledArgs(int32_t arity, const int16_t* argVar,
        const NameId* argFixed, const NameId* boundCanon, NameId* outArgs) {
    assert(arity >= 0 && arity <= ExecutionParameters::MAX_ARITY
        && "phase3ResolveCompiledArgs: arity exceeds MAX_ARITY");
    for (int32_t a = 0; a < arity; ++a) {
        const NameId val = (argVar[a] < 0) ? argFixed[a] : boundCanon[argVar[a]];
        if (val == 0) return false;
        outArgs[a] = val;
    }
    return true;
}

/// @brief Append @p rawFid (and @p canonFid) to a unique fixed-constant list if not already seen.
/// @details Deduplicates by @p rawFid so repeated occurrences of the same `u_` constant inside a
///          rule count once toward `join_distinct_binding` multiplicity checks (`I-407`).
/// @param rawFid   Non-zero block `NameId` of the fixed constant.
/// @param canonFid Non-zero canonical `NameId` of the fixed constant at the target scope.
/// @param seenRaw  Caller-owned unique raw-id array of capacity @p cap.
/// @param seenCanon Caller-owned parallel canonical-id array of capacity @p cap.
/// @param count    In/out number of unique fixed constants recorded.
/// @param cap      Capacity of @p seenRaw and @p seenCanon.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts non-zero ids and capacity bound.
inline void phase3AddUniqueFixedId(NameId rawFid, NameId canonFid, NameId* seenRaw,
        NameId* seenCanon, int32_t& count, int32_t cap) {
    assert(rawFid != 0 && canonFid != 0
        && "phase3AddUniqueFixedId: fixed argument ids must be non-zero");
    for (int32_t i = 0; i < count; ++i) {
        if (seenRaw[i] == rawFid) return;
    }
    assert(count < cap && "phase3AddUniqueFixedId: fixed constant cap exceeded");
    seenRaw[count] = rawFid;
    seenCanon[count] = canonFid;
    ++count;
}

/// @brief Tally distinct-binding slot counts for @p varCount bound variables and @p fixedN unique constants.
/// @details Populates @p slots via @ref phase3AddSlotCount. Returns `false` if any variable in
///          `[0, varCount)` is still unbound (`0`).
/// @param varCount    Number of rule variables (`>= 0`).
/// @param boundCanon  Variable bindings (`0` means unbound).
/// @param fixedCanon  Unique fixed-constant canonical ids (`0..fixedN`).
/// @param fixedN      Count of unique fixed constants.
/// @param slots       Caller-owned output array of capacity @p cap.
/// @param slotN       Receives number of distinct canonical ids tallied.
/// @param cap         Capacity of @p slots.
/// @return `true` iff all @p varCount variables were bound and tallied.
/// @invariant Zero heap allocation.
inline bool phase3CollectDistinctSlotCounts(int32_t varCount, const NameId* boundCanon,
        const NameId* fixedCanon, int32_t fixedN, Phase3SlotCount* slots,
        int32_t& slotN, int32_t cap) {
    slotN = 0;
    for (int32_t v = 0; v < varCount; ++v) {
        if (boundCanon[v] == 0) return false;
        phase3AddSlotCount(slots, slotN, cap, boundCanon[v], true);
    }
    for (int32_t f = 0; f < fixedN; ++f) {
        phase3AddSlotCount(slots, slotN, cap, fixedCanon[f], false);
    }
    return true;
}

/// @brief Run an iterative zero-heap MRV backtracking match of compiled atoms over @ref Phase3CanonTable.
/// @details Selects the unmatched premise with the shortest predicate or bound-argument posting list
///          at each depth (`D-1011`), binds variables via @ref phase3MatchAndBindPremise, invokes
///          @p onMatch on complete matches, and halts immediately when @p onMatch returns `true`.
/// @tparam OnMatchFn Callable `bool(const NameId* boundCanon, const int32_t* matchedRowIdx)`.
/// @param table       Canonical row table containing posting lists.
/// @param atoms       Array of @p premN compiled premises (`predId` must be block `NameId`).
/// @param fixedCanon  Parallel array of canonicalized fixed ids (`fixedCanon[p][a]`).
/// @param predBuckets Parallel array of 1-based predicate posting buckets (`> 0`).
/// @param premN       Number of premises (`0 <= premN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS`).
/// @param boundCanon  In/out variable binding array (`0` denotes unbound); restored on exit.
/// @param onMatch     Callback invoked for each complete match; return `true` to stop early.
/// @return `true` iff @p onMatch requested early termination.
/// @invariant Zero heap allocation; strictly iterative (`D-1011`); asserts premise bounds and buckets.
template <typename OnMatchFn>
inline bool phase3MatchAtomsMRV(const Phase3CanonTable& table, const Phase3CompiledAtom* atoms,
        const NameId (*fixedCanon)[ExecutionParameters::MAX_ARITY], const int32_t* predBuckets,
        int32_t premN, NameId* boundCanon, OnMatchFn&& onMatch) {
    assert(premN >= 0 && premN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
        && "phase3MatchAtomsMRV: premise count exceeds cap");
    int32_t matchedRow[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    for (int32_t p = 0; p < premN; ++p) matchedRow[p] = -1;
    if (premN == 0) {
        return onMatch(boundCanon, matchedRow);
    }
    struct Frame {
        int32_t chosen;
        int32_t cursor;
        bool useArgNodes;
        int16_t boundVars[ExecutionParameters::MAX_ARITY];
        int32_t boundCount;
    };
    Frame frames[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    bool matched[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS] = {};
    int32_t sp = 0;
    bool initFrame = true;
    while (true) {
        if (initFrame) {
            if (sp == premN) {
                if (onMatch(boundCanon, matchedRow)) {
                    for (int32_t k = sp - 1; k >= 0; --k) {
                        for (int32_t b = 0; b < frames[k].boundCount; ++b) {
                            boundCanon[frames[k].boundVars[b]] = 0;
                        }
                    }
                    return true;
                }
                initFrame = false;
                --sp;
                continue;
            }
            int32_t chosen = -1;
            int32_t chosenHead = -1;
            int32_t chosenCount = INT32_MAX;
            bool chosenUseArg = false;
            bool deadEnd = false;
            for (int32_t p = 0; p < premN; ++p) {
                if (matched[p]) continue;
                assert(predBuckets[p] > 0 && "phase3MatchAtomsMRV: premise missing predicate bucket");
                const Phase3CompiledAtom& atom = atoms[p];
                int32_t lHead = -1;
                int32_t lCount = 0;
                bool lUseArg = false;
                phase3SelectBestPostingList(atom.predId, atom.negated ? 1 : 0, atom.arity,
                    predBuckets[p],
                    [&](int32_t a) -> int32_t {
                        const int16_t v = atom.argVar[a];
                        return static_cast<int32_t>(v < 0 ? fixedCanon[p][a] : boundCanon[v]);
                    },
                    table.predLists, table.argKeySet, table.argLists, lHead, lCount, lUseArg);
                if (lCount == 0) {
                    deadEnd = true;
                    break;
                }
                if (lCount < chosenCount) {
                    chosen = p;
                    chosenHead = lHead;
                    chosenCount = lCount;
                    chosenUseArg = lUseArg;
                    if (chosenCount == 1) break;
                }
            }
            if (deadEnd) {
                initFrame = false;
                if (sp == 0) break;
                --sp;
                continue;
            }
            assert(chosen >= 0 && "phase3MatchAtomsMRV: MRV must select an unmatched premise");
            matched[chosen] = true;
            frames[sp].chosen = chosen;
            frames[sp].cursor = chosenHead;
            frames[sp].useArgNodes = chosenUseArg;
            frames[sp].boundCount = 0;
        } else {
            Frame& f = frames[sp];
            for (int32_t b = 0; b < f.boundCount; ++b) {
                boundCanon[f.boundVars[b]] = 0;
            }
            f.boundCount = 0;
            if (f.cursor >= 0) {
                f.cursor = f.useArgNodes ? table.argNodes[f.cursor].next : table.predNext[f.cursor];
            }
        }
        Frame& f = frames[sp];
        const int32_t chosen = f.chosen;
        const Phase3CompiledAtom& atom = atoms[chosen];
        bool descended = false;
        while (f.cursor >= 0) {
            const int32_t rowIdx = f.useArgNodes ? table.argNodes[f.cursor].rowIdx : f.cursor;
            if (phase3MatchAndBindPremise(atom.arity, atom.argVar, fixedCanon[chosen],
                    table.rows[rowIdx].args, boundCanon, f.boundVars, &f.boundCount)) {
                matchedRow[chosen] = rowIdx;
                ++sp;
                initFrame = true;
                descended = true;
                break;
            }
            f.cursor = f.useArgNodes ? table.argNodes[f.cursor].next : table.predNext[f.cursor];
        }
        if (!descended) {
            matched[chosen] = false;
            matchedRow[chosen] = -1;
            initFrame = false;
            if (sp == 0) break;
            --sp;
        }
    }
    return false;
}

/// @brief Fold `ScopeSyntax::joinFactScopes` across @p baseScope and @p premN matched rows of @p table.
/// @details Computes the combined supporting scope across @p baseScope (when non-zero) and every
///          `table.rows[matchedRow[p]].scopeId` (skipping negative entries). Rejects joins that
///          fail or land in a closed or ignored scope.
/// @param mb         Owning logical block.
/// @param baseScope  Initial scope id (`0` to start from the first matched row).
/// @param table      Canonical row table supplying matched row scopes.
/// @param matchedRow Parallel array of matched row indices into `table.rows`.
/// @param premN      Number of entries in @p matchedRow.
/// @param joinedOut  Receives the resulting non-zero live scope id on success.
/// @return `true` iff all joins succeeded and @p joinedOut is neither closed nor ignored.
/// @invariant Pure read; zero heap allocation.
inline bool phase3JoinedMatchScope(const Memory& mb, NameId baseScope,
        const Phase3CanonTable& table, const int32_t* matchedRow, int32_t premN,
        NameId& joinedOut) {
    NameId cur = baseScope;
    for (int32_t p = 0; p < premN; ++p) {
        const int32_t r = matchedRow[p];
        if (r < 0) continue;
        const NameId rowScope = table.rows[r].scopeId;
        if (cur == 0) {
            cur = rowScope;
            continue;
        }
        NameId next = 0;
        if (!ScopeSyntax::joinFactScopes(mb.nameMap, cur, rowScope, next,
                mb.stepHeadContradictionScope)) {
            return false;
        }
        cur = next;
    }
    if (cur == 0 || phase3ScopeClosedOrIgnored(mb, cur)) return false;
    joinedOut = cur;
    return true;
}

/// @brief Return whether @p table contains a positive arity-4 operator row matching the specified slots.
/// @details Treats `0` in @p a0, @p a1, or @p outVal as a wildcard (requiring @p opVal `!= 0`).
///          Probes the narrowest posting list via @ref phase3SelectBestPostingList, accepts swapped
///          `(in0, in1)` when @p isComm is true, and optionally enforces `row.scopeId` visibility
///          at @p visibleAtScope.
/// @param table          Canonical row table containing positive arity-4 operator facts.
/// @param predId         Operator predicate `NameId` (`0` returns `false`).
/// @param in0            First input slot index (`0..3`).
/// @param in1            Second input slot index (`0..3`).
/// @param outIdx         Output slot index (`0..3`).
/// @param opIdx          Operation selector slot index (`0..3`).
/// @param a0             Canonical first-input id, or `0` for wildcard.
/// @param a1             Canonical second-input id, or `0` for wildcard.
/// @param outVal         Canonical output id, or `0` for wildcard.
/// @param opVal          Canonical operation selector id (`0` returns `false`).
/// @param isComm         When true, accepts swapped `(in0, in1)`.
/// @param mb             Optional block pointer required when @p visibleAtScope `!= 0`.
/// @param visibleAtScope When non-zero, requires `phase3IsRowVisibleAt(*mb, row.scopeId, visibleAtScope)`.
/// @return `true` iff a matching row exists in @p table.
/// @invariant Pure read; zero heap allocation.
inline bool phase3HasArity4OpMatch(const Phase3CanonTable& table, NameId predId,
        int32_t in0, int32_t in1, int32_t outIdx, int32_t opIdx,
        NameId a0, NameId a1, NameId outVal, NameId opVal, bool isComm,
        const Memory* mb = nullptr, NameId visibleAtScope = 0) {
    assert((visibleAtScope == 0 || mb != nullptr)
        && "phase3HasArity4OpMatch: visibleAtScope requires non-null mb");
    if (predId == 0 || opVal == 0) return false;
    const int32_t bucket = table.lookupPredBucket(predId, 0, 4);
    if (bucket == 0) return false;
    NameId want[4]{};
    want[in0] = a0;
    want[in1] = a1;
    want[outIdx] = outVal;
    want[opIdx] = opVal;
    int32_t lHead = -1;
    int32_t lCount = 0;
    bool useArg = false;
    phase3SelectBestPostingList(predId, 0, 4, bucket,
        [&](int32_t s) -> int32_t {
            if (isComm && (s == in0 || s == in1) && !(a0 != 0 && a1 != 0 && a0 == a1)) return 0;
            return static_cast<int32_t>(want[s]);
        },
        table.predLists, table.argKeySet, table.argLists, lHead, lCount, useArg);
    for (int32_t cur = lHead; cur >= 0; cur = useArg ? table.argNodes[cur].next : table.predNext[cur]) {
        const int32_t rIdx = useArg ? table.argNodes[cur].rowIdx : cur;
        const Phase3CanonRow& row = table.rows[rIdx];
        if (visibleAtScope != 0 && !phase3IsRowVisibleAt(*mb, row.scopeId, visibleAtScope)) continue;
        if (row.args[opIdx] != opVal) continue;
        if (outVal != 0 && row.args[outIdx] != outVal) continue;
        const bool direct = (a0 == 0 || row.args[in0] == a0) && (a1 == 0 || row.args[in1] == a1);
        if (direct) return true;
        if (isComm && (a0 == 0 || row.args[in1] == a0) && (a1 == 0 || row.args[in0] == a1)) {
            return true;
        }
    }
    return false;
}

/// @brief Iteratively bind `anchorN` main-anchor atoms against `mainAnchors` canonicalized at @p scope.
/// @details Uses a fixed stack of depth @ref kPhase3MaxAnchorDepth (zero recursion), binds into
///          caller-owned @p boundCanon via @ref phase3MatchAndBindPremise, rolls back on exit,
///          and invokes @p onComplete() for each complete anchor binding.
/// @tparam OnComplete Callable `void(const NameId* boundCanon)` invoked per complete anchor assignment.
/// @param mb          Owning logical block.
/// @param canonicalizer Canonicalizer resolving anchor argument representatives at @p scope.
/// @param scope       Target scope id for canonicalizing main anchor arguments.
/// @param mainAnchors Collected positive `main`-scope anchors.
/// @param ancAtoms    Array of @p anchorN compiled anchor atoms.
/// @param ancFixed    Parallel canonicalized fixed arguments for @p ancAtoms.
/// @param anchorN     Number of anchor premises (`0 <= anchorN <= kPhase3MaxAnchorDepth`).
/// @param boundCanon  In/out variable binding array; restored on return.
/// @param gArena      Worker general scratch arena.
/// @param onComplete        Callback invoked on each full anchor match.
/// @param matchedAncRowsOut Optional array of length @p anchorN receiving matched indices into @p mainAnchors.
/// @return Nothing.
/// @invariant Zero heap allocation; strictly iterative (`D-1011`).
template <typename OnComplete>
inline void phase3MatchMainAnchors(Memory& mb, Canonicalizer& canonicalizer, NameId scope,
        const PagedVector<Phase3MainAnchorIds>& mainAnchors,
        const Phase3CompiledAtom* ancAtoms,
        const NameId (*ancFixed)[ExecutionParameters::MAX_ARITY],
        int32_t anchorN, NameId* boundCanon, ScratchArena& gArena, OnComplete&& onComplete,
        int32_t* matchedAncRowsOut = nullptr) {
    assert(anchorN >= 0 && anchorN <= kPhase3MaxAnchorDepth
        && "phase3MatchMainAnchors: anchorN out of bounds");
    if (anchorN == 0) {
        onComplete(boundCanon);
        return;
    }
    const int32_t poolN = mainAnchors.size();
    if (poolN == 0) return;
    struct Frame {
        int32_t cursor;
        int16_t boundVars[ExecutionParameters::MAX_ARITY];
        int32_t boundCount;
    };
    Frame frames[kPhase3MaxAnchorDepth]{};
    int32_t sp = 0;
    while (sp >= 0) {
        Frame& f = frames[sp];
        for (int32_t b = 0; b < f.boundCount; ++b) boundCanon[f.boundVars[b]] = 0;
        f.boundCount = 0;
        bool descended = false;
        const Phase3CompiledAtom& atom = ancAtoms[sp];
        while (f.cursor < poolN) {
            const Phase3MainAnchorIds& anc = mainAnchors[f.cursor++];
            if (anc.predId != static_cast<NameId>(atom.predId) || anc.arity != atom.arity) continue;
            NameId cArgs[ExecutionParameters::MAX_ARITY];
            for (int32_t a = 0; a < anc.arity; ++a) {
                cArgs[a] = phase3CanonicalIdAt(mb, canonicalizer, anc.args[a], scope, gArena);
            }
            if (!phase3MatchAndBindPremise(atom.arity, atom.argVar, ancFixed[sp],
                    cArgs, boundCanon, f.boundVars, &f.boundCount)) {
                continue;
            }
            if (matchedAncRowsOut != nullptr) matchedAncRowsOut[sp] = f.cursor - 1;
            if (sp + 1 == anchorN) {
                onComplete(boundCanon);
                for (int32_t b = 0; b < f.boundCount; ++b) boundCanon[f.boundVars[b]] = 0;
                f.boundCount = 0;
            } else {
                ++sp;
                frames[sp].cursor = 0;
                frames[sp].boundCount = 0;
                descended = true;
                break;
            }
        }
        if (!descended) --sp;
    }
}

/// @brief Return the shallowest eligible local owner scope of @p chainId visible at @p targetScope.
/// @details Scans all rule owners of @p chainId in `mb.overallHashMemory.originals`, filtering by
///          @p filter and `phase3IsRowVisibleAt(mb, ownerScope, targetScope)`, and returns the
///          visible eligible owner with the smallest `mb.nameMap.ancLen(ownerScope)` (`0` if none).
/// @param mb          Owning logical block.
/// @param chainId     1-based chain identifier in `mb.overallHashMemory.originals`.
/// @param targetScope Non-zero target validity scope id.
/// @param filter      Owner eligibility filter (`ActiveNonHypo`, `NotPhase3Ignored`, `MainOnly`).
/// @return Shallowest visible eligible owner `NameId`, or `0` when none qualifies.
/// @invariant Pure read; allocates nothing; asserts non-zero `targetScope` and owner scopes.
/// @see phase3LocalChainVisible, phase3IsRowVisibleAt.
inline NameId phase3ShallowestVisibleLocalOwner(const Memory& mb, int32_t chainId,
        NameId targetScope, Phase3OwnerFilter filter) {
    assert(targetScope != 0 && "phase3ShallowestVisibleLocalOwner: targetScope must be non-zero");
    const auto& orig = mb.overallHashMemory.originals;
    const int32_t ownerN = orig.runLen(chainId);
    NameId best = 0;
    int32_t bestAnc = INT32_MAX;
    for (int32_t o = 0; o < ownerN; ++o) {
        const RuleOwner owner = readRuleOwnerAt(orig, chainId, o);
        const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
        assert(ownerScope != 0 && "phase3ShallowestVisibleLocalOwner: rule owner scope must be non-zero");
        bool eligible = false;
        if (filter == Phase3OwnerFilter::ActiveNonHypo) {
            eligible = !phase3ScopeClosedOrIgnored(mb, ownerScope);
        } else if (filter == Phase3OwnerFilter::NotPhase3Ignored) {
            eligible = !mb.phase3IgnoresScope(ownerScope);
        } else {
            eligible = (ownerScope == NameMap::MAIN_ID);
        }
        if (!eligible || !phase3IsRowVisibleAt(mb, ownerScope, targetScope)) continue;
        const int32_t al = mb.nameMap.ancLen(ownerScope);
        if (al < bestAnc) {
            bestAnc = al;
            best = ownerScope;
        }
    }
    return best;
}

/// @brief Deduplicate @p scopesOut and append live equivalence-class and caller-supplied scopes.
/// @details Preserves the existing order of @p scopesOut while dropping duplicate or closed or ignored
///          scopes, optionally appends live scopes from `mb.equivalenceClassesMap`, and appends
///          any live non-zero entries of @p extraScopes (deduplicated against all previously kept
///          scopes).
/// @param mb                   Owning logical block.
/// @param gArena               Worker general scratch arena for deduplication set storage.
/// @param scopesOut            In/out vector of unique live scope ids.
/// @param extraScopes          Optional caller array of additional candidate scope ids.
/// @param extraN               Number of entries in @p extraScopes (`>= 0`; asserted paired).
/// @param includeEqClassScopes When true, also appends live keys from `mb.equivalenceClassesMap`.
/// @return Nothing.
/// @invariant Zero heap allocation.
/// @see phase3CollectActiveFactScopes, phase3ScopeClosedOrIgnored.
inline void phase3AppendUniqueActiveScopes(const Memory& mb, ScratchArena& gArena,
        PagedVector<NameId>& scopesOut, const NameId* extraScopes, int32_t extraN,
        bool includeEqClassScopes) {
    assert((extraN == 0 || extraScopes != nullptr)
        && "phase3AppendUniqueActiveScopes: extraScopes must be non-null when extraN > 0");
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<NameId>> seen(&gArena, &dirty);
    int32_t writeIdx = 0;
    for (int32_t i = 0; i < scopesOut.size(); ++i) {
        const NameId sc = scopesOut[i];
        if (sc == 0 || phase3ScopeClosedOrIgnored(mb, sc)) continue;
        const int32_t before = seen.count();
        seen.mint(sc);
        if (seen.count() != before) scopesOut.setAt(writeIdx++, sc);
    }
    scopesOut.truncate(writeIdx);
    const auto addScope = [&](NameId sc) {
        if (sc == 0 || phase3ScopeClosedOrIgnored(mb, sc)) return;
        const int32_t before = seen.count();
        seen.mint(sc);
        if (seen.count() != before) scopesOut.push_back(sc);
    };
    if (includeEqClassScopes) {
        const int32_t eqCount = mb.equivalenceClassesMap.count();
        for (int32_t kid = 1; kid <= eqCount; ++kid) {
            addScope(mb.equivalenceClassesMap.keyAt(kid));
        }
    }
    for (int32_t i = 0; i < extraN; ++i) addScope(extraScopes[i]);
}

/// @brief Unify one compiled atom against raw argument ids modulo @p candScope's equivalence classes.
/// @details Initializes @p candScope's canonical equivalence view, canonicalizes each entry of
///          @p rawArgs and each fixed slot of @p atom at @p candScope via @ref phase3CanonicalIdAt,
///          matches via @ref phase3MatchAndBindPremise, and commits newly bound variables into
///          @p varBind on match.
/// @param mb            Owning logical block.
/// @param canonicalizer Canonicalizer resolving representatives at @p candScope.
/// @param candScope     Non-zero validity scope id.
/// @param atom          Compiled rule atom referencing raw `NameId` fixed slots.
/// @param rawArgs       Raw uncanonicalized argument ids of length `atom.arity`.
/// @param varBind       In/out variable binding array; unchanged on failure.
/// @param gArena        Worker general scratch arena.
/// @return `true` iff all slots unify under @p candScope's equivalence classes.
/// @invariant Zero heap allocation; asserts non-zero `candScope` and non-zero `rawArgs` entries.
/// @see phase3RawRowsUnifyAtScope, phase3MatchAndBindPremise.
inline bool phase3UnifyAtomRawArgsAtScope(Memory& mb, Canonicalizer& canonicalizer,
        NameId candScope, const Phase3CompiledAtom& atom, const NameId* rawArgs,
        NameId* varBind, ScratchArena& gArena) {
    assert(candScope != 0 && "phase3UnifyAtomRawArgsAtScope: candScope must be non-zero");
    assert(rawArgs != nullptr && "phase3UnifyAtomRawArgsAtScope: rawArgs must be non-null");
    canonicalizer.initializeCanonicalScope(mb, candScope);
    NameId cRow[ExecutionParameters::MAX_ARITY];
    NameId cFixed[ExecutionParameters::MAX_ARITY]{};
    for (int32_t a = 0; a < atom.arity; ++a) {
        assert(rawArgs[a] != 0 && "phase3UnifyAtomRawArgsAtScope: raw argument id must be non-zero");
        cRow[a] = phase3CanonicalIdAt(mb, canonicalizer, rawArgs[a], candScope, gArena);
        if (atom.argVar[a] < 0) {
            assert(atom.argFixed[a] != 0
                && "phase3UnifyAtomRawArgsAtScope: fixed argument id must be non-zero");
            cFixed[a] = phase3CanonicalIdAt(mb, canonicalizer,
                static_cast<NameId>(atom.argFixed[a]), candScope, gArena);
        }
    }
    int16_t boundVars[ExecutionParameters::MAX_ARITY];
    int32_t boundN = 0;
    return phase3MatchAndBindPremise(atom.arity, atom.argVar, cFixed, cRow, varBind,
        boundVars, &boundN);
}

/// @brief Unify @p atomN compiled atoms against matched `Phase3CanonTable` rows' `rawArgs` at @p candScope.
/// @details Iterates @p atoms[0..atomN-1], invoking @ref phase3UnifyAtomRawArgsAtScope against
///          `table.rows[matchedRows[i]].rawArgs` into @p varBind.
/// @param mb            Owning logical block.
/// @param canonicalizer Canonicalizer resolving representatives at @p candScope.
/// @param table         Canonical row table built with `keepRawArgs = true`.
/// @param candScope     Non-zero validity scope id.
/// @param atoms         Array of @p atomN compiled atoms.
/// @param matchedRows   Parallel indices into `table.rows`.
/// @param atomN         Number of atoms to unify (`>= 0`).
/// @param varBind       In/out variable binding array.
/// @param gArena        Worker general scratch arena.
/// @return `true` iff every atom unifies with its matched row's `rawArgs` at @p candScope.
/// @invariant Zero heap allocation; asserts non-zero `candScope`.
/// @see phase3UnifyAtomRawArgsAtScope, phase3MatchRequiresScope.
inline bool phase3RawRowsUnifyAtScope(Memory& mb, Canonicalizer& canonicalizer,
        const Phase3CanonTable& table, NameId candScope, const Phase3CompiledAtom* atoms,
        const int32_t* matchedRows, int32_t atomN, NameId* varBind, ScratchArena& gArena) {
    assert(candScope != 0 && "phase3RawRowsUnifyAtScope: candScope must be non-zero");
    for (int32_t i = 0; i < atomN; ++i) {
        if (!phase3UnifyAtomRawArgsAtScope(mb, canonicalizer, candScope, atoms[i],
                table.rows[matchedRows[i]].rawArgs, varBind, gArena)) {
            return false;
        }
    }
    return true;
}

/// @brief Test whether @p scope is the shallowest scope needed to realize a match rooted at @p baseScope.
/// @details Returns `true` immediately when `baseScope == scope`, and `false` when @p scope is a
///          strict ancestor of @p baseScope (a child `_if_` scope owns its own iteration). When
///          @p baseScope is a strict ancestor of @p scope, walks `[baseScope, parentOf(scope)]`
///          and returns `false` if @p matchesAt already succeeds strictly above @p scope. Otherwise
///          asserts `ScopeSyntax::contradictionViewSees(mb.nameMap, scope, baseScope, ...)` and
///          tests @p baseScope plus any strict ancestor of @p scope that sees @p baseScope through
///          the contradiction view, returning `false` if any already unifies, else `true`.
/// @tparam MatchesAtFn  Callable `bool(NameId candScope)` returning true iff the raw match unifies at `candScope`.
/// @param mb            Owning logical block.
/// @param canonicalizer Canonicalizer initialized for each candidate scope tested.
/// @param scope         Non-zero scope of the active `Phase3CanonTable` iteration.
/// @param baseScope     Non-zero joined supporting scope of the rule, goal, and matched rows.
/// @param matchesAt     Raw-argument unification predicate at a candidate scope.
/// @return `true` iff @p scope is required (no shallower/owning scope already unifies the match).
/// @invariant Zero heap allocation; asserts non-zero scopes and contradiction-view reachability.
/// @see phase3RawRowsUnifyAtScope, phase3JoinedMatchScope.
template <typename MatchesAtFn>
inline bool phase3MatchRequiresScope(Memory& mb, Canonicalizer& canonicalizer,
        NameId scope, NameId baseScope, MatchesAtFn&& matchesAt) {
    assert(scope != 0 && baseScope != 0
        && "phase3MatchRequiresScope: scope and baseScope must be non-zero");
    if (baseScope == scope) return true;
    if (mb.nameMap.isStrictAncestor(scope, baseScope)) return false;
    if (mb.nameMap.isStrictAncestor(baseScope, scope)) {
        const int32_t baseIdx = mb.nameMap.ancLen(baseScope) - 1;
        const int32_t scopeAncN = mb.nameMap.ancLen(scope);
        assert(baseIdx >= 0 && baseIdx < scopeAncN - 1
            && mb.nameMap.ancAt(scope, baseIdx) == baseScope
            && "phase3MatchRequiresScope: baseScope must lie on scope's ancestor chain");
        for (int32_t k = baseIdx; k < scopeAncN - 1; ++k) {
            const NameId candScope = mb.nameMap.ancAt(scope, k);
            canonicalizer.initializeCanonicalScope(mb, candScope);
            if (matchesAt(candScope)) return false;
        }
        return true;
    }
    assert(ScopeSyntax::contradictionViewSees(mb.nameMap, scope, baseScope, mb.stepHeadContradictionScope)
        && "phase3MatchRequiresScope: non-comparable baseScope must be visible through contradiction view");
    canonicalizer.initializeCanonicalScope(mb, baseScope);
    if (matchesAt(baseScope)) return false;
    const int32_t scopeAncN = mb.nameMap.ancLen(scope);
    for (int32_t k = 0; k < scopeAncN - 1; ++k) {
        const NameId candScope = mb.nameMap.ancAt(scope, k);
        if (!ScopeSyntax::contradictionViewSees(mb.nameMap, candScope, baseScope, mb.stepHeadContradictionScope)) {
            continue;
        }
        canonicalizer.initializeCanonicalScope(mb, candScope);
        if (matchesAt(candScope)) return false;
    }
    return true;
}

/// @brief Append deduplicated active owner scopes visible to @p targetScopes.
/// @details Handles both theorem-store chains (emitting `NameMap::MAIN_ID` when visible)
///          and local `originals` chains (scanning `orig.runLen(chainId)` and deduplicating
///          strictly within the newly appended slice of @p ownersOut).
/// @param mb           Owning logical block providing visibility predicates.
/// @param src          Chain-owning block (`*store.storeBlock` or @p mb).
/// @param chainId      1-based chain identifier in `src.overallHashMemory.originals`.
/// @param fromStore    True when the chain comes from the cumulative theorem store.
/// @param targetScopes Active scopes that must be able to see an owner scope.
/// @param ownersOut    Output vector receiving deduplicated owner scope IDs.
/// @return Number of owner scopes appended to @p ownersOut.
/// @invariant Zero heap allocation; preserves first-seen order.
/// @see phase3VisibleToAnyScope, phase3ScopeClosedOrIgnored.
inline int32_t phase3CollectVisibleChainOwners(const Memory& mb, const Memory& src,
        int32_t chainId, bool fromStore, const PagedVector<NameId>& targetScopes,
        PagedVector<NameId>& ownersOut) {
    const int32_t ownerStart = ownersOut.size();
    if (fromStore) {
        if (phase3VisibleToAnyScope(mb, NameMap::MAIN_ID, targetScopes)) {
            ownersOut.push_back(NameMap::MAIN_ID);
        }
        return ownersOut.size() - ownerStart;
    }
    const auto& orig = src.overallHashMemory.originals;
    const int32_t ownerN = orig.runLen(chainId);
    for (int32_t o = 0; o < ownerN; ++o) {
        const NameId ownerScope = static_cast<NameId>(
            static_cast<uint64_t>(readRuleOwnerAt(orig, chainId, o)) & 0xffffffffu);
        assert(ownerScope != 0
            && "phase3CollectVisibleChainOwners: rule owner scope must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, ownerScope)
            || !phase3VisibleToAnyScope(mb, ownerScope, targetScopes)) {
            continue;
        }
        bool dup = false;
        for (int32_t k = ownerStart; k < ownersOut.size(); ++k) {
            if (ownersOut[k] == ownerScope) {
                dup = true;
                break;
            }
        }
        if (!dup) ownersOut.push_back(ownerScope);
    }
    return ownersOut.size() - ownerStart;
}

/// @brief Look up posting buckets and canonicalize fixed constants for a rule's premises.
/// @details Optionally aborts early when @p requireAllBuckets is true and any premise lacks
///          a bucket in @p table, and optionally records unique `(raw, canon)` fixed ids.
/// @param mb                Owning logical block.
/// @param canonicalizer     Canonicalizer resolving representatives at @p scope.
/// @param table             Per-scope canonical fact table providing predicate buckets.
/// @param scope             Non-zero target validity scope id.
/// @param prems             Compiled rule premises of length @p premN.
/// @param premN             Number of premises to prepare.
/// @param fixedOut          Output canonical fixed-id matrix `[premN][MAX_ARITY]`.
/// @param bucketsOut        Output 1-based predicate posting bucket ids (`0` when absent).
/// @param gArena            Worker general scratch arena.
/// @param requireAllBuckets When true, returns false on the first missing bucket.
/// @param fixedRawOut       Optional output array receiving unique raw fixed ids.
/// @param fixedCanonOut     Optional output array parallel to @p fixedRawOut.
/// @param fixedNOut         Optional counter pointer paired with @p fixedRawOut.
/// @return True if and only if all required premise buckets exist in @p table.
/// @invariant Zero heap allocation; asserts paired optional fixed-tracking pointers.
/// @see phase3CanonicalizeAtomFixed, phase3AddUniqueFixedId.
inline bool phase3PrepareRuleAtomsAtScope(Memory& mb, Canonicalizer& canonicalizer,
        const Phase3CanonTable& table, NameId scope, const Phase3CompiledAtom* prems,
        int32_t premN, NameId (*fixedOut)[ExecutionParameters::MAX_ARITY], int32_t* bucketsOut,
        ScratchArena& gArena, bool requireAllBuckets,
        NameId* fixedRawOut = nullptr, NameId* fixedCanonOut = nullptr,
        int32_t* fixedNOut = nullptr) {
    assert((fixedRawOut == nullptr) == (fixedCanonOut == nullptr)
        && (fixedRawOut == nullptr) == (fixedNOut == nullptr)
        && "phase3PrepareRuleAtomsAtScope: optional fixed outputs must all be supplied or null");
    for (int32_t p = 0; p < premN; ++p) {
        const Phase3CompiledAtom& ep = prems[p];
        bucketsOut[p] = table.lookupPredBucket(
            static_cast<NameId>(ep.predId), ep.negated ? 1 : 0, ep.arity);
        if (requireAllBuckets && bucketsOut[p] == 0) return false;
        phase3CanonicalizeAtomFixed(mb, canonicalizer, scope, ep, fixedOut[p], gArena);
        if (fixedRawOut != nullptr) {
            for (int32_t a = 0; a < ep.arity; ++a) {
                if (ep.argVar[a] < 0) {
                    phase3AddUniqueFixedId(static_cast<NameId>(ep.argFixed[a]), fixedOut[p][a],
                        fixedRawOut, fixedCanonOut, *fixedNOut, ExecutionParameters::MAX_KEY_SLOTS);
                }
            }
        }
    }
    return true;
}

/// @brief Collect, compile, and canonicalize anchor premises from a flattened rule chain.
/// @details Scans `elems[0..premiseN)`, compiles each anchor premise via @ref phase3CompileAtom,
///          and canonicalizes its fixed arguments at @p scope.
/// @tparam InternFn     Callable `(StrSpan) -> int32_t` performing non-minting lookup.
/// @param mb            Owning logical block.
/// @param canonicalizer Canonicalizer resolving representatives at @p scope.
/// @param scope         Non-zero target validity scope id.
/// @param elems         Flattened rule-chain element spans.
/// @param premiseN      Number of premise elements (excluding head).
/// @param varNames      In/out rule variable table.
/// @param varCount      In/out logical length of @p varNames.
/// @param varCap        Maximum capacity of @p varNames.
/// @param internFn      Non-minting predicate/constant lookup callback.
/// @param ancAtomsOut   Output compiled anchor atoms (capacity `kPhase3MaxAnchorDepth`).
/// @param ancFixedOut   Output canonicalized fixed arguments parallel to @p ancAtomsOut.
/// @param anchorNOut    Receives number of compiled anchor atoms.
/// @param gArena        Worker general scratch arena.
/// @param requireFlat   When true, rejects non-flat anchor spans cleanly.
/// @param contextMsg    Assertion message on `kPhase3MaxAnchorDepth` overflow.
/// @return True if and only if all anchor premises compiled cleanly.
/// @invariant Zero heap allocation; asserts `anchorNOut < kPhase3MaxAnchorDepth` before write.
/// @see phase3MatchMainAnchors, phase3CompileAtom.
template <typename InternFn>
inline bool phase3CompileAnchorAtoms(Memory& mb, Canonicalizer& canonicalizer, NameId scope,
        const StrSpan* elems, int32_t premiseN, StrSpan* varNames, int32_t& varCount,
        int32_t varCap, InternFn&& internFn, Phase3CompiledAtom* ancAtomsOut,
        NameId (*ancFixedOut)[ExecutionParameters::MAX_ARITY], int32_t& anchorNOut,
        ScratchArena& gArena, bool requireFlat, const char* contextMsg) {
    anchorNOut = 0;
    for (int32_t k = 0; k < premiseN; ++k) {
        if (!AdmissionPolicy::isAnchorSpan(elems[k])) continue;
        assert(anchorNOut < kPhase3MaxAnchorDepth && contextMsg);
        if ((requireFlat && !phase3IsFlatAtom(elems[k]))
            || !phase3CompileAtom(elems[k], false, varNames, varCount, varCap,
                    internFn, internFn, ancAtomsOut[anchorNOut])) {
            return false;
        }
        phase3CanonicalizeAtomFixed(mb, canonicalizer, scope,
            ancAtomsOut[anchorNOut], ancFixedOut[anchorNOut], gArena);
        ++anchorNOut;
    }
    return true;
}

/// @brief Queued compound contradiction candidate for deterministic Phase-3 opening.
struct Phase3ReductioCandidate {
    NameId scopeId;
    int32_t depth;
    PagedCharSlice scopeSlice;
    PagedCharSlice exprSlice;
    PagedCharSlice auxA;
    PagedCharSlice auxB;
};

/// @brief Sort, deduplicate, and deterministically open compound contradiction subproofs.
/// @details Orders @p list via @ref phase3SortDedupByComparator by `(depth, scopeSlice, exprSlice)`
///          when @p sortByDepth is true or `(scopeSlice, exprSlice)` otherwise, optionally skips
///          entries whose `exprSlice` was already opened at an ancestor scope, evaluates
///          @p extraSkipFn, and opens positive or negated contradiction subproofs through
///          @p implicationSubproofs while raising `mb.mutatedThisBurst` on prepared-set growth.
/// @tparam ImplicationSubproofsT Subproof owner providing `prepare{Positive,Negated}CompoundContradiction`.
/// @tparam ExtraSkipFn           Callable `(const Phase3ReductioCandidate&, StrSpan expr, StrSpan scope) -> bool`.
/// @param mb                   Owning logical block.
/// @param implicationSubproofs Subproof preparation collaborator.
/// @param gArena               Worker general scratch arena.
/// @param strArena             Worker string scratch arena.
/// @param textBuf              Scratch buffer backing candidate character slices.
/// @param list                 Candidate list to sort, deduplicate, and open.
/// @param positive             True to open positive compound contradictions; false for negated.
/// @param sortByDepth          True to include ascending `depth` as primary sort key.
/// @param dedupAncestors       True to skip entries covered by an earlier ancestor-scope open.
/// @param extraSkipFn          Caller skip predicate evaluated on copied scratch spans.
/// @return True if and only if at least one new contradiction subproof was prepared.
/// @invariant Zero heap allocation; copies spans before minting (`I-3`); deterministic order (`I-84`).
/// @see phase3SortDedupByComparator.
template <typename ImplicationSubproofsT, typename ExtraSkipFn>
inline bool phase3OpenSortedReductios(Memory& mb, ImplicationSubproofsT& implicationSubproofs,
        ScratchArena& gArena, ScratchArena& strArena, const PagedVector<char>& textBuf,
        const PagedVector<Phase3ReductioCandidate>& list, bool positive,
        bool sortByDepth, bool dedupAncestors, ExtraSkipFn&& extraSkipFn) {
    if (list.empty()) return false;
    const ArenaOffset sortMark = gArena.cursor();
    int32_t uniqueN = 0;
    int32_t* order = phase3SortDedupByComparator(gArena, list.size(), uniqueN,
        [&](int32_t a, int32_t b) {
            if (sortByDepth && list[a].depth != list[b].depth)
                return list[a].depth < list[b].depth ? -1 : 1;
            const int sc = phase3CompareSlices(textBuf, list[a].scopeSlice, list[b].scopeSlice);
            if (sc != 0) return sc;
            return phase3CompareSlices(textBuf, list[a].exprSlice, list[b].exprSlice);
        });
    struct OpenedEntry {
        NameId scopeId;
        PagedCharSlice exprSlice;
    };
    DirtyState openedDirty = DirtyState::Clean;
    PagedVector<OpenedEntry> opened(&gArena, &openedDirty);
    bool openedAny = false;
    for (int32_t i = 0; i < uniqueN; ++i) {
        const Phase3ReductioCandidate& c = list[order[i]];
        if (dedupAncestors) {
            bool covered = false;
            for (int32_t oi = 0; oi < opened.size(); ++oi) {
                if (phase3IsRowVisibleAt(mb, opened[oi].scopeId, c.scopeId)
                    && phase3CompareSlices(textBuf, opened[oi].exprSlice, c.exprSlice) == 0) {
                    covered = true;
                    break;
                }
            }
            if (covered) continue;
        }
        ScratchScope itemFrame(strArena);
        const ScratchString exprCopy = phase3CopySliceToScratch(strArena, textBuf, c.exprSlice);
        const ScratchString scopeCopy = phase3CopySliceToScratch(strArena, textBuf, c.scopeSlice);
        if (extraSkipFn(c, StrSpan(exprCopy), StrSpan(scopeCopy))) continue;
        const int32_t prepBefore = mb.integrationPrepared.count();
        if (positive) {
            implicationSubproofs.preparePositiveCompoundContradiction(
                StrSpan(exprCopy), mb, StrSpan(scopeCopy));
        } else {
            implicationSubproofs.prepareNegatedCompoundContradiction(
                StrSpan(exprCopy), mb, StrSpan(scopeCopy));
        }
        if (mb.integrationPrepared.count() != prepBefore) {
            mb.mutatedThisBurst = true;
            openedAny = true;
            if (dedupAncestors) opened.push_back(OpenedEntry{ c.scopeId, c.exprSlice });
        }
    }
    gArena.popTo(sortMark);
    return openedAny;
}

/// @brief Active `(ownerScope, goalValueId)` pair attached to a rule chain.
struct Phase3GoalRuleOwner {
    NameId scope;
    int32_t goalId;
};

/// @brief Collect deduplicated active goal-rule owners for @p chainId in `mb.overallHashMemory.originals`.
/// @details Scans every owner of @p chainId, asserts non-zero owner scopes and goal identifiers,
///          skips closed and ignored scopes, resolves `mb.lbMemory.integrationRuleGoals`
///          directly and indirectly through `joinRules->copyRuleOwners`, and appends unique
///          `(ownerScope, goalId)` pairs to @p out.
/// @param mb      Owning logical block.
/// @param chainId 1-based chain identifier in `mb.overallHashMemory.originals`.
/// @param out     Output vector cleared and populated with deduplicated goal-rule owners.
/// @return Number of unique owners collected in @p out.
/// @invariant Zero heap allocation; preserves first-seen order; asserts non-zero owner scope and goal id.
/// @see phase3ScopeClosedOrIgnored, JoinRuleStore::copyRuleOwners.
inline int32_t phase3CollectGoalRuleOwners(
    const Memory& mb, int32_t chainId, PagedVector<Phase3GoalRuleOwner>& out) {
    out.clear();
    const HashMemory& hm = mb.overallHashMemory;
    const auto& orig = hm.originals;
    const auto addOwner = [&](NameId sc, int32_t goalId) {
        assert(goalId != 0
            && "phase3CollectGoalRuleOwners: goal value id must be non-zero");
        for (int32_t i = 0; i < out.size(); ++i) {
            if (out[i].scope == sc && out[i].goalId == goalId) return;
        }
        out.push_back(Phase3GoalRuleOwner{ sc, goalId });
    };
    const int32_t ownerN = orig.runLen(chainId);
    for (int32_t o = 0; o < ownerN; ++o) {
        const RuleOwner owner = readRuleOwnerAt(orig, chainId, o);
        const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
        assert(ownerScope != 0
            && "phase3CollectGoalRuleOwners: rule owner scope must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, ownerScope)) continue;
        if (const int32_t* directGoal = mb.lbMemory.integrationRuleGoals.find(owner)) {
            addOwner(ownerScope, *directGoal);
        } else if (hm.joinRules != nullptr && hm.joinPool != 0) {
            RuleOwner ruleOwners[JoinRuleStore::kMaxCopyRuleOwners];
            const int32_t roN = hm.joinRules->copyRuleOwners(
                owner, hm.joinPool, ruleOwners, JoinRuleStore::kMaxCopyRuleOwners);
            for (int32_t j = 0; j < roN; ++j) {
                if (const int32_t* indirectGoal = mb.lbMemory.integrationRuleGoals.find(ruleOwners[j])) {
                    addOwner(ownerScope, *indirectGoal);
                }
            }
        }
    }
    return out.size();
}

/// @brief Visit every visible rule chain whose positive flat head unifies with open goal @p g.
/// @details Materializes @p g's predicate and goal text on @p strArena, canonicalizes @p g's
///          arguments at @p canonScope (skipping unminted argument tokens), gathers head-indexed
///          local and theorem-store chains via @ref phase3GatherHeadChains, copies each chain onto
///          @p strArena (`I-3`), compiles the positive flat head via @ref phase3CompileAtom,
///          canonicalizes fixed head arguments at @p canonScope, binds against @p g's canonical
///          arguments via @ref phase3MatchAndBindPremise, and invokes @p onMatch.
/// @tparam OnMatchFn Callback `void(const StrSpan* elems, int32_t premiseN, StrSpan* varNames, int32_t& varCount, NameId* baseBound)`.
/// @param mb                 Owning logical block.
/// @param canonicalizer      Canonicalizer resolving argument representatives at @p canonScope.
/// @param store              Resolved cumulative theorem-store view.
/// @param textBuf            Backing character buffer owning `g.predSlice` and `g.goalSlice`.
/// @param g                  Open positive flat goal record.
/// @param canonScope         Non-zero scope at which goal and head constants are canonicalized.
/// @param ownerFilter        Local rule-chain owner visibility filter.
/// @param sortAndDedupChains When true, sorts and deduplicates gathered chains.
/// @param verifyHeadPredSpan When true, asserts chain length bound and verifies raw head predicate matches @p g.
/// @param maxVars            Variable-table capacity allocated on @p gArena for each matched chain.
/// @param gArena             Worker general scratch arena.
/// @param strArena           Worker string scratch arena.
/// @param chainRefs          Caller-owned scratch vector reused by @ref phase3GatherHeadChains.
/// @param onMatch              Callback invoked for each unifying rule chain.
/// @param activeChainFromStore Optional output flag set to `cr.fromStore` immediately before each @p onMatch call.
/// @return Nothing.
/// @invariant Zero heap allocation; mints nothing into `mb.nameMap`; asserts goal arity matches `g.arity`.
/// @see phase3GatherHeadChains, phase3CompileAtom, phase3MatchAndBindPremise.
template <typename OnMatchFn>
inline void phase3ForEachGoalHeadChainMatch(
    Memory& mb, Canonicalizer& canonicalizer, const Phase3StoreView& store,
    const PagedVector<char>& textBuf, const Phase3OpenGoal& g, NameId canonScope,
    Phase3OwnerFilter ownerFilter, bool sortAndDedupChains, bool verifyHeadPredSpan,
    int32_t maxVars, ScratchArena& gArena, ScratchArena& strArena,
    PagedVector<Phase3ChainRef>& chainRefs, OnMatchFn&& onMatch,
    bool* activeChainFromStore = nullptr) {
    assert(canonScope != 0 && "phase3ForEachGoalHeadChainMatch: canonScope must be non-zero");
    assert(maxVars > 0 && "phase3ForEachGoalHeadChainMatch: maxVars must be positive");
    ScratchScope goalFrame(strArena);
    const ScratchString gPred = phase3CopySliceToScratch(strArena, textBuf, g.predSlice);
    const ScratchString gText = phase3CopySliceToScratch(strArena, textBuf, g.goalSlice);
    StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
    const int32_t goalArgN = getArgsSpans(StrSpan(gText), goalArgs, ExecutionParameters::MAX_ARITY);
    assert(goalArgN == g.arity && "phase3ForEachGoalHeadChainMatch: goal arity mismatch");
    NameId goalCanon[ExecutionParameters::MAX_ARITY];
    for (int32_t a = 0; a < goalArgN; ++a) {
        const NameId aid = mb.nameMap.lookup(goalArgs[a]);
        if (aid == 0) return;
        goalCanon[a] = phase3CanonicalIdAt(mb, canonicalizer, aid, canonScope, gArena);
    }
    const auto internFn = [&](StrSpan tok) {
        return static_cast<int32_t>(mb.nameMap.lookup(tok));
    };
    phase3GatherHeadChains(mb, store, StrSpan(gPred), g.scopeId, ownerFilter,
        /*filterLocalOwners=*/true, /*filterStoreOwners=*/true,
        chainRefs, gArena, /*clearOut=*/true, sortAndDedupChains);
    for (int32_t ci = 0; ci < chainRefs.size(); ++ci) {
        const Phase3ChainRef& cr = chainRefs[ci];
        const Memory& src = phase3ResolveChainSource(mb, store, cr);
        const IdVecKeyView kv = phase3ChainKeyView(src, cr.chainId);
        const int32_t count = kv.count();
        if (count < 2) continue;
        if (verifyHeadPredSpan) {
            assert(count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
                && "phase3ForEachGoalHeadChainMatch: chain exceeds MAX_RULE_CHAIN_ELEMENTS");
            const StrSpan rawHead = src.ruleInterner.decodeView(kv.idAt(count - 1));
            if (!phase3IsFlatAtom(rawHead) || rawHead.ptr[0] != '('
                || !equalSpans(extractExpressionSpan(rawHead), StrSpan(gPred))) {
                continue;
            }
        }
        const int32_t premiseN = count - 1;
        ScratchScope chainFrame(strArena);
        ScratchScope varFrame(gArena);
        StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
        phase3CopyChainViews(src, kv, strArena, elems, ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS);
        const StrSpan head = elems[premiseN];
        if (!phase3IsFlatAtom(head) || head.ptr[0] != '(') continue;
        StrSpan* varNames = allocScratchArray<StrSpan>(gArena, maxVars);
        int32_t varCount = 0;
        Phase3CompiledAtom headAtom{};
        if (!phase3CompileAtom(head, false, varNames, varCount, maxVars,
                [](StrSpan) { return 1; }, internFn, headAtom)
            || headAtom.arity != goalArgN) {
            continue;
        }
        NameId headFixed[ExecutionParameters::MAX_ARITY];
        phase3CanonicalizeAtomFixed(mb, canonicalizer, canonScope, headAtom, headFixed, gArena);
        NameId* baseBound = allocScratchArray<NameId>(gArena, maxVars);
        std::memset(baseBound, 0, static_cast<std::size_t>(maxVars) * sizeof(NameId));
        int16_t tmpV[ExecutionParameters::MAX_ARITY];
        int32_t tmpN = 0;
        if (!phase3MatchAndBindPremise(headAtom.arity, headAtom.argVar, headFixed,
                goalCanon, baseBound, tmpV, &tmpN)) {
            continue;
        }
        if (activeChainFromStore != nullptr) {
            *activeChainFromStore = cr.fromStore;
        }
        onMatch(elems, premiseN, varNames, varCount, baseBound);
    }
}

/// @brief Sort, deduplicate, filter, and file queued `Phase3TwoInputOpCandidate` records.
/// @details Orders @p candidates by @ref phase3CompareTwoInputOpCandidate, optionally drops
///          commutative twins sharing `(scope, core, op)` with swapped `(d0, d1)`, evaluates
///          @p keepCandidate into `liveOrder` strictly before any `fileTwoInputOpDemand` minting
///          (`I-3`), and files each surviving entry via @ref phase3FileTwoInputOpCandidate.
/// @tparam AdmissionMemT Type providing `fileTwoInputOpDemand`.
/// @tparam KeepFn        Predicate `bool(const Phase3TwoInputOpCandidate&)`.
/// @param mb              Owning logical block.
/// @param admissionMemory Admission-map writer.
/// @param gArena          Worker general scratch arena (rewound on return).
/// @param strArena        Worker string scratch arena.
/// @param candChars       Backing character buffer for candidate slices.
/// @param candidates      Collected two-input operator demand candidates.
/// @param skipCommTwins   When true, suppresses swapped `(d0, d1)` twins for commutative operations.
/// @param recursionStatus Passed to `fileTwoInputOpDemand`.
/// @param keepCandidate   Pre-filing filter run strictly before any minting.
/// @return Nothing.
/// @invariant Zero heap allocation; deterministic filing order (`I-84`); minting strictly follows filtering (`I-3`).
/// @see phase3CompareTwoInputOpCandidate, phase3FileTwoInputOpCandidate.
template <typename AdmissionMemT, typename KeepFn>
inline void phase3FlushTwoInputOpCandidates(
    Memory& mb, AdmissionMemT& admissionMemory,
    ScratchArena& gArena, ScratchArena& strArena,
    const PagedVector<char>& candChars,
    const PagedVector<Phase3TwoInputOpCandidate>& candidates,
    bool skipCommTwins, bool recursionStatus, KeepFn&& keepCandidate) {
    if (candidates.empty()) return;
    ScratchScope sortFrame(gArena);
    int32_t uniqueCandN = 0;
    int32_t* candOrder = phase3SortDedupByComparator(gArena, candidates.size(), uniqueCandN,
        [&](int32_t a, int32_t b) {
            return phase3CompareTwoInputOpCandidate(candChars, candidates[a], candidates[b]);
        });
    int32_t* liveOrder = allocScratchArray<int32_t>(gArena, uniqueCandN);
    int32_t liveN = 0;
    for (int32_t i = 0; i < uniqueCandN; ++i) {
        const int32_t repIdx = candOrder[i];
        const Phase3TwoInputOpCandidate& rep = candidates[repIdx];
        if (skipCommTwins && rep.isComm && phase3CompareSlices(candChars, rep.d0, rep.d1) != 0) {
            bool commDup = false;
            for (int32_t k = liveN - 1; k >= 0; --k) {
                const Phase3TwoInputOpCandidate& prev = candidates[liveOrder[k]];
                if (phase3CompareSlices(candChars, prev.scope, rep.scope) != 0
                    || phase3CompareSlices(candChars, prev.core, rep.core) != 0) {
                    break;
                }
                if (prev.isComm
                    && phase3CompareSlices(candChars, prev.op, rep.op) == 0
                    && phase3CompareSlices(candChars, prev.d0, rep.d1) == 0
                    && phase3CompareSlices(candChars, prev.d1, rep.d0) == 0) {
                    commDup = true;
                    break;
                }
            }
            if (commDup) continue;
        }
        if (keepCandidate(rep)) liveOrder[liveN++] = repIdx;
    }
    for (int32_t li = 0; li < liveN; ++li) {
        phase3FileTwoInputOpCandidate(mb, admissionMemory, strArena, candChars,
            candidates[liveOrder[li]], recursionStatus);
    }
}

/// @brief Sort, deduplicate, and file queued `Phase3TwoInputSlotCandidate` records.
/// @details Orders @p candidates by @ref phase3CompareTwoInputSlotCandidate, optionally drops
///          commutative swapped-slot twins sharing `(scope, core, op, out, markedSlotVal)` with
///          different `markedSlot`, and files each survivor via @ref phase3FileTwoInputSlotCandidate.
/// @tparam AdmissionMemT Type providing `fileTwoInputOpSlotDemand`.
/// @param mb              Owning logical block.
/// @param admissionMemory Admission-map writer.
/// @param gArena          Worker general scratch arena (rewound on return).
/// @param strArena        Worker string scratch arena.
/// @param candChars       Backing character buffer for candidate slices.
/// @param candidates      Collected two-input slot demand candidates.
/// @param skipCommTwins   When true, suppresses swapped-input-slot twins for commutative operations.
/// @param recursionStatus Passed to `fileTwoInputOpSlotDemand`.
/// @return Nothing.
/// @invariant Zero heap allocation; deterministic filing order (`I-84`).
/// @see phase3CompareTwoInputSlotCandidate, phase3FileTwoInputSlotCandidate.
template <typename AdmissionMemT>
inline void phase3FlushTwoInputSlotCandidates(
    Memory& mb, AdmissionMemT& admissionMemory,
    ScratchArena& gArena, ScratchArena& strArena,
    const PagedVector<char>& candChars,
    const PagedVector<Phase3TwoInputSlotCandidate>& candidates,
    bool skipCommTwins, bool recursionStatus) {
    if (candidates.empty()) return;
    ScratchScope sortFrame(gArena);
    int32_t uniqueCandN = 0;
    int32_t* candOrder = phase3SortDedupByComparator(gArena, candidates.size(), uniqueCandN,
        [&](int32_t a, int32_t b) {
            return phase3CompareTwoInputSlotCandidate(candChars, candidates[a], candidates[b]);
        });
    if (!skipCommTwins) {
        for (int32_t i = 0; i < uniqueCandN; ++i) {
            phase3FileTwoInputSlotCandidate(mb, admissionMemory, strArena, candChars,
                candidates[candOrder[i]], recursionStatus);
        }
        return;
    }
    int32_t* liveOrder = allocScratchArray<int32_t>(gArena, uniqueCandN);
    int32_t liveN = 0;
    for (int32_t i = 0; i < uniqueCandN; ++i) {
        const int32_t repIdx = candOrder[i];
        const Phase3TwoInputSlotCandidate& rep = candidates[repIdx];
        bool commDup = false;
        if (rep.isComm) {
            for (int32_t k = liveN - 1; k >= 0; --k) {
                const Phase3TwoInputSlotCandidate& prev = candidates[liveOrder[k]];
                if (phase3CompareSlices(candChars, prev.scope, rep.scope) != 0
                    || phase3CompareSlices(candChars, prev.core, rep.core) != 0) {
                    break;
                }
                if (prev.isComm
                    && prev.markedSlot != rep.markedSlot) {
                    assert((prev.markedSlot == prev.in0 || prev.markedSlot == prev.in1)
                        && (rep.markedSlot == rep.in0 || rep.markedSlot == rep.in1)
                        && "phase3FlushTwoInputSlotCandidates: parked marked slot must be an input slot");
                    const int32_t prevOther = (prev.markedSlot == prev.in0) ? prev.in1 : prev.in0;
                    const int32_t repOther = (rep.markedSlot == rep.in0) ? rep.in1 : rep.in0;
                    if (phase3CompareSlices(candChars, prev.args[prev.opIdx], rep.args[rep.opIdx]) == 0
                        && phase3CompareSlices(candChars, prev.args[prev.outIdx], rep.args[rep.outIdx]) == 0
                        && phase3CompareSlices(candChars, prev.args[prevOther], rep.args[repOther]) == 0) {
                        commDup = true;
                        break;
                    }
                }
            }
        }
        if (!commDup) liveOrder[liveN++] = repIdx;
    }
    for (int32_t li = 0; li < liveN; ++li) {
        phase3FileTwoInputSlotCandidate(mb, admissionMemory, strArena, candChars,
            candidates[liveOrder[li]], recursionStatus);
    }
}

/// @brief Probe whether @p rawDemand matches a parked algebra template at or above @p scopeId.
/// @details Canonicalizes @p rawDemand via `canonicalAdmissionText` and delegates to
///          @ref phase3HasParkedTemplateAtOrAbove over `rejectedMap` and `algebraParkMatches`.
/// @param mb                 Owning logical block.
/// @param canonicalTemplates Canonical template matcher.
/// @param strArena           Worker string scratch arena.
/// @param rawDemand          Raw single-marker demand atom span.
/// @param scopeId            Non-zero target scope id.
/// @param scopeSpan          Target scope spelling.
/// @return True if and only if a matching parked algebra template exists at or above @p scopeId.
/// @invariant Zero heap allocation; asserts `scopeId != 0`.
/// @see phase3HasParkedTemplateAtOrAbove, phase3TryQueueParkedTwoInputSlotDemand.
inline bool phase3HasParkedAlgebraDemand(
    Memory& mb, CanonicalTemplateMatcher& canonicalTemplates,
    ScratchArena& strArena, StrSpan rawDemand, NameId scopeId, StrSpan scopeSpan) {
    assert(scopeId != 0 && "phase3HasParkedAlgebraDemand: scopeId must be non-zero");
    const ScratchString query =
        canonicalTemplates.canonicalAdmissionText(mb, rawDemand, scopeId, strArena);
    return phase3HasParkedTemplateAtOrAbove(mb, canonicalTemplates,
        mb.overallHashMemory.rejectedMap,
        mb.lbMemory.canonicalUses.algebraParkMatches,
        StrSpan(query), scopeSpan, scopeId, strArena);
}

/// @brief Validate and enqueue a single-marker arity-4 two-input operator slot demand.
/// @details Checks whether the candidate already matches a known row via @p table, verifies
///          witness budgets `(1, 1)` on the formatted atom, optionally requires a matching parked
///          algebra template (direct or commutative twin) via @ref phase3HasParkedAlgebraDemand,
///          and appends the packed @ref Phase3TwoInputSlotCandidate into @p candidates.
/// @tparam AdmissionMemT Type providing `isDeclaredCommutativeOperation`.
/// @param mb                 Owning logical block.
/// @param admissionMemory    Operation commutativity metadata source.
/// @param admissionPolicy    Witness-budget policy evaluator.
/// @param canonicalTemplates Canonical template matcher.
/// @param parameters         Execution witness budgets.
/// @param table              Per-scope canonical fact table.
/// @param strArena           Worker string scratch arena.
/// @param candChars          Backing character buffer for candidate slices.
/// @param candidates         Output candidate vector.
/// @param curScope           Non-zero target scope id.
/// @param core               Operator predicate core spelling.
/// @param coreId             Non-zero interned operator predicate id.
/// @param markedSlot         Argument index in `[0, 4)` holding `marker`.
/// @param in0                First input slot index.
/// @param in1                Second input slot index.
/// @param outIdx             Output slot index.
/// @param opIdx              Operation selector slot index.
/// @param candArgs           Four canonical argument spans.
/// @param candIds            Four interned argument ids (`0` for the marked slot).
/// @param requireParked      When true, requires a matching parked algebra template.
/// @return True if and only if the candidate passed all checks and was appended.
/// @invariant Zero heap allocation; asserts non-zero `curScope`, `coreId`, and all five slot indices (`markedSlot`, `in0`, `in1`, `outIdx`, `opIdx`) in `[0, 4)`.
/// @see phase3HasParkedAlgebraDemand, phase3MakeTwoInputSlotCandidate.
template <typename AdmissionMemT>
inline bool phase3TryQueueParkedTwoInputSlotDemand(
    Memory& mb, AdmissionMemT& admissionMemory, const AdmissionPolicy& admissionPolicy,
    CanonicalTemplateMatcher& canonicalTemplates, const ProverParameters& parameters,
    const Phase3CanonTable& table, ScratchArena& strArena,
    PagedVector<char>& candChars, PagedVector<Phase3TwoInputSlotCandidate>& candidates,
    NameId curScope, StrSpan core, NameId coreId,
    int32_t markedSlot, int32_t in0, int32_t in1, int32_t outIdx, int32_t opIdx,
    const StrSpan candArgs[4], const NameId candIds[4], bool requireParked) {
    assert(curScope != 0 && coreId != 0
        && markedSlot >= 0 && markedSlot < 4
        && in0 >= 0 && in0 < 4 && in1 >= 0 && in1 < 4
        && outIdx >= 0 && outIdx < 4 && opIdx >= 0 && opIdx < 4
        && "phase3TryQueueParkedTwoInputSlotDemand: valid scope, coreId, and slot indices required");
    const bool isComm = admissionMemory.isDeclaredCommutativeOperation(mb, candArgs[opIdx]);
    bool allNonMarkedMinted = true;
    for (int32_t s = 0; s < 4; ++s) {
        if (s != markedSlot && candIds[s] == 0) {
            allNonMarkedMinted = false;
            break;
        }
    }
    if (allNonMarkedMinted && phase3HasArity4OpMatch(table, coreId, in0, in1, outIdx, opIdx,
            candIds[in0], candIds[in1], candIds[outIdx], candIds[opIdx],
            isComm, &mb, curScope)) {
        return false;
    }
    ScratchScope budgetFrame(strArena);
    const ScratchString demandAtom = phase3BuildFlatAtom(strArena, core, candArgs, 4);
    const StrSpan demandSpan(demandAtom);
    if (!phase3WithinWitnessBudgets(admissionPolicy, parameters, mb, demandSpan, curScope, 1, 1)) {
        return false;
    }
    const StrSpan scopeView = mb.nameMap.decodeView(curScope);
    const ScratchString scopeCopy = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
    const StrSpan scopeSpan(scopeCopy);
    if (requireParked
        && !phase3HasParkedWithCommutativeTwin(core, in0, in1, candArgs, demandSpan, isComm, strArena,
                [&](StrSpan rawDemand) {
                    return phase3HasParkedAlgebraDemand(
                        mb, canonicalTemplates, strArena, rawDemand, curScope, scopeSpan);
                })) {
        return false;
    }
    candidates.push_back(phase3MakeTwoInputSlotCandidate(
        candChars, scopeSpan, core, curScope, markedSlot,
        in0, in1, outIdx, opIdx, isComm, candArgs));
    return true;
}

/// @brief Check whether a rule's companion premise is satisfied under @p bound, handling positive equalities directly.
/// @details For positive binary `=` premises, returns `l == r` when both sides resolve and `true`
///          when exactly one side resolves or both share the same variable slot. Otherwise looks up
///          the premise's posting bucket in @p table and matches it via single-atom @ref phase3MatchAtomsMRV.
/// @param table      Per-scope canonical fact table.
/// @param eqPredId   Interned `=` predicate id.
/// @param otherAtom  Compiled companion premise atom.
/// @param otherFixed Canonicalized fixed arguments for @p otherAtom.
/// @param bound      Current variable bindings of length @p varCount.
/// @param varCount   Number of rule variables (`0 <= varCount <= MAX_ADMISSION_REM_ARGS`).
/// @return True if and only if @p otherAtom is satisfiable under @p bound.
/// @invariant Zero heap allocation; never mutates @p bound.
/// @see phase3MatchAtomsMRV.
inline bool phase3MatchOtherPremiseWithPosEq(
    const Phase3CanonTable& table, NameId eqPredId,
    const Phase3CompiledAtom& otherAtom, const NameId* otherFixed,
    const NameId* bound, int32_t varCount) {
    assert(varCount >= 0 && varCount <= ExecutionParameters::MAX_ADMISSION_REM_ARGS
        && "phase3MatchOtherPremiseWithPosEq: varCount exceeds MAX_ADMISSION_REM_ARGS");
    if (!otherAtom.negated && static_cast<NameId>(otherAtom.predId) == eqPredId && otherAtom.arity == 2) {
        const NameId l = otherAtom.argVar[0] < 0 ? otherFixed[0] : bound[otherAtom.argVar[0]];
        const NameId r = otherAtom.argVar[1] < 0 ? otherFixed[1] : bound[otherAtom.argVar[1]];
        if (l != 0 && r != 0) return l == r;
        if ((l != 0) != (r != 0)
            || (otherAtom.argVar[0] >= 0 && otherAtom.argVar[0] == otherAtom.argVar[1])) {
            return true;
        }
    }
    const int32_t ob = table.lookupPredBucket(
        static_cast<NameId>(otherAtom.predId), otherAtom.negated ? 1 : 0, otherAtom.arity);
    if (ob == 0) return false;
    NameId oBind[ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
    for (int32_t v = 0; v < varCount; ++v) oBind[v] = bound[v];
    NameId oFixed[1][ExecutionParameters::MAX_ARITY]{};
    for (int32_t a = 0; a < otherAtom.arity; ++a) oFixed[0][a] = otherFixed[a];
    return phase3MatchAtomsMRV(table, &otherAtom, oFixed, &ob, 1, oBind,
        [](const NameId*, const int32_t*) { return true; });
}

} // namespace gl
