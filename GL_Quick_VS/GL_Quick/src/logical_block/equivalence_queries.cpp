/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "equivalence_queries.hpp"
namespace gl {
/// @brief Bind inputs for equivalence queries.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
EquivalenceQueries::EquivalenceQueries(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer) : canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer) {}

/// @brief Check for a fully disintegrated equivalent expression at one scope.
        /// @details Forwards to the span implementation, whose identity uses the
        /// complete target-scope classes. Ancestor and sibling receipt ownership
        /// does not satisfy this scope's disintegration gate.
        /// @param expr Candidate expression, owned by the caller.
        /// @param validityName Exact disintegration scope.
        /// @param memoryBlock Owning block and complete class views.
        /// @return Whether an equivalent known row is fully disintegrated here.
        /// @see checkForEquivalence(StrSpan, StrSpan, Memory&).
bool EquivalenceQueries::checkForEquivalence(const std::string& expr,
    const std::string& validityName,
    Memory& memoryBlock) {
    return checkForEquivalence(StrSpan(expr), StrSpan(validityName), memoryBlock);
}

/// @brief Test the canonical identity of fully disintegrated known rows.
        /// @details An already completed literal row is a direct hit. Otherwise
        /// the shared posting index compares both sides at the exact target scope
        /// and reads the live fullyDisintegrated bit from each matching original
        /// record. Classes come from the complete view; no Cartesian expression
        /// family is materialized. Existing application multiplication is separate.
        /// @param expr Candidate expression on caller-owned storage.
        /// @param validityName Registered scope of this disintegration attempt.
        /// @param memoryBlock Owning block, classes and known-statement store.
        /// @return Whether a matching row is fully disintegrated at this scope.
        /// @invariant Uses arena-backed derived indexes; creates no proof row.
        /// @see matchingCanonicalTemplates, CanonicalTemplateIndex.
/// @brief Hinted equivalence check avoiding redundant `NameMap` lookups when IDs are known.
/// @details Uses @p hintOrigId and @p hintScopeId when non-zero to query `intKnownStatements`
/// and indexed canonical equivalence templates directly; zero-allocation scratch only.
/// @param expr         Candidate expression span on caller-owned storage.
/// @param validityName Registered target scope span.
/// @param memoryBlock  Owning logic block, classes, and known-statement store.
/// @param hintOrigId   Optional pre-looked-up id for @p expr (0 forces lookup).
/// @param hintScopeId  Optional pre-looked-up id for @p validityName (0 forces lookup).
/// @return True iff a matching row is fully disintegrated at this scope.
bool EquivalenceQueries::checkForEquivalence(StrSpan expr,
    StrSpan validityName,
    Memory& memoryBlock) {
    return checkForEquivalence(expr, validityName, memoryBlock, 0, 0);
}

/// @brief Hinted equivalence check avoiding redundant `NameMap` lookups when IDs are known.
/// @details Uses @p hintOrigId and @p hintScopeId when non-zero to query `intKnownStatements`
/// and indexed canonical equivalence templates directly; zero-allocation scratch only.
/// @param expr         Candidate expression span on caller-owned storage.
/// @param validityName Registered target scope span.
/// @param memoryBlock  Owning logic block, classes, and known-statement store.
/// @param hintOrigId   Optional pre-looked-up id for @p expr (0 forces lookup).
/// @param hintScopeId  Optional pre-looked-up id for @p validityName (0 forces lookup).
/// @return True iff a matching row is fully disintegrated at this scope.
bool EquivalenceQueries::checkForEquivalence(StrSpan expr,
    StrSpan validityName,
    Memory& memoryBlock,
    NameId hintOrigId,
    NameId hintScopeId) {
    const NameId scope=(hintScopeId!=0) ? hintScopeId : memoryBlock.nameMap.lookup(validityName);
    assert(scope!=0 && "checkForEquivalence: expected a registered scope");
    const NameId origId=(hintOrigId!=0) ? hintOrigId : memoryBlock.nameMap.lookup(expr);
    const StatementFlags* direct=(origId!=0)
        ? memoryBlock.intKnownStatements.find(StatementKey{origId,scope}) : nullptr;
    if(direct!=nullptr && direct->fullyDisintegrated) return true;
    const int32_t bucket=memoryBlock.canonicalEquivalenceClassesMap.lookup(scope);
    if(bucket==0 || memoryBlock.canonicalEquivalenceClassesMap.runLen(bucket)==0) {
        return false;
    }
    const unsigned slot=gl::WorkerContext::coreId()>=0 ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount()-1;
    ScratchArena& arena=genScratchArenas().forSlot(slot);
    ScratchScope frame(arena);
    DirtyState dirty=DirtyState::Clean;
    canonicalizer.initializeCanonicalScope(memoryBlock,scope);
    PagedVector<int64_t> matches(&arena,&dirty);
    canonicalTemplates.matchingCanonicalTemplates(memoryBlock,memoryBlock.intKnownStatements,
        memoryBlock.lbMemory.canonicalUses.statementMatches,expr,scope,scope,matches,arena,true,false);
    for(int32_t i=0;i<matches.size();++i) {
        const StatementFlags* record=memoryBlock.intKnownStatements.find(Codec<StatementKey>::decode(matches[i]));
        assert(record!=nullptr);
        if(record->fullyDisintegrated) return true;
    }
    return false;
}

/// @brief Test whether a compact is a known statement at one scope, up to
///        that scope's complete equivalence classes.
///
/// @details The known-part check of `prepareIntegrationCore2` Case A: an
/// implication compact that is already a known statement needs no subproof.
/// A literal row at the exact scope is a direct hit. Otherwise the shared
/// statement posting index compares the compact with every known statement
/// owned by that exact scope after both are normalized through the scope's
/// complete class view (I-254), so a statement that names another member of a
/// class counts. Unlike `checkForEquivalence`, the disintegration state of the
/// matching row is irrelevant: a known statement is known whether or not it
/// was disintegrated.
///
/// @param compact Candidate compact statement on caller-owned storage.
/// @param validityName Exact scope that owns the matching statement; it must
///        already be registered in the block's name map.
/// @param memoryBlock Owning block, its classes and known-statement store.
/// @return Whether the compact, or a class variant of it at this scope, is a
///         known statement owned by that scope.
/// @invariant Creates no proof row; only arena-backed derived comparison
///            indexes are synchronized.
/// @see checkForEquivalence, matchingCanonicalTemplates.
bool EquivalenceQueries::compactKnownUpToEquality(StrSpan compact,
    StrSpan validityName,
    Memory& memoryBlock) {
    if (lookupStatementFlags(memoryBlock.intKnownStatements, memoryBlock.nameMap,
            compact, validityName) != nullptr)
        return true;
    const NameId scope = memoryBlock.nameMap.lookup(validityName);
    assert(scope != 0 && "compactKnownUpToEquality: expected a registered scope");
    canonicalizer.initializeCanonicalScope(memoryBlock, scope);
    const int32_t view = memoryBlock.canonicalEquivalenceClassesMap.lookup(scope);
    if (view == 0 || memoryBlock.canonicalEquivalenceClassesMap.runLen(view) == 0) return false;
    const unsigned strSlot = gl::WorkerContext::coreId() >= 0
        ? static_cast<unsigned>(gl::WorkerContext::coreId()) : scratchArenas().slotCount() - 1;
    ScratchArena& strings = scratchArenas().forSlot(strSlot);
    ScratchScope strFrame(strings);
    bool relevant = false;
    bool queryChanged = false;
    const StrSpan canonical = canonicalTemplates.canonicalAdmissionTextAndRelevance(
        memoryBlock, compact, scope, strings, /*prefixed=*/false, StrSpan(), relevant, queryChanged);
    if (!relevant) return false;
    if (queryChanged) {
        const NameId canonId = memoryBlock.nameMap.lookup(canonical);
        if (canonId != 0
            && memoryBlock.intKnownStatements.find(StatementKey{ canonId, scope }) != nullptr) {
            return true;
        }
    }
    const unsigned slot = gl::WorkerContext::coreId() >= 0
        ? static_cast<unsigned>(gl::WorkerContext::coreId()) : genScratchArenas().slotCount() - 1;
    ScratchArena& arena = genScratchArenas().forSlot(slot);
    ScratchScope frame(arena);
    auto& index = memoryBlock.lbMemory.canonicalUses.statementMatches;
    canonicalTemplates.ensureCanonicalTemplateIndex(memoryBlock, memoryBlock.intKnownStatements, index, arena, true);
    int32_t headLen = 0;
    while (headLen < canonical.len && canonical[headLen] != '[') ++headLen;
    const int32_t label = index.labels.lookup(StrSpan(canonical.ptr, headLen));
    if (label == 0 || !index.keysByShape.containsKey(packInt32Pair(label, scope))) return false;
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> matches(&arena, &dirty);
    canonicalTemplates.matchingCanonicalTemplatesPrepared(memoryBlock, memoryBlock.intKnownStatements,
        index, canonical, label, scope, scope, matches, arena, strings, true, false);
    return matches.size() > 0;
}

/// @brief Whether a disjunct is already refuted at a scope or an ancestor
///        (D-789).
///
/// @details
/// True when the disjunct's negation is known at @p scopeId or an ancestor —
/// literally or up to the complete classes of @p scopeId
/// (`elementKnownAtOrAbove` on the negated text, built by
/// `DefinitionExpansion::negateScratch`: a leading `!` is dropped, otherwise
/// one is added) — or when the disjunct is a positive conjunction (an
/// `and`-category compact, named or numbered, looked up in @p definitions) one
/// of whose flattened elements is refuted by the same test, e.g.
/// `(and23[0,n,r,p])` = `(0 = n && r = p)` under a known `!(=[0,n])`. The
/// mirror of `CaseProcessor::orDisjunctTrueAt`, which needs every element; one
/// refuted element refutes the conjunction. A negated disjunct is refuted only
/// through its own positive row. Uses an explicit heap-free scratch frame stack
/// (`genScratchArenas`).
///
/// @param definitions Compiled definition registry resolving conjunction
///                    entities and their elements.
/// @param clean       Clean (u_-stripped) disjunct text on caller-owned
///                    storage.
/// @param scopeId     Minted scope where the disjunct is tested.
/// @param mb          Owning block, its classes and known-statement store.
/// @param depth       Conjunction nesting depth of this call (0 at the top;
///                    bounded by `MAX_INSTRUCTION_ELEMENTS`).
/// @return True iff the disjunct is refuted at @p scopeId or an ancestor.
/// @invariant Creates no proof row, mints nothing in the NameMap, uses zero
///            heap, and has zero recursion; only `elementKnownAtOrAbove`'s
///            arena-backed derived comparison indexes are synchronized.
/// @see elementKnownAtOrAbove, CaseProcessor::orDisjunctTrueAt,
///      CaseProcessor::retireRefutedOrIntegrationCases,
///      IntegrationProcessor::prepareIntegrationCore2NoDrain.
bool EquivalenceQueries::orDisjunctRefutedAt(const CompiledDefinitionRegistry& definitions,
                                             StrSpan clean, NameId scopeId, Memory& mb,
                                             int32_t depth) {
    assert(depth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
        && "orDisjunctRefutedAt: cyclic conjunction definition");
    assert(clean.len > 0 && "orDisjunctRefutedAt: empty disjunct");
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    ScratchArena& arena = scratchArenas().forSlot(slot);
    ScratchScope rootScope(arena);

    auto probeKnown = [&](StrSpan candidate) -> bool {
        ScratchScope probeScope(arena);
        return elementKnownAtOrAbove(
            gl::DefinitionExpansion::negateScratch(arena, candidate), scopeId, mb);
    };

    if (probeKnown(clean)) return true;
    if (clean.ptr[0] != '(') return false;
    const StaticLogicalEntity* rootDef =
        definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(clean));
    if (rootDef == nullptr || rootDef->category != EntityCategory::And) return false;

    struct Frame {
        const StaticLogicalEntity* definition;
        StrReplacement substitution[ExecutionParameters::MAX_ARITY];
        int32_t count;
        int32_t elemIdx;
        ArenaOffset childMark;
    };
    ScratchArena& frameArena = genScratchArenas().forSlot(slot);
    ScratchScope frameScope(frameArena);
    Frame* frames = allocScratchArray<Frame>(
        frameArena, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
    int32_t sp = 0;

    auto initFrame = [&](int32_t idx, StrSpan curClean, const StaticLogicalEntity* def) {
        assert(depth + idx < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "orDisjunctRefutedAt: cyclic conjunction definition");
        Frame& f = frames[idx];
        f.definition = def;
        StrSpan formal[ExecutionParameters::MAX_ARITY];
        StrSpan actual[ExecutionParameters::MAX_ARITY];
        f.count = getArgsSpans(def->signature,
            formal, ExecutionParameters::MAX_ARITY);
        assert(f.count == getArgsSpans(curClean, actual, ExecutionParameters::MAX_ARITY)
            && "orDisjunctRefutedAt: conjunction arity differs from its definition");
        for (int32_t i = 0; i < f.count; ++i) f.substitution[i] = { formal[i], actual[i] };
        assert(!def->elements.empty()
            && "orDisjunctRefutedAt: conjunction definition without elements");
        f.elemIdx = 0;
        f.childMark = arena.cursor();
    };

    initFrame(0, clean, rootDef);
    while (sp >= 0) {
        Frame& f = frames[sp];
        const int32_t elemN = f.definition->elements.size();
        bool descended = false;
        while (f.elemIdx < elemN) {
            f.childMark = arena.cursor();
            const ScratchString child = replaceKeysScratch(arena,
                f.definition->elements[f.elemIdx++], f.substitution, f.count);
            const StrSpan childSpan(child);
            assert(depth + sp + 1 < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "orDisjunctRefutedAt: cyclic conjunction definition");
            assert(childSpan.len > 0 && "orDisjunctRefutedAt: empty disjunct");
            if (probeKnown(childSpan)) return true;
            if (childSpan.ptr[0] == '(') {
                const StaticLogicalEntity* childDef =
                    definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(childSpan));
                if (childDef != nullptr && childDef->category == EntityCategory::And) {
                    ++sp;
                    initFrame(sp, childSpan, childDef);
                    descended = true;
                    break;
                }
            }
            arena.popTo(f.childMark);
        }
        if (!descended) {
            --sp;
            if (sp >= 0) arena.popTo(frames[sp].childMark);
        }
    }
    return false;
}

/// @brief Hoist a chain of empty zero-new-assumption bare `_orint_` branch
///        scopes up to the shallowest non-`main` parent holding equivalent
///        knowledge.
///
/// @details
/// Starting at @p scopeId, walks parent-ward while each visited scope `cur` is:
/// (1) neither filtered (`intValidityNamesToFilter`), queued for wipe
/// (`pendingWipeScopes`), nor empty-stacked; (2) a bare `orint_` scope
/// (`orint_<orSig>_(<head>)`, never goal-qualified `<goal>_subproof_orint_...`
/// and never hoisting onto `NameMap::MAIN_ID`); (3) an instance whose compiled
/// `or`-category signature flattens iteratively (explicit frame stack on
/// `genScratchArenas()`) so every peer disjunct other than the single
/// matched selected disjunct `<head>` already has its negation known at or
/// above `parentOf(cur)` (`elementKnownAtOrAbove`); and (4) free of any live
/// known statement row at `cur` itself in `mb.intKnownStatements`. Blocks
/// with `primedForContradiction == true` return @p scopeId unchanged.
///
/// Because such an empty bare `_orint_` branch introduces zero assumptions
/// beyond `parentOf(cur)` and holds zero local rows, preparing a new goal or
/// subproof at `parentOf(cur)` reaches the exact same facts without
/// repeating or permuting identical preparations across nested sibling
/// chains.
///
/// @param definitions Compiled definition registry resolving `or` entities
///                    and nested `or` elements.
/// @param scopeId     Candidate scope id to potentially hoist (`0` or
///                    `NameMap::MAIN_ID` returns itself).
/// @param mb          Owning block, its NameMap, classes, and statement store.
/// @return Nearest ancestor scope id (possibly `scopeId` unchanged) whose
///         intervening bare `_orint_` scopes add zero assumptions and hold
///         no statements; never returns `0` for non-zero @p scopeId.
/// @invariant Zero heap allocation, zero recursion, zero NameMap mints, and
///            no proof rows modified; only `elementKnownAtOrAbove`'s
///            arena-backed comparison indexes are synchronized.
/// @see orDisjunctRefutedAt, elementKnownAtOrAbove,
///      ScopeSyntax::classifyOrScopeView,
///      IntegrationProcessor::prepareIntegrationNoDrain.
NameId EquivalenceQueries::hoistEmptyOrIntScope(const CompiledDefinitionRegistry& definitions,
                                                  NameId scopeId, Memory& mb) {
    if (scopeId == 0 || scopeId == NameMap::MAIN_ID || mb.primedForContradiction) return scopeId;
    const unsigned slot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : scratchArenas().slotCount() - 1;
    ScratchArena& arena = scratchArenas().forSlot(slot);
    ScratchArena& frameArena = genScratchArenas().forSlot(slot);

    NameId cur = scopeId;
    while (cur != 0 && cur != NameMap::MAIN_ID) {
        if (mb.intValidityNamesToFilter.lookup(cur) != 0
            || mb.pendingWipeScopes.lookup(cur) != 0
            || mb.nameMap.stackEmpty(cur)) {
            break;
        }
        const StrSpan topSeg = mb.nameMap.decodeSubView(mb.nameMap.stackBack(cur));
        if (!startsWithSpan(topSeg, "orint_", 6)) break;

        StrSpan curOrSigView;
        StrSpan curWrappedHeadView;
        if (gl::ScopeSyntax::classifyOrScopeView(mb.nameMap, cur, curOrSigView, curWrappedHeadView)
                != OrScopeKind::Integration) {
            break;
        }
        const NameId parent = mb.nameMap.parentOf(cur);
        if (parent == 0 || parent == NameMap::MAIN_ID) break;
        assert(curWrappedHeadView.len >= 2 && curWrappedHeadView.ptr[0] == '('
            && curWrappedHeadView.ptr[curWrappedHeadView.len - 1] == ')'
            && "hoistEmptyOrIntScope: orint case payload must be a wrapped (disjunct)");
        const StrSpan curHeadView(curWrappedHeadView.ptr + 1, curWrappedHeadView.len - 2);

        bool allPeersKnownNegated = true;
        bool matchedSelected = false;
        int32_t leafCount = 0;
        {
            ScratchScope stepScope(arena);
            const ScratchString curOrSig = ScratchString::copyFrom(
                arena, curOrSigView.ptr, curOrSigView.len);
            const ScratchString curHead = ScratchString::copyFrom(
                arena, curHeadView.ptr, curHeadView.len);
            const StaticLogicalEntity* rootDef =
                definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(StrSpan(curOrSig)));
            assert(rootDef != nullptr && rootDef->category == EntityCategory::Or
                && "hoistEmptyOrIntScope: orint scope signature must resolve to compiled or");

            struct Frame {
                const StaticLogicalEntity* definition;
                StrReplacement substitution[ExecutionParameters::MAX_ARITY];
                int32_t count;
                int32_t elemIdx;
                ArenaOffset childMark;
            };
            ScratchScope frameScope(frameArena);
            Frame* frames = allocScratchArray<Frame>(
                frameArena, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
            int32_t sp = 0;

            auto initFrame = [&](int32_t idx, StrSpan expr, const StaticLogicalEntity* def) {
                assert(idx < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "hoistEmptyOrIntScope: cyclic or definition");
                Frame& f = frames[idx];
                f.definition = def;
                StrSpan formal[ExecutionParameters::MAX_ARITY];
                StrSpan actual[ExecutionParameters::MAX_ARITY];
                f.count = getArgsSpans(def->signature,
                    formal, ExecutionParameters::MAX_ARITY);
                assert(f.count == getArgsSpans(expr, actual, ExecutionParameters::MAX_ARITY)
                    && "hoistEmptyOrIntScope: or arity differs from its definition");
                for (int32_t i = 0; i < f.count; ++i) f.substitution[i] = { formal[i], actual[i] };
                assert(!def->elements.empty()
                    && "hoistEmptyOrIntScope: or definition without elements");
                f.elemIdx = 0;
                f.childMark = arena.cursor();
            };

            initFrame(0, StrSpan(curOrSig), rootDef);
            while (sp >= 0) {
                Frame& f = frames[sp];
                const int32_t elemN = f.definition->elements.size();
                bool descended = false;
                while (f.elemIdx < elemN) {
                    f.childMark = arena.cursor();
                    const ScratchString child = replaceKeysScratch(arena,
                        f.definition->elements[f.elemIdx++], f.substitution, f.count);
                    const StrSpan childSpan(child);
                    assert(childSpan.len > 0 && "hoistEmptyOrIntScope: empty or disjunct");
                    const StaticLogicalEntity* childDef = (childSpan.ptr[0] == '(')
                        ? definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(childSpan))
                        : nullptr;
                    if (childDef != nullptr && childDef->category == EntityCategory::Or) {
                        ++sp;
                        initFrame(sp, childSpan, childDef);
                        descended = true;
                        break;
                    }
                    ++leafCount;
                    if (!matchedSelected && equalSpans(childSpan, StrSpan(curHead))) {
                        matchedSelected = true;
                    } else {
                        ScratchScope probeScope(arena);
                        if (!elementKnownAtOrAbove(
                                gl::DefinitionExpansion::negateScratch(arena, childSpan),
                                parent, mb)) {
                            allPeersKnownNegated = false;
                            break;
                        }
                    }
                    arena.popTo(f.childMark);
                }
                if (!allPeersKnownNegated) break;
                if (!descended) {
                    --sp;
                    if (sp >= 0) arena.popTo(frames[sp].childMark);
                }
            }
        }
        assert(!allPeersKnownNegated || leafCount >= 2);
        if (!allPeersKnownNegated || !matchedSelected) break;

        bool hasStatementAtCur = false;
        const int32_t knownN = mb.intKnownStatements.count();
        for (int32_t i = 1; i <= knownN; ++i) {
            if (mb.intKnownStatements.decodeKey(i).validity == cur) {
                hasStatementAtCur = true;
                break;
            }
        }
        if (hasStatementAtCur) break;

        cur = parent;
    }
    return cur;
}
}
