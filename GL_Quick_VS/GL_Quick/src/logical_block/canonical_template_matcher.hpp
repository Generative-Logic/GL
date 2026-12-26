/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "canonicalizer.hpp"
#include "scope_syntax.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../memory_infra/replacement_key_index.hpp"
#include "../proof/worker_context.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
namespace gl {

/// @brief Return the scratch-arena slot index for the current worker or single-threaded fallback.
/// @details Uses `WorkerContext::coreId()` when non-negative, otherwise selects `slotCount - 1`.
/// @param slotCount Total arena slots on the tier (positive).
/// @return Zero-based slot index.
/// @invariant Mints and allocates nothing.
GL_FORCEINLINE unsigned workerScratchSlot(unsigned slotCount) noexcept {
    return gl::WorkerContext::coreId() >= 0
        ? static_cast<unsigned>(gl::WorkerContext::coreId()) : slotCount - 1;
}

/// @brief Return the scratch arena on the general tier bound to the active worker slot.
/// @details Uses `WorkerContext::coreId()` when running on a worker thread, or the final reserved slot single-threaded (`D-163`).
/// @return Borrowed per-worker `ScratchArena` in `genScratchArenas()`.
/// @invariant Mints and allocates nothing.
/// @see workerStringScratch, genScratchArenas.
GL_FORCEINLINE ScratchArena& workerGenScratch() {
    return genScratchArenas().forSlot(workerScratchSlot(genScratchArenas().slotCount()));
}

/// @brief Return the scratch arena on the string tier bound to the active worker slot.
/// @details Uses `WorkerContext::coreId()` when running on a worker thread, or the final reserved slot single-threaded (`D-163`).
/// @return Borrowed per-worker `ScratchArena` in `scratchArenas()`.
/// @invariant Mints and allocates nothing.
/// @see workerGenScratch, scratchArenas.
GL_FORCEINLINE ScratchArena& workerStringScratch() {
    return scratchArenas().forSlot(workerScratchSlot(scratchArenas().slotCount()));
}

/// @brief Whether @p scope or any ancestor is already wiped or queued for wiping.
/// @details Walks `nameMap.parentOf` upward testing `intValidityNamesToFilter` and `pendingWipeScopes`.
/// @param body  Owning logic block holding the validity forest and wipe sets.
/// @param scope Scope identifier to inspect (`0` returns `false`).
/// @return True when @p scope or an ancestor appears in either closed set.
/// @invariant Pure read; allocates and mints nothing.
/// @see ImplicationSubproofs::scopeClosedOrQueued, IfScopeIdentity::collectOpenIfScopes.
inline bool scopeClosedOrQueued(const Memory& body, NameId scope) {
    for (NameId s = scope; s != 0; s = body.nameMap.parentOf(s))
        if (body.intValidityNamesToFilter.contains(s) || body.pendingWipeScopes.contains(s)) return true;
    return false;
}

/// @brief Append `count` packed `StatementKey` values from @p keyAt into @p ordered in decoded `(template, scope)` order.
/// @details Fast-paths `count <= 1` without allocating sort temporaries; otherwise sorts ordinal indices `[0, count)` via `ChunkSortedOrdinals` comparing decoded template or statement text (`nameMap` when @p statements is true, `templateInterner` otherwise) then `nameMap.decodeView(validity)` under `compareSpans`.
/// @tparam KeyAt Callable `int64_t(int32_t index)` returning the unsorted packed key at `index`.
/// @param mb         Owning block providing `templateInterner` and `nameMap`.
/// @param arena      General-tier scratch arena hosting temporary sort ordinals (byte-bump storage reclaimed on return; page-tier @p ordered storage unaffected).
/// @param count      Number of unsorted keys supplied by @p keyAt (non-negative, asserted).
/// @param keyAt      Indexed accessor over `[0, count)`.
/// @param ordered    Output vector appended in ascending canonical decoded `(template, scope)` order.
/// @param statements True to decode `orig` from `mb.nameMap` instead of `mb.templateInterner`.
/// @return Nothing.
/// @invariant Deterministic (`I-84`); zero heap allocations; mints nothing.
template <typename KeyAt>
inline void sortTemplateKeysDecoded(const Memory& mb, ScratchArena& arena, int32_t count,
        KeyAt&& keyAt, PagedVector<int64_t>& ordered, bool statements = false) {
    assert(count >= 0 && "sortTemplateKeysDecoded: expected non-negative count");
    if (count <= 1) {
        if (count == 1) ordered.push_back(keyAt(0));
        return;
    }
    ScratchScope sortScope(arena);
    const auto decodeOrig = [&](NameId id) {
        return statements ? mb.nameMap.decodeView(id) : mb.templateInterner.decodeView(id);
    };
    const auto less = [&](int32_t a, int32_t b) {
        const StatementKey ka = Codec<StatementKey>::decode(keyAt(a));
        const StatementKey kb = Codec<StatementKey>::decode(keyAt(b));
        const int c = compareSpans(decodeOrig(ka.orig), decodeOrig(kb.orig));
        return c != 0 ? c < 0 : compareSpans(mb.nameMap.decodeView(ka.validity),
            mb.nameMap.decodeView(kb.validity)) < 0;
    };
    ChunkSortedOrdinals<decltype(less)> order(arena, count, 0, less);
    for (int32_t i = 0; i < count; ++i) ordered.push_back(keyAt(order.next()));
}

/// @brief Append packed `StatementKey` entries from @p unsorted into @p ordered in decoded `(template, scope)` order.
/// @details Convenience overload forwarding `(unsorted.size(), [&](int32_t i) { return unsorted[i]; })` to the indexed `sortTemplateKeysDecoded` template.
/// @param mb         Owning block providing `templateInterner` and `nameMap`.
/// @param arena      General-tier scratch arena hosting temporary sort ordinals.
/// @param unsorted   Input vector of packed `StatementKey` values.
/// @param ordered    Output vector appended in ascending decoded `(template, scope)` order.
/// @param statements True to decode `orig` from `mb.nameMap` instead of `mb.templateInterner`.
/// @return Nothing.
/// @invariant Deterministic (`I-84`); zero heap allocations; mints nothing.
inline void sortTemplateKeysDecoded(const Memory& mb, ScratchArena& arena,
        const PagedVector<int64_t>& unsorted, PagedVector<int64_t>& ordered, bool statements = false) {
    sortTemplateKeysDecoded(mb, arena, unsorted.size(), [&](int32_t i) { return unsorted[i]; }, ordered, statements);
}
/// @brief Match admission and source templates against complete canonical scope views.
/// @details Owns canonical text, template projection and matching operations without
/// changing source-record ownership or the target-scope comparison contract.
class CanonicalTemplateMatcher {
public:

/// @brief Test an integration instruction's applied values canonically.
        /// @details The selected instruction's own history is compared through
        /// complete target representatives. Original stored values remain available
        /// until ordinary record maintenance coalesces them.
        /// @param mb Owning block with current complete classes.
        /// @param entries Selected admission record's arena snapshot.
        /// @param entry Instruction row within that snapshot.
        /// @param argument Witness argument to test.
        /// @param scope Effective target scope.
        /// @return Whether an equivalent value already occurs in this instruction.
inline bool integrationValueSeenAtScope(Memory& mb,const ArenaIntegrationMap& entries,
                int32_t entry,StrSpan argument,NameId scope) {
            const StrSpan canonical=canonicalArgumentAtScope(mb,argument,scope);
            for(int32_t node=entries.entries[entry].valHead;node>=0;node=entries.valNodes[node].prev) {
                const StrSpan previous=mb.valueInterner.decodeView(entries.valNodes[node].valueId);
                if(equalSpans(canonical,canonicalArgumentAtScope(mb,previous,scope))) return true;
            }
            return false;
        }
/// @brief Bind complete-scope canonicalization operations.
/// @details The peer outlives this matcher; derived indices remain on Memory.
/// @param canonicalizer Scope initialization and complete class-view operations.
/// @return Constructed canonical template matcher.
CanonicalTemplateMatcher(Canonicalizer& canonicalizer) : canonicalizer(canonicalizer) {}

/// @brief Canonicalize fixed admission arguments without binding placeholders.
        /// @details Mixed chains identify fixed names with u_; already renamed
        /// chains identify them through remainingArgs. Complete scope representatives
        /// are selected before the existing alpha-renamer separates colliding free
        /// names. Fixed metadata absent from the premises stays in the output value.
        /// An Anchor-changing chain retains its original names and reports its
        /// existing substitution exclusion to the caller.
        /// @param mb Owning block and equality evidence.
        /// @param key Ordered premise chain on stable caller storage.
        /// @param keyN Number of premise elements, within the admission capacity.
        /// @param remainingArgs Sorted fixed-name metadata.
        /// @param remN Number of fixed names, within the admission capacity.
        /// @param canonicalScope Exact effective comparison scope.
        /// @param sArena String arena owning every resulting chain span.
        /// @param outChain Output buffer with room for keyN elements.
        /// @param outRemaining Output buffer with room for remN fixed names.
        /// @param excludedAnchor Whether representative substitution would change an Anchor.
        /// @param substitutions Optional complete-component substitutions for a maintenance hook.
        /// @param substitutionN Number of supplied substitutions; zero uses the complete scope view.
        /// @return Number of distinct output fixed names.
        /// @invariant No scoped equality substitutes a free placeholder.
        /// @see renamingChainScratch, updateAdmissionMap.
inline int32_t canonicalAdmissionChain(Memory& mb,
            const StrSpan* key, int32_t keyN, const StrSpan* remainingArgs, int32_t remN,
            NameId canonicalScope, ScratchArena& sArena, StrSpan* outChain,
            StrSpan* outRemaining, bool& excludedAnchor,
            const StrReplacement* substitutions = nullptr, int32_t substitutionN = 0,
            const ReplacementKeyIndex* subIndex = nullptr) {
            assert(canonicalScope != 0);
            assert(keyN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                && remN <= ExecutionParameters::MAX_ADMISSION_REM_ARGS);
            if (substitutions == nullptr || substitutionN == 0) {
                canonicalizer.initializeCanonicalScope(mb, canonicalScope);
            }
            const auto representativeOf = [&](StrSpan name) {
                if (substitutions != nullptr) {
                    if (subIndex != nullptr) {
                        const int32_t idx = subIndex->find(name);
                        return idx >= 0 ? substitutions[idx].value : name;
                    }
                    for (int32_t i = 0; i < substitutionN; ++i)
                        if (equalSpans(name, substitutions[i].key)) return substitutions[i].value;
                    return name;
                }
                return canonicalArgumentAtScope(mb, name, canonicalScope);
            };
            bool prefixedChain = false;
            for (int32_t i = 0; i < keyN; ++i)
                forEachSubstitutionToken(key[i], [&](StrSpan token) {
                    if (startsWithSpan(token, "u_", 2)) prefixedChain = true;
                });
            const auto fixedArgument = [&](StrSpan token) {
                if (startsWithSpan(token, "u_", 2)) return true;
                if (prefixedChain || equalSpans(token, StrSpan("marker", 6))) return false;
                if (spanListContains(remainingArgs, remN, token)) return true;
                return !isDecimalSpan(token);
            };
            StrSpan canonicalKey[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            StrSpan canonicalRemaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            StrSpan renameRemaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            const StrSpan* renameRemainingArgs = remainingArgs;
            int32_t renameRemainingN = remN;
            excludedAnchor = false;
            for (int32_t i = 0; i < keyN; ++i) {
                StrSpan text = key[i];
                if (!text.empty() && text[0] == '!') text = StrSpan(text.ptr + 1, text.len - 1);
                if (!startsWithSpan(text, "(Anchor", 7)) continue;
                forEachSubstitutionToken(text, [&](StrSpan token) {
                    const StrSpan name = stripUPrefixSpan(token);
                    if (fixedArgument(token) && !equalSpans(name, representativeOf(name))) excludedAnchor = true;
                });
            }
            const int32_t canonicalBucket = excludedAnchor ? 0
                : ((substitutions != nullptr && substitutionN != 0) ? 1
                    : mb.canonicalEquivalenceClassesMap.lookup(canonicalScope));
            if (!excludedAnchor && (substitutionN != 0
                || (canonicalBucket != 0 && mb.canonicalEquivalenceClassesMap.runLen(canonicalBucket) != 0))) {
                // Bare arguments in a mixed u_-prefixed chain are bound
                // variables. In an already renamed chain, remainingArgs
                // identifies the concrete arguments. Keep that distinction
                // while selecting true representatives, then let the existing
                // renamer avoid capturing a bound name with a representative.
                for (int32_t i = 0; i < keyN; ++i) {
                    StrReplacement pairs[ExecutionParameters::MAX_ARITY];
                    int32_t pairN = 0;
                    forEachSubstitutionToken(key[i], [&](StrSpan token) {
                        if (!fixedArgument(token) || replacementPairsContainKey(pairs, pairN, token)) return;
                        const StrSpan representative = representativeOf(stripUPrefixSpan(token));
                        assert(pairN < ExecutionParameters::MAX_ARITY);
                        pairs[pairN++] = {token, StrSpan(uPrefixScratch(sArena, representative))};
                    });
                    canonicalKey[i] = StrSpan(replaceKeysScratch(sArena, key[i], pairs, pairN));
                }
                for (int32_t i = 0; i < remN; ++i) {
                    const StrSpan canonical = representativeOf(remainingArgs[i]);
                    canonicalRemaining[i] = StrSpan(ScratchString::copyFrom(sArena, canonical.ptr, canonical.len));
                }
                remN = sortUniqueSpans(canonicalRemaining, remN);
                key = canonicalKey; remainingArgs = canonicalRemaining;
                renameRemainingArgs = remainingArgs;
                renameRemainingN = remN;
                if (!prefixedChain) {
                    // A previously renamed chain may retain fixed names
                    // absent from its remaining premises. They still belong
                    // to the admission value, but cannot constrain the local
                    // alpha-renaming of arguments that occur in this chain.
                    renameRemainingN = 0;
                    for (int32_t r = 0; r < remN; ++r) {
                        bool present = false;
                        for (int32_t i = 0; i < keyN && !present; ++i)
                            forEachSubstitutionToken(key[i], [&](StrSpan token) {
                                if (startsWithSpan(token, "u_", 2)
                                    && equalSpans(stripUPrefixSpan(token), remainingArgs[r])) present = true;
                            });
                        if (present) renameRemaining[renameRemainingN++] = remainingArgs[r];
                    }
                    renameRemainingArgs = renameRemaining;
                }
            }
            StrSpan renamedKey[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t renamedN = 0;
            {
                RT_SCOPE_HERE("UAM_RENAME_CHAIN");
                renamedN = DefinitionExpansion::renamingChainScratch(sArena, key, keyN,
                    renameRemainingArgs, renameRemainingN, renamedKey,
                    ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
            }

            for (int32_t i = 0; i < keyN; ++i) outChain[i] = renamedKey[i];
            for (int32_t i = 0; i < remN; ++i) outRemaining[i] = remainingArgs[i];
            return remN;
        }

/// @brief Index the substitution names of one scope-owned expression.
        /// @details Exact tokens and their one-level instruction prefixes share
        /// dependencies; the consumer still applies its own shape and marker rules.
        /// The private index never mints names into the proof's NameMap.
        /// @param index Derived record-dependency index.
        /// @param key Stable logical record key.
        /// @param scope Effective scope of the record.
        /// @param text Expression or marked template to index.
        /// @param refreshExisting True to promote already-present token edges to head.
        /// @return Nothing.
inline void indexCanonicalText(CanonicalUseIndex& index, int64_t key,
                                       NameId scope, StrSpan text,
                                       bool refreshExisting = false) {
            index.remember(key);
            StrSpan literalGoal, body;
            if (gl::ScopeSyntax::splitSubproofPayload(text,literalGoal,body)) text=body;

            if (!text.empty() && !containsSpan(text, StrSpan("[", 1))) index.add(key, scope, text, refreshExisting);
            forEachSubstitutionToken(text, [&](StrSpan token) {
                index.add(key, scope, token, refreshExisting);
                if (startsWithSpan(token, "u_", 2) && token.len > 2)
                    index.add(key, scope, StrSpan(token.ptr + 2, token.len - 2), refreshExisting);
            });
        }

/// @brief Read a bare argument's representative in the complete scope view.
        /// @details The maintained member snapshot provides the same normal chooser
        /// result as the complete class. Names outside any component retain their
        /// spelling; no interner is minted and no proof state changes.
        /// @param mb Owning block with initialized target classes.
        /// @param argument Bare concrete argument.
        /// @param scope Exact canonical scope.
        /// @return Canonical name span, or the original unclassified argument span.
inline StrSpan canonicalArgumentAtScope(Memory& mb,StrSpan argument,NameId scope) {
            assert(scope!=0);
            const NameId member=mb.nameMap.lookup(argument);
            if(member==0) return argument;
            const NameId canonical=canonicalMemberIdAtScope(mb,member,scope);
            return canonical==member ? argument : mb.nameMap.decodeView(canonical);
        }

/// @brief Read a member's representative id in the complete scope view.
        /// @details
        /// The id form of `canonicalArgumentAtScope`: the maintained member
        /// snapshot (`canonicalMemberRepresentatives`) gives the normal chooser
        /// result of the member's complete class at the scope. A member in no
        /// class of the view, or in a class without a strong member, is its own
        /// representative. Two members are in one class of the view exactly when
        /// their representatives are equal, since the classes of one view are
        /// disjoint (I-218). Reads only; no interner is minted.
        /// @param mb Owning block with initialized target classes.
        /// @param member The member's NameMap id (nonzero).
        /// @param scope Exact canonical scope (nonzero).
        /// @return The representative's NameMap id, or @p member itself.
        /// @see canonicalArgumentAtScope, AdmissionMemory::oneWayWitnessAtScope.
inline NameId canonicalMemberIdAtScope(Memory& mb,NameId member,NameId scope) {
            assert(member!=0 && scope!=0);
            const int64_t* representatives=mb.lbMemory.canonicalMemberRepresentatives.find(packInt32Pair(member,scope));
            if(representatives==nullptr) return member;
            const NameId canonical=canonicalRecordNormal(*representatives);
            return canonical==0 ? member : canonical;
        }

/// @brief Normalize an admission expression through the complete target view.
        /// @details Concrete tokens use the ordinary representative chooser. Optional
        /// u_ tokens retain their prefix; markers, protected witness names and Anchor
        /// identities retain their spelling. This changes no bound-variable scheme.
        /// @param mb Owning block with a current canonical view.
        /// @param text Expression or bare argument to normalize.
        /// @param scope Effective comparison scope.
        /// @param arena String arena owning the returned bytes.
        /// @param prefixed Whether rigid u_-prefixed arguments participate.
        /// @param protect Literal witness token to retain, or an empty span.
        /// @return Owned canonical text on the caller's string arena.
inline ScratchString canonicalAdmissionText(Memory& mb, StrSpan text, NameId scope,
                ScratchArena& arena, bool prefixed = false, StrSpan protect = StrSpan()) {
            assert(scope != 0);
            const ScratchString owned = ScratchString::copyFrom(arena, text.ptr, text.len);
            canonicalizer.initializeCanonicalScope(mb, scope);
            const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(scope);
            if (bucket == 0 || mb.canonicalEquivalenceClassesMap.runLen(bucket) == 0) return owned;
            bool changed = false;
            const StrSpan result = canonicalAdmissionTextPrepared(
                mb, StrSpan(owned), scope, arena, prefixed, protect, changed);
            return changed ? ScratchString::wrap(arena, const_cast<char*>(result.ptr), result.len) : owned;
        }

/// @brief Whether an integration goal is one of the block's retired
        ///        hypothesis goals.
        ///
        /// @details
        /// A weak step block whose usefulness test found its hypothesis dead
        /// (`Memory::hypothesisRetired`) keeps the hypothesis's own goals in
        /// `Memory::hypothesisOwnGoalIds`: the premises of its one instance
        /// that are not keys on the block's chain, and their marked forms. An
        /// instruction, park or marker preparation whose original goal is one
        /// of them serves only the dead hypothesis and takes no fill. The goal
        /// is compared literally first, then through the complete class view
        /// at @p scope (`canonicalAdmissionText` of both sides), since a class
        /// re-key may have respelled the instruction's goal. In a block
        /// without a retired hypothesis the answer is false after one flag
        /// test; the check itself has the runtime scope
        /// `RETIRED_HYPOTHESIS_GOAL`.
        ///
        /// @param mb    The owning block.
        /// @param goal  The instruction's original goal text (non-empty).
        /// @param scope The scope the instruction lives at (registered).
        /// @return True iff the block's hypothesis is retired and @p goal
        ///         equals one of its own goals up to the classes at @p scope.
        /// @invariant Mints into no interner and writes no statement, rule or
        ///            admission record. The class read initializes @p scope's
        ///            canonical classes when they were never built
        ///            (`Canonicalizer::initializeCanonicalScope`), which may
        ///            stage a subproof recheck; scopes are initialized at their
        ///            creation, so this is rare. Heap-free (the slot's string
        ///            scratch, released on return).
        /// @see InductionUsefulness::retireDeadHypothesis,
        ///      AdmissionMemory::route3BaseGatesRefuse.
inline bool retiredHypothesisGoal(Memory& mb, StrSpan goal, NameId scope) {
            if (!mb.hypothesisRetired) return false;
            RT_SCOPE_HERE("RETIRED_HYPOTHESIS_GOAL");
            assert(goal.len > 0 && scope != 0 && "retiredHypothesisGoal: a goal at a registered scope");
            for (int32_t i = 0; i < mb.hypothesisOwnGoalCount; ++i)
                if (equalSpans(mb.nameMap.decodeView(mb.hypothesisOwnGoalIds[i]), goal)) return true;
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            // Owned copies: the canonical reads below initialize the scope's
            // classes, and the caller's span may alias an interner.
            const ScratchString goalCopy = ScratchString::copyFrom(strings, goal.ptr, goal.len);
            const ScratchString canonicalGoal = canonicalAdmissionText(mb, StrSpan(goalCopy), scope, strings);
            for (int32_t i = 0; i < mb.hypothesisOwnGoalCount; ++i) {
                const StrSpan ownView = mb.nameMap.decodeView(mb.hypothesisOwnGoalIds[i]);
                const ScratchString own = ScratchString::copyFrom(strings, ownView.ptr, ownView.len);
                if (equalSpans(StrSpan(canonicalAdmissionText(mb, StrSpan(own), scope, strings)),
                        StrSpan(canonicalGoal)))
                    return true;
            }
            return false;
        }

        /// @brief Zero-copy-when-unchanged variant of `canonicalAdmissionText`
        ///        assuming `initializeCanonicalScope(mb, scope)` and non-empty
        ///        class bucket are already verified by the caller.
        /// @details Returns `text` directly (`changedOut = false`) without
        ///          allocating or copying onto `arena` when no substitution fires.
        /// @param mb         Resident logic block holding canonical member representatives.
        /// @param text       Input expression or subproof carrier text.
        /// @param scope      Interned non-zero scope id.
        /// @param arena      String-scratch arena used only when @p changedOut becomes true.
        /// @param prefixed   True when tokens carry the `u_` variable prefix.
        /// @param protect    Optional protected token excluded from substitution.
        /// @param changedOut Receives true iff any token was rewritten.
        /// @return Original @p text when unchanged, or rewritten span allocated on @p arena.
        inline StrSpan canonicalAdmissionTextPrepared(Memory& mb, StrSpan text, NameId scope,
                ScratchArena& arena, bool prefixed, StrSpan protect, bool& changedOut) {
            return canonicalAdmissionTextImpl(mb, text, scope, arena, prefixed, protect, nullptr, changedOut);
        }

        /// @brief Single-pass relevance check + prepared canonical normalization.
        /// @details Assumes `initializeCanonicalScope(mb, scope)` and non-empty
        ///          class bucket are already verified by the caller. Walks
        ///          substitution tokens once to report both whether any token is
        ///          a class member at @p scope (`anyClassMemberOut`) and whether
        ///          any token rewrites (`changedOut`), allocating on @p arena
        ///          only when @p changedOut becomes true.
        /// @param mb                Resident logic block holding canonical member representatives.
        /// @param text              Input expression or subproof carrier text.
        /// @param scope             Interned non-zero scope id.
        /// @param arena             String-scratch arena used only when @p changedOut becomes true.
        /// @param prefixed          True when tokens carry the `u_` variable prefix.
        /// @param protect           Optional protected token excluded from substitution.
        /// @param anyClassMemberOut Receives true iff any token is a class member at @p scope.
        /// @param changedOut        Receives true iff any token was rewritten.
        /// @return Original @p text when unchanged, or rewritten span allocated on @p arena.
        inline StrSpan canonicalAdmissionTextAndRelevance(Memory& mb, StrSpan text, NameId scope,
                ScratchArena& arena, bool prefixed, StrSpan protect,
                bool& anyClassMemberOut, bool& changedOut) {
            return canonicalAdmissionTextImpl(mb, text, scope, arena, prefixed, protect,
                &anyClassMemberOut, changedOut);
        }

        /// @brief Shared implementation of `canonicalAdmissionTextPrepared` and
        ///        `canonicalAdmissionTextAndRelevance`.
        /// @details Walks substitution tokens once; when @p anyClassMemberOut is
        ///          non-null, records whether any token hits `canonicalMemberRepresentatives`
        ///          at @p scope.
        /// @param mb                Resident logic block holding canonical member representatives.
        /// @param text              Input expression or subproof carrier text.
        /// @param scope             Interned non-zero scope id.
        /// @param arena             String-scratch arena used only when @p changedOut becomes true.
        /// @param prefixed          True when tokens carry the `u_` variable prefix.
        /// @param protect           Optional protected token excluded from substitution.
        /// @param anyClassMemberOut Optional output flag receiving class-membership relevance.
        /// @param changedOut        Receives true iff any token was rewritten.
        /// @return Original @p text when unchanged, or rewritten span allocated on @p arena.
        inline StrSpan canonicalAdmissionTextImpl(Memory& mb, StrSpan text, NameId scope,
                ScratchArena& arena, bool prefixed, StrSpan protect,
                bool* anyClassMemberOut, bool& changedOut) {
            assert(scope != 0);
            StrSpan cur = text;
            StrSpan literalGoal, payload;
            while (gl::ScopeSyntax::splitSubproofPayload(cur, literalGoal, payload)) {
                cur = payload;
            }
            const int32_t prefix = static_cast<int32_t>(cur.ptr - text.ptr);

            StrSpan body = cur;
            if (!body.empty() && body[0] == '!') body = StrSpan(body.ptr + 1, body.len - 1);
            if (startsWithSpan(body, "(Anchor", 7) || startsWithSpan(body, "Anchor", 6)) {
                if (anyClassMemberOut != nullptr) *anyClassMemberOut = false;
                changedOut = false;
                return text;
            }
            StrReplacement pairs[ExecutionParameters::MAX_ARITY];
            int32_t count = 0;
            bool anyMember = false;
            const bool bare = !containsSpan(cur, StrSpan("[", 1));
            const auto token = [&](StrSpan original) {
                if (equalSpans(original, StrSpan("marker", 6)) || equalSpans(original, protect)) return;
                const bool prefixFlag = prefixed && startsWithSpan(original, "u_", 2);
                const StrSpan name = prefixFlag ? stripUPrefixSpan(original) : original;
                if (anyClassMemberOut != nullptr) {
                    const NameId member = mb.nameMap.lookup(name);
                    if (member == 0) return;
                    const int64_t* rep = mb.lbMemory.canonicalMemberRepresentatives.find(packInt32Pair(member, scope));
                    if (rep == nullptr) return;
                    anyMember = true;
                    const NameId canon = canonicalRecordNormal(*rep);
                    if (canon == 0 || canon == member) return;
                    if (replacementPairsContainKey(pairs, count, original)) return;
                    StrSpan replacement = mb.nameMap.decodeView(canon);
                    if (prefixFlag) replacement = StrSpan(uPrefixScratch(arena, replacement));
                    assert(count < ExecutionParameters::MAX_ARITY);
                    pairs[count++] = { original, replacement };
                    return;
                }
                if (replacementPairsContainKey(pairs, count, original)) return;
                StrSpan replacement = canonicalArgumentAtScope(mb, name, scope);
                if (equalSpans(replacement, name)) return;
                if (prefixFlag) replacement = StrSpan(uPrefixScratch(arena, replacement));
                assert(count < ExecutionParameters::MAX_ARITY);
                pairs[count++] = { original, replacement };
            };
            if (bare) token(cur);
            else forEachSubstitutionToken(cur, token);
            if (anyClassMemberOut != nullptr) *anyClassMemberOut = anyMember;
            if (count == 0) {
                changedOut = false;
                return text;
            }
            changedOut = true;
            const StrSpan normalizedText = bare
                ? StrSpan(ScratchString::copyFrom(arena, pairs[0].value.ptr, pairs[0].value.len))
                : StrSpan(replaceKeysScratch(arena, cur, pairs, count));
            if (prefix == 0) return normalizedText;
            return StrSpan(concatScratch(arena, { StrSpan(text.ptr, prefix), normalizedText }));
        }

        /// @brief Extract the shape prefix of @p text up to `'['`, or @p text when `'['` is absent.
        /// @details Scans sequentially for `'['` and returns the leading slice. Pure read.
        /// @param text Statement or template span.
        /// @return Leading slice before the first `'['`, or all of @p text.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see ensureCanonicalTemplateIndex, knownStatementShapeLabel.
        static inline StrSpan shapePrefixSpan(StrSpan text) {
            assert(text.len >= 0 && (text.len == 0 || text.ptr != nullptr)
                && "shapePrefixSpan: expected valid text span");
            int32_t length = 0;
            while (length < text.len && text.ptr[length] != '[') ++length;
            return StrSpan(text.ptr, length);
        }

        /// @brief Index the bare substitution tokens of one authoritative source key.
        /// @details Mirrors `canonicalAdmissionTextPrepared`'s subproof-prefix strip,
        ///          `Anchor` exclusion, bare-token handling, `"marker"` skip, and
        ///          optional `u_`-prefix stripping so `index.sources` maps every
        ///          concrete member name that could become non-canonical at a
        ///          descendant target scope directly to the source key.
        /// @param index    Source dependency index (`CanonicalTemplateIndex::sources`).
        /// @param key      Packed `(orig, sourceScope)` logical source key.
        /// @param scope    Exact owning source scope (`sourceScope`).
        /// @param text     Source statement or template text.
        /// @param prefixed True when non-statement templates carry rigid `u_` prefixes.
        /// @return Nothing.
        /// @invariant Never mints into `mb.nameMap` or `mb.templateInterner`.
        /// @see ensureCanonicalTemplateIndex, textHasNonCanonicalAt.
        static inline void indexSourceTokens(CanonicalUseIndex& index, int64_t key,
                NameId scope, StrSpan text, bool prefixed) {
            index.remember(key);
            StrSpan cur = text;
            StrSpan literalGoal, payload;
            while (gl::ScopeSyntax::splitSubproofPayload(cur, literalGoal, payload)) {
                cur = payload;
            }
            StrSpan body = cur;
            if (!body.empty() && body[0] == '!') body = StrSpan(body.ptr + 1, body.len - 1);
            if (startsWithSpan(body, "(Anchor", 7) || startsWithSpan(body, "Anchor", 6)) return;
            const auto addToken = [&](StrSpan original) {
                if (equalSpans(original, StrSpan("marker", 6))) return;
                const StrSpan name = (prefixed && startsWithSpan(original, "u_", 2))
                    ? stripUPrefixSpan(original) : original;
                if (!name.empty()) index.add(key, scope, name);
            };
            if (!containsSpan(cur, StrSpan("[", 1))) addToken(cur);
            else forEachSubstitutionToken(cur, addToken);
        }

        /// @brief Test whether @p text contains any token whose normal representative
        ///        at @p scope differs from itself.
        /// @details Shares exact subproof-prefix, `Anchor`, `"marker"`, and
        ///          `prefixed` `u_`-strip semantics with `canonicalAdmissionTextPrepared`,
        ///          returning true iff canonicalizing @p text at @p scope would change it.
        /// @param mb       Owning block holding `nameMap` and `canonicalMemberRepresentatives`.
        /// @param text     Source statement or template text.
        /// @param scope    Initialized non-zero comparison target scope.
        /// @param prefixed True when non-statement templates carry rigid `u_` prefixes.
        /// @return True iff at least one concrete token in @p text rewrites at @p scope.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see canonicalAdmissionTextPrepared, ensureCanonicalTemplateIndex.
        inline bool textHasNonCanonicalAt(Memory& mb, StrSpan text, NameId scope, bool prefixed) {
            assert(scope != 0 && "textHasNonCanonicalAt: expected registered target scope");
            const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(scope);
            if (bucket == 0 || mb.canonicalEquivalenceClassesMap.runLen(bucket) == 0) return false;
            StrSpan cur = text;
            StrSpan literalGoal, payload;
            while (gl::ScopeSyntax::splitSubproofPayload(cur, literalGoal, payload)) {
                cur = payload;
            }
            StrSpan body = cur;
            if (!body.empty() && body[0] == '!') body = StrSpan(body.ptr + 1, body.len - 1);
            if (startsWithSpan(body, "(Anchor", 7) || startsWithSpan(body, "Anchor", 6)) return false;
            bool hasNonCanon = false;
            const auto checkToken = [&](StrSpan original) {
                if (hasNonCanon || equalSpans(original, StrSpan("marker", 6))) return;
                const StrSpan name = (prefixed && startsWithSpan(original, "u_", 2))
                    ? stripUPrefixSpan(original) : original;
                const NameId member = mb.nameMap.lookup(name);
                if (member != 0 && canonicalMemberIdAtScope(mb, member, scope) != member)
                    hasNonCanon = true;
            };
            if (!containsSpan(cur, StrSpan("[", 1))) checkToken(cur);
            else forEachSubstitutionToken(cur, checkToken);
            return hasNonCanon;
        }

        /// @brief Seed Set-2 pending projections for a newly requested `(queryLabel, sourceScope) -> targetScope` target.
        /// @details Registers `targetScope -> sourceScope` in `index.sourcesByTarget`
        ///          and walks only non-canonical class members at @p targetScope,
        ///          queuing matching keys of @p queryLabel from `index.sources`
        ///          that are live in @p map and not yet projected in `index.forms`.
        /// @tparam Map         Authoritative map or set.
        /// @param mb           Owning block holding complete canonical classes.
        /// @param map          Authoritative store checked for key liveness.
        /// @param index        Derived canonical template index.
        /// @param queryLabel   Positive shape label id being queried.
        /// @param sourceScope  Exact source scope of queried keys.
        /// @param targetScope  Initialized comparison scope.
        /// @param arena        Per-slot general scratch arena for straddling class views.
        /// @return Nothing.
        /// @invariant Never projects keys whose tokens are all canonical at @p targetScope (Set 1).
        /// @see matchingCanonicalTemplates, matchingCanonicalTemplatesPrepared.
        template<class Map>
        inline void seedTargetNonCanonicalKeys(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                int32_t queryLabel, NameId sourceScope, NameId targetScope, ScratchArena& arena) {
            index.sourcesByTarget.insert(targetScope, sourceScope);
            const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(targetScope);
            if (bucket == 0) return;
            const int32_t classCount = mb.canonicalEquivalenceClassesMap.runLen(bucket);
            for (int32_t ci = 0; ci < classCount; ++ci) {
                ScratchScope clsScope(arena);
                int32_t blen = 0;
                const char* bp = mb.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, ci, blen, arena);
                const EquivalenceClassView view{ bp, blen };
                const int32_t mCount = view.memberCount();
                for (int32_t mi = 0; mi < mCount; ++mi) {
                    const NameId member = view.memberId(mi);
                    if (canonicalMemberIdAtScope(mb, member, targetScope) == member) continue;
                    index.sources.forEach(sourceScope, mb.nameMap.decodeView(member), [&](int64_t key) {
                        const StatementKey src = Codec<StatementKey>::decode(key);
                        const int32_t* labelPtr = index.labelByOrig.find(src.orig);
                        assert(labelPtr != nullptr
                            && "CanonicalTemplateMatcher::seedTargetNonCanonicalKeys: indexed source missing shape label");
                        if (*labelPtr != queryLabel) return;
                        const int64_t identity = packInt32Pair(src.orig, targetScope);
                        if (index.forms.lookup(identity) == 0 && map.lookup(key) != 0) {
                            index.enqueueProjection(identity, queryLabel);
                        }
                    });
                }
            }
        }

/// @brief Extend template-shape and scope postings for newly stored keys.
        /// @details Existing projections remain in place. New keys index their
        /// bare tokens into `index.sources` and are queued only for active
        /// target scopes where at least one token is non-canonical (Set 2);
        /// unchanged keys are served directly in O(1) via Set 1.
        /// @tparam Map Authoritative template-keyed map or set.
        /// @param mb Owning block and template interner.
        /// @param map Source records whose original keys remain authoritative.
        /// @param index Derived matching index for this store.
        /// @param arena Caller-owned scratch.
        /// @param statements Read originals from NameMap instead of the template interner.
        /// @return Nothing.
template<class Map>
        inline void ensureCanonicalTemplateIndex(Memory& mb,const Map& map,CanonicalTemplateIndex& index,ScratchArena& arena,bool statements=false) {
            RT_SCOPE_HERE("CANONICAL_MATCH_INDEX_SYNC");
            index.sources.synchronize(map,arena,[&](int64_t key) {
                const StatementKey source=Codec<StatementKey>::decode(key);
                const StrSpan text=statements ? mb.nameMap.decodeView(source.orig) : mb.templateInterner.decodeView(source.orig);
                const int32_t label = index.labels.mint(shapePrefixSpan(text));
                index.labelByOrig.upsert(source.orig, label);
                indexSourceTokens(index.sources, key, source.validity, text, !statements);
                const int64_t shapeScope=packInt32Pair(label,source.validity);
                index.keysByShape.insert(shapeScope,key);
                index.scopesByShape.insert(label,source.validity);
                index.targetsByShape.forEach(shapeScope,[&](int64_t target) {
                    const NameId targetScope = static_cast<NameId>(target);
                    const int64_t identity=packInt32Pair(source.orig,targetScope);
                    if (index.forms.lookup(identity) == 0
                        && textHasNonCanonicalAt(mb, text, targetScope, !statements)) {
                        index.enqueueProjection(identity, label);
                    }
                });
            });
        }

/// @brief Find original template keys equivalent at one effective scope.
        /// @details First use projects eligible source templates once. Later source
        /// insertions and equality changes update only dependent projections. Cached
        /// keys never change ancestor ownership, and the authoritative map excludes
        /// retired results. Returned keys are sorted by their original template.
        /// @tparam Map Authoritative admission, source or demand map.
        /// @param mb Owning block and current canonical classes.
        /// @param map Authoritative map queried without mutation.
        /// @param index Derived comparison cache for this map.
        /// @param expression Query template, with the map's ordinary marker/prefix shape.
        /// @param sourceScope Exact original ownership scope permitted by this route.
        /// @param targetScope Scope where both compared forms are normalized.
        /// @param output Empty caller-owned vector receiving existing source keys.
        /// @param arena Caller-owned page-tier scratch.
        /// @param statements Use NameMap originals and preserve statement-specific shape rules.
        /// @return Nothing.
template<class Map>
        inline void matchingCanonicalTemplates(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                StrSpan expression, NameId sourceScope, NameId targetScope,
                PagedVector<int64_t>& output, ScratchArena& arena, bool statements=false,
                bool sortOutput=true) {
            RT_SCOPE_HERE("CANONICAL_MATCH_QUERY");
            assert(sourceScope == targetScope || mb.nameMap.isStrictAncestor(sourceScope, targetScope));
            const auto originalText = [&](int32_t id) -> StrSpan {
                return statements ? mb.nameMap.decodeView(id) : mb.templateInterner.decodeView(id);
            };
            canonicalizer.initializeCanonicalScope(mb, targetScope);
            bool relevant = false;
            const int32_t view = mb.canonicalEquivalenceClassesMap.lookup(targetScope);
            if (view != 0) {
                StrSpan literalGoal, dependencyText = expression, payload;
                if (gl::ScopeSyntax::splitSubproofPayload(expression,literalGoal,payload)) dependencyText = payload;
                forEachSubstitutionToken(dependencyText, [&](StrSpan token) {
                    if (relevant) return;
                    if (!statements) token = stripUPrefixSpan(token);
                    const NameId member = mb.nameMap.lookup(token);
                    if (member != 0 && mb.lbMemory.canonicalMemberRepresentatives.lookup(packInt32Pair(member, targetScope)) != 0)
                        relevant = true;
                });
            }
            if (!relevant) {
                const int32_t text = statements ? mb.nameMap.lookup(expression) : mb.templateInterner.lookup(expression);
                const int64_t key = packInt32Pair(text, sourceScope);
                if (text != 0 && map.lookup(key) != 0) output.push_back(key);
                return;
            }

            ScratchArena& strings = workerStringScratch();
            ScratchScope queryLifetime(strings);
            const ScratchString queryText = ScratchString::copyFrom(strings, expression.ptr, expression.len);
            expression = StrSpan(queryText);

            ensureCanonicalTemplateIndex(mb, map, index, arena, statements);
            const int32_t queryLabel = index.labels.mint(shapePrefixSpan(expression));
            const int64_t shapeScope = packInt32Pair(queryLabel, sourceScope);
            if (index.targetsByShape.insert(shapeScope, targetScope)) {
                index.dirty = DirtyState::Restructured;
                seedTargetNonCanonicalKeys(mb, map, index, queryLabel, sourceScope, targetScope, arena);
            }
            const int64_t queryPendingKey = packInt32Pair(queryLabel, targetScope);
            const int64_t unlabeledPendingKey = packInt32Pair(0, targetScope);
            const bool hasLabeledPending = index.pendingByShape.containsKey(queryPendingKey);
            const bool hasUnlabeledPending = index.pendingByShape.containsKey(unlabeledPendingKey);
            if (hasLabeledPending || hasUnlabeledPending) {
                rebuildPendingCanonicalTemplates(mb, index, queryLabel, targetScope,
                    mb.canonicalEquivalenceClassesMap.runLen(view) != 0,
                    hasLabeledPending, hasUnlabeledPending, arena, strings, statements);
            }
            ScratchScope queryFrame(strings);
            bool queryChanged = false;
            const StrSpan canonical = (mb.canonicalEquivalenceClassesMap.runLen(view) != 0)
                ? canonicalAdmissionTextPrepared(mb, expression, targetScope, strings, !statements, StrSpan(), queryChanged)
                : expression;
            collectCanonicalTemplateMatches(mb, map, index, canonical, sourceScope, targetScope,
                output, arena, statements, sortOutput);
        }

        /// @brief Rebuild queued pending entries for `(queryLabel, targetScope)` and `(0, targetScope)`.
        /// @details Shared helper unifying the rebuild/erase loops of `matchingCanonicalTemplates`
        ///          and `matchingCanonicalTemplatesPrepared`.
        /// @param mb                  Owning block and canonical classes.
        /// @param index               Canonical comparison cache owning pending queues.
        /// @param queryLabel          Shape label id of the active query.
        /// @param targetScope         Scope where forms are normalized.
        /// @param hasNonEmptyClasses  Whether @p targetScope holds any canonical equivalence class.
        /// @param hasLabeledPending   Whether `pendingByShape` has entries for `(queryLabel, targetScope)`.
        /// @param hasUnlabeledPending Whether `pendingByShape` has entries for `(0, targetScope)`.
        /// @param arena               Caller page-tier scratch.
        /// @param strings             Caller string scratch.
        /// @param statements          True when keys reference `mb.nameMap`; false for `templateInterner`.
        /// @return Nothing.
        inline void rebuildPendingCanonicalTemplates(Memory& mb, CanonicalTemplateIndex& index,
                int32_t queryLabel, NameId targetScope, bool hasNonEmptyClasses,
                bool hasLabeledPending, bool hasUnlabeledPending,
                ScratchArena& arena, ScratchArena& strings, bool statements) {
            const auto originalText = [&](int32_t id) -> StrSpan {
                return statements ? mb.nameMap.decodeView(id) : mb.templateInterner.decodeView(id);
            };
            const int64_t queryPendingKey = packInt32Pair(queryLabel, targetScope);
            const int64_t unlabeledPendingKey = packInt32Pair(0, targetScope);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> pending(&arena, &dirty);
            if (hasLabeledPending) {
                index.pendingByShape.forEach(queryPendingKey, [&](int64_t key) { pending.push_back(key); });
            }
            const int32_t labeledCount = pending.size();
            if (hasUnlabeledPending) {
                index.pendingByShape.forEach(unlabeledPendingKey, [&](int64_t key) { pending.push_back(key); });
            }
            if (pending.empty()) return;
            const auto processPendingKey = [&](int64_t key) {
                RT_SCOPE_HERE("CANONICAL_MATCH_REBUILD");
                RT_NOTE_ITERATIONS_HERE(1);
                ++index.rebuildCount;
                ScratchScope frame(strings);
                const StatementKey original = Codec<StatementKey>::decode(key);
                const StrSpan origText = originalText(original.orig);
                bool changed = false;
                const StrSpan canonicalSpan = hasNonEmptyClasses
                    ? canonicalAdmissionTextPrepared(mb, origText, targetScope, strings, !statements, StrSpan(), changed)
                    : origText;
                const int32_t result = (!statements && !changed)
                    ? original.orig
                    : mb.templateInterner.encode(canonicalSpan);
                const int32_t* previous = index.forms.find(key);
                if (previous == nullptr || *previous != result) {
                    if (previous != nullptr) index.matches.erase(packInt32Pair(*previous, targetScope), original.orig);
                    index.forms.upsert(key, result);
                    index.matches.insert(packInt32Pair(result, targetScope), original.orig);
                    if (previous != nullptr) index.uses.erase(key, arena);
                    indexCanonicalText(index.uses, key, targetScope, originalText(original.orig));
                    if (changed)
                        indexCanonicalText(index.uses, key, targetScope, mb.templateInterner.decodeView(result));
                }
            };
            if (pending.size() == 1) {
                processPendingKey(pending[0]);
            } else {
                const auto less = [&](int32_t a, int32_t b) {
                    return compareSpans(originalText(Codec<StatementKey>::decode(pending[a]).orig),
                        originalText(Codec<StatementKey>::decode(pending[b]).orig)) < 0;
                };
                ChunkSortedOrdinals<decltype(less)> order(arena, pending.size(), 0, less);
                for (int32_t i = 0; i < pending.size(); ++i) processPendingKey(pending[order.next()]);
            }
            for (int32_t i = 0; i < pending.size(); ++i) {
                const int64_t shapeKey = (i < labeledCount) ? queryPendingKey : unlabeledPendingKey;
                const bool shapeErased = index.pendingByShape.erase(shapeKey, pending[i]);
                assert(shapeErased);
                const bool erased = index.pending.erase(targetScope, pending[i]);
                assert(erased);
            }
            index.dirty = DirtyState::Restructured;
            index.pending.maintain();
            index.pendingByShape.maintain();
        }

        /// @brief Emit exact and projected canonical matches from @p map and @p index into @p output.
        /// @details Shared lookup tail unifying `matchingCanonicalTemplates` and
        ///          `matchingCanonicalTemplatesPrepared`.
        /// @tparam Map         Authoritative map queried without mutation.
        /// @param mb           Owning block.
        /// @param map          Authoritative map.
        /// @param index        Synchronized canonical comparison cache.
        /// @param canonical    Already-normalized query expression span.
        /// @param sourceScope  Exact original ownership scope permitted by the route.
        /// @param targetScope  Scope where forms are normalized.
        /// @param output       Destination vector receiving matching keys.
        /// @param arena        Caller page-tier scratch.
        /// @param statements   True when keys reference `mb.nameMap`; false for `templateInterner`.
        /// @param sortOutput   Whether to deduplicate and sort output keys.
        /// @return Nothing.
        template<class Map>
        inline void collectCanonicalTemplateMatches(Memory& mb, const Map& map,
                CanonicalTemplateIndex& index, StrSpan canonical, NameId sourceScope,
                NameId targetScope, PagedVector<int64_t>& output, ScratchArena& arena,
                bool statements, bool sortOutput) {
            const int32_t exactOrig = statements ? mb.nameMap.lookup(canonical)
                                                 : mb.templateInterner.lookup(canonical);
            const int64_t exactKey = exactOrig != 0 ? packInt32Pair(exactOrig, sourceScope) : 0;
            const bool hasExact = exactOrig != 0 && map.lookup(exactKey) != 0;
            const int32_t query = statements ? mb.templateInterner.lookup(canonical) : exactOrig;
            if (query == 0) {
                if (hasExact) output.push_back(exactKey);
                return;
            }
            if (!sortOutput) {
                if (hasExact) output.push_back(exactKey);
                index.matches.forEach(packInt32Pair(query, targetScope), [&](int64_t original) {
                    if (hasExact && static_cast<int32_t>(original) == exactOrig) return;
                    const int64_t key = packInt32Pair(static_cast<int32_t>(original), sourceScope);
                    if (map.lookup(key) != 0) output.push_back(key);
                });
                return;
            }
            DirtyState dirty = DirtyState::Clean;
            TypedColdSet<int64_t> found(&arena, &dirty);
            if (hasExact) found.mint(exactKey);
            index.matches.forEach(packInt32Pair(query, targetScope), [&](int64_t original) {
                const int64_t key = packInt32Pair(static_cast<int32_t>(original), sourceScope);
                if (map.lookup(key) != 0) found.mint(key);
            });
            if (found.count() == 0) return;
            sortTemplateKeysDecoded(mb, arena, found.count(), [&](int32_t i) { return found.keyAt(i + 1); },
                output, statements);
        }

/// @brief Query a pre-normalized, pre-synchronized canonical template index.
        /// @details Caller guarantees `initializeCanonicalScope(mb, targetScope)`
        ///          with a non-empty class bucket, `ensureCanonicalTemplateIndex`
        ///          already synchronized, and `canonicalExpression` already
        ///          normalized at @p targetScope with shape label @p queryLabel.
        /// @tparam Map Authoritative map queried without mutation.
        /// @param mb                  Owning block and current canonical classes.
        /// @param map                 Authoritative map queried without mutation.
        /// @param index               Pre-synchronized canonical comparison cache.
        /// @param canonicalExpression Query expression already normalized at @p targetScope.
        /// @param queryLabel          Shape label id of @p canonicalExpression (> 0).
        /// @param sourceScope         Exact original ownership scope permitted by this route.
        /// @param targetScope         Scope where both compared forms are normalized.
        /// @param output              Caller-owned vector receiving matching source keys.
        /// @param arena               Caller-owned page-tier scratch.
        /// @param strings             Caller-owned string scratch (holding @p canonicalExpression below any rewind).
        /// @param statements          Use NameMap originals for statement keys.
        /// @param sortOutput          Whether to sort returned keys.
        /// @return Nothing.
template<class Map>
        inline void matchingCanonicalTemplatesPrepared(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                StrSpan canonicalExpression, int32_t queryLabel, NameId sourceScope, NameId targetScope,
                PagedVector<int64_t>& output, ScratchArena& arena, ScratchArena& strings,
                bool statements=true, bool sortOutput=false) {
            RT_SCOPE_HERE("CANONICAL_MATCH_QUERY");
            assert(queryLabel != 0);
            assert(sourceScope == targetScope || mb.nameMap.isStrictAncestor(sourceScope, targetScope));
            const int64_t shapeScope = packInt32Pair(queryLabel, sourceScope);
            if (index.targetsByShape.insert(shapeScope, targetScope)) {
                index.dirty = DirtyState::Restructured;
                seedTargetNonCanonicalKeys(mb, map, index, queryLabel, sourceScope, targetScope, arena);
            }
            const int64_t queryPendingKey = packInt32Pair(queryLabel, targetScope);
            const int64_t unlabeledPendingKey = packInt32Pair(0, targetScope);
            const bool hasLabeledPending = index.pendingByShape.containsKey(queryPendingKey);
            const bool hasUnlabeledPending = index.pendingByShape.containsKey(unlabeledPendingKey);
            if (hasLabeledPending || hasUnlabeledPending) {
                rebuildPendingCanonicalTemplates(mb, index, queryLabel, targetScope,
                    /*hasNonEmptyClasses=*/true, hasLabeledPending, hasUnlabeledPending,
                    arena, strings, statements);
            }
            collectCanonicalTemplateMatches(mb, map, index, canonicalExpression, sourceScope,
                targetScope, output, arena, statements, sortOutput);
        }

/// @brief Test admission identity at its effective scope while retaining ownership.
        /// @details Exact source-owned raw or target-canonical keys establish a
        /// positive answer without projecting other records. Aliases use the same
        /// canonical projection cache as record-valued reads. A missing template
        /// is an ordinary absence; scope eligibility and proof policy are unchanged.
        /// @tparam Map Authoritative marked-template map or set.
        /// @param mb Owning block.
        /// @param map Authoritative records.
        /// @param index Derived comparisons for this record kind.
        /// @param expression Query template.
        /// @param validity Source ownership scope.
        /// @param target Effective comparison scope, or zero for the source scope.
        /// @return Whether at least one original record matches canonically.
template<class Map>
        inline bool canonicalTemplatePresent(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                StrSpan expression, StrSpan validity, NameId target = 0) {
            return canonicalTemplatePresentIf(mb, map, index, expression, validity, target,
                [](int64_t) { return true; });
        }

/// @brief Test whether @p expression matches canonically at @p validity or at `"main"` for @p validity.
        /// @details Resolves @p validity once as target scope and probes `canonicalTemplatePresent` at @p validity and `"main"`.
        /// @tparam Map Authoritative marked-template map or set.
        /// @param mb Owning block.
        /// @param map Authoritative records.
        /// @param index Derived comparisons for this record kind.
        /// @param expression Query template.
        /// @param validity Target validity scope name.
        /// @return True iff either probe matches canonically.
        /// @invariant Adds no record; may extend the derived index only.
        /// @see canonicalTemplatePresent.
template<class Map>
        inline bool templatePresentAtScopeOrMain(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                StrSpan expression, StrSpan validity) {
            assert(expression.len > 0 && "templatePresentAtScopeOrMain: expression must be non-empty");
            assert(validity.len > 0 && "templatePresentAtScopeOrMain: validity scope must be non-empty");
            const NameId target = mb.nameMap.lookup(validity);
            return canonicalTemplatePresent(mb, map, index, expression, validity, target)
                || canonicalTemplatePresent(mb, map, index, expression, StrSpan("main", 4), target);
        }

/// @brief Look up the shape label of @p expression in `statementMatches`, optionally syncing the index.
        /// @details When @p ensureIndex is true, synchronizes `statementMatches` against `mb.intKnownStatements` on worker scratch first.
        /// @param mb Owning block holding `intKnownStatements` and `canonicalUses.statementMatches`.
        /// @param expression Statement text whose shape prefix is queried.
        /// @param ensureIndex Whether to synchronize `statementMatches` before looking up the label.
        /// @return Positive shape label identifier in `statementMatches.labels`, or `0` when absent.
        /// @invariant Mints nothing into `mb.nameMap`.
        /// @see shapePrefixSpan, anyKnownStatementOfShapeAtOrAbove.
        inline int32_t knownStatementShapeLabel(Memory& mb, StrSpan expression, bool ensureIndex = true) {
            assert(expression.len > 0 && "knownStatementShapeLabel: expression must be non-empty");
            if (ensureIndex) {
                ScratchArena& arena = workerGenScratch();
                ScratchScope frame(arena);
                ensureCanonicalTemplateIndex(
                    mb, mb.intKnownStatements, mb.lbMemory.canonicalUses.statementMatches, arena, true);
            }
            return mb.lbMemory.canonicalUses.statementMatches.labels.lookup(shapePrefixSpan(expression));
        }

/// @brief Return whether any known statement with shape @p label at @p scope or an ancestor satisfies @p predicate.
        /// @details Walks `mb.nameMap` ancestors in order, probes `keysByShape` for `(label, ancestor)`, skips keys absent from `mb.intKnownStatements`, and stops on the first known statement for which @p predicate returns true.
        /// @tparam Predicate Callable `bool(StrSpan knownStatement)`.
        /// @param mb Owning block (`intKnownStatements`, `nameMap`, and `statementMatches` read-only).
        /// @param label Positive shape label returned by `knownStatementShapeLabel`.
        /// @param scope Registered query validity scope identifier.
        /// @param predicate Callable tested on each candidate statement span; returning true stops the scan.
        /// @return True iff @p predicate accepted at least one active known statement.
        /// @invariant Mints and allocates nothing.
        /// @see knownStatementShapeLabel.
template<class Predicate>
        static inline bool anyKnownStatementOfShapeAtOrAbove(const Memory& mb, int32_t label, NameId scope,
                Predicate&& predicate) {
            assert(label > 0 && "anyKnownStatementOfShapeAtOrAbove: expected positive shape label");
            assert(scope != 0 && "anyKnownStatementOfShapeAtOrAbove: expected registered validity scope");
            const CanonicalTemplateIndex& index = mb.lbMemory.canonicalUses.statementMatches;
            bool hit = false;
            const int32_t ancestorN = mb.nameMap.ancLen(scope);
            for (int32_t k = 0; k < ancestorN && !hit; ++k) {
                index.keysByShape.forEachWhile(packInt32Pair(label, mb.nameMap.ancAt(scope, k)), [&](int64_t key) {
                    if (mb.intKnownStatements.lookup(key) == 0) return true;
                    hit = predicate(mb.nameMap.decodeView(Codec<StatementKey>::decode(key).orig));
                    return !hit;
                });
            }
            return hit;
        }

/// @brief Test admission identity owned at a scope or at any strict
        ///        ancestor of it, compared at the scope.
        ///
        /// @details
        /// The record visibility of a stored instruction's continuation
        /// (D-572): a record owned at an
        /// ancestor holds below it as well. The scope itself is probed first,
        /// then each strict ancestor in `ScopeSyntax::copyStrictAncestorSpans`
        /// order, every probe `canonicalTemplatePresent` with the owning scope as
        /// source and @p validity as target. An unregistered @p validity is an
        /// ordinary absence, as for `canonicalTemplatePresent`. The query text
        /// and the scope are copied before the first probe, since the
        /// class-aware match mints templates.
        /// @tparam Map Authoritative marked-template map or set.
        /// @param mb Owning block.
        /// @param map Authoritative records.
        /// @param index Derived comparisons for this record kind.
        /// @param expression Query template.
        /// @param validity The comparison scope; owners at it or above count.
        /// @return Whether a record owned at @p validity or at a strict
        ///         ancestor matches canonically at @p validity.
        /// @invariant Adds no record; may extend the derived index only.
        /// @see canonicalTemplatePresent,
        ///      IntegrationProcessor::prepareIntegrationCore2,
        ///      ImplicationSubproofs::openImplicationSubproof.
template<class Map>
        inline bool canonicalTemplatePresentAtOrAbove(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                StrSpan expression, StrSpan validity) {
            const NameId target = mb.nameMap.lookup(validity);
            if (target == 0) return false;
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            const ScratchString text = ScratchString::copyFrom(strings, expression.ptr, expression.len);
            const ScratchString scope = ScratchString::copyFrom(strings, validity.ptr, validity.len);
            StrSpan ancestors[ExecutionParameters::MAX_SCOPE_DEPTH];
            const int32_t ancestorN = gl::ScopeSyntax::copyStrictAncestorSpans(mb, StrSpan(scope), ancestors, strings);
            if (canonicalTemplatePresent(mb, map, index, StrSpan(text), StrSpan(scope), target)) return true;
            for (int32_t a = 0; a < ancestorN; ++a)
                if (canonicalTemplatePresent(mb, map, index, StrSpan(text), ancestors[a], target)) return true;
            return false;
        }

/// @brief Test admission identity at its effective scope, counting only the
        ///        original records a predicate accepts.
        /// @details
        /// The shared core of `canonicalTemplatePresent`: the exact raw key,
        /// then the target-canonical key, then the class-aware matches
        /// (`matchingCanonicalTemplates`, in their sorted order), each counted
        /// only when @p accept returns true for its packed source key. A
        /// rejected exact hit falls through to the later forms, which may name
        /// another record. With an accept-all predicate the answer equals the
        /// former unfiltered test, probe for probe. The predicate is a pure
        /// read; it must not mutate @p map.
        /// @tparam Map Authoritative marked-template map or set.
        /// @tparam Accept Callable `bool(int64_t key)` over packed source keys.
        /// @param mb Owning block.
        /// @param map Authoritative records.
        /// @param index Derived comparisons for this record kind.
        /// @param expression Query template.
        /// @param validity Source ownership scope.
        /// @param target Effective comparison scope, or zero for the source scope.
        /// @param accept Whether a matching record counts.
        /// @return Whether at least one accepted original record matches canonically.
        /// @see canonicalTemplatePresent, matchingCanonicalTemplates,
        ///      AdmissionMemory::isAdmittedIntegrationDouble.
template<class Map, class Accept>
        inline bool canonicalTemplatePresentIf(Memory& mb, const Map& map, CanonicalTemplateIndex& index,
                StrSpan expression, StrSpan validity, NameId target, const Accept& accept) {
            const NameId source = mb.nameMap.lookup(validity);
            if (source == 0) return false;
            if (target == 0) target = source;
            assert(source == target || mb.nameMap.isStrictAncestor(source, target));
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const ScratchString original = ScratchString::copyFrom(strings, expression.ptr, expression.len);
            canonicalizer.initializeCanonicalScope(mb, target);
            const auto probe = [&](StrSpan candidate) {
                const int32_t id = mb.templateInterner.lookup(candidate);
                const int64_t key = packInt32Pair(id, source);
                return id != 0 && map.lookup(key) != 0 && accept(key);
            };
            if (probe(StrSpan(original))) return true;
            const ScratchString canonical = canonicalAdmissionText(mb, StrSpan(original), target, strings, true);
            if (probe(StrSpan(canonical))) return true;
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            matchingCanonicalTemplates(mb, map, index, StrSpan(canonical), source, target, matches, arena);
            for (int32_t i = 0; i < matches.size(); ++i)
                if (accept(matches[i])) return true;
            return false;
        }

        /// @brief Initialize canonical scope state on `mb` through the bound canonicalizer.
        /// @param mb    Owning block.
        /// @param scope Target validity scope id.
        void initializeCanonicalScope(Memory& mb, NameId scope) const {
            canonicalizer.initializeCanonicalScope(mb, scope);
        }

private:
Canonicalizer& canonicalizer;
};
}
