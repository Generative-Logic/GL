/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "implication_subproofs.hpp"
#include "admission_memory.hpp"
#include "scope_lifecycle.hpp"
#include "scope_syntax.hpp"
#include <algorithm>
namespace gl {
/// @brief Bind inputs for implication subproofs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Shared canonical matcher used by parked-subproof maintenance.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Read-only compiled implication templates and their formal inputs.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface (the replay of a promoted trial's source); must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface (the served test of a candidate's part); must outlive this component.
/// @return None; construction binds the supplied references.
ImplicationSubproofs::ImplicationSubproofs(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, IntegrationInstructionBuilder& integrationBuilder, const ProverParameters& parameters, EquivalenceQueries& equivalenceQueries, StatementMemory& statementMemory, RejectedSourceReplay& rejectedSourceReplay, AdmissionMemory& admissionMemory) : canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), definitions(definitions), integrationBuilder(integrationBuilder), parameters(parameters), equivalenceQueries(equivalenceQueries), statementMemory(statementMemory), rejectedSourceReplay(rejectedSourceReplay), admissionMemory(admissionMemory) {}

/// @brief Test whether distinct implication inputs coincide without an equality premise.
///
/// @details The compiled signature defines the input positions independently of
/// their actual names. Only a direct positive equality premise between the same
/// two formal inputs permits their identification, in either orientation. The
/// conclusion, nested compounds and bound premise variables grant no permission.
/// Complete equality classes at the supplied scope include ancestors but never
/// sibling or descendant facts; weak representatives do not affect membership.
///
/// @param signature Clean numbered implication instance whose inputs are fixed.
/// @param scope Registered scope at which to compare the actual input objects.
/// @param body Resident logic block supplying the complete equality view.
/// @return True exactly when an unlicensed pair of distinct input positions is equal.
/// @invariant This search predicate derives no statement and reads no proof history.
/// @see retireEqualInputImplicationSubproofs; openImplicationSubproof.
bool ImplicationSubproofs::hasForbiddenEqualInputs(StrSpan signature, NameId scope, Memory& body) {
    assert(scope != 0 && startsWithSpan(signature, "(implication", 12));
    StrSpan actual[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(signature, actual, ExecutionParameters::MAX_ARITY);
    if (count < 2) return false;

    canonicalizer.initializeCanonicalScope(body, scope);
    ScratchArena& arena = workerGenScratch();
    ScratchScope frame(arena);
    NameId names[ExecutionParameters::MAX_ARITY]{};
    int32_t classes[ExecutionParameters::MAX_ARITY]{};
    for (int32_t i = 0; i < count; ++i) names[i] = body.nameMap.lookup(actual[i]);
    const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(scope);
    if (bucket != 0) {
        const int32_t classCount = body.canonicalEquivalenceClassesMap.runLen(bucket);
        for (int32_t c = 0; c < classCount; ++c) {
            ScratchScope classFrame(arena);
            int32_t length = 0;
            const char* bytes = body.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, c, length, arena);
            const EquivalenceClassView view{bytes, length};
            for (int32_t i = 0; i < count; ++i)
                if (names[i] != 0 && classHasMember(view, names[i])) classes[i] = c + 1;
        }
    }

    const StaticLogicalEntity* definition = nullptr;
    StrSpan formal[ExecutionParameters::MAX_ARITY];
    for (int32_t a = 0; a < count; ++a) {
        for (int32_t b = a + 1; b < count; ++b) {
            if (!equalSpans(actual[a], actual[b])
                && (classes[a] == 0 || classes[a] != classes[b])) continue;
            if (definition == nullptr) {
                definition = definitions.staticImage().compiledEntity(extractExpressionSpan(signature));
                assert(definition != nullptr && definition->category == EntityCategory::Implication);
                assert(definition->elements.size() >= 2);
                const int32_t formalCount = getArgsSpans(definition->signature, formal,
                    ExecutionParameters::MAX_ARITY);
                assert(formalCount == count && definition->arity == count);
            }
            if (equalSpans(formal[a], formal[b])) continue;
            bool allowed = false;
            for (int32_t p = 0; p + 1 < definition->elements.size() && !allowed; ++p) {
                const StrSpan premise = definition->elements[p];
                if (!startsWithSpan(premise, "(=[", 3)) continue;
                StrSpan pair[2];
                const int32_t pairCount = getArgsSpans(premise, pair, 2);
                assert(pairCount == 2);
                allowed = (equalSpans(pair[0], formal[a]) && equalSpans(pair[1], formal[b]))
                    || (equalSpans(pair[0], formal[b]) && equalSpans(pair[1], formal[a]));
            }
            if (!allowed) return true;
        }
    }
    return false;
}

/// @brief Test whether an implication instance names a built-on-listed object.
///
/// @details An argument names a built-on-listed object (I-293) when it is in
/// `Memory::builtOnListedWitnesses` and every member of its complete equality
/// class at the scope is in the registry too. A class member outside the
/// registry names the same object without the listed construction, so the
/// verdict does not depend on which member the class-canonical choice
/// (`compareWitnessNames`, I-88) puts into the instance (I-217). An argument
/// in no class stands for itself. Complete equality classes at the supplied
/// scope include ancestors but never sibling or descendant facts.
///
/// @param signature Clean numbered implication instance whose inputs are fixed.
/// @param scope Registered scope at which to compare the actual input objects.
/// @param body Resident logic block supplying the registry and the complete equality view.
/// @return True exactly when some argument's whole class is built-on-listed.
/// @invariant This search predicate derives no statement and reads no proof history.
/// @see openImplicationSubproof; hasForbiddenEqualInputs.
bool ImplicationSubproofs::hasBuiltOnListedArgument(StrSpan signature, NameId scope, Memory& body) {
    assert(scope != 0 && "hasBuiltOnListedArgument: expected a registered scope");
    StrSpan actual[ExecutionParameters::MAX_ARITY];
    const int32_t count = getArgsSpans(signature, actual, ExecutionParameters::MAX_ARITY);
    bool anyListed = false;
    for (int32_t i = 0; i < count && !anyListed; ++i)
        anyListed = body.builtOnListedWitnesses.lookup(actual[i]) != 0;
    if (!anyListed) return false;

    canonicalizer.initializeCanonicalScope(body, scope);
    ScratchArena& arena = workerGenScratch();
    ScratchScope frame(arena);
    const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(scope);
    for (int32_t i = 0; i < count; ++i) {
        if (body.builtOnListedWitnesses.lookup(actual[i]) == 0) continue;
        // Every class member is interned at class commit (I-88), so a listed
        // name the NameMap never interned is in no class and stands for itself.
        const NameId name = body.nameMap.lookup(actual[i]);
        bool unlistedMember = false;
        if (name != 0 && bucket != 0) {
            const int32_t classCount = body.canonicalEquivalenceClassesMap.runLen(bucket);
            for (int32_t c = 0; c < classCount && !unlistedMember; ++c) {
                ScratchScope classFrame(arena);
                int32_t length = 0;
                const char* bytes = body.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, c, length, arena);
                const EquivalenceClassView view{bytes, length};
                if (!classHasMember(view, name)) continue;
                for (int32_t m = 0; m < view.memberCount() && !unlistedMember; ++m)
                    unlistedMember = body.builtOnListedWitnesses.lookup(
                        body.nameMap.decodeView(view.memberId(m))) == 0;
            }
        }
        if (!unlistedMember) return true;
    }
    return false;
}

/// @brief Retire implication subproofs whose distinct inputs become equal without permission.
///
/// @details Only induction-step blocks (recursionAuxyImplId != 0) are checked;
/// ordinary, contradiction, typing and induction-zero blocks are unchanged.
/// Both bare and goal-qualified numbered implication subproofs are selected
/// through their prepared scope identities. The input predicate reads
/// each subproof's own complete equality view. A hit queues that scope and its
/// descendants for the ordinary deferred wipe; history and the prepared key
/// survive, so the same candidate cannot reopen. This abandons search and never
/// records a contradiction, a proved implication or a parent goal closure.
///
/// @param body Resident logic block whose open implication subproofs are checked.
/// @return Nothing; offending scope roots are added to pendingWipeScopes.
/// @invariant Closed scopes and descendants of an already queued root are skipped.
/// @see hasForbiddenEqualInputs; retireSettledImplicationSubproofs.
void ImplicationSubproofs::retireEqualInputImplicationSubproofs(Memory& body) {
    if (body.recursionAuxyImplId == 0 || body.integrationPrepared.count() == 0) return;
    ScratchArena& arena = workerStringScratch();
    ScratchScope frame(arena);
    forEachPreparedImplicationSubproof(body, arena, /*wantOpen=*/true, /*bareOnly=*/false,
        [&](NameId scope, NameId, StrSpan bare, StrSpan, StrSpan) {
            ScratchScope candidateFrame(arena);
            const ScratchString signature = ScratchString::copyFrom(arena, bare.ptr, bare.len);
            if (hasForbiddenEqualInputs(StrSpan(signature), scope, body)) {
                RT_SCOPE_HERE("RETIRE_EQUAL_INPUT_SUBPROOF_HIT");
                body.pendingWipeScopes.mint(scope);
            }
            return true;
        });
}

/// @brief Retire the open induction scopes whose admitted names all equal
///        names their root holds.
///
/// @details An induction scope carries no assumption (D-519): its admission's
/// facts hold at its root, and a hypothesis instance on names the root
/// already holds is the root's in-place advance. A scope whose admitted
/// names, the one or two names its scope name carries after the chain
/// (`ScopeSyntax::inductionScopeNames`), each share a class of the scope's
/// complete equality view with a root name adds nothing the root does not
/// hold, so it joins the wipe drain (D-545). A
/// root name is an ordinary name (a number, `rec`, a copy) or a witness of an
/// ancestor block (its level below the block's). A scope of a settled tree,
/// and a scope that is wiped or queued itself or through an ancestor, is no
/// candidate, and so is an in-place scope, a one-name scope named by a root
/// name (D-546): it carries the path its aliases
/// duplicate. Nothing keeps a later admission from opening the scope again.
/// Only a block whose hypothesis ate (`LbMemory::inductionEats` non-empty)
/// scans its NameMap; candidates come in NameMap id order. Heap-free (Rule
/// 28): the payload names and the strong chain are copied onto the string
/// tier, the class views ride the gen-scratch tier.
///
/// @param body Resident logic block whose induction scopes are swept.
/// @return Nothing; retired scopes are added to pendingWipeScopes.
/// @invariant Deterministic: NameMap id order, one pass.
/// @see ScopeSyntax::inductionScopeNames; retireEqualInputImplicationSubproofs;
///      Memory::settleInductionTrees.
void ImplicationSubproofs::retireAliasInductionScopes(Memory& body) {
    if (body.lbMemory.inductionEats.count() == 0) return;
    ScratchArena& gArena = workerGenScratch();
    ScratchScope gFrame(gArena);
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sFrame(sArena);
    // The strong step's chains (sum and product,
    // D-566): a scope one of them opened carries
    // two names.
    StrSpan strongChains[2];
    int32_t strongChainN = 0;
    for (const NameId chainId : { body.inductionDoubleChainId, body.inductionProductChainId }) {
        if (chainId == 0) continue;
        const StrSpan view = body.nameMap.decodeView(chainId);
        strongChains[strongChainN++] = StrSpan(ScratchString::copyFrom(sArena, view.ptr, view.len));
    }
    const auto rootName = [&](StrSpan name) {
        const WitnessName witness = classifyWitnessName(name);
        return witness.kind == WitnessNameKind::Ordinary || witness.level < body.level;
    };
    const int32_t nameHighWater = body.nameMap.nameCount();
    for (NameId id = 1; id <= nameHighWater; ++id) {
        if (body.nameMap.parentOf(id) == 0 || !gl::ScopeSyntax::isInductionScope(body.nameMap, id)) continue;
        if (scopeClosedOrQueued(body, id) || body.inductionTreeSettled(id)) continue;
        ScratchScope candidateFrame(sArena);
        const StrSpan payloadView = body.nameMap.decodeSubView(body.nameMap.stackBack(id));
        const StrSpan payload(ScratchString::copyFrom(sArena, payloadView.ptr, payloadView.len));
        bool strongPayload = false;
        for (int32_t k = 0; k < strongChainN && !strongPayload; ++k)
            strongPayload = gl::ScopeSyntax::inductionPayloadNamesChain(payload, &strongChains[k], 1);
        const int32_t nameN = strongPayload ? 2 : 1;
        StrSpan names[2];
        gl::ScopeSyntax::inductionScopeNames(payload, nameN, names);
        // A one-name scope named by a root name is an in-place eat: it carries
        // the path its aliases duplicate and is never wiped
        // (D-546).
        if (nameN == 1 && rootName(names[0])) continue;
        bool alias = true;
        for (int32_t k = 0; k < nameN && alias; ++k) {
            if (rootName(names[k])) continue;
            alias = false;
            const NameId nameId = body.nameMap.lookup(names[k]);
            if (nameId == 0) break;
            canonicalizer.initializeCanonicalScope(body, id);
            const int32_t bucket = body.canonicalEquivalenceClassesMap.lookup(id);
            if (bucket == 0) break;
            const int32_t classCount = body.canonicalEquivalenceClassesMap.runLen(bucket);
            for (int32_t c = 0; c < classCount; ++c) {
                ScratchScope classFrame(gArena);
                int32_t length = 0;
                const char* bytes = body.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, c, length, gArena);
                const EquivalenceClassView view{bytes, length};
                if (!classHasMember(view, nameId)) continue;
                for (int32_t m = 0; m < view.memberCount() && !alias; ++m) {
                    const NameId member = view.memberId(m);
                    alias = member != nameId && rootName(body.nameMap.decodeView(member));
                }
                break;
            }
        }
        if (alias) {
            RT_SCOPE_HERE("RETIRE_ALIAS_INDUCTION_SCOPE_HIT");
            body.pendingWipeScopes.mint(id);
        }
    }
}

/// @brief Classify how one and of an integration instruction ties a
///        candidate to the part it was tried for.
///
/// @details
/// A candidate is tried for a part: an and of an integration instruction
/// whose signature holds the candidate. @p candidateToken is the
/// candidate's spelling in @p andSignature: `marker` in a stored, marked
/// instruction, `u_<candidate>` in a rewritten one. Without the token the
/// and is no tie. Otherwise the tie is superseded when the signature with
/// the token as `marker` is served at @p scopeId
/// (`AdmissionMemory::instructionGoalServed`: one open position, uniquely
/// definable, a version known at the scope or an ancestor) and the
/// signature with the candidate is not known there up to the scope's
/// classes (`EquivalenceQueries::elementKnownAtOrAbove`): the part already
/// has a value, and it is not the candidate. A token at two positions, or
/// at a position that is not uniquely definable, is never served, so the
/// tie stays open. Nothing is recorded or derived.
///
/// @param andSignature   The and's signature, `u_` prefixed.
/// @param candidateToken The candidate's spelling in @p andSignature.
/// @param candidate      The candidate's name (no `u_`).
/// @param scopeId        The scope of the candidate's subproof (registered).
/// @param body           The owning block.
/// @return `None`, `Open` or `Superseded`.
/// @invariant Mints nothing into the name map; the texts ride the string
///            scratch tier, rewound on return.
/// @see candidateSupersededAtOpening, findSupersededCandidates,
///      AdmissionMemory::instructionGoalServed,
///      EquivalenceQueries::elementKnownAtOrAbove.
CandidateTie ImplicationSubproofs::candidateTieOf(StrSpan andSignature, StrSpan candidateToken,
        StrSpan candidate, NameId scopeId, Memory& body) {
    assert(scopeId != 0 && candidateToken.len > 0 && candidate.len > 0
        && "candidateTieOf: a registered scope and a named candidate");
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(andSignature, args, ExecutionParameters::MAX_ARITY);
    bool holds = false;
    for (int32_t i = 0; i < argN && !holds; ++i) holds = equalSpans(args[i], candidateToken);
    if (!holds) return CandidateTie::None;
    RT_SCOPE_HERE("SUPERSEDED_CANDIDATE_TEST");
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    const StrReplacement asMarker[1] = { { candidateToken, StrSpan("marker", 6) } };
    const ScratchString markedU = replaceKeysScratch(strings, andSignature, asMarker, 1);
    const ScratchString marked = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(markedU));
    const StrReplacement asCandidate[1] = { { candidateToken, candidate } };
    const ScratchString valuedU = replaceKeysScratch(strings, andSignature, asCandidate, 1);
    const ScratchString valued = gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(valuedU));
    if (!admissionMemory.instructionGoalServed(body, StrSpan(marked), scopeId)) return CandidateTie::Open;
    return equivalenceQueries.elementKnownAtOrAbove(StrSpan(valued), scopeId, body)
        ? CandidateTie::Open : CandidateTie::Superseded;
}

/// @brief Whether a continuation's candidate is superseded for an
///        implication about to be opened.
///
/// @details
/// The ands of @p wi that list the implication entity @p entity
/// (`isParentAndOf`) and hold the candidate as `u_<candidate>` are its ties
/// (`candidateTieOf`). The candidate is superseded when it has a tie and
/// every tie is superseded; one open tie keeps it.
///
/// @param wi        The rewritten instruction (the fill's `marker` written
///                  `u_<candidate>`); read only.
/// @param entity    Index of the implication entity in @p wi.
/// @param candidate The name the fill wrote for the marker (no `u_`).
/// @param scopeId   The opening scope (registered).
/// @param body      The owning block.
/// @return True iff the candidate has a tie and every tie is superseded.
/// @invariant Mints nothing into the name map.
/// @see openImplicationSubproof, candidateTieOf.
bool ImplicationSubproofs::candidateSupersededAtOpening(const WorkInstruction& wi, int32_t entity,
        StrSpan candidate, NameId scopeId, Memory& body) {
    assert(entity >= 0 && entity < wi.entityCount() && candidate.len > 0
        && "candidateSupersededAtOpening: an implication entity and a named candidate");
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    const ScratchString token = concatScratch(strings, { StrSpan("u_", 2), candidate });
    const ScratchString name = ScratchString::copyFrom(strings, candidate.ptr, candidate.len);
    int32_t ties = 0;
    for (int32_t p = 0; p < wi.entityCount(); ++p) {
        if (!isParentAndOf(wi, p, wi.signature(entity))) continue;
        const CandidateTie tie = candidateTieOf(wi.signature(p), StrSpan(token), StrSpan(name), scopeId, body);
        if (tie == CandidateTie::None) continue;
        if (tie == CandidateTie::Open) return false;
        ++ties;
    }
    return ties > 0;
}

/// @brief Find, among open bare implication subproofs, the candidates whose
///        parts already have another value.
///
/// @details
/// A subproof's tie to its candidate lives in the stored integration
/// instruction the candidate filled: the fill wrote the candidate into that
/// record's payload (`AdmissionMemory::continueIntegrationInstruction`).
/// The argument names of the payloads @p payloads that are fill values
/// (`ValueInterner::lookup`, non-minting) are looked for in the value run of
/// every record of `admissionMapIntegration` owned at a subproof's parent or
/// at an ancestor of it (`ArenaIntegrationMap::peekColdEntryHeaderAndHasValue`).
/// A record holding one is loaded. Only an implication entity that holds
/// `marker` can tie: its signature, with `marker` read as that name and
/// `u_` stripped, is compared with the payloads of the subproofs that hold
/// the name. Equal to a payload, it ties that subproof to each and listing
/// the entity (`isParentAndOf`, classified by `candidateTieOf` with the
/// token `marker` at the subproof's parent). Not equal, but with the
/// payload's core (the same text once every argument is dropped: the
/// payload in another spelling), it counts as an open tie, so the subproof
/// is kept. A subproof is superseded when it has a tie and every tie is
/// superseded.
///
/// @param body       The owning block (resident).
/// @param payloads   The subproofs' bare payloads, on storage stable across
///                   the call.
/// @param parents    The subproofs' parent scopes.
/// @param count      Number of subproofs.
/// @param superseded Receives, per subproof, whether it is superseded.
/// @return Nothing.
/// @invariant Mints nothing into the name map; heap-free: the records and
///            texts ride the scratch tiers, rewound on return.
/// @see retireSettledImplicationSubproofs, candidateTieOf.
void ImplicationSubproofs::findSupersededCandidates(Memory& body, const StrSpan* payloads,
        const NameId* parents, int32_t count, bool* superseded) {
    assert(count >= 0 && (count == 0 || (payloads != nullptr && parents != nullptr && superseded != nullptr))
        && "findSupersededCandidates: arrays for every subproof");
    for (int32_t k = 0; k < count; ++k) superseded[k] = false;
    const auto& records = body.overallHashMemory.admissionMapIntegration;
    if (count == 0 || records.count() == 0) return;
    RT_SCOPE_HERE("RETIRE_SUPERSEDED_CANDIDATE_SCAN");
    ScratchArena& gArena = workerGenScratch();
    ScratchScope gFrame(gArena);
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sFrame(sArena);
    // The payloads' argument names that are fill values somewhere.
    int32_t* names = allocScratchArray<int32_t>(gArena, count * ExecutionParameters::MAX_ARITY);
    int32_t nameN = 0;
    for (int32_t k = 0; k < count; ++k) {
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(payloads[k], args, ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < argN; ++a) {
            const int32_t id = body.valueInterner.lookup(args[a]);
            if (id == 0) continue;
            bool seen = false;
            for (int32_t j = 0; j < nameN && !seen; ++j) seen = names[j] == id;
            if (!seen) names[nameN++] = id;
        }
    }
    if (nameN == 0) return;
    int32_t* ties = allocScratchArray<int32_t>(gArena, count, true);
    bool* open = allocScratchArray<bool>(gArena, count, true);
    bool* hit = allocScratchArray<bool>(gArena, nameN, true);
    const StrSpan marker("marker", 6);
    // The core of a text: the text with every argument dropped, so the
    // predicates, connectives, negations, brackets and commas stay.
    const auto coreOf = [&](StrSpan text) -> StrSpan {
        char* out = sArena.allocBytes(text.len > 0 ? text.len : 1);
        int32_t n = 0;
        int32_t depth = 0;
        for (int32_t i = 0; i < text.len; ++i) {
            const char c = text.ptr[i];
            if (c == '[') ++depth;
            else if (c == ']') --depth;
            else if (depth > 0 && c != ',') continue;
            out[n++] = c;
        }
        return StrSpan(out, n);
    };
    // Per subproof, its payload's core and which names its payload holds.
    StrSpan* payloadCores = allocScratchArray<StrSpan>(gArena, count);
    bool* holdsName = allocScratchArray<bool>(gArena, count * nameN, true);
    for (int32_t k = 0; k < count; ++k) {
        payloadCores[k] = coreOf(payloads[k]);
        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t argN = getArgsSpans(payloads[k], args, ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < argN; ++a) {
            const int32_t id = body.valueInterner.lookup(args[a]);
            for (int32_t j = 0; j < nameN && id != 0; ++j)
                if (names[j] == id) holdsName[k * nameN + j] = true;
        }
    }
    const int32_t keyN = records.count();
    for (int32_t id = 1; id <= keyN; ++id) {
        const int64_t pk = records.keyAt(id);
        const NameId owner = Codec<StatementKey>::decode(pk).validity;
        bool visible = false;
        for (int32_t k = 0; k < count && !visible; ++k)
            visible = owner == parents[k] || body.nameMap.isStrictAncestor(owner, parents[k]);
        if (!visible) continue;
        const int32_t runId = records.lookup(pk);
        assert(runId != 0 && "findSupersededCandidates: a listed key has its run");
        const int32_t runN = records.runLen(runId);
        for (int32_t r = 0; r < runN; ++r) {
            ScratchScope recordFrame(gArena);
            int32_t length = 0;
            const char* bytes = records.peekRecordBytes(runId, r, length, gArena);
            bool any = false;
            for (int32_t j = 0; j < nameN; ++j) {
                int32_t goalId = 0;
                int32_t pathVarsId = 0;
                IntegrationForbiddenSets forbidden;
                bool has = false;
                ArenaIntegrationMap::peekColdEntryHeaderAndHasValue(bytes, length, goalId, pathVarsId, forbidden,
                    names[j], has);
                hit[j] = has;
                any = any || has;
            }
            if (!any) continue;
            WorkInstruction wi(&gArena);
            ArenaIntegrationMap::loadColdBlobInto(bytes, length, wi, body.valueInterner);
            for (int32_t j = 0; j < nameN; ++j) {
                if (!hit[j]) continue;
                ScratchScope nameFrame(sArena);
                const StrSpan valueView = body.valueInterner.decodeView(names[j]);
                const ScratchString value = ScratchString::copyFrom(sArena, valueView.ptr, valueView.len);
                const StrReplacement fill[1] = { { marker, StrSpan(value) } };
                for (int32_t e = 0; e < wi.entityCount(); ++e) {
                    if (!equalSpans(wi.category(e), StrSpan("implication", 11))) continue;
                    ScratchScope textFrame(sArena);
                    const ScratchString filledU = replaceKeysScratch(sArena, wi.signature(e), fill, 1);
                    // An entity without `marker` does not depend on the fill.
                    if (equalSpans(StrSpan(filledU), wi.signature(e))) continue;
                    const ScratchString filled = gl::DefinitionExpansion::removeUPrefixScratch(sArena, StrSpan(filledU));
                    StrSpan filledCore;
                    for (int32_t k = 0; k < count; ++k) {
                        if (open[k] || !holdsName[k * nameN + j]) continue;
                        if (owner != parents[k] && !body.nameMap.isStrictAncestor(owner, parents[k])) continue;
                        if (!equalSpans(StrSpan(filled), payloads[k])) {
                            // The payload's core in another spelling: the
                            // tie may be this one, so it counts as open.
                            if (filledCore.ptr == nullptr) filledCore = coreOf(StrSpan(filled));
                            if (equalSpans(filledCore, payloadCores[k])) open[k] = true;
                            continue;
                        }
                        for (int32_t p = 0; p < wi.entityCount() && !open[k]; ++p) {
                            if (!isParentAndOf(wi, p, wi.signature(e))) continue;
                            const CandidateTie tie = candidateTieOf(wi.signature(p), marker, StrSpan(value),
                                parents[k], body);
                            if (tie == CandidateTie::Open) open[k] = true;
                            else if (tie == CandidateTie::Superseded) ++ties[k];
                        }
                    }
                }
            }
        }
    }
    for (int32_t k = 0; k < count; ++k) superseded[k] = ties[k] > 0 && !open[k];
}

/// @brief End-of-burst retirement of settled implication subproofs —
///        a subproof whose implication is already known or refuted at
///        its parent is wiped, and of two subproofs whose implications
///        became class-equal the one with more statements survives.
///
/// @details
/// Candidates are the OPEN implication subproofs: those with a bare
/// payload — `prepareIntegrationCore2` Case A scopes opened by an
/// arriving statement (admission and marker replays) or nested below
/// another scope — and the goal-driven ones (`<goal>_subproof_`
/// payloads, whose implication follows the prefix), covering both numbered
/// `(implication...` payloads and configured single-implication definitions
/// (`subset`, `primeseq`, `ordered`). The prepared key
/// at the parent names the payload; the scope is
/// `<parent>_boundary_<payload>`, found by a non-minting lookup. A
/// scope in `intValidityNamesToFilter` (already wiped) or queued on
/// `pendingWipeScopes`, itself or through an ancestor, is not open.
///
/// Five retirements, all queued on `pendingWipeScopes` so this
/// burst's wipe drain removes them:
/// 0. Settled goals: in a block whose own goals are all proved
///    (`ownGoalsSettled`), every open candidate, bare or goal-driven —
///    the block stays alive only for its descendants, which receive
///    `main` facts alone (D-792).
/// 1. Known part: the implication is a known statement at the parent
///    scope, exactly or through the parent's complete classes
///    (`compactKnownUpToEquality`) — the subproof can add nothing.
///    This is the one retirement of a goal-driven subproof: a composed
///    implication publishes its compact
///    (`UnaryIntegrationProcessor::publishSubproofCompact`), and the
///    goal uses the compact directly. Otherwise a goal-driven subproof
///    follows its goal's lifecycle: disproof cleanup relies on each
///    goal owning its own copy, so steps 2 to 4 skip it.
/// 2. Refuted: outside a primed contradiction block, the negated
///    payload is known at the parent scope or an ancestor, literally
///    or through the parent's complete classes
///    (`elementKnownAtOrAbove`) — written there by the subproof's
///    reductio (`prepareNegatedCompoundContradiction`, primed at
///    opening) or derived otherwise. The implication is false at the
///    parent, so the subproof can never close. A refutation at a scope
///    retires the implication's subproofs at that scope and below it,
///    never above it (D-532). A primed
///    block keeps its subproofs: its parent is meant to be
///    inconsistent.
/// 3. Superseded candidate: outside the goal-driven ones and outside a
///    primed contradiction block, a subproof opened for a candidate whose
///    part already has another value (`findSupersededCandidates`): every
///    and of the stored instruction the candidate filled that lists the
///    implication and holds the candidate has, at the candidate's
///    uniquely definable position, a value known at the parent that is
///    not class-equal to the candidate.
/// 4. Collapse: open candidates under one parent whose payloads have
///    the same canonical form at the parent (`canonicalFormAtScope`)
///    are one case; the KEEPER is the one with the most statements in
///    its scope and nested scopes (`scopeSubtreeStatementCount`),
///    ties to the byte-lex smaller payload — deterministic. Every
///    other one is wiped.
/// The prepared key of a wiped subproof stays, so admission never
/// reopens it, and the wipe adds the scope to
/// `intValidityNamesToFilter`, so it is never queued again. Wipes
/// never touch proof history (I-44). The remaining work runs under
/// the survivor, whose result every equal compact matches through the
/// classes (I-254).
///
/// Runs in `standardProcessing` after the OR freeze and release
/// drains, immediately before the `pendingWipeScopes` drain, so no
/// other sweep sees a queued subproof. Heap-free (Rule 28): the
/// candidate runs ride the gen-scratch tier and the payload, scope
/// name and canonical texts ride the string tier, reclaimed at exit.
/// Mints nothing into the NameMap or the template interner.
///
/// @param body The LB whose open subproofs are swept (containers
///             resident — the drain runs inside the LB's own burst).
/// @return (void)
/// @invariant Candidates process in `integrationPrepared` insertion
///            order; the keeper of a collapse group is a pure function
///            of container content.
/// @invariant A scope is queued at most once over the LB's lifetime.
/// @see retireDuplicateOrCohorts — the OR-cohort twin;
///      compactKnownUpToEquality; elementKnownAtOrAbove;
///      scopeSubtreeStatementCount; findSupersededCandidates;
///      retireSubproofReductios — the reductio scopes of the retired
///      subproofs.
void ImplicationSubproofs::retireSettledImplicationSubproofs(Memory& body) {
    if (body.integrationPrepared.count() == 0) return;

    ScratchArena& gArena = workerGenScratch();
    const ArenaOffset gMark = gArena.cursor();
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sweepStrings(sArena);

    struct Candidate { NameId scope; NameId parent; StrSpan payload; StrSpan parentName; StrSpan canonical; bool goalDriven; };
    DirtyState dirty = DirtyState::Clean;
    PagedVector<Candidate> open(&gArena, &dirty);
    forEachPreparedImplicationSubproof(body, sArena, /*wantOpen=*/true, /*bareOnly=*/false,
        [&](NameId scope, NameId parent, StrSpan bareView, StrSpan payloadView, StrSpan parentView) {
            const ScratchString payload = ScratchString::copyFrom(sArena, bareView.ptr, bareView.len);
            const ScratchString parentName = ScratchString::copyFrom(sArena, parentView.ptr, parentView.len);
            open.push_back(Candidate{ scope, parent, StrSpan(payload), StrSpan(parentName), StrSpan(),
                                      bareView.len != payloadView.len });
            return true;
        },
        &this->definitions);
    if (open.empty()) { gArena.popTo(gMark); return; }

    // 0. Settled goals: no goal of the block is left, every candidate goes.
    // 1. Known part: the implication is already known at the parent scope.
    // 2. Refuted: its negation is known at the parent or an ancestor.
    // A goal-driven subproof otherwise follows its goal: step 1 only.
    const bool settled = ownGoalsSettled(body);
    PagedVector<int32_t> alive(&gArena, &dirty);
    for (int32_t i = 0; i < open.size(); ++i) {
        const Candidate& c = open[i];
        if (settled) {
            RT_SCOPE_HERE("RETIRE_SETTLED_GOALS_SUBPROOF");
            body.pendingWipeScopes.mint(c.scope);
            continue;
        }
        if (equivalenceQueries.compactKnownUpToEquality(c.payload, c.parentName, body)) {
            body.pendingWipeScopes.mint(c.scope);
            continue;
        }
        if (c.goalDriven) continue;
        if (!body.primedForContradiction) {
            ScratchScope negationScope(sArena);
            const StrSpan negation = gl::DefinitionExpansion::negateScratch(sArena, c.payload);
            if (equivalenceQueries.elementKnownAtOrAbove(negation, c.parent, body)) {
                RT_SCOPE_HERE("RETIRE_REFUTED_IMPLICATION_SUBPROOF_HIT");
                body.pendingWipeScopes.mint(c.scope);
                continue;
            }
        }
        alive.push_back(i);
    }
    if (alive.empty()) { gArena.popTo(gMark); return; }

    // 3. Superseded: the part a candidate was tried for already has another
    // value at the candidate's uniquely definable position.
    const int32_t testedN = alive.size();
    StrSpan* testedPayloads = allocScratchArray<StrSpan>(gArena, testedN);
    NameId* testedParents = allocScratchArray<NameId>(gArena, testedN);
    bool* superseded = allocScratchArray<bool>(gArena, testedN, true);
    for (int32_t a = 0; a < testedN; ++a) {
        testedPayloads[a] = open[alive[a]].payload;
        testedParents[a] = open[alive[a]].parent;
    }
    // A primed contradiction block keeps them, as for the refuted reason:
    // two different objects satisfying one uniquely defined part is a route
    // to the contradiction it is primed for.
    if (!body.primedForContradiction) {
        findSupersededCandidates(body, testedPayloads, testedParents, testedN, superseded);
    } else {
#if RT_MEASUREMENT
        findSupersededCandidates(body, testedPayloads, testedParents, testedN, superseded);
        for (int32_t a = 0; a < testedN; ++a) {
            if (superseded[a]) {
                RT_SCOPE_HERE("RETIRE_SUPERSEDED_PRIMED_EXEMPT");
            }
            superseded[a] = false;
        }
#endif
    }
    PagedVector<int32_t> remaining(&gArena, &dirty);
    for (int32_t a = 0; a < testedN; ++a) {
        if (!superseded[a]) {
            remaining.push_back(alive[a]);
            continue;
        }
        RT_SCOPE_HERE("RETIRE_SUPERSEDED_CANDIDATE_SUBPROOF_HIT");
        body.pendingWipeScopes.mint(open[alive[a]].scope);
    }
    if (remaining.size() < 2) { gArena.popTo(gMark); return; }

    // 4. Collapse: equal canonical payloads under one parent form one group.
    for (int32_t a = 0; a < remaining.size(); ++a) {
        Candidate c = open[remaining[a]];
        int lvRun[256];
        int32_t lvN = 0;
        const CanonicalForm form = canonicalizer.canonicalFormAtScope(c.payload, c.parentName, body,
                                                        sArena, lvRun, lvN, 256);
        c.canonical = form.text;
        open.setAt(remaining[a], c);
    }
    const int32_t aliveN = remaining.size();
    int32_t* order = reinterpret_cast<int32_t*>(gArena.resolve(gArena.alloc(
        aliveN * static_cast<int32_t>(sizeof(int32_t)), static_cast<int32_t>(alignof(int32_t)))));
    for (int32_t a = 0; a < aliveN; ++a) order[a] = remaining[a];
    std::sort(order, order + aliveN, [&](int32_t x, int32_t y) {
        const Candidate& l = open[x];
        const Candidate& r = open[y];
        if (l.parent != r.parent) return l.parent < r.parent;
        const int c = compareSpans(l.canonical, r.canonical);
        if (c != 0) return c < 0;
        return compareSpans(l.payload, r.payload) < 0;
    });
    for (int32_t start = 0; start < aliveN;) {
        int32_t end = start + 1;
        while (end < aliveN && open[order[end]].parent == open[order[start]].parent
               && equalSpans(open[order[end]].canonical, open[order[start]].canonical))
            ++end;
        if (end - start >= 2) {
            // Keeper: most statements in its subtree; ties to the byte-lex
            // smaller payload, which the sort already put first.
            int32_t keep = start;
            int32_t keepScore = scopeSubtreeStatementCount(body, open[order[start]].scope);
            for (int32_t k = start + 1; k < end; ++k) {
                const int32_t score = scopeSubtreeStatementCount(body, open[order[k]].scope);
                if (score > keepScore) { keep = k; keepScore = score; }
            }
            for (int32_t k = start; k < end; ++k)
                if (k != keep) body.pendingWipeScopes.mint(open[order[k]].scope);
        }
        start = end;
    }
    gArena.popTo(gMark);
}

/// @brief Whether a block's own goals are all proved: a goal was once
///        registered at its `main` scope and none is left there.
///
/// @details
/// Such a block stays alive only as the ancestor of active blocks, and
/// its descendants receive its `main` facts alone (I-26). An implication
/// subproof there serves no goal of the block: `openImplicationSubproof`
/// refuses to open one, and `retireSettledImplicationSubproofs` retires
/// the open ones (D-792). A block whose `main`
/// never held a goal (a premise block, the anchor block) is never
/// settled, and neither is a primed contradiction block, whose goal is
/// the contradiction itself. The survey counts `main` goals with
/// `ScopeLifecycle::mainGoalCount` (the I-48 survey); the goal registry
/// lives in the persistent pool, so no residency door is needed (I-108).
///
/// @param body The block to examine.
/// @return True when `body.hadMainGoal` is set, `body` is not primed for
///         contradiction and no goal is left at its `main` scope.
/// @see Memory::hadMainGoal — set by the goal door;
///      ScopeLifecycle::mainGoalCount; retireSettledImplicationSubproofs;
///      openImplicationSubproof.
bool ImplicationSubproofs::ownGoalsSettled(const Memory& body) {
    return body.hadMainGoal && !body.primedForContradiction
        && ScopeLifecycle::mainGoalCount(body) == 0;
}

/// @brief Queue the reductio scope of every closed or queued bare implication
///        subproof for the wipe drain.
///
/// @details
/// A bare numbered implication subproof opened outside a primed contradiction
/// block has its reductio beside it: `contradiction_!(<payload>)` pushed on
/// the same parent (`openImplicationSubproof`, step 5). The reductio serves
/// only the subproof's retirement, so it ends with the subproof
/// (D-532): once the subproof scope is closed
/// (in `intValidityNamesToFilter` — proved, retired or wiped with an
/// ancestor) or queued on `pendingWipeScopes` in this burst, its reductio
/// scope, when it exists and is still open, is queued too. A reductio that
/// discharged its refutation already queued itself, and one below a closed or
/// queued ancestor goes with that ancestor.
///
/// Candidates come from `integrationPrepared` in insertion order: bare
/// payloads starting `(implication`, whose subproof scope
/// `<parent>_boundary_<payload>` exists. Both scope names are found by
/// non-minting lookups. A primed contradiction block is skipped: its subproofs
/// get no reductio.
///
/// Runs in `standardProcessing` after every other retirement of the burst and
/// immediately before the `pendingWipeScopes` drain, so it sees every scope
/// queued in this burst. Heap-free (Rule 28): the scope names ride the string
/// tier, reclaimed per key. Mints nothing into the NameMap or the template
/// interner; reads no proof history.
///
/// @param body The LB whose reductio scopes are swept (containers resident —
///             the drain runs inside the LB's own burst).
/// @return (void)
/// @invariant A reductio scope is queued at most once: the wipe adds it to
///            `intValidityNamesToFilter`.
/// @see openImplicationSubproof; prepareNegatedCompoundContradiction;
///      retireSettledImplicationSubproofs;
///      GoalProcessor::dischargeContradictionScopes.
void ImplicationSubproofs::retireSubproofReductios(Memory& body) {
    if (body.primedForContradiction || body.integrationPrepared.count() == 0) return;

    ScratchArena& sArena = workerStringScratch();
    ScratchScope sweepStrings(sArena);

    const StrSpan reductioPrefix("contradiction_!", 15);
    const StrSpan boundary(NameMap::BOUNDARY_STR, static_cast<int32_t>(NameMap::BOUNDARY_LEN));
    forEachPreparedImplicationSubproof(body, sArena, /*wantOpen=*/false, /*bareOnly=*/true,
        [&](NameId, NameId, StrSpan, StrSpan payloadView, StrSpan parentView) {
            ScratchScope keyStrings(sArena);
            const ScratchString reductioName = concatScratch(sArena, {
                parentView, boundary, reductioPrefix, payloadView
            });
            const NameId reductio = body.nameMap.lookup(StrSpan(reductioName));
            if (reductio == 0 || scopeClosedOrQueued(body, reductio)) return true;
            RT_SCOPE_HERE("RETIRE_SUBPROOF_REDUCTIO_HIT");
            body.pendingWipeScopes.mint(reductio);
            return true;
        });
}

/// @brief Count runtime statements in one scope and every scope nested below
///        it.
///
/// @details The collapse census of `retireSettledImplicationSubproofs`: one
/// pass over `intEncodedStatements`, counting each row whose validity is the
/// scope itself or a strict descendant in the validity forest. Reads no proof
/// history and mints nothing.
///
/// @param body  Owning resident block.
/// @param scope Minted validity id of the subtree root.
/// @return Number of runtime statements in the subtree.
/// @see retireSettledImplicationSubproofs; orCohortStatementCount.
int32_t ImplicationSubproofs::scopeSubtreeStatementCount(const Memory& body,
    NameId scope) const {
    assert(scope != 0 && "scopeSubtreeStatementCount: expected a minted scope");
    int32_t count = 0;
    for (int32_t i = 0; i < body.intEncodedStatements.size(); ++i) {
        const NameId validity = body.intEncodedStatements[i].validityId;
        if (validity == scope || body.nameMap.isStrictAncestor(scope, validity)) ++count;
    }
    return count;
}
}
