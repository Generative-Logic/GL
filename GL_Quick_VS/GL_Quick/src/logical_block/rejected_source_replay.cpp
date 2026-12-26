/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/statement_registry_operations.hpp"
#include "../infra/diagnostics_log.hpp"
#include "rejected_source_replay.hpp"
#include "known_core_index.hpp"
#include "logical_block_work_queue.hpp"
#include "marked_premise_groups.hpp"
#include "case_processor.hpp"
#include <cstdlib>
namespace gl {
namespace {

/// @brief Format @p parts sequentially with a trailing newline and write atomically to `diagnosticsLog()`.
/// @details Copies spans into a bounded stack buffer, appends `'\n'`, and flushes under `diagnosticsLogMutex()`.
/// @param parts Span sequence forming the diagnostics line before the trailing newline.
/// @return Nothing.
/// @invariant Zero heap allocations; asserts line length fits the fixed buffer.
void writeDiagnosticsLine(std::initializer_list<StrSpan> parts) {
    char line[2 * kDemandBuiltRuleTextCap + 64];
    int32_t at = 0;
    for (const StrSpan part : parts) {
        assert(at + part.len + 1 <= static_cast<int32_t>(sizeof(line))
            && "writeDiagnosticsLine: formatted diagnostics line exceeds buffer");
        if (part.len > 0) std::memcpy(line + at, part.ptr, static_cast<std::size_t>(part.len));
        at += part.len;
    }
    line[at++] = '\n';
    std::lock_guard<std::mutex> lock(diagnosticsLogMutex());
    diagnosticsLog().write(line, at);
    diagnosticsLog().flush();
}

/// @brief Return the shallowest scope on @p target's chain `[0, ancN)` that knows @p text, or `0`.
/// @details Looks up @p text without minting and scans ancestors root-first for `intKnownStatements`.
/// @param mb     Owning logical block.
/// @param target Minted target scope identifier.
/// @param ancN   Precomputed ancestor chain length `mb.nameMap.ancLen(target)`.
/// @param text   Ground statement spelling to probe.
/// @return Shallowest ancestor scope knowing @p text, or `0` when absent.
/// @invariant Probes only; mints and allocates nothing.
NameId shallowestKnownOnChain(const Memory& mb, NameId target, int32_t ancN, StrSpan text) {
    const NameId id = mb.nameMap.lookup(text);
    if (id == 0) return 0;
    for (int32_t k = 0; k < ancN; ++k) {
        const NameId anc = mb.nameMap.ancAt(target, k);
        if (mb.intKnownStatements.find(StatementKey{ id, anc }) != nullptr) return anc;
    }
    return 0;
}

/// @brief Return the shallowest scope on @p target's chain `[0, ancN)` holding expanded rule @p rule, or `0`.
/// @details Looks up @p rule in `mb.lbStateInterner` and scans root-first for a minted pair in `mb.expandedImplications`, optionally returning the interned rule text and holding-scope identifiers.
/// @param mb                  Owning logical block.
/// @param target              Minted target scope identifier.
/// @param ancN                Precomputed ancestor chain length `mb.nameMap.ancLen(target)`.
/// @param rule                Expanded rule text to test.
/// @param outRuleTextId       Optional pointer receiving `mb.lbStateInterner.lookup(rule)`.
/// @param outRuleScopeStateId Optional pointer receiving the matching scope state identifier.
/// @return Shallowest holding scope `NameId`, or `0` when unheld on the chain.
/// @invariant Probes only; mints and allocates nothing.
NameId findExpandedRuleOnChain(const Memory& mb, NameId target, int32_t ancN, StrSpan rule,
    int32_t* outRuleTextId = nullptr, int32_t* outRuleScopeStateId = nullptr) {
    const int32_t ruleTextId = mb.lbStateInterner.lookup(rule);
    if (outRuleTextId != nullptr) *outRuleTextId = ruleTextId;
    if (ruleTextId == 0) return 0;
    for (int32_t k = 0; k < ancN; ++k) {
        const NameId anc = mb.nameMap.ancAt(target, k);
        const int32_t scopeId = mb.lbStateInterner.lookup(mb.nameMap.decodeView(anc));
        if (scopeId != 0 && mb.expandedImplications.lookup(LbStatePairKey{ ruleTextId, scopeId }) != 0) {
            if (outRuleScopeStateId != nullptr) *outRuleScopeStateId = scopeId;
            return anc;
        }
    }
    return 0;
}

/// @brief Collect candidate rule indices held locally by @p mb and sort them by rule text.
/// @details Filters candidate indices emitted by @p visitCandidates against `mb.lbStateInterner`,
///          materializes the surviving indices onto @p gen, and sorts them lexicographically by rule text.
/// @tparam RuleAtFn Callable `const DemandBuiltRule&(int32_t)`.
/// @tparam VisitFn Callable `void(Callback)` invoking `Callback(int32_t)` per candidate.
/// @param mb Owning block whose `lbStateInterner` filters held rules.
/// @param gen General-tier scratch arena hosting the returned sorted index array.
/// @param ruleAt Accessor mapping a candidate index to its `DemandBuiltRule`.
/// @param visitCandidates Generator emitting candidate indices.
/// @param outCount Receives the number of held candidate indices.
/// @return Sorted array on @p gen, or null when @p outCount is zero.
/// @invariant Zero heap allocations; deterministic byte-lexicographic rule ordering.
template <class RuleAtFn, class VisitFn>
int32_t* collectSortedHeldRuleIndices(const Memory& mb, ScratchArena& gen,
    RuleAtFn&& ruleAt, VisitFn&& visitCandidates, int32_t& outCount) {
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int32_t> held(&gen, &dirty);
    visitCandidates([&](int32_t idx) {
        if (mb.lbStateInterner.lookup(ruleAt(idx).textSpan()) != 0) held.push_back(idx);
    });
    outCount = held.size();
    if (outCount == 0) return nullptr;
    int32_t* order = allocScratchArray<int32_t>(gen, outCount);
    for (int32_t i = 0; i < outCount; ++i) order[i] = held[i];
    if (outCount > 1) {
        std::sort(order, order + outCount, [&](int32_t a, int32_t b) {
            return compareSpans(ruleAt(a).textSpan(), ruleAt(b).textSpan()) < 0;
        });
    }
    return order;
}

/// @brief Instantiate an equality introduction head for @p values and stage it once
///        in `Memory::equalityIntroductionRequests` and `Memory::pendingDeferredOrEvents`.
/// @details Instantiates `rule.head` onto stack storage, packs `(headId, scopeId)`, deduplicates
///          via `equalityIntroductionRequests`, mints new requests, and queues them for the deferred drain.
/// @param mb Owning block.
/// @param rule Parsed `EqualityIntroduction` rule.
/// @param values Instantiation values aligned with `rule.bound`.
/// @param scopeId Minted target scope identifier.
/// @return `true` iff a new request was minted and queued; `false` if already present.
/// @invariant Idempotent per `(instance, scopeId)`; values must not alias `mb.nameMap` (I-3).
bool stageEqualityIntroductionRequest(Memory& mb, const DemandBuiltRule& rule,
    const StrSpan* values, NameId scopeId) {
    char instance[kDemandBuiltTextCap];
    const int32_t length = instantiateDemandBuiltPart(rule, rule.head, values, instance, kDemandBuiltTextCap);
    const int64_t key = packStatementKey(mb.nameMap.encode(StrSpan(instance, length)), scopeId);
    if (mb.equalityIntroductionRequests.lookup(key) != 0) return false;
    mb.equalityIntroductionRequests.mint(key);
    mb.pendingDeferredOrEvents.push_back(key);
    return true;
}

/// @brief Format the swapped binary equality twin of @p text into @p out, or return `0`.
///
/// @details Recognizes positive and negated binary equalities (`(=[a,b])` and
///          `!(=[a,b])`) whose two operand spans differ, and writes the swapped
///          spelling (`(=[b,a])` or `!(=[b,a])`) into @p out.
///
/// @param text Ground atom text to inspect.
/// @param out  Destination buffer of length @p cap.
/// @param cap  Capacity of @p out in bytes.
/// @return Written byte length when @p text is a distinct-operand binary equality, else `0`.
/// @invariant Heap-free; asserts @p out has capacity for the swapped spelling.
/// @see knownOnChainOrSwappedEq, registerOrRefutationWaits.
int32_t formatSwappedEquality(StrSpan text, char* out, int32_t cap) {
    bool neg = false;
    StrSpan body;
    StrSpan core;
    if (!parseFlatAtomHeader(text, neg, body, core)) return 0;
    if (core.len != 1 || core.ptr[0] != '=') return 0;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (getArgsSpans(body, args, ExecutionParameters::MAX_ARITY) != 2) return 0;
    if (equalSpans(args[0], args[1])) return 0;
    const int32_t need = (neg ? 1 : 0) + 4 + args[1].len + 1 + args[0].len + 2;
    assert(need <= cap && "formatSwappedEquality: swapped equality exceeds buffer");
    int32_t pos = 0;
    if (neg) out[pos++] = '!';
    out[pos++] = '(';
    out[pos++] = '=';
    out[pos++] = '[';
    std::memcpy(out + pos, args[1].ptr, static_cast<std::size_t>(args[1].len));
    pos += args[1].len;
    out[pos++] = ',';
    std::memcpy(out + pos, args[0].ptr, static_cast<std::size_t>(args[0].len));
    pos += args[0].len;
    out[pos++] = ']';
    out[pos++] = ')';
    return pos;
}

/// @brief Check whether a ground atom or its swapped equality twin is known on
///        a scope chain.
///
/// @details
/// Queries `shallowestKnownOnChain` for @p text directly; when @p text is a
/// positive or negated binary equality (`(=[a,b])` or `!(=[a,b])`), also
/// probes the swapped operand order (`(=[b,a])` or `!(=[b,a])`) so symmetric
/// inequality and equality rows match either orientation without allocating.
///
/// @param mb     The owning logical block.
/// @param target The demand scope `NameId`.
/// @param ancN   Precomputed `mb.nameMap.ancLen(target)`.
/// @param text   Ground atom text (positive or negated).
/// @return True when @p text or its swapped equality twin is known at or above
///         @p target.
/// @invariant Heap-free; read-only on @p mb (non-minting).
/// @see shallowestKnownOnChain, orRefutationLeavesAtMostOneDisjunct, formatSwappedEquality.
bool knownOnChainOrSwappedEq(const Memory& mb, NameId target, int32_t ancN, StrSpan text) {
    if (shallowestKnownOnChain(mb, target, ancN, text) != 0) return true;
    char swapped[kDemandBuiltTextCap + 1];
    const int32_t swappedLen = formatSwappedEquality(text, swapped, static_cast<int32_t>(sizeof swapped));
    if (swappedLen == 0) return false;
    return shallowestKnownOnChain(mb, target, ancN, StrSpan(swapped, swappedLen)) != 0;
}

/// @brief Format the direct complement span of a parsed flat atom into @p negBuf.
///
/// @details Returns `leafBody` directly when @p leafNeg is true; otherwise
///          prepends `'!'` into @p negBuf and asserts capacity.
///
/// @param leafNeg  Whether the source atom is already negated.
/// @param leafBody Unnegated body span `(pred[...])`.
/// @param negBuf   Destination buffer used when @p leafNeg is false.
/// @param cap      Capacity of @p negBuf in bytes.
/// @return Complement span (aliasing either @p leafBody or @p negBuf).
/// @invariant Heap-free; asserts @p negBuf fits `'!'` plus @p leafBody.
StrSpan formatDirectComplement(bool leafNeg, StrSpan leafBody, char* negBuf, int32_t cap) {
    if (leafNeg) return leafBody;
    assert(leafBody.len + 1 <= cap && "formatDirectComplement: negated disjunct exceeds buffer");
    negBuf[0] = '!';
    std::memcpy(negBuf + 1, leafBody.ptr, static_cast<std::size_t>(leafBody.len));
    return StrSpan(negBuf, leafBody.len + 1);
}

/// @brief Check whether a `Refutation` event on a demand-built OR-headed rule
///        leaves at most one disjunct unrefuted.
///
/// @details
/// For a two-disjunct OR rule, a single refutation immediately leaves at most
/// one disjunct (unit propagation), so this returns true immediately. For an
/// OR rule with three or more disjuncts (such as trichotomy
/// `x < y | x = y | y < x`), a single refutation (for example `!(x = y)`)
/// leaves two disjuncts open and materializes both the full OR and its
/// reduced companion (`x < y | y < x`) across every refuted pair without
/// deciding an atomic fact. This predicate checks each `CaseDemand` disjunct
/// instantiated with @p values for either its direct complement or, for a
/// positive `and` compact with `conjunctionRefutationsPrepared`, any grounded
/// conjunction refuter (mirroring `analyzeDemandBuiltRule`). It returns false
/// as soon as two disjuncts remain unrefuted; `registerOrRefutationWaits`
/// registers waits on the remaining unrefuted disjuncts' refuters so a later
/// ancestor refutation wakes this event again.
///
/// @param mb          The owning logical block.
/// @param target      The event scope `NameId`.
/// @param ancN        Precomputed `mb.nameMap.ancLen(target)`.
/// @param rule        The matched demand-built rule (`DemandBuiltKind::OrHead`).
/// @param values      Matched bound-variable values from `matchDemandBuiltTemplate`.
/// @param definitions Read-only compiled definition registry.
/// @return True when the rule has at most two disjuncts or at most one disjunct
///         remains unrefuted at or above @p target.
/// @invariant Heap-free; read-only on @p mb; does not affect `CaseDemand` or
///            `Goal` triggers.
/// @see drainDeferredOrEvents, knownOnChainOrSwappedEq, registerOrRefutationWaits.
bool orRefutationLeavesAtMostOneDisjunct(const Memory& mb, NameId target, int32_t ancN,
    const DemandBuiltRule& rule, const StrSpan* values, const CompiledDefinitionRegistry& definitions) {
    int32_t disjunctN = 0;
    for (int32_t t = 0; t < rule.triggerCount; ++t) {
        if (rule.triggerKinds[t] == DemandBuiltTrigger::CaseDemand) ++disjunctN;
    }
    if (disjunctN <= 2) return true;

    int32_t unrefuted = 0;
    for (int32_t t = 0; t < rule.triggerCount; ++t) {
        if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
        char leafBuf[kDemandBuiltTextCap];
        char negBuf[kDemandBuiltTextCap + 1];
        StrSpan leafSpan;
        bool leafNeg = false;
        StrSpan leafCore;
        StrSpan directComp;
        RejectedSourceReplay::parseCaseDemandLeaf(
            rule, t, values, leafBuf, negBuf, leafSpan, leafNeg, leafCore, directComp);
        const StaticLogicalEntity* andEntity = nullptr;
        if (!RejectedSourceReplay::disjunctLeafRefutedOnChain(
                mb, target, ancN, leafSpan, leafNeg, leafCore, directComp, definitions, andEntity)) {
            ++unrefuted;
            if (unrefuted >= 2) return false;
        }
    }
    return true;
}

/// @brief Register deferred-OR wake waits on every refuter of unrefuted disjuncts.
///
/// @details Called only when `orRefutationLeavesAtMostOneDisjunct` returns false
///          for a 3+-disjunct `OrHead` `Refutation` event. For each unrefuted
///          `CaseDemand` disjunct instantiated with @p values, records a wait on
///          @p eventKey under the direct complement, its swapped equality twin (when
///          a distinct-operand binary equality), and for a positive `and` compact
///          with `conjunctionRefutationsPrepared`, every grounded conjunction
///          refuter (plus swapped equality twin). A later refutation arriving at
///          @p target or any strict ancestor wakes @p eventKey in
///          `drainDeferredOrEvents` Phase A so the child scope evaluates unit
///          propagation with both refutations visible.
///
/// @param mb          The owning logical block.
/// @param eventKey    Packed `(origId, validityId)` key of the deferred refutation event.
/// @param target      The event scope `NameId`.
/// @param ancN        Precomputed `mb.nameMap.ancLen(target)`.
/// @param rule        The matched demand-built rule (`DemandBuiltKind::OrHead`).
/// @param values      Matched bound-variable values (caller-owned copy, safe across `nameMap.encode`).
/// @param definitions Read-only compiled definition registry.
/// @param overlay     Active drain wait overlay receiving new wait registrations.
/// @return Nothing; mints refuter spellings in `mb.nameMap` and updates @p overlay.
/// @invariant Heap-free; preserves `values` validity (`I-3`, caller copies into `workerStringScratch`).
/// @see orRefutationLeavesAtMostOneDisjunct, drainDeferredOrEvents, formatSwappedEquality.
void registerOrRefutationWaits(Memory& mb, int64_t eventKey, NameId target, int32_t ancN,
    const DemandBuiltRule& rule, const StrSpan* values, const CompiledDefinitionRegistry& definitions,
    DeferredOrWaitOverlay& overlay) {
    const auto addRefuterWait = [&](StrSpan refuter) {
        const NameId refuterId = mb.nameMap.encode(refuter);
        overlay.addWait(mb, static_cast<int32_t>(refuterId), eventKey);
        char swapped[kDemandBuiltTextCap + 1];
        const int32_t swappedLen = formatSwappedEquality(
            refuter, swapped, static_cast<int32_t>(sizeof swapped));
        if (swappedLen > 0) {
            const NameId swappedId = mb.nameMap.encode(StrSpan(swapped, swappedLen));
            overlay.addWait(mb, static_cast<int32_t>(swappedId), eventKey);
        }
    };
    for (int32_t t = 0; t < rule.triggerCount; ++t) {
        if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
        char leafBuf[kDemandBuiltTextCap];
        char negBuf[kDemandBuiltTextCap + 1];
        StrSpan leafSpan;
        bool leafNeg = false;
        StrSpan leafCore;
        StrSpan directComp;
        RejectedSourceReplay::parseCaseDemandLeaf(
            rule, t, values, leafBuf, negBuf, leafSpan, leafNeg, leafCore, directComp);
        const StaticLogicalEntity* andEntity = nullptr;
        if (RejectedSourceReplay::disjunctLeafRefutedOnChain(
                mb, target, ancN, leafSpan, leafNeg, leafCore, directComp, definitions, andEntity)) {
            continue;
        }
        addRefuterWait(directComp);
        if (andEntity != nullptr) {
            RejectedSourceReplay::forEachConjunctionRefuter(*andEntity, leafSpan, [&](StrSpan refuterSpan) {
                addRefuterWait(refuterSpan);
                return false;
            });
        }
    }
}

} // namespace

/// @brief Instantiate a `CaseDemand` trigger disjunct and format its direct complement.
/// @details Populates @p leafBuffer with the instantiated atom, parses its polarity and predicate core,
///          asserts flat-atom syntax, and writes its direct complement into @p complementBuffer when positive.
/// @param rule                Matched demand-built OR-headed rule.
/// @param triggerIndex        Index of the `CaseDemand` trigger inside @p rule.
/// @param values              Matched bound-variable values (non-null, asserted).
/// @param leafBuffer          Output buffer of size `kDemandBuiltTextCap` (non-null, asserted).
/// @param complementBuffer    Output buffer of size `kDemandBuiltTextCap + 1` (non-null, asserted).
/// @param outLeafSpan         Receives the instantiated leaf span aliasing @p leafBuffer.
/// @param outLeafNegated      Receives `true` iff the leaf is negated.
/// @param outLeafCore         Receives the predicate core span aliasing @p leafBuffer.
/// @param outDirectComplement Receives the direct complement span.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts flat-atom trigger shape.
/// @see orRefutationLeavesAtMostOneDisjunct, registerOrRefutationWaits.
void RejectedSourceReplay::parseCaseDemandLeaf(
        const DemandBuiltRule& rule, int32_t triggerIndex, const StrSpan* values,
        char* leafBuffer, char* complementBuffer,
        StrSpan& outLeafSpan, bool& outLeafNegated, StrSpan& outLeafCore, StrSpan& outDirectComplement) {
    assert(triggerIndex >= 0 && triggerIndex < rule.triggerCount
        && rule.triggerKinds[triggerIndex] == DemandBuiltTrigger::CaseDemand
        && "parseCaseDemandLeaf: triggerIndex must select a CaseDemand trigger");
    assert(values != nullptr && leafBuffer != nullptr && complementBuffer != nullptr
        && "parseCaseDemandLeaf: non-null values and output buffers required");
    const int32_t leafLength = instantiateDemandBuiltAtom(rule, rule.triggerSpan(triggerIndex), values,
        leafBuffer, kDemandBuiltTextCap);
    outLeafSpan = StrSpan(leafBuffer, leafLength);
    StrSpan leafBody;
    const bool parsed = parseFlatAtomHeader(outLeafSpan, outLeafNegated, leafBody, outLeafCore);
    assert(parsed && "parseCaseDemandLeaf: CaseDemand trigger must be a flat atom");
    (void)parsed;
    outDirectComplement = formatDirectComplement(
        outLeafNegated, leafBody, complementBuffer, kDemandBuiltTextCap + 1);
}

/// @brief Test whether an instantiated `CaseDemand` disjunct is refuted on @p targetScope's chain.
/// @details Checks @p directComplement (and its swapped equality twin) first; for positive atoms whose
///          compiled entity is a prepared `and` compact, stores it in @p outAndEntity and scans its
///          grounded conjunction refuters.
/// @param memoryBlock      Owning logical block.
/// @param targetScope      Event scope `NameId`.
/// @param ancestorCount    Precomputed `memoryBlock.nameMap.ancLen(targetScope)`.
/// @param leafSpan         Instantiated disjunct atom text.
/// @param leafNegated      Whether @p leafSpan begins with `'!'`.
/// @param leafCore         Predicate core span of @p leafSpan.
/// @param directComplement Direct complement spelling of @p leafSpan.
/// @param registry         Read-only compiled definition registry.
/// @param outAndEntity     Set to the prepared `and` entity when checked, otherwise `nullptr`.
/// @return `true` iff the disjunct is refuted at or above @p targetScope.
/// @invariant Zero heap allocation; read-only on @p memoryBlock.
/// @see forEachConjunctionRefuter, orRefutationLeavesAtMostOneDisjunct, registerOrRefutationWaits.
bool RejectedSourceReplay::disjunctLeafRefutedOnChain(
        const Memory& memoryBlock, NameId targetScope, int32_t ancestorCount,
        StrSpan leafSpan, bool leafNegated, StrSpan leafCore, StrSpan directComplement,
        const CompiledDefinitionRegistry& registry, const StaticLogicalEntity*& outAndEntity) {
    outAndEntity = nullptr;
    if (knownOnChainOrSwappedEq(memoryBlock, targetScope, ancestorCount, directComplement)) return true;
    if (leafNegated) return false;
    const StaticLogicalEntity* leafEntity = registry.staticImage().compiledEntity(leafCore);
    if (leafEntity == nullptr || leafEntity->category != EntityCategory::And
        || !leafEntity->conjunctionRefutationsPrepared) {
        return false;
    }
    outAndEntity = leafEntity;
    return forEachConjunctionRefuter(*leafEntity, leafSpan, [&](StrSpan refuterSpan) {
        return knownOnChainOrSwappedEq(memoryBlock, targetScope, ancestorCount, refuterSpan);
    });
}

/// @brief Record the validated install-level run for a held local demand-built rule.
/// @details Shared implementation of `recordEqualityIntroductionLevels` and `recordNegatedContrapositiveLevels`:
///          verifies registration, kind match, block ownership at @p scope, strips non-derived `{-1}`, asserts
///          ascending non-negative levels, writes the matching level map, and mints `heldNegatedContrapositiveRules`
///          for `NegatedContrapositive` rules.
/// @param memoryBlock  Owning logical block.
/// @param rule         Registered demand-built rule text.
/// @param scope        Scope at which the rule is held.
/// @param levels       Ascending level run (or `{-1}`).
/// @param levelCount   Length of @p levels.
/// @param expectedKind `DemandBuiltKind::EqualityIntroduction` or `DemandBuiltKind::NegatedContrapositive` (asserted).
/// @return Nothing.
/// @invariant Zero heap allocation; mints nothing in `nameMap`.
/// @see recordEqualityIntroductionLevels, recordNegatedContrapositiveLevels.
void RejectedSourceReplay::recordLocalDemandBuiltLevels(
        Memory& memoryBlock, StrSpan rule, StrSpan scope,
        const int* levels, int32_t levelCount, DemandBuiltKind expectedKind) {
    assert((expectedKind == DemandBuiltKind::EqualityIntroduction
            || expectedKind == DemandBuiltKind::NegatedContrapositive)
        && "recordLocalDemandBuiltLevels: expected local demand-built rule kind");
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    const int32_t ruleIndex = registry.findIndex(rule);
    assert(ruleIndex >= 0 && "recordLocalDemandBuiltLevels: the held rule is registered");
    if (registry.at(ruleIndex).kind != expectedKind) return;
    const int32_t textId = memoryBlock.lbStateInterner.lookup(rule);
    const int32_t scopeId = memoryBlock.lbStateInterner.lookup(scope);
    assert(textId != 0 && scopeId != 0
        && memoryBlock.expandedImplications.lookup(LbStatePairKey{ textId, scopeId }) != 0
        && "recordLocalDemandBuiltLevels: the block holds the rule at the scope");
    // The non-derived tier carries no level constraint (I-51).
    if (levelCount == 1 && levels[0] == -1) levelCount = 0;
    for (int32_t i = 0; i < levelCount; ++i) {
        assert(levels[i] >= 0 && (i == 0 || levels[i - 1] < levels[i])
            && "recordLocalDemandBuiltLevels: an ascending run of real levels");
    }
    if (expectedKind == DemandBuiltKind::EqualityIntroduction) {
        memoryBlock.equalityIntroductionLevels.assignSet(packInt32Pair(textId, scopeId), levels, levelCount);
    } else {
        memoryBlock.negatedContrapositiveLevels.assignSet(packInt32Pair(textId, scopeId), levels, levelCount);
        memoryBlock.heldNegatedContrapositiveRules.mint(ruleIndex);
    }
}

/// @brief Collect held `GatedOrCopyRegistry` rule indices for @p memoryBlock sorted by rule text.
/// @details Delegates to `collectSortedHeldRuleIndices` over `GatedOrCopyRegistry::instance()`.
/// @param memoryBlock Owning logical block filtering held rules.
/// @param genArena    General-tier scratch arena hosting the returned sorted array.
/// @param outCount    Receives the number of held gated rules.
/// @return Sorted index array on @p genArena, or null when @p outCount is zero.
/// @invariant Zero heap allocation; deterministic byte-lexicographic rule ordering.
/// @see buildWaitingInstances, buildGatedOrCaseInstances.
int32_t* RejectedSourceReplay::collectSortedHeldGatedRules(
        const Memory& memoryBlock, ScratchArena& genArena, int32_t& outCount) {
    const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
    return collectSortedHeldRuleIndices(memoryBlock, genArena,
        [&](int32_t ruleIndex) -> const DemandBuiltRule& { return gatedRegistry.ruleAt(ruleIndex); },
        [&](auto&& pushCandidate) {
            const int32_t ruleCount = gatedRegistry.ruleCount();
            for (int32_t ruleIndex = 0; ruleIndex < ruleCount; ++ruleIndex) pushCandidate(ruleIndex);
        },
        outCount);
}

/// @brief Decide at a rule's installation whether it is demand-built, and
///        register it when it is.
///
/// @details
/// The block's anchor arguments (`ScopeSyntax::anchorArgumentSpans`) bound
/// the sets and operators the criterion admits and fix the anchor slots of
/// a theorem rule's anchor premise; `analyzeDemandBuiltRule` applies the
/// criterion to the rule text and the compiled definitions. A demand-built
/// rule is parsed into the process-wide registry, once per rule text; the
/// caller then records that the block holds it instead of installing it
/// (D-596, D-597, D-632, D-660). An equality introduction
/// (D-815) carries the disintegration
/// flags its eager firing would give its head: the D-241 half of
/// `HashRuleInstaller::addToHashMemory` (the rule's justification is
/// `implication`, so `HashRuleClassifier::isOrIntroInstall` alone decides)
/// and the route-(b) signal (D-32: a premise holds a `u_` argument; I-184:
/// no subset exclusion). The first registration of a rule text writes one
/// `[demand built]` line to the run diagnostics log.
///
/// @param mb      The installing block.
/// @param rule    The expanded rule text.
/// @param carrier The statement whose expansion produced it.
/// @return True when the rule is demand-built and must not be installed.
/// @invariant Mints nothing in the block; the shape detectors use the slot's
///            scratch arena only.
/// @see analyzeDemandBuiltRule, CompactRuleProcessor::installExpandedImplication.
bool RejectedSourceReplay::deferDemandBuiltRule(Memory& mb, StrSpan rule, StrSpan carrier) {
    if (rule.len < 4 || !startsWithSpan(rule, "(>[", 3)) return false;
    StrSpan anchors[ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
        anchors, ExecutionParameters::MAX_ARITY);
    DemandBuiltRule parsed;
    if (!analyzeDemandBuiltRule(rule, carrier, definitions, anchorInfo.nameSpan(), anchors, anchorN, parsed))
        return false;
    if (parsed.kind == DemandBuiltKind::EqualityIntroduction) {
        if (equalityIntroductionsEager) return false;
        StrSpan premises[kDemandBuiltPremiseCap];
        bool fixedArgument = false;
        for (int32_t p = 0; p < parsed.premiseCount; ++p) {
            premises[p] = parsed.sliceSpan(parsed.premises[p]);
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(premises[p], arguments, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argumentN; ++a)
                fixedArgument = fixedArgument || startsWithSpan(arguments[a], "u_", 2);
        }
        const StrSpan head = parsed.sliceSpan(parsed.head);
        parsed.firingDisintegrates = !hashRuleClassifier.isOrIntroInstall(premises, parsed.premiseCount, head);
        parsed.firingAllowsOrDisintegration = fixedArgument
            && !hashRuleClassifier.isSubsetExclusionInstall(premises, parsed.premiseCount, head);
    }
    if (DemandBuiltRuleRegistry::instance().add(parsed))
        writeDiagnosticsLine({ StrSpan("[demand built] rule=", 20), rule });
    return true;
}

/// @brief Record the levels a block installs an equality introduction with.
///
/// @details
/// D-815. One equality-introduction text
/// may reach several blocks from different carriers, so a build cannot read
/// the rule's levels from the registered record's carrier. When the block
/// first holds such a rule at a scope, the install's level run replaces the
/// run of the rule's `expandedImplications` pair in
/// `Memory::equalityIntroductionLevels`: the rule levels its eager firing
/// would carry, the non-derived tier `{-1}` left out as
/// `HashRuleInstaller::addToHashMemory` leaves it out (I-51). A rule of
/// another kind records nothing.
///
/// @param mb         The installing block.
/// @param rule       The rule text just recorded as held (registered,
///                   asserted).
/// @param scope      The scope it is held at (its pair is minted, asserted).
/// @param levels     The install's ascending level run.
/// @param levelCount Its length.
/// @return Nothing; replaces the pair's level run.
/// @invariant Mints nothing in the name spaces; a real level run never mixes
///            in the non-derived tier and ascends (asserted).
/// @see CompactRuleProcessor::installExpandedImplication, buildDemandedInstance.
void RejectedSourceReplay::recordEqualityIntroductionLevels(Memory& mb, StrSpan rule, StrSpan scope,
    const int* levels, int32_t levelCount) {
    recordLocalDemandBuiltLevels(mb, rule, scope, levels, levelCount, DemandBuiltKind::EqualityIntroduction);
}

/// @brief Record the levels and held registry index for a newly held local
///        negated contrapositive rule.
///
/// @details
/// D-1164. Mirrors
/// `recordEqualityIntroductionLevels` into `Memory::negatedContrapositiveLevels`
/// and `Memory::heldNegatedContrapositiveRules` so a block's demand-side builds
/// carry the exact eager install levels (excluding `-1`, I-51) while keeping
/// `Memory::equalityIntroductionLevels` exclusive to `EqualityIntroduction`
/// rules and per-block trigger checks O(held). A rule of another kind records
/// nothing.
///
/// @param mb         The installing block.
/// @param rule       The rule text just recorded as held (registered, asserted).
/// @param scope      The scope it is held at (its pair is minted, asserted).
/// @param levels     The install's ascending level run.
/// @param levelCount Its length.
/// @return Nothing; updates `negatedContrapositiveLevels` and `heldNegatedContrapositiveRules`.
/// @invariant Mints nothing in `nameMap`; a real level run never mixes in `-1`
///            and ascends (asserted).
/// @see recordEqualityIntroductionLevels, CompactRuleProcessor::installExpandedImplication,
///      buildDemandedInstance.
void RejectedSourceReplay::recordNegatedContrapositiveLevels(Memory& mb, StrSpan rule, StrSpan scope,
    const int* levels, int32_t levelCount) {
    recordLocalDemandBuiltLevels(mb, rule, scope, levels, levelCount, DemandBuiltKind::NegatedContrapositive);
}

/// @brief Stage the equality-introduction instances an OR premise of the
///        variable-copy check requests.
///
/// @details
/// D-815, the variable-copy event. For
/// every registered equality introduction, in rule-text order, whose head
/// (its `Goal` template) matches @p premise, each bound variable's value
/// that is a copied name becomes its copy; a value that is an uncopied name
/// makes no request, since the instance would rest on a reflexive equality
/// no block knows. The instance so spelled is minted, recorded in
/// `Memory::equalityIntroductionRequests` at @p validityName and staged for
/// `drainDeferredOrEvents`, which builds it through `buildDemandedInstance`
/// once its equalities are known on the chain, or lets it wait for the
/// missing one. A request made before is not staged again: its build or its
/// wait is under way.
///
/// @param mb           The owning block.
/// @param premise      The determined OR premise, `u_` prefixes removed.
/// @param copied       The goal arguments with a copy, bare names.
/// @param copies       Their copies, position for position.
/// @param copyN        Their number.
/// @param uncopied     The goal arguments whose copy verdict holds without a
///                     copy.
/// @param uncopiedN    Their number.
/// @param validityName The goal's scope (minted, asserted).
/// @return Nothing; writes the request set and the pending events.
/// @invariant Heap-free (stack buffers, the slot's scratch arena); mints the
///            instance text only, after every span it reads is in hand
///            (spans alias the caller's buffers and the registry, never the
///            name map, I-3).
/// @see IntegrationProcessor::checkNecessityForEquality, drainDeferredOrEvents.
void RejectedSourceReplay::requestEqualityIntroductions(Memory& mb, StrSpan premise, const StrSpan* copied,
    const StrSpan* copies, int32_t copyN, const StrSpan* uncopied, int32_t uncopiedN, StrSpan validityName) {
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    if (!registry.hasEqualityIntroductions()) return;
    const NameId scopeId = mb.nameMap.lookup(validityName);
    assert(scopeId != 0 && "requestEqualityIntroductions: the goal's scope is minted");
    ScratchArena& arena = workerGenScratch();
    ScratchScope frame(arena);
    const int32_t ruleN = registry.count();
    int32_t* order = allocScratchArray<int32_t>(arena, ruleN);
    const int32_t orN = registry.orderedOrRules(order, ruleN);
    for (int32_t m = 0; m < orN; ++m) {
        const int32_t ruleIdx = order[m];
        const DemandBuiltRule& rule = registry.at(ruleIdx);
        if (rule.kind != DemandBuiltKind::EqualityIntroduction) continue;
        const int32_t burstStart = WorkerContext::burstStartDemandBuiltCount();
        if (burstStart >= 0 && ruleIdx >= burstStart
            && mb.lbStateInterner.lookup(rule.textSpan()) == 0)
            continue;
        for (int32_t t = 0; t < rule.triggerCount; ++t) {
            if (rule.triggerKinds[t] != DemandBuiltTrigger::Goal) continue;
            StrSpan values[kDemandBuiltBoundCap];
            if (!matchDemandBuiltTemplate(rule, t, premise, values)) continue;
            bool reflexive = false;
            for (int32_t b = 0; b < rule.boundCount; ++b) {
                reflexive = reflexive || gl::spanListContains(uncopied, uncopiedN, values[b]);
                for (int32_t k = 0; k < copyN; ++k) {
                    if (!equalSpans(values[b], copied[k])) continue;
                    values[b] = copies[k];
                    break;
                }
            }
            if (reflexive) continue;
            stageEqualityIntroductionRequest(mb, rule, values, scopeId);
        }
    }
}

/// @brief Stage an equality-introduction instance with explicit bound values at
///        @p scopeId for deferred drain (D-996).
///
/// @details
/// Instantiates @p rule's head on stack storage from @p values, deduplicates
/// against `Memory::equalityIntroductionRequests` at @p scopeId, and on first
/// request mints the `(instance, scopeId)` key and appends it to
/// `Memory::pendingDeferredOrEvents` so `drainDeferredOrEvents` builds the OR
/// instance once its equality premises hold.
///
/// @param memoryBlock The owning logical block.
/// @param rule        Registered `DemandBuiltRule` of kind
///                    `DemandBuiltKind::EqualityIntroduction` (asserted).
/// @param values      Bound argument spans aligned with `rule.bound`
///                    (non-null, spans stable across `nameMap` mints per I-3).
/// @param scopeId     Minted target scope id (non-zero, asserted).
/// @return `true` iff this `(instance, scopeId)` request was newly staged.
/// @invariant Heap-free (stack storage only); idempotent per `(instance, scopeId)`.
/// @see requestEqualityIntroductions, requestReflexiveInstance,
///      drainDeferredOrEvents, IntegrationProcessor::demandGoalEqualityIntroductions.
bool RejectedSourceReplay::stageEqualityIntroductionAtScope(Memory& memoryBlock, const DemandBuiltRule& rule,
    const StrSpan* values, NameId scopeId) {
    assert(rule.kind == DemandBuiltKind::EqualityIntroduction
        && "stageEqualityIntroductionAtScope: expected EqualityIntroduction rule");
    assert(values != nullptr && "stageEqualityIntroductionAtScope: expected bound values");
    assert(scopeId != 0 && "stageEqualityIntroductionAtScope: expected minted scope id");
    return stageEqualityIntroductionRequest(memoryBlock, rule, values, scopeId);
}

/// @brief Request the reflexive instance of an equality introduction a
///        join batch's block newly holds.
///
/// @details
/// D-920. A join batch writes no
/// variable copies (D-863), so the variable-copy event of D-815 never comes;
/// reflexivity (D-864) takes its place. Every bound variable of the rule
/// takes the fixed name a premise `(=[l,r])` equates it with: the premise's
/// other side, which is not a bound variable of the rule, without its `u_`
/// (`demandBuiltArgumentCore`, as `instantiateDemandBuiltPart` writes fixed
/// names). The head so instantiated is minted, recorded in
/// `Memory::equalityIntroductionRequests` at @p scope and staged for
/// `drainDeferredOrEvents`; its premises are reflexive equalities, which
/// `buildRuleInstance` reads as known at the root of the scope's chain in a
/// join batch, so the drain builds the OR instance with the firing's history
/// row. No request is made in a hash batch, for a rule of another kind, when
/// a bound variable has no premise that equates it with a fixed name or has
/// two that equate it with different fixed names, and when the instance is
/// already requested at the scope.
///
/// @param mb    The block that newly holds the rule.
/// @param rule  The rule text just recorded as held (registered, asserted).
/// @param scope The scope the rule is held at (minted, asserted).
/// @return Nothing; writes the request set and the pending events.
/// @invariant Heap-free (stack buffers); mints the instance text only,
///            after the scope's id is in hand; the values alias the
///            registry's record, never the name map (I-3).
/// @see CompactRuleProcessor::installExpandedImplication,
///      requestEqualityIntroductions, drainDeferredOrEvents, buildRuleInstance.
void RejectedSourceReplay::requestReflexiveInstance(Memory& mb, StrSpan rule, StrSpan scope) {
    if (parameters.inference_engine != InferenceEngine::join) return;
    const DemandBuiltRule* parsed = DemandBuiltRuleRegistry::instance().find(rule);
    assert(parsed != nullptr && "requestReflexiveInstance: the held rule is registered");
    if (parsed->kind != DemandBuiltKind::EqualityIntroduction) return;
    const NameId scopeId = mb.nameMap.lookup(scope);
    assert(scopeId != 0 && "requestReflexiveInstance: the rule's scope is minted");
    StrSpan values[kDemandBuiltBoundCap];
    for (int32_t b = 0; b < parsed->boundCount; ++b) {
        const StrSpan variable = parsed->sliceSpan(parsed->bound[b]);
        StrSpan value;
        for (int32_t p = 0; p < parsed->premiseCount; ++p) {
            StrSpan sides[ExecutionParameters::MAX_ARITY];
            const int32_t sideN = getArgsSpans(parsed->sliceSpan(parsed->premises[p]), sides,
                ExecutionParameters::MAX_ARITY);
            assert(sideN == 2 && "requestReflexiveInstance: an equality premise has two sides");
            for (int32_t s = 0; s < 2; ++s) {
                if (!equalSpans(sides[s], variable)) continue;
                const StrSpan other = sides[1 - s];
                if (parsed->boundIndex(other) >= 0) continue;
                const StrSpan name = demandBuiltArgumentCore(other);
                // Two different fixed names: no reflexive instance exists.
                if (value.len > 0 && !equalSpans(value, name)) return;
                value = name;
            }
        }
        // No fixed name: the variable has no reflexive value.
        if (value.len == 0) return;
        values[b] = value;
    }
    stageEqualityIntroductionRequest(mb, *parsed, values, scopeId);
}

/// @brief Whether a rule that is not demand-built is an anchored theorem
///        rule with a positive OR head.
///
/// @details
/// The first half of the gated-copy criterion (D-728):
/// such a rule's original is left out of hash memory when it also holds a
/// fact premise (`gatesOrHeadedRule`). Theorem rules only: the rule must
/// hold the block's anchor premise, so the compiler's OR-introduction rules
/// (no anchor premise) are never gated: those over positive equalities are
/// demand-built before this test (`deferDemandBuiltRule`), the others stay
/// installed. The head test is `hasPositiveOrHead` with the compiled
/// definitions.
///
/// @param rule The expanded rule text.
/// @return True when the rule holds the anchor premise and its head is a
///         positive compiled OR.
/// @invariant Pure; mints and allocates nothing.
/// @see hasPositiveOrHead, deferDemandBuiltRule,
///      CompactRuleProcessor::installExpandedImplication.
bool RejectedSourceReplay::skipsOrHeadedRule(StrSpan rule) const {
    if (!hasPositiveOrHead(rule, definitions)) return false;
    // Theorem rules only: the anchor premise marks an installed theorem; the
    // compiler's OR-introduction rules carry none and are never gated.
    bool anchored = false;
    StrSpan head;
    const StrSpan anchorName = anchorInfo.nameSpan();
    ce::disintegrateImplicationSpans(rule, head, [&](StrSpan key, const StrSpan*, int32_t) {
        anchored = anchored || (key.len > 2 && key.ptr[0] == '('
            && equalSpans(extractExpressionSpan(key), anchorName));
    });
    return anchored;
}

/// @brief Whether an eager OR-headed theorem rule is installed as gated
///        copies.
///
/// @details
/// D-728: a rule that
/// `skipsOrHeadedRule` names and that holds a fact premise
/// (`hasFactPremise`) is installed as its gated copies (`gatedOrCopies`); a
/// rule over typings alone stays eager.
///
/// @param rule The expanded rule text (not demand-built).
/// @return True when the rule is installed as gated copies.
/// @invariant Pure; mints and allocates nothing.
/// @see gatedOrCopies, CompactRuleProcessor::installExpandedImplication.
bool RejectedSourceReplay::gatesOrHeadedRule(StrSpan rule) const {
    return skipsOrHeadedRule(rule) && hasFactPremise(rule, anchorInfo.nameSpan());
}

/// @brief Build and register the gated copies of an OR-headed rule.
///
/// @details
/// One copy per disjunct of the rule's OR head (`buildGatedOrCopies`), each
/// registered in the process-wide `GatedOrCopyRegistry` with the original,
/// its gate template and @p carrier, so that its firings cite the original
/// on the other premises. The original is parsed for its case builds
/// (`analyzeGatedOrRule`, `buildGatedOrCaseInstances`) and registered too.
///
/// @param mb      The installing block (its anchor arguments).
/// @param rule    A rule `gatesOrHeadedRule` names (asserted).
/// @param carrier The statement whose expansion produced the rule.
/// @param copies  Receives the copies' texts.
/// @param lengths Receives their lengths.
/// @param cap     Capacity of @p copies (asserted against the disjuncts).
/// @return The number of copies.
/// @invariant Heap-free; registers each copy once per process.
/// @see buildGatedOrCopies, GatedOrCopyRegistry.
int32_t RejectedSourceReplay::gatedOrCopies(const Memory& mb, StrSpan rule, StrSpan carrier,
    char (*copies)[kDemandBuiltRuleTextCap], int32_t* lengths, int32_t cap) const {
    assert(gatesOrHeadedRule(rule) && "gatedOrCopies: the rule is installed as gated copies");
    char gates[kGatedOrDisjunctCap][kDemandBuiltTextCap];
    int32_t gateLengths[kGatedOrDisjunctCap];
    assert(cap <= kGatedOrDisjunctCap && "gatedOrCopies: capacity beyond the gate buffer");
    const int32_t copyN = buildGatedOrCopies(rule, definitions, copies, lengths, gates, gateLengths, cap);
    GatedOrCopyRegistry& registry = GatedOrCopyRegistry::instance();
    for (int32_t k = 0; k < copyN; ++k)
        registry.add(StrSpan(copies[k], lengths[k]), rule, StrSpan(gates[k], gateLengths[k]), carrier);
    StrSpan anchors[ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
        anchors, ExecutionParameters::MAX_ARITY);
    DemandBuiltRule parsed;
    if (analyzeGatedOrRule(rule, carrier, definitions, anchorInfo.nameSpan(), anchors, anchorN, parsed))
        registry.addRule(parsed);
    return copyN;
}
/// @brief The strong-step copies of a demand-built rule that a strong step
///        block installs in hash memory.
///
/// @details
/// For a registered operator totality, every number variable the head makes
/// the result of the anchor's addition or multiplication
/// (`demandBuiltCopyVariables`) yields one copy with that variable fixed to
/// the block's induction variable, `u_<n>` (`demandBuiltStrongCopy`); `n`
/// is the second argument of the block's key `(in2[recK,n,s])` (or of its
/// parent strong step block when @p mb is a strong-step complement-reductio
/// child). Each copy is registered with its original
/// (`DemandBuiltRuleRegistry::addCopy`), so its firings cite the original;
/// the first registration of a copy text writes one `[strong copy]` line to
/// the run diagnostics log. An OR-headed rule (D-628) and a
/// defined-witness existence (D-660) have no copies.
///
/// @param mb      The installing strong step block (asserted).
/// @param rule    A registered demand-built rule's text (asserted).
/// @param copies  Receives the copies' texts.
/// @param lengths Receives their lengths.
/// @param cap     Capacity of @p copies and @p lengths (asserted).
/// @return The number of copies written.
/// @invariant Mints nothing in the block; allocates nothing.
/// @see demandBuiltCopyVariables, demandBuiltStrongCopy,
///      CompactRuleProcessor::installExpandedImplication.
int32_t RejectedSourceReplay::strongStepCopies(Memory& mb, StrSpan rule, char (*copies)[kDemandBuiltRuleTextCap],
    int32_t* lengths, int32_t cap) {
    assert(mb.strongStepBlock && "strongStepCopies: only a strong step block holds strong-step copies");
    DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    const DemandBuiltRule* parsed = registry.find(rule);
    assert(parsed != nullptr && "strongStepCopies: the rule is a registered demand-built rule");
    if (parsed->kind != DemandBuiltKind::OperatorWitness) return 0;
    StrSpan anchors[ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(mb, anchorInfo.nameSpan(),
        anchors, ExecutionParameters::MAX_ARITY);
    const DemandBuiltAnchorRoles roles = demandBuiltAnchorRoles(definitions, anchorInfo.nameSpan());
    int32_t variables[kDemandBuiltBoundCap];
    const int32_t variableN = demandBuiltCopyVariables(*parsed, definitions, anchors, anchorN, roles, variables);
    assert(variableN <= cap && "strongStepCopies: more copies than the caller's capacity");
    // The induction variable: the second argument of the step key (or the
    // parent strong step block's key when installing copies inside its
    // complement-reductio child).
    StrSpan keyArguments[ExecutionParameters::MAX_ARITY];
    const Memory* stepOwner = &mb;
    if (mb.stepReductioAuxyIndex >= 0) {
        assert(mb.parentMemory != nullptr && mb.parentMemory->strongStepBlock
            && "strongStepCopies: step-reductio child must sit under a strong step block");
        stepOwner = mb.parentMemory;
    }
    const StrSpan key = stepOwner->exprKeyView();
    const int32_t keyArgumentN = getArgsSpans(key, keyArguments, ExecutionParameters::MAX_ARITY);
    assert(key.len > 8 && startsWithSpan(key, "(in2[rec", 8) && keyArgumentN == 3
        && "strongStepCopies: a strong step block's key is (in2[recK,n,s])");
    (void)keyArgumentN;
    const StrSpan inductionVariable = keyArguments[1];
    for (int32_t k = 0; k < variableN; ++k) {
        lengths[k] = demandBuiltStrongCopy(*parsed, variables[k], inductionVariable, copies[k], kDemandBuiltRuleTextCap);
        const StrSpan copy(copies[k], lengths[k]);
        if (!registry.addCopy(copy, rule)) continue;
        writeDiagnosticsLine({ StrSpan("[strong copy] copy=", 19), copy, StrSpan(" rule=", 6), rule });
    }
    return variableN;
}

/// @brief Build the instances of the demand-built rules a demand key names.
///
/// @details
/// Every registered rule whose witness template matches @p key
/// (`matchDemandBuiltWitness`) is built for the matched values, in rule-text
/// order, by `buildDemandedInstance`. Called at every key gain that passes a
/// revival seam with a visible demand, and by `buildWaitingInstances`.
///
/// @param mb           The owning block.
/// @param key          The demand key in bare marker form.
/// @param validityName The demand's scope.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free; the matched order is deterministic.
/// @see buildDemandedInstance, buildWaitingInstances.
void RejectedSourceReplay::buildDemandedInstances(Memory& mb, StrSpan key, StrSpan validityName) {
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    // Only a rule with witness templates matches a demand key.
    if (!registry.hasWitnessRules()) return;
    const int32_t ruleN = registry.count();
    if (ruleN == 0) return;
    // Matched rules, their values and their order, sized by the registry on
    // this slot's scratch arena (the registry has no capacity of its own).
    ScratchArena& arena = workerGenScratch();
    ScratchScope frame(arena);
    int32_t* matched = allocScratchArray<int32_t>(arena, ruleN);
    int32_t* order = allocScratchArray<int32_t>(arena, ruleN);
    StrSpan* values = allocScratchArray<StrSpan>(arena, ruleN * kDemandBuiltBoundCap);
    int32_t matchN = 0;
    registry.forEachWitnessRuleIndex([&](int32_t i) {
        assert(matchN < ruleN && "buildDemandedInstances: matched count exceeded snapshot");
        if (matchDemandBuiltWitness(registry.at(i), key, values + matchN * kDemandBuiltBoundCap))
            matched[matchN++] = i;
    }, ruleN);
    for (int32_t m = 0; m < matchN; ++m) order[m] = m;
    std::sort(order, order + matchN, [&](int32_t left, int32_t right) {
        return compareSpans(registry.at(matched[left]).textSpan(), registry.at(matched[right]).textSpan()) < 0;
    });
    for (int32_t m = 0; m < matchN; ++m) {
        int32_t missingPremise = -1;
        buildDemandedInstance(mb, registry.at(matched[order[m]]), values + order[m] * kDemandBuiltBoundCap,
            validityName, mb.sameIterationInternalMail, missingPremise);
    }
}

/// @brief Build one demand-built rule's instance for matched values, exactly
///        as the rule's firing would.
///
/// @details
/// The rule's premises and head are instantiated with @p values
/// (`instantiateDemandBuiltPart`) and the instance is built by
/// `buildRuleInstance`: nothing is built unless, on the demand scope's
/// chain, the block holds the rule (its installed-rule index) and knows
/// every instantiated typing premise; nor, in a hash batch, for a repeated
/// premise instance (the hash engine never uses one statement for two
/// premises; a join batch builds it, D-864), a premise
/// beyond the generation cap, or a head already known. Otherwise the head
/// instance enters the internal mail as the firing record would deposit it.
/// The rule itself is handed on, so an equality introduction takes the
/// block's own install levels (`Memory::equalityIntroductionLevels`) in
/// place of its carrier's and the disintegration signals of its eager firing
/// (the record's `firingDisintegrates` and `firingAllowsOrDisintegration`).
///
/// @param mb             The owning block.
/// @param rule           The demand-built rule.
/// @param values         Each bound variable's value.
/// @param validityName   The demand's scope.
/// @param output         The internal-mail channel the instance enters.
/// @param missingPremise Receives the first premise not known on the chain
///                       when the result is `Untyped`.
/// @return The outcome.
/// @invariant Heap-free (stack buffers and the slot's scratch arena).
/// @see buildRuleInstance, HashRuleEvaluator::fireRuleRecord.
DemandBuildResult RejectedSourceReplay::buildDemandedInstance(Memory& mb, const DemandBuiltRule& rule,
    const StrSpan* values, StrSpan validityName, ColdMail& output, int32_t& missingPremise) {
    const int32_t premiseN = rule.premiseCount;
    char premiseText[kDemandBuiltPremiseCap][kDemandBuiltTextCap];
    StrSpan premises[kDemandBuiltPremiseCap];
    char headText[kDemandBuiltTextCap];
    StrSpan head;
    {
        RT_SCOPE_HERE("DEMAND_BUILD_INSTANTIATE");
        for (int32_t p = 0; p < premiseN; ++p)
            premises[p] = StrSpan(premiseText[p],
                instantiateDemandBuiltPart(rule, rule.premises[p], values, premiseText[p], kDemandBuiltTextCap));
        head = StrSpan(headText,
            instantiateDemandBuiltPart(rule, rule.head, values, headText, kDemandBuiltTextCap));
    }
    return buildRuleInstance(mb, rule.textSpan(), rule.carrierSpan(), premises, premiseN, head, validityName,
        output, missingPremise, &rule);
}

/// @brief Build an instance of a rule the block holds, from its premise and
///        head instances, exactly as the rule's firing would.
///
/// @details
/// Nothing is built unless, on the demand scope's chain, the block holds the
/// rule (its installed-rule index; `NoRule`), no two premise instances are
/// one statement in a hash batch (`Diagonal`: the hash engine never uses one
/// statement for two premises; in a join batch one statement may stand for
/// two premises, as in the join, and a positive equality whose two sides
/// are one name holds by reflexivity at the chain's root without a
/// statement, D-864), every premise is known on the
/// chain (`Untyped`, the first
/// missing one in @p missingPremise), no premise is beyond the generation
/// cap (`BeyondGeneration`), the head is not known at the firing scope or
/// above (`Known`), and outside compressor mode and mid-absorb rule staging
/// (`Memory::ruleStagingArmDepth == 0`) a positive OR-head or non-registry
/// OR/implication head is not already implied by a known disjunct
/// (`Implied`, via `CaseProcessor::compactStatementImplied`, preserving
/// `I-174` via `CaseProcessor::stageOrReleaseForRefusedDeposit` when the head
/// is minted). Otherwise the head is written as the firing record
/// would deposit it: at the deepest of the rule's scope and the premises'
/// scopes (each the shallowest scope that knows it), with the union of
/// their levels and the rule's (the carrier's levels at the rule's scope;
/// for an equality introduction the block's own install levels,
/// `Memory::equalityIntroductionLevels`), witness generation one above the
/// premises', the `implication` history row (the rule at its scope, then the
/// premises in expression then scope order) and the disintegration signals:
/// an equality introduction's those of its eager firing (the record's
/// `firingDisintegrates` and `firingAllowsOrDisintegration`), then for every
/// rule the incubator disintegration gate (D-29). The head enters @p output,
/// the internal mail.
///
/// @param mb             The owning block.
/// @param rule           The rule's text as installed.
/// @param carrier        The statement whose expansion produced the rule
///                       (known to the block; asserted unless the rule is an
///                       equality introduction, which one text may reach in
///                       several blocks from different carriers).
/// @param premises       The premise instances, in the rule's chain order.
/// @param premiseN       Their number (at most sixteen; asserted).
/// @param head           The head instance.
/// @param validityName   The demand's scope (minted; asserted).
/// @param output         The internal-mail channel the instance enters.
/// @param missingPremise Receives the first premise not known on the chain
///                       when the result is `Untyped`.
/// @param demandRule     The demand-built rule whose instance this is
///                       (`buildDemandedInstance`), or null for a rule outside
///                       the registry. An equality introduction among them
///                       takes its install levels and its eager firing's
///                       signals from it (D-815).
/// @return The outcome.
/// @invariant Heap-free (stack buffers and the slot's scratch arena). The
///            spans may alias NameMap views: they are copied before
///            anything mints (I-3).
/// @see buildDemandedInstance.
DemandBuildResult RejectedSourceReplay::buildRuleInstance(Memory& mb, StrSpan rule, StrSpan carrier,
    const StrSpan* premises, int32_t premiseN, StrSpan head, StrSpan validityName, ColdMail& output,
    int32_t& missingPremise, const DemandBuiltRule* demandRule) {
    constexpr int32_t kPremiseCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    assert(premiseN <= kPremiseCap && "buildRuleInstance: a rule holds at most the storage cap of premises");
    const NameId target = mb.nameMap.lookup(validityName);
    assert(target != 0 && "buildRuleInstance: the demand scope is minted");
    const int32_t ancN = mb.nameMap.ancLen(target);
    int32_t ruleScopeStateId = 0;
    int32_t ruleTextId = 0;
    NameId ruleScope = 0;
    {
        RT_SCOPE_HERE("DEMAND_BUILD_RULE_LOOKUP");
        ruleScope = findExpandedRuleOnChain(mb, target, ancN, rule, &ruleTextId, &ruleScopeStateId);
    }
    if (ruleScope == 0) return DemandBuildResult::NoRule;

    // The hash engine never uses one statement for two premises. The join
    // does, and reads a positive equality whose two sides are one name by
    // reflexivity, known at the chain's root without a statement
    // (D-864).
    const bool joinBatch = parameters.inference_engine == InferenceEngine::join;
    NameId premiseScopes[kPremiseCap];
    int premiseIteration = -1;
    {
        RT_SCOPE_HERE("DEMAND_BUILD_PREMISE_LOOKUP");
        if (!joinBatch)
            for (int32_t p = 0; p < premiseN; ++p)
                for (int32_t q = 0; q < p; ++q)
                    if (equalSpans(premises[q], premises[p])) return DemandBuildResult::Diagonal;
        for (int32_t p = 0; p < premiseN; ++p) {
            premiseScopes[p] = joinBatch && isReflexiveEquality(premises[p])
                ? mb.nameMap.ancAt(target, 0) : shallowestKnownOnChain(mb, target, ancN, premises[p]);
            if (premiseScopes[p] == 0) {
                missingPremise = p;
                return DemandBuildResult::Untyped;
            }
            premiseIteration = std::max(premiseIteration, admissionPolicy.extractMaxIterationNumber(premises[p]));
        }
    }
    if (premiseIteration > parameters.maxIterationNumberVariable) return DemandBuildResult::BeyondGeneration;
    NameId firing = ruleScope;
    for (int32_t p = 0; p < premiseN; ++p)
        if (mb.nameMap.ancLen(premiseScopes[p]) > mb.nameMap.ancLen(firing)) firing = premiseScopes[p];
    {
        RT_SCOPE_HERE("DEMAND_BUILD_KNOWN_CHECK");
        const NameId headId = mb.nameMap.lookup(head);
        if (!parameters.compressor_mode && headId != 0
            && gl::StatementKnowledge::ancestorKnown(mb, headId, firing, true))
            return DemandBuildResult::Known;
        if (!parameters.compressor_mode
            && mb.ruleStagingArmDepth == 0
            && head.len > 0 && head.ptr[0] == '('
            && (demandRule == nullptr || demandRule->kind == DemandBuiltKind::OrHead)) {
            bool firingClosed = mb.phase3IgnoresScope(firing);
            if (!firingClosed && !mb.intValidityNamesToFilter.empty()) {
                for (int32_t k = 0, n = mb.nameMap.ancLen(firing); k < n; ++k) {
                    if (mb.intValidityNamesToFilter.contains(mb.nameMap.ancAt(firing, k))) {
                        firingClosed = true;
                        break;
                    }
                }
            }
            if (!firingClosed && caseProcessor.compactStatementImplied(head, firing, mb)) {
                if (headId != 0)
                    caseProcessor.stageOrReleaseForRefusedDeposit(mb, headId, firing);
                return DemandBuildResult::Implied;
            }
        }
    }
    RT_SCOPE_HERE("DEMAND_BUILD_WRITE");

    // A local demand-built rule: an equality introduction (D-815) or a negated
    // contrapositive (D-1164).
    const bool introduction = demandRule != nullptr && demandRule->kind == DemandBuiltKind::EqualityIntroduction;
    const bool negatedContra = demandRule != nullptr && demandRule->kind == DemandBuiltKind::NegatedContrapositive;
    // Levels: the premises' and the rule's runs (the rule's are its
    // carrier's, or for local demand-built rules its install levels in this
    // block), the non-derived tier excluded, sorted and unique.
    int levels[(kPremiseCap + 1) * 64];
    int levelN = 0;
    const auto addLevels = [&](NameId id, NameId scope) {
        const int32_t run = mb.intStatementLevelsMap.lookup(packStatementKey(id, scope));
        if (run == 0) return;
        for (int32_t j = 0; j < mb.intStatementLevelsMap.runLen(run); ++j) {
            const int level = mb.intStatementLevelsMap.valueAt(run, j);
            if (level < 0) continue;
            assert(levelN < static_cast<int>(sizeof levels / sizeof levels[0])
                && "buildRuleInstance: level run exceeds its capacity");
            levels[levelN++] = level;
        }
    };
    for (int32_t p = 0; p < premiseN; ++p) addLevels(mb.nameMap.lookup(premises[p]), premiseScopes[p]);
    if (introduction || negatedContra) {
        // The block's own install levels: one local rule text may reach
        // several blocks from different carriers.
        const auto& levelMap = introduction ? mb.equalityIntroductionLevels : mb.negatedContrapositiveLevels;
        const int32_t install = levelMap.lookup(packInt32Pair(ruleTextId, ruleScopeStateId));
        assert(install != 0 && "buildRuleInstance: a held local demand-built rule has its install levels");
        for (int32_t j = 0; j < levelMap.runLen(install); ++j) {
            assert(levelN < static_cast<int>(sizeof levels / sizeof levels[0])
                && "buildRuleInstance: level run exceeds its capacity");
            levels[levelN++] = levelMap.valueAt(install, j);
        }
    } else {
        const NameId carrierId = mb.nameMap.lookup(carrier);
        assert(carrierId != 0 && "buildRuleInstance: the block knows the rule's carrier");
        addLevels(carrierId, ruleScope);
    }
    std::sort(levels, levels + levelN);
    levelN = static_cast<int>(std::unique(levels, levels + levelN) - levels);

    // An equality introduction's head carries the signals of its eager
    // firing (D-241, D-32, I-184); then the incubator disintegration gate
    // (D-29): an anchor block never disintegrates a fired head, another block
    // only when a matched premise is its own derivation.
    bool doNotDisintegrate = introduction && !demandRule->firingDisintegrates;
    const bool allowOrDisintegration = introduction && demandRule->firingAllowsOrDisintegration;
    if (parameters.incubator_mode && !parameters.ban_disintegration && !doNotDisintegrate) {
        const StrSpan blockKey = mb.exprKeyView();
        const StrSpan anchorName = anchorInfo.nameSpan();
        bool anchorBlock = blockKey.len > anchorName.len + 1 && blockKey.ptr[0] == '('
            && std::memcmp(blockKey.ptr + 1, anchorName.ptr, static_cast<std::size_t>(anchorName.len)) == 0;
        bool localPremise = false;
        for (int32_t p = 0; p < premiseN && !localPremise; ++p)
            localPremise = mb.intLocalEncodedStatementsSet.contains(
                packStatementKey(mb.nameMap.lookup(premises[p]), premiseScopes[p]));
        doNotDisintegrate = anchorBlock || !localPremise;
    }

    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    // Every span copied before the mail doors mint (I-3).
    const ScratchString firingName = copyDecodedNameToScratch(mb.nameMap, firing, strings);
    const ScratchString ruleScopeName = copyDecodedNameToScratch(mb.nameMap, ruleScope, strings);
    const ScratchString ruleText = copySpanToScratch(strings, rule);
    const ScratchString headText = copySpanToScratch(strings, head);
    OriginDep deps[kPremiseCap + 1];
    deps[0] = OriginDep{ StrSpan(ruleText), StrSpan(ruleScopeName) };
    for (int32_t p = 0; p < premiseN; ++p) {
        const ScratchString premise = copySpanToScratch(strings, premises[p]);
        const ScratchString name = copyDecodedNameToScratch(mb.nameMap, premiseScopes[p], strings);
        deps[1 + p] = OriginDep{ StrSpan(premise), StrSpan(name) };
    }
    std::sort(deps + 1, deps + 1 + premiseN, [](const OriginDep& a, const OriginDep& b) {
        const int expression = compareSpans(a.original, b.original);
        return expression != 0 ? expression < 0 : compareSpans(a.validity, b.validity) < 0;
    });
    insertInternalStatement(output, mb.nameMap, StrSpan(headText), StrSpan(firingName), levels, levelN);
    if (parameters.trackHistory) {
        addInternalMailOrigin(output, mb.originInterner, StrSpan(headText), StrSpan(firingName),
            OriginTag::implication, deps, 1 + premiseN, maxOriginsCap());
    }
    setInternalDisintegrationSignal(output, mb.nameMap, StrSpan(headText), StrSpan(firingName),
        doNotDisintegrate, allowOrDisintegration, premiseIteration + 1, false, false, false, true);
    return DemandBuildResult::Built;
}

/// @brief Offer every stored demand of a demand-built rule's shape to the
///        build again, once per burst.
///
/// @details
/// A demand filed before the block held the rule, or before an input was
/// typed, built nothing when it was filed; the eager rule would fire in the
/// burst the late rule or typing arrived. At the end of every burst's
/// algebra admission drain, each stored algebra and integration demand key
/// that matches a registered witness template and has a visible demand is
/// offered to `buildDemandedInstances`, and each stored case demand
/// (`admissionMapOrdis2`) shaped like a registered OR head's or gated OR
/// rule's disjunct is offered when `CaseProcessor::inductionHypothesisDemandedAt`
/// or `CaseProcessor::goalRuleDemandedAt` holds (`D-751`, `D-1056`,
/// `D-1224`); non-goal ordinary demands
/// build nothing (`D-727`, `I-381`), and a known instance builds nothing.
///
/// @param mb The owning block.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free; keys are visited in map order; an algebra key whose
///            visible demand is only goal back tracking values
///            (`demandOnlyGoalBacktrack`) is not offered.
/// @see AdmissionMemory::drainAdmissionKeysAlgebra.
void RejectedSourceReplay::buildWaitingInstances(Memory& mb) {
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();
    const int32_t ruleN = registry.count();
    const int32_t gatedRuleN = gatedRegistry.ruleCount();
    if (ruleN == 0 && gatedRuleN == 0) return;
    ScratchArena& strings = workerStringScratch();
    ScratchArena& gen = workerGenScratch();
    ScratchScope genFrame(gen);
    DirtyState dirty = DirtyState::Clean;

    // Part A: pre-collect witness rules actually held by this block, sorted
    // once by rule text, and their distinct predicate cores.
    int32_t heldWitnessN = 0;
    int32_t* hwOrder = registry.hasWitnessRules()
        ? collectSortedHeldRuleIndices(mb, gen,
            [&](int32_t idx) -> const DemandBuiltRule& { return registry.at(idx); },
            [&](auto&& push) { registry.forEachWitnessRuleIndex(push); },
            heldWitnessN)
        : nullptr;
    if (heldWitnessN > 0) {
        PagedVector<StrSpan> witnessCores(&gen, &dirty);
        const auto hasWitnessCore = [&](StrSpan core) {
            for (int32_t c = 0; c < witnessCores.size(); ++c)
                if (equalSpans(witnessCores[c], core)) return true;
            return false;
        };
        for (int32_t h = 0; h < heldWitnessN; ++h) {
            const DemandBuiltRule& rule = registry.at(hwOrder[h]);
            for (int32_t t = 0; t < rule.witnessCount; ++t) {
                const StrSpan core = extractExpressionSpan(rule.witnessSpan(t));
                if (!hasWitnessCore(core)) witnessCores.push_back(core);
            }
        }
        StrSpan* matchedValues = allocScratchArray<StrSpan>(gen, heldWitnessN * kDemandBuiltBoundCap);
        int32_t* matchedIdx = allocScratchArray<int32_t>(gen, heldWitnessN);
        const auto scan = [&](const auto& map, bool integration) {
            const int32_t count = map.count();
            for (int32_t id = 1; id <= count; ++id) {
                StrSpan keyView;
                StrSpan scopeView;
                decodeTemplateKeyView(map.keyAt(id), mb.templateInterner, mb.nameMap, keyView, scopeView);
                if (keyView.len < 3 || keyView.ptr[0] != '(') continue;
                if (!hasWitnessCore(extractExpressionSpan(keyView))) continue;
                ScratchScope frame(strings);
                // Copies before the build mints (I-3); an integration key spells
                // its fixed arguments u_, the builds take the bare form.
                const ScratchString key = integration
                    ? gl::DefinitionExpansion::removeUPrefixScratch(strings, keyView)
                    : copySpanToScratch(strings, keyView);
                int32_t matchN = 0;
                for (int32_t h = 0; h < heldWitnessN; ++h) {
                    const int32_t idx = hwOrder[h];
                    if (matchDemandBuiltWitness(registry.at(idx), StrSpan(key),
                            matchedValues + matchN * kDemandBuiltBoundCap)) {
                        matchedIdx[matchN++] = idx;
                    }
                }
                if (matchN == 0) continue;
                const ScratchString scope = copySpanToScratch(strings, scopeView);
                if (!integration && demandOnlyGoalBacktrack(mb, StrSpan(key), StrSpan(scope))) continue;
                if (!hasPotentialParkedDemand(mb, StrSpan(key), StrSpan(scope), integration)) continue;
                for (int32_t m = 0; m < matchN; ++m) {
                    int32_t missingPremise = -1;
                    buildDemandedInstance(mb, registry.at(matchedIdx[m]),
                        matchedValues + m * kDemandBuiltBoundCap,
                        StrSpan(scope), mb.sameIterationInternalMail, missingPremise);
                }
            }
        };
        {
            RT_SCOPE_HERE("WAITING_ALGEBRA_KEYS");
            scan(mb.overallHashMemory.admissionMap, false);
        }
        {
            RT_SCOPE_HERE("WAITING_INTEGRATION_KEYS");
            scan(mb.overallHashMemory.admissionMapIntegration, true);
        }
    }

    // Part B: pre-collect held deferred-OR case rules and held gated-OR rules,
    // sorted once, plus a shared trigger `(negated, core)` prefilter and a lazy
    // `GatedOrKnownIndex` shared across every `ordis2` key of this call.
    // Skip entirely when `admissionMapOrdis2` is empty or none of Part B's
    // inputs changed since the last completed scan.
    const auto& ordis2 = mb.overallHashMemory.admissionMapOrdis2;
    if (ordis2.empty()) return;
    const Memory::WaitingOrCaseStamp waitingStamp{
        true,
        mb.intKnownStatements.inner().writeEpoch(),
        mb.intToBeProved.inner().writeEpoch(),
        ordis2.inner().writeEpoch(),
        mb.expandedImplications.inner().writeEpoch(),
        mb.lbMemory.statementLevelsMutEpoch,
        mb.intEncodedStatements.eraseEpoch(),
        mb.intEncodedStatements.size(),
        mb.recursionAuxyImplId,
        ruleN,
        gatedRuleN,
    };
    if (mb.waitingOrCaseStamp == waitingStamp) return;

    RT_SCOPE_HERE("WAITING_OR_CASE_DEMANDS");
    int32_t heldOrCaseN = 0;
    int32_t* orOrder = registry.hasOrRules()
        ? collectSortedHeldRuleIndices(mb, gen,
            [&](int32_t idx) -> const DemandBuiltRule& { return registry.at(idx); },
            [&](auto&& push) {
                registry.forEachOrHeadRuleIndex([&](int32_t idx) {
                    const DemandBuiltRule& rule = registry.at(idx);
                    for (int32_t t = 0; t < rule.triggerCount; ++t) {
                        if (rule.triggerKinds[t] == DemandBuiltTrigger::CaseDemand) {
                            push(idx);
                            return;
                        }
                    }
                });
            },
            heldOrCaseN)
        : nullptr;
    int32_t heldGatedN = 0;
    int32_t* gatedOrder = collectSortedHeldGatedRules(mb, gen, heldGatedN);
    if (heldOrCaseN == 0 && heldGatedN == 0) {
        mb.waitingOrCaseStamp = waitingStamp;
        return;
    }

    struct Ordis2TriggerCore {
        bool negated = false;
        StrSpan core;
        uint8_t mask = 0; // bit 1 = orCase, bit 2 = gated
    };
    PagedVector<Ordis2TriggerCore> triggerCores(&gen, &dirty);
    const auto addRuleTriggers = [&](const DemandBuiltRule& rule, uint8_t bit) {
        for (int32_t t = 0; t < rule.triggerCount; ++t) {
            if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
            bool neg = false;
            StrSpan trigBody;
            StrSpan core;
            if (!parseFlatAtomHeader(rule.triggerSpan(t), neg, trigBody, core)) continue;
            bool found = false;
            for (int32_t c = 0; c < triggerCores.size(); ++c) {
                if (triggerCores[c].negated == neg && equalSpans(triggerCores[c].core, core)) {
                    Ordis2TriggerCore spec = triggerCores[c];
                    spec.mask |= bit;
                    triggerCores.setAt(c, spec);
                    found = true;
                    break;
                }
            }
            if (!found) triggerCores.push_back(Ordis2TriggerCore{ neg, core, bit });
        }
    };
    for (int32_t i = 0; i < heldOrCaseN; ++i) addRuleTriggers(registry.at(orOrder[i]), 1);
    for (int32_t i = 0; i < heldGatedN; ++i) addRuleTriggers(gatedRegistry.ruleAt(gatedOrder[i]), 2);

    GatedOrKnownIndex knownIndex(gen, gatedOrder, heldGatedN);
    ColdMail& orOutput = activeReplayMail(mb);
    const int32_t demandN = ordis2.count();
    for (int32_t id = 1; id <= demandN; ++id) {
        StrSpan keyView;
        StrSpan scopeView;
        decodeTemplateKeyView(ordis2.keyAt(id), mb.templateInterner, mb.nameMap, keyView, scopeView);
        bool kneg = false;
        StrSpan kbody;
        StrSpan kcore;
        if (!parseFlatAtomHeader(keyView, kneg, kbody, kcore)) continue;
        uint8_t matchMask = 0;
        for (int32_t c = 0; c < triggerCores.size(); ++c) {
            if (triggerCores[c].negated == kneg && equalSpans(triggerCores[c].core, kcore)) {
                matchMask = triggerCores[c].mask;
                break;
            }
        }
        if (matchMask == 0) continue;
        ScratchScope frame(strings);
        // Copies: the first build mints before the second reads (I-3).
        const ScratchString key = copySpanToScratch(strings, keyView);
        const ScratchString scope = copySpanToScratch(strings, scopeView);
        const bool demanded = CaseProcessor::inductionHypothesisDemandedAt(mb, StrSpan(key), StrSpan(scope), gen)
            || CaseProcessor::goalRuleDemandedAt(mb, StrSpan(key), StrSpan(scope), gen);
        if (!demanded) continue;
        if ((matchMask & 1) != 0) {
            RT_SCOPE_HERE("WAITING_DEFERRED_OR_CASE");
            buildMatchingOrCaseRules(mb, orOrder, heldOrCaseN, StrSpan(key), StrSpan(scope), orOutput);
        }
        if ((matchMask & 2) != 0) {
            RT_SCOPE_HERE("WAITING_GATED_OR_CASE");
            buildGatedOrCaseInstancesForHeld(mb, StrSpan(key), StrSpan(scope),
                gatedOrder, heldGatedN, knownIndex);
        }
    }
    mb.waitingOrCaseStamp = waitingStamp;
}

/// @brief Serve the marked premise groups whose other premises are known
///        (D-740).
///
/// @details
/// Once per burst, after `AdmissionMemory::fileMarkedPremiseGroups`, every
/// group, in filing order, whose premises without the marker are known at
/// its scope or above (`AdmissionMemory::markedGroupOthersKnown`) is served:
/// - it is offered to every registered defined-witness demand-built rule
///   whose head holds the group's marked premises
///   (`MarkedPremiseGroups::matchDemandBuiltGroup`), which is built for the
///   matched values at the group's scope (`buildDemandedInstance`), exactly
///   as a demand on its witness builds it. The offer repeats every burst, as
///   `buildWaitingInstances` offers the stored demands again: a rule the
///   block receives later is built in the burst after it arrives, and a
///   known instance builds nothing;
/// - once, in the first burst its other premises are known, every parked
///   integration existence at the group's scope or below whose variant holds
///   the group through the park's constituent
///   (`MarkedPremiseGroups::coversGroup`) is queued for replay
///   (`queueParkedExistence`), which admits its witness through route 6. An
///   existence that arrives later meets route 6 at its own split.
///
/// @param mb The owning LB (single-threaded seam).
/// @return Nothing; writes the internal mail and the woken set.
/// @invariant 0% heap; parks are read through snapshots and never erased.
/// @see AdmissionMemory::markedGroupAdmits, buildWaitingInstances.
void RejectedSourceReplay::recheckMarkedPremiseGroups(Memory& mb) {
    const int32_t groupN = mb.lbMemory.markedPremiseGroups.count();
    if (groupN == 0) return;
    ScratchArena& strings = workerStringScratch();
    ScratchArena& gen = workerGenScratch();
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    for (int32_t id = 1; id <= groupN; ++id) {
        const int64_t entry = mb.lbMemory.markedPremiseGroups.keyAt(id);
        ScratchScope frame(strings);
        ScratchScope genFrame(gen);
        const NameId scope = static_cast<NameId>(entry);
        // Copies before the builds and replays mint (I-3).
        const StrSpan textView = mb.lbStateInterner.decodeView(static_cast<int32_t>(static_cast<uint64_t>(entry) >> 32));
        const ScratchString text = copySpanToScratch(strings, textView);
        const ScratchString scopeName = copyDecodedNameToScratch(mb.nameMap, scope, strings);
        MarkedGroupView group;
        MarkedPremiseGroups::parseGroupText(StrSpan(text), group);
        if (!admissionMemory.markedGroupOthersKnown(mb, group, scope)) continue;
        for (int32_t i = 0; i < registry.count(); ++i) {
            StrSpan values[kDemandBuiltBoundCap];
            if (!MarkedPremiseGroups::matchDemandBuiltGroup(registry.at(i), definitions, group, strings, values))
                continue;
            int32_t missingPremise = -1;
            buildDemandedInstance(mb, registry.at(i), values, StrSpan(scopeName),
                mb.sameIterationInternalMail, missingPremise);
        }
        if (mb.lbMemory.markedPremiseGroupsWoken.contains(entry)) continue;
        const auto& parks = mb.overallHashMemory.rejectedMapIntegration;
        for (int32_t p = 1; p <= parks.count(); ++p) {
            ScratchScope parkFrame(strings);
            const int64_t parkKey = parks.keyAt(p);
            StrSpan keyView;
            StrSpan parkScopeView;
            decodeTemplateKeyView(parkKey, mb.templateInterner, mb.nameMap, keyView, parkScopeView);
            const NameId parkScope = mb.nameMap.lookup(parkScopeView);
            if (parkScope != scope && !mb.nameMap.isStrictAncestor(scope, parkScope)) continue;
            const ScratchString key = copySpanToScratch(strings, keyView);
            const ScratchString parkScopeName = copySpanToScratch(strings, parkScopeView);
            ScratchScope visitGenFrame(gen);
            const auto records = snapshotRejectedRun(parks, parkKey, gen);
            ReplayVisit visit{StrSpan(key), StrSpan(parkScopeName), true};
            visit.route3Arena = &gen;
            for (int32_t r = 0; r < records.count; ++r) {
                const StrSpan source = mb.valueInterner.decodeView(records.views[r].sourceExpressionId());
                if (!MarkedPremiseGroups::coversGroup(definitions, source, StrSpan(key), group, strings)) continue;
                queueParkedExistence(mb, StrSpan(key), records.views[r], StrSpan(parkScopeName),
                    StrSpan(parkScopeName), true, visit);
            }
        }
        mb.lbMemory.markedPremiseGroupsWoken.mint(entry);
    }
}

/// @brief Build the instances of the OR heads the staged events name
///        (D-597).
///
/// @details
/// The staged rows move to a scratch list first, so that the events a
/// premise arrival re-stages from `Memory::deferredOrWaiting` join the same
/// pass. A row neither known, nor an active goal (directly at its scope or
/// in an active non-closed, non-hypothetical, non-restricted descendant of an
/// open goal), nor a variable-copy request
/// (`Memory::equalityIntroductionRequests`) ends its event. Waiting rows
/// whose missing premise becomes known at the wait's scope or a descendant
/// re-stage directly or at the active descendant scope without dropping an
/// ancestor wait needed by sibling branches
/// (`D-977`), excluding closed, ignored,
/// frozen, hypothetical, and restricted (`ScopeSyntax::atOrBelowRestrictedScope`)
/// scopes. A known row that matches a registered OR head's refutation
/// template or an equality introduction's negation template, a goal that
/// matches a goal template, or a request that matches an equality
/// introduction's goal template (D-815) builds that instance into @p output,
/// in rule-text then template order; an instance whose premise is not known
/// on the row's chain waits under that premise's text.
///
/// @param mb     The owning block.
/// @param output The running call's internal-mail output channel.
/// @return Nothing; writes @p output and the waiting index.
/// @invariant Heap-free (the slot's scratch arenas); the pending list is
///            empty on return. Deterministic wake ordering (`I-84`).
/// @see StatementArrivals::stageDeferredOrEvent, buildDemandedInstance.
void RejectedSourceReplay::drainDeferredOrEvents(Memory& mb, ColdMail& output) {
    if (mb.pendingDeferredOrEvents.size() == 0) return;
    RT_SCOPE_HERE("SP_DEFERRED_OR_DRAIN");
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena);
    const int32_t ruleN = registry.count();
    int32_t* order = allocScratchArray<int32_t>(arena, ruleN);
    int32_t orN = 0;
    registry.forEachOrHeadRuleIndex([&](int32_t idx) {
        if (mb.lbStateInterner.lookup(registry.at(idx).textSpan()) != 0) {
            assert(orN < ruleN && "drainDeferredOrEvents: held OR-head index within snapshot");
            order[orN++] = idx;
        }
    }, ruleN);
    if (!mb.equalityIntroductionLevels.empty()) {
        registry.forEachEqualityIntroductionRuleIndex([&](int32_t idx) {
            if (mb.lbStateInterner.lookup(registry.at(idx).textSpan()) != 0) {
                assert(orN < ruleN && "drainDeferredOrEvents: held equality introduction index within snapshot");
                order[orN++] = idx;
            }
        }, ruleN);
    }
    if (registry.hasNegatedContrapositives() && !mb.heldNegatedContrapositiveRules.empty()) {
        const int32_t heldN = mb.heldNegatedContrapositiveRules.count();
        for (int32_t h = 1; h <= heldN; ++h) {
            const int32_t idx = mb.heldNegatedContrapositiveRules.decodeKey(h);
            if (idx < 0 || idx >= ruleN) continue;
            if (registry.at(idx).kind != DemandBuiltKind::NegatedContrapositive) continue;
            assert(orN < ruleN
                && "drainDeferredOrEvents: held negated contrapositive index within snapshot");
            order[orN++] = idx;
        }
    }
    if (orN == 0 && mb.deferredOrWaiting.empty()) {
        mb.pendingDeferredOrEvents.clear();
        return;
    }
    if (orN > 1) {
        std::sort(order, order + orN, [&](int32_t left, int32_t right) {
            return compareSpans(registry.at(left).textSpan(), registry.at(right).textSpan()) < 0;
        });
    }
    DirtyState dirty = DirtyState::Clean;
    struct TriggerPosting { int32_t m; int32_t t; int32_t next; };
    struct TriggerBucket { int32_t head; int32_t tail; };
    ColdHashSet<BytesKeyStore> triggerCores(&arena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> triggerBucketKeys(&arena, &dirty);
    PagedVector<TriggerBucket> triggerBuckets(&arena, &dirty);
    PagedVector<TriggerPosting> triggerPostings(&arena, &dirty);
    for (int32_t m = 0; m < orN; ++m) {
        const DemandBuiltRule& rule = registry.at(order[m]);
        for (int32_t t = 0; t < rule.triggerCount; ++t) {
            if (rule.triggerKinds[t] == DemandBuiltTrigger::CaseDemand) continue;
            bool trigNeg = false;
            StrSpan trigBody;
            StrSpan trigCore;
            const bool parsedTrigger = parseFlatAtomHeader(rule.triggerSpan(t), trigNeg, trigBody, trigCore);
            assert(parsedTrigger && "drainDeferredOrEvents: deferred trigger template must be a flat atom");
            (void)parsedTrigger;
            const int32_t coreId = triggerCores.mint(trigCore);
            const int32_t bucketId = triggerBucketKeys.mint(packInt32Pair(coreId, trigNeg ? 1 : 0)) - 1;
            if (bucketId == triggerBuckets.size()) triggerBuckets.push_back(TriggerBucket{ -1, -1 });
            assert(bucketId < triggerBuckets.size() && "drainDeferredOrEvents: trigger bucket ids are dense");
            TriggerBucket bucket = triggerBuckets[bucketId];
            appendPagedChainNode(triggerPostings, bucket.head, bucket.tail, TriggerPosting{ m, t, -1 });
            triggerBuckets.setAt(bucketId, bucket);
        }
    }

    PagedVector<int64_t> keys(&arena, &dirty);
    ColdHashMap<PodKeyStore<int64_t>, int32_t> lastQueuedIndex(&arena, &dirty);
    const auto enqueueDeferredKey = [&](int64_t deferredKey) {
        upsertInt64ToInt32(lastQueuedIndex, deferredKey, keys.size());
        keys.push_back(deferredKey);
    };
    const int32_t initialN = mb.pendingDeferredOrEvents.size();
    for (int32_t q = 0; q < initialN; ++q) enqueueDeferredKey(mb.pendingDeferredOrEvents[q]);
    mb.pendingDeferredOrEvents.clear();

    ColdHashSet<PodKeyStore<int64_t>> matchedKeys(&arena, &dirty);
    ColdHashMap<PodKeyStore<int64_t>, int32_t> lastWakeEpoch(&arena, &dirty);
    DeferredOrWaitOverlay overlay(arena);
    PagedVector<int64_t> kept(&arena, &dirty);
    PagedVector<int64_t> woken(&arena, &dirty);

    for (int32_t i = 0; i < keys.size(); ++i) {
        const int64_t key = keys[i];
        const StatementKey decodedKey = Codec<StatementKey>::decode(key);
        const NameId original = decodedKey.orig;
        const NameId validity = decodedKey.validity;
        const int32_t origInt = static_cast<int32_t>(original);
        const bool alreadyMatched = matchedKeys.lookup(key) != 0;
        if (alreadyMatched) {
            const int32_t* wokeAt = lastWakeEpoch.find(key);
            if (wokeAt == nullptr || overlay.waitEpochFor(origInt) <= *wokeAt) continue;
        }
        DeferredOrEventState eventState;
        if (alreadyMatched) {
            eventState.known = true;
        } else {
            eventState = classifyDeferredOrEvent(mb, key, original, validity);
            if (!eventState.any()) continue;
        }
        // Phase A: the events that waited for this row as their missing premise.
        if (eventState.known) {
            upsertInt64ToInt32(lastWakeEpoch, key, overlay.waitEpochFor(origInt));
            if (overlay.hasWaits(mb, origInt)) {
                kept.resetKeepingPages();
                woken.resetKeepingPages();
                bool anyRemoved = false;
                overlay.visitWaits(mb, origInt, [&](int64_t wKey) {
                    const StatementKey decodedWait = Codec<StatementKey>::decode(wKey);
                    const NameId wOrig = decodedWait.orig;
                    const NameId wVal = decodedWait.validity;
                    const DeferredOrEventState waitState = classifyDeferredOrEvent(mb, wKey, wOrig, wVal);
                    if (!waitState.any()) {
                        anyRemoved = true;
                        return;
                    }
                    if (validity == wVal || mb.nameMap.isStrictAncestor(validity, wVal)) {
                        woken.push_back(wKey);
                        anyRemoved = true;
                    } else if (mb.nameMap.isStrictAncestor(wVal, validity)) {
                        kept.push_back(wKey);
                        if (!scopeClosedOrIgnoredOrHypo(mb, validity)) {
                            if (waitState.goal) {
                                woken.push_back(packStatementKey(wOrig, validity));
                            } else if (waitState.contraRequested
                                || (waitState.known && hasHeldNegatedContrapositiveTrigger(
                                    mb, mb.nameMap.decodeView(wOrig), DemandBuiltTrigger::Refutation))) {
                                const StrSpan wOrigView = mb.nameMap.decodeView(wOrig);
                                const bool negatedAlreadyKnown = wOrigView.len > 0 && wOrigView.ptr[0] == '!'
                                    && gl::StatementKnowledge::ancestorKnown(mb, wOrig, validity, /*includeSelf=*/true);
                                if (!negatedAlreadyKnown) {
                                    const int64_t descKey = packStatementKey(wOrig, validity);
                                    if (mb.negatedContrapositiveRequests.lookup(descKey) == 0) {
                                        mb.negatedContrapositiveRequests.mint(descKey);
                                    }
                                    woken.push_back(descKey);
                                }
                            }
                        }
                    } else {
                        kept.push_back(wKey);
                    }
                });
                if (anyRemoved) overlay.replaceWaits(mb, origInt, kept);
                if (!woken.empty()) {
                    ScratchScope wakeSortScope(arena);
                    const int32_t wokenN = woken.size();
                    int64_t* sortedWoken = allocScratchArray<int64_t>(arena, wokenN);
                    for (int32_t j = 0; j < wokenN; ++j) sortedWoken[j] = woken[j];
                    if (wokenN > 1) {
                        std::sort(sortedWoken, sortedWoken + wokenN, [&](int64_t a, int64_t b) {
                            const StatementKey leftKey = Codec<StatementKey>::decode(a);
                            const StatementKey rightKey = Codec<StatementKey>::decode(b);
                            if (leftKey.orig != rightKey.orig) {
                                const int c = compareSpans(mb.nameMap.decodeView(leftKey.orig),
                                                           mb.nameMap.decodeView(rightKey.orig));
                                if (c != 0) return c < 0;
                            }
                            return compareSpans(mb.nameMap.decodeView(leftKey.validity),
                                                mb.nameMap.decodeView(rightKey.validity)) < 0;
                        });
                    }
                    for (int32_t j = 0; j < wokenN; ++j) {
                        if (j > 0 && sortedWoken[j] == sortedWoken[j - 1]) continue;
                        const int64_t wKey = sortedWoken[j];
                        const int32_t* lastQ = lastQueuedIndex.find(wKey);
                        if (lastQ == nullptr || *lastQ <= i) enqueueDeferredKey(wKey);
                    }
                }
            }
        }
        if (alreadyMatched) continue;
        // Phase B: match held rules whose trigger (core, negated) matches this row.
        matchedKeys.mint(key);
        if (orN == 0) continue;
        ScratchScope textFrame(strings);
        // Copies before the build mints (I-3).
        const ScratchString text = copyDecodedNameToScratch(mb.nameMap, original, strings);
        bool textNeg = false;
        StrSpan textBody;
        StrSpan textCore;
        if (!parseFlatAtomHeader(StrSpan(text), textNeg, textBody, textCore)) continue;
        const int32_t coreId = triggerCores.lookup(textCore);
        if (coreId == 0) continue;
        const int32_t bucketSlot = triggerBucketKeys.lookup(packInt32Pair(coreId, textNeg ? 1 : 0));
        if (bucketSlot == 0) continue;
        const ScratchString scope = copyDecodedNameToScratch(mb.nameMap, validity, strings);
        const int32_t validityAncN = mb.nameMap.ancLen(validity);
        for (int32_t p = triggerBuckets[bucketSlot - 1].head; p != -1; p = triggerPostings[p].next) {
            const int32_t m = triggerPostings[p].m;
            const int32_t t = triggerPostings[p].t;
            const DemandBuiltRule& rule = registry.at(order[m]);
            const DemandBuiltTrigger trigger = rule.triggerKinds[t];
            const bool event =
                (trigger == DemandBuiltTrigger::Refutation
                    && (eventState.known
                        || (eventState.contraRequested && rule.kind == DemandBuiltKind::NegatedContrapositive)))
                || (trigger == DemandBuiltTrigger::Negation && eventState.known)
                || (trigger == DemandBuiltTrigger::Goal
                    && (eventState.goal
                        || (eventState.requested && rule.kind == DemandBuiltKind::EqualityIntroduction)
                        || (eventState.contraRequested && rule.kind == DemandBuiltKind::NegatedContrapositive)));
            if (!event) continue;
            StrSpan values[kDemandBuiltBoundCap];
            if (!matchDemandBuiltTemplate(rule, t, StrSpan(text), values)) continue;
            if (trigger == DemandBuiltTrigger::Refutation
                && rule.kind == DemandBuiltKind::OrHead
                && !orRefutationLeavesAtMostOneDisjunct(mb, validity, validityAncN, rule, values, definitions)) {
                registerOrRefutationWaits(mb, key, validity, validityAncN, rule, values, definitions, overlay);
                continue;
            }
            int32_t missingPremise = -1;
            const DemandBuildResult result =
                buildDemandedInstance(mb, rule, values, StrSpan(scope), output, missingPremise);
            if (result != DemandBuildResult::Untyped) continue;
            if (equalSpans(rule.sliceSpan(rule.premises[missingPremise]), rule.sliceSpan(rule.head))) continue;
            char premiseText[kDemandBuiltTextCap];
            const int32_t premiseLength = instantiateDemandBuiltPart(rule, rule.premises[missingPremise],
                values, premiseText, kDemandBuiltTextCap);
            const StrSpan premiseSpan(premiseText, premiseLength);
            if (rule.kind == DemandBuiltKind::NegatedContrapositive) {
                const StrSpan textSpan(text);
                const bool premEqualsHead = (trigger == DemandBuiltTrigger::Goal)
                    ? equalSpans(premiseSpan, textSpan)
                    : (premiseSpan.len == textSpan.len + 1 && premiseSpan.ptr[0] == '!'
                        && equalSpans(StrSpan(premiseSpan.ptr + 1, premiseSpan.len - 1), textSpan));
                if (premEqualsHead) continue;
            }
            const NameId premiseId = mb.nameMap.encode(premiseSpan);
            overlay.addWait(mb, static_cast<int32_t>(premiseId), key);
            if (rule.kind == DemandBuiltKind::NegatedContrapositive
                && !scopeClosedOrIgnoredOrHypo(mb, validity)
                && hasHeldNegatedContrapositiveTrigger(mb, premiseSpan, DemandBuiltTrigger::Goal)) {
                const int64_t chainKey = packStatementKey(premiseId, validity);
                if (mb.negatedContrapositiveRequests.lookup(chainKey) == 0) {
                    mb.negatedContrapositiveRequests.mint(chainKey);
                    const int32_t* lastQ = lastQueuedIndex.find(chainKey);
                    if (lastQ == nullptr || *lastQ <= i) enqueueDeferredKey(chainKey);
                }
            }
        }
    }
    overlay.flushTo(mb);
}

/// @brief Stage every known row, goal, request, or active OR leaf that is an
///        event of a newly held OR-headed demand-built rule, equality
///        introduction, or local negated contrapositive (D-597, D-815,
///        D-1164).
///
/// @details
/// For `OrHead` and `EqualityIntroduction`, stages matching known rows, goals,
/// and (for equality introductions) variable-copy requests. For
/// `NegatedContrapositive`, resolves each existing known positive complement,
/// matching goal, existing request, and active OR source's positive leaves (and
/// positive flat conjuncts of `and` leaves) against @p ruleScope so events at
/// ancestors of @p ruleScope stage at @p ruleScope and events at/below
/// @p ruleScope stage at their own scope. An operator-totality or
/// defined-witness rule stages nothing.
///
/// @param mb        The owning block.
/// @param ruleText  The rule text just recorded as held.
/// @param ruleScope The scope the rule was just held at.
/// @return Nothing; appends to `Memory::pendingDeferredOrEvents` (and, for a
///         negated contrapositive, `Memory::negatedContrapositiveRequests`).
/// @invariant The rule is registered (asserted).
/// @see CompactRuleProcessor::installExpandedImplication.
void RejectedSourceReplay::stageExistingDeferredOrEvents(Memory& mb, StrSpan ruleText, StrSpan ruleScope) {
    const DemandBuiltRule* rule = DemandBuiltRuleRegistry::instance().find(ruleText);
    assert(rule != nullptr && "stageExistingDeferredOrEvents: the deferred rule is registered");
    if (rule->kind == DemandBuiltKind::NegatedContrapositive) {
        const NameId ruleScopeId = mb.nameMap.lookup(ruleScope);
        if (ruleScopeId == 0) return;
        const auto matchesTrigger = [&](StrSpan text, DemandBuiltTrigger kind) -> bool {
            for (int32_t t = 0; t < rule->triggerCount; ++t) {
                if (rule->triggerKinds[t] != kind) continue;
                StrSpan values[kDemandBuiltBoundCap];
                if (matchDemandBuiltTemplate(*rule, t, text, values)) return true;
            }
            return false;
        };
        const auto resolveTargetScope = [&](NameId eventScope) -> NameId {
            if (eventScope == ruleScopeId || mb.nameMap.isStrictAncestor(ruleScopeId, eventScope))
                return eventScope;
            if (mb.nameMap.isStrictAncestor(eventScope, ruleScopeId))
                return ruleScopeId;
            return 0;
        };
        const auto mintRequestAndStage = [&](NameId orig, NameId targetScope) {
            const int64_t reqKey = packStatementKey(orig, targetScope);
            if (mb.negatedContrapositiveRequests.lookup(reqKey) == 0) {
                mb.negatedContrapositiveRequests.mint(reqKey);
            }
            mb.pendingDeferredOrEvents.push_back(reqKey);
        };
        const auto stageAtResolvedTarget = [&](NameId orig, NameId eventScope, bool mintIfPromoted) {
            const NameId target = resolveTargetScope(eventScope);
            if (target == 0) return;
            if (mintIfPromoted && target != eventScope) mintRequestAndStage(orig, target);
            else mb.pendingDeferredOrEvents.push_back(packStatementKey(orig, target));
        };
        const int32_t knownN = mb.intKnownStatements.count();
        for (int32_t id = 1; id <= knownN; ++id) {
            const StatementKey entry = mb.intKnownStatements.decodeKey(id);
            if (matchesTrigger(mb.nameMap.decodeView(entry.orig), DemandBuiltTrigger::Refutation))
                stageAtResolvedTarget(entry.orig, entry.validity, true);
        }
        const int32_t goalN = mb.intToBeProved.count();
        for (int32_t id = 1; id <= goalN; ++id) {
            const StatementKey entry = mb.intToBeProved.decodeKey(id);
            if (matchesTrigger(mb.nameMap.decodeView(entry.orig), DemandBuiltTrigger::Goal))
                stageAtResolvedTarget(entry.orig, entry.validity, false);
        }
        const int32_t reqN = mb.negatedContrapositiveRequests.count();
        for (int32_t id = 1; id <= reqN; ++id) {
            const StatementKey entry = Codec<StatementKey>::decode(mb.negatedContrapositiveRequests.decodeKey(id));
            const StrSpan text = mb.nameMap.decodeView(entry.orig);
            if (matchesTrigger(text, DemandBuiltTrigger::Refutation)
                || matchesTrigger(text, DemandBuiltTrigger::Goal)) {
                stageAtResolvedTarget(entry.orig, entry.validity, true);
            }
        }
        const int32_t srcN = mb.orImplications.sources.count();
        for (int32_t id = 1; id <= srcN; ++id) {
            const OrImplicationSource src = mb.orImplications.sources.valueAt(id);
            if ((src.flags & OrImplications::Active) == 0) continue;
            const int64_t srcKey = mb.orImplications.sources.keyAt(id);
            const NameId orScope = static_cast<NameId>(uint64_t(srcKey));
            const NameId target = resolveTargetScope(orScope);
            if (target == 0) continue;
            for (int32_t l = 0; l < src.leafCount; ++l) {
                const NameId litId = mb.orImplications.leaves[src.leafStart + l].literalId;
                stageNegatedContrapositiveOrLeaf(mb, definitions, mb.nameMap.decodeView(litId), target, rule);
            }
        }
        return;
    }
    if (rule->kind != DemandBuiltKind::OrHead && rule->kind != DemandBuiltKind::EqualityIntroduction) return;
    const auto stageMatching = [&](int32_t count, auto&& packedKeyAt, bool checkRefute) {
        for (int32_t id = 1; id <= count; ++id) {
            const int64_t packed = packedKeyAt(id);
            const StrSpan text = mb.nameMap.decodeView(Codec<StatementKey>::decode(packed).orig);
            const bool matched = checkRefute
                ? (demandBuiltHasTrigger(*rule, text, DemandBuiltTrigger::Refutation)
                    || demandBuiltHasTrigger(*rule, text, DemandBuiltTrigger::Negation))
                : demandBuiltHasTrigger(*rule, text, DemandBuiltTrigger::Goal);
            if (matched) mb.pendingDeferredOrEvents.push_back(packed);
        }
    };
    const auto packDecoded = [](const auto& map, int32_t id) {
        const StatementKey entry = map.decodeKey(id);
        return packStatementKey(entry.orig, entry.validity);
    };
    stageMatching(mb.intKnownStatements.count(),
        [&](int32_t id) { return packDecoded(mb.intKnownStatements, id); }, true);
    stageMatching(mb.intToBeProved.count(),
        [&](int32_t id) { return packDecoded(mb.intToBeProved, id); }, false);
    if (rule->kind != DemandBuiltKind::EqualityIntroduction) return;
    stageMatching(mb.equalityIntroductionRequests.count(),
        [&](int32_t id) { return mb.equalityIntroductionRequests.decodeKey(id); }, false);
}

/// @brief Match and build all `CaseDemand` trigger templates across the ordered
///        `DemandBuiltRuleRegistry` entries @p order `[0, count)`.
/// @details Scans @p order sequentially and evaluates each `CaseDemand` trigger template on @p text
///          via `matchDemandBuiltTemplate`, forwarding matched variable tuples to
///          `buildDemandedInstance` at @p scope into @p output.
/// @param memoryBlock The owning block.
/// @param order       Sorted registry indices of candidate OR-headed rules.
/// @param count       Number of indices in @p order.
/// @param text        Ground demanded disjunct text (caller-owned copy across mints).
/// @param scope       Demand scope text (caller-owned copy across mints).
/// @param output      Internal-mail channel receiving built instances.
/// @return Nothing.
/// @invariant Heap-free; delegates every matched build to `buildDemandedInstance`.
/// @see buildDemandedOrCaseInstances, buildWaitingInstances.
void RejectedSourceReplay::buildMatchingOrCaseRules(Memory& memoryBlock, const int32_t* order, int32_t count,
    StrSpan text, StrSpan scope, ColdMail& output) {
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    for (int32_t m = 0; m < count; ++m) {
        const DemandBuiltRule& rule = registry.at(order[m]);
        for (int32_t t = 0; t < rule.triggerCount; ++t) {
            if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
            StrSpan values[kDemandBuiltBoundCap];
            if (!matchDemandBuiltTemplate(rule, t, text, values)) continue;
            int32_t missingPremise = -1;
            buildDemandedInstance(memoryBlock, rule, values, scope, output, missingPremise);
        }
    }
}

/// @brief Build the instances of the OR heads a case demand names
///        (D-597).
///
/// @details
/// A case-split demand for a disjunct (`admissionMapOrdis2`, ground
/// disjunct text) opens an OR only when that OR is deposited; a deferred OR
/// must therefore exist where the demand is. Every registered OR head is a
/// typed OR theorem, so its instance is a free disjunction, which is built
/// and opened only when the demand key of @p groundText at @p validityName
/// holds an induction-hypothesis record
/// (`CaseProcessor::inductionHypothesisDemandedAt`, D-727) or a record of a
/// rule concluding an open goal of the block
/// (`CaseProcessor::goalRuleDemandedAt`, D-751, D-1056,
/// D-1224); ordinary non-goal demands
/// build nothing (I-381). Then every registered OR head whose
/// case-demand template matches @p groundText is built for the matched
/// values through `buildDemandedInstance`, in rule-text then template order,
/// into the running absorb's output channel when called inside an absorb
/// (`Memory::replayMailDuringAbsorb`, whose input clear would drop a
/// same-iteration deposit), else into the same-iteration channel. A refused
/// build ends here: the stored demand is offered again once per burst by
/// `buildWaitingInstances`.
///
/// @param mb           The owning block.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free (the slot's scratch arena); copies its inputs before
///            the build mints (I-3).
/// @see revisitRejectedOrdis2, buildWaitingInstances.
void RejectedSourceReplay::buildDemandedOrCaseInstances(Memory& mb, StrSpan groundText, StrSpan validityName) {
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    if (!registry.hasOrTrigger(groundText, DemandBuiltTrigger::CaseDemand)) return;
    ScratchArena& gen = workerGenScratch();
    if (!CaseProcessor::inductionHypothesisDemandedAt(mb, groundText, validityName, gen)
        && !CaseProcessor::goalRuleDemandedAt(mb, groundText, validityName, gen))
        return;
    ScratchScope genFrame(gen);
    const int32_t ruleN = registry.count();
    int32_t orN = 0;
    int32_t* order = collectSortedHeldRuleIndices(mb, gen,
        [&](int32_t idx) -> const DemandBuiltRule& { return registry.at(idx); },
        [&](auto&& push) { registry.forEachOrHeadRuleIndex(push, ruleN); },
        orN);
    if (orN == 0) return;
    ColdMail& output = activeReplayMail(mb);
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    const ScratchString text = copySpanToScratch(strings, groundText);
    const ScratchString scope = copySpanToScratch(strings, validityName);
    buildMatchingOrCaseRules(mb, order, orN, StrSpan(text), StrSpan(scope), output);
}

/// @brief Build the instances of the gated OR rules a case demand names.
///
/// @details
/// D-729. A gated
/// rule fires through its copies only where a fact refutes a disjunct, so a
/// case split on its instance finds no instance. When the demand key of
/// @p groundText at @p validityName holds an induction-hypothesis record
/// (`CaseProcessor::inductionHypothesisDemandedAt`) or a record of a rule
/// that concludes a goal of the block (`CaseProcessor::goalRuleDemandedAt`,
/// D-751, D-1056), every parsed gated rule whose
/// case-demand template matches @p groundText is built: the template binds
/// the variables the disjunct names, the remaining ones take their values
/// from known statements on the demand scope's chain that match a premise
/// (premises in chain order, statements in key order), and each complete
/// binding goes through `buildDemandedInstance`, which checks every premise,
/// writes the instance with the original rule's history and the premises'
/// levels, and refuses a known or untyped instance. Other demands build
/// nothing: their case splits stay suppressed.
///
/// @param mb           The owning block.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free (the slot's scratch arenas); copies its inputs before
///            the builds mint (I-3), and collects every binding before the
///            first build.
/// @see analyzeGatedOrRule, buildDemandedOrCaseInstances, buildWaitingInstances.
void RejectedSourceReplay::buildGatedOrCaseInstances(Memory& mb, StrSpan groundText, StrSpan validityName) {
    const GatedOrCopyRegistry& registry = GatedOrCopyRegistry::instance();
    const int32_t ruleN = registry.ruleCount();
    if (ruleN == 0) return;
    bool shaped = false;
    for (int32_t i = 0; i < ruleN && !shaped; ++i) {
        const DemandBuiltRule& rule = registry.ruleAt(i);
        for (int32_t t = 0; t < rule.triggerCount && !shaped; ++t)
            shaped = demandBuiltSameShape(rule.triggerSpan(t), groundText);
    }
    if (!shaped) return;
    ScratchArena& gen = workerGenScratch();
    if (!CaseProcessor::inductionHypothesisDemandedAt(mb, groundText, validityName, gen)
        && !CaseProcessor::goalRuleDemandedAt(mb, groundText, validityName, gen))
        return;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    ScratchScope genFrame(gen);
    const ScratchString text = copySpanToScratch(strings, groundText);
    const ScratchString scope = copySpanToScratch(strings, validityName);
    int32_t heldN = 0;
    int32_t* order = collectSortedHeldGatedRules(mb, gen, heldN);
    if (heldN == 0) return;
    GatedOrKnownIndex knownIndex(gen, order, heldN);
    buildGatedOrCaseInstancesForHeld(mb, StrSpan(text), StrSpan(scope), order, heldN, knownIndex);
}

/// @brief Emit case instances of held gated-OR rules matched by @p text at @p scope using @p knownIndex.
/// @details Shared interior of `buildGatedOrCaseInstances`, `buildWaitingInstances`, and
///          `IntegrationProcessor::wakeGoalDemandedParkedOrs`: checks chain rule ownership
///          (`expandedImplications`) and pre-bound premises before triggering lazy construction
///          of @p knownIndex, then joins only over the indexed predicate/arity bucket of each
///          unbound premise while pruning dead branches on newly closed premises. Every binding
///          is collected before the first build. Caller must already have verified shape and
///          hypothesis/goal demand eligibility.
/// @param mb             The owning block.
/// @param text           The demanded disjunct, ground text (caller-owned).
/// @param scope          The demand's scope (caller-owned).
/// @param heldGatedRules Indices into `GatedOrCopyRegistry` held by @p mb, sorted by rule text.
/// @param heldGatedN     Count of @p heldGatedRules.
/// @param knownIndex     Lazy per-signature bucket index over `intKnownStatements`.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free (gen & string scratch arenas); `intKnownStatements`
///            is unmodified across all builds in a sweep.
/// @see buildGatedOrCaseInstances, buildWaitingInstances, IntegrationProcessor::wakeGoalDemandedParkedOrs.
void RejectedSourceReplay::buildGatedOrCaseInstancesForHeld(Memory& mb, StrSpan text, StrSpan scope,
    const int32_t* heldGatedRules, int32_t heldGatedN, GatedOrKnownIndex& knownIndex) {
    if (heldGatedN == 0) return;
    const GatedOrCopyRegistry& registry = GatedOrCopyRegistry::instance();
    ScratchArena& gen = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ColdMail& output = activeReplayMail(mb);
    const NameId target = mb.nameMap.lookup(scope);
    assert(target != 0 && "buildGatedOrCaseInstancesForHeld: the demand scope is minted");
    const int32_t chainN = mb.nameMap.ancLen(target);
    const auto onChain = [&](NameId validity) {
        for (int32_t k = 0; k < chainN; ++k)
            if (mb.nameMap.ancAt(target, k) == validity) return true;
        return false;
    };
    const bool joinBatch = parameters.inference_engine == InferenceEngine::join;
    for (int32_t m = 0; m < heldGatedN; ++m) {
        const DemandBuiltRule& rule = registry.ruleAt(heldGatedRules[m]);
        RT_SCOPE_HERE("WAITING_GATED_OR_RULE");
        if (findExpandedRuleOnChain(mb, target, chainN, rule.textSpan()) == 0) continue;
        const int32_t boundN = rule.boundCount;
        assert(boundN <= kDemandBuiltBoundCap);
        uint32_t premiseVarMasks[kDemandBuiltPremiseCap] = {};
        for (int32_t p = 0; p < rule.premiseCount; ++p) {
            StrSpan premise = rule.sliceSpan(rule.premises[p]);
            if (premise.len > 0 && premise.ptr[0] == '!') premise = StrSpan(premise.ptr + 1, premise.len - 1);
            StrSpan pArgs[ExecutionParameters::MAX_ARITY];
            const int32_t pArgN = getArgsSpans(premise, pArgs, ExecutionParameters::MAX_ARITY);
            uint32_t mask = 0;
            for (int32_t j = 0; j < pArgN; ++j) {
                const int32_t b = rule.boundIndex(pArgs[j]);
                if (b >= 0) mask |= (uint32_t{1} << b);
            }
            premiseVarMasks[p] = mask;
        }
        const uint32_t fullMask = boundN == 32 ? 0xffffffffu : ((uint32_t{1} << boundN) - 1u);
        // The bucket a premise's statements are in: its polarity, core and
        // arity, read as the join reads them.
        const auto premiseBucket = [&](int32_t p) {
            bool negated = false;
            StrSpan premiseBody;
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = GatedOrKnownIndex::extractSignedAtomArgs(
                rule.sliceSpan(rule.premises[p]), negated, premiseBody, arguments);
            return knownIndex.findBucket(negated, extractExpressionSpan(premiseBody), argumentN);
        };
        for (int32_t t = 0; t < rule.triggerCount; ++t) {
            if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
            StrSpan values[kDemandBuiltBoundCap];
            bool found[kDemandBuiltBoundCap] = {};
            uint32_t foundMask = 0;
            const auto premiseSatisfied = [&](int32_t p) -> bool {
                char pBuf[kDemandBuiltTextCap];
                const int32_t pLen = instantiateDemandBuiltPart(
                    rule, rule.premises[p], values, pBuf, kDemandBuiltTextCap);
                const StrSpan pSpan(pBuf, pLen);
                if (joinBatch && isReflexiveEquality(pSpan)) return true;
                return shallowestKnownOnChain(mb, target, chainN, pSpan) != 0;
            };
            {
                RT_SCOPE_HERE("WAITING_GATED_OR_TEMPLATE");
                if (!matchDemandBuiltTemplatePartial(rule, t, text, values, found)) continue;
                for (int32_t b = 0; b < boundN; ++b)
                    if (found[b]) foundMask |= (uint32_t{1} << b);
                bool preBoundMissing = false;
                for (int32_t p = 0; p < rule.premiseCount; ++p) {
                    if ((premiseVarMasks[p] & ~foundMask) == 0 && !premiseSatisfied(p)) {
                        preBoundMissing = true;
                        break;
                    }
                }
                if (preBoundMissing) continue;
            }
            if (foundMask == fullMask) {
                RT_SCOPE_HERE("WAITING_GATED_OR_DIRECT");
                int32_t missingPremise = -1;
                buildDemandedInstance(mb, rule, values, scope, output, missingPremise);
                continue;
            }
            knownIndex.ensureBuilt(mb);
            for (int32_t p = 0; p < rule.premiseCount; ++p) {
                if ((premiseVarMasks[p] & ~foundMask) == 0) continue;
                const int32_t bucket = premiseBucket(p);
                if (bucket >= 0) knownIndex.ensurePostings(mb, bucket);
            }
            ScratchScope genFrame(gen);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int32_t> bindings(&gen, &dirty);
            NameId source[kDemandBuiltBoundCap] = {};
            int32_t sourceArgument[kDemandBuiltBoundCap] = {};
            // The join walks the open premises depth first on explicit frames,
            // in the order a recursive walk would take them. Every binding
            // goes into `*joinOut`: per variable the statement that binds it
            // and the argument position, 0 for a template value. With
            // `joinPostings` a premise reads one posting chain of its bucket:
            // a statement whose argument differs from a value the binding
            // fixes at that position (a constant, or a variable the template
            // or an earlier premise bound) cannot match, so the shortest
            // posting chain of a fixed position holds every statement that
            // can, in bucket order. A join restores the open variables when it
            // ends.
            struct JoinFrame {
                int32_t pick;
                bool negated;
                StrSpan arguments[ExecutionParameters::MAX_ARITY];
                int32_t argumentN;
                // The next node of the bucket chain, or with `viaPostings` the
                // next posting node; -1 when the frame is exhausted.
                int32_t cursor;
                bool viaPostings;
                int32_t newly[ExecutionParameters::MAX_ARITY];
                int32_t newlyN;
                uint32_t newlyMask;
            };
            JoinFrame frames[kDemandBuiltBoundCap + 1];
            int32_t sp = -1;
            PagedVector<int32_t>* joinOut = nullptr;

            // Push the frame of the next open premise, or, when no premise is
            // open, record the binding. False when nothing was pushed: a
            // recorded binding, a premise without a bucket, or a fixed
            // position no statement of the bucket holds.
            auto initOrComplete = [&]() -> bool {
                int32_t pick = -1;
                for (int32_t p = 0; p < rule.premiseCount && pick < 0; ++p) {
                    if ((premiseVarMasks[p] & ~foundMask) != 0) pick = p;
                }
                if (pick < 0) {
                    for (int32_t b = 0; b < boundN; ++b) {
                        joinOut->push_back(static_cast<int32_t>(source[b]));
                        joinOut->push_back(sourceArgument[b]);
                    }
                    return false;
                }
                bool negated = false;
                StrSpan premiseBody;
                StrSpan arguments[ExecutionParameters::MAX_ARITY];
                const int32_t argumentN = GatedOrKnownIndex::extractSignedAtomArgs(
                    rule.sliceSpan(rule.premises[pick]), negated, premiseBody, arguments);
                const StrSpan core = extractExpressionSpan(premiseBody);
                const int32_t bucket = knownIndex.findBucket(negated, core, argumentN);
                if (bucket < 0) return false;
                int32_t cursor = knownIndex.heads[bucket];
                bool viaPostings = false;
                {
                    int32_t narrowest = -1;
                    for (int32_t j = 0; j < argumentN; ++j) {
                        const int32_t b = rule.boundIndex(arguments[j]);
                        if (b >= 0 && !found[b]) continue;
                        const int32_t list = knownIndex.postingFor(bucket, j,
                            b < 0 ? demandBuiltArgumentCore(arguments[j]) : values[b]);
                        if (list < 0) return false;
                        if (narrowest < 0 || knownIndex.postings[list].count < knownIndex.postings[narrowest].count)
                            narrowest = list;
                    }
                    if (narrowest >= 0) {
                        cursor = knownIndex.postings[narrowest].head;
                        viaPostings = true;
                    }
                }
                ++sp;
                assert(sp <= kDemandBuiltBoundCap && "buildGatedOrCaseInstancesForHeld: join frame exceeds cap");
                JoinFrame& nf = frames[sp];
                nf.pick = pick;
                nf.negated = negated;
                for (int32_t a = 0; a < argumentN; ++a) nf.arguments[a] = arguments[a];
                nf.argumentN = argumentN;
                nf.cursor = cursor;
                nf.viaPostings = viaPostings;
                nf.newlyN = 0;
                nf.newlyMask = 0;
                return true;
            };

            const auto unwindJoinFrame = [&](JoinFrame& frame) {
                foundMask &= ~frame.newlyMask;
                for (int32_t k = 0; k < frame.newlyN; ++k) {
                    found[frame.newly[k]] = false;
                    source[frame.newly[k]] = 0;
                }
                frame.newlyN = 0;
                frame.newlyMask = 0;
            };
            const auto runJoin = [&](PagedVector<int32_t>& out) {
                assert(sp == -1 && "buildGatedOrCaseInstancesForHeld: a join starts with no frame");
                joinOut = &out;
                if (!initOrComplete()) return;
                while (sp >= 0) {
                    JoinFrame& f = frames[sp];
                    bool descended = false;
                    while (f.cursor != -1) {
                        int32_t curNi;
                        if (f.viaPostings) {
                            curNi = knownIndex.postingNodes[f.cursor].node;
                            f.cursor = knownIndex.postingNodes[f.cursor].next;
                        } else {
                            curNi = f.cursor;
                            f.cursor = knownIndex.nodes[curNi].next;
                        }
                        const StatementKey key = knownIndex.nodes[curNi].key;
                        if (!onChain(key.validity)) continue;
                        bool statementNegated = false;
                        StrSpan statementBody;
                        StrSpan statementArguments[ExecutionParameters::MAX_ARITY];
                        const int32_t sArgN = GatedOrKnownIndex::extractSignedAtomArgs(
                            mb.nameMap.decodeView(key.orig), statementNegated, statementBody, statementArguments);
                        assert(statementNegated == f.negated && "GatedOrKnownIndex: bucket polarity invariant");
                        assert(sArgN == f.argumentN && "GatedOrKnownIndex: bucket arity invariant");
                        (void)sArgN;
                        f.newlyN = 0;
                        f.newlyMask = 0;
                        bool matches = true;
                        for (int32_t j = 0; j < f.argumentN && matches; ++j) {
                            const int32_t b = rule.boundIndex(f.arguments[j]);
                            if (b < 0) {
                                matches = equalSpans(demandBuiltArgumentCore(f.arguments[j]), statementArguments[j]);
                            } else if (found[b]) {
                                matches = equalSpans(values[b], statementArguments[j]);
                            } else {
                                values[b] = statementArguments[j];
                                found[b] = true;
                                source[b] = key.orig;
                                sourceArgument[b] = j;
                                f.newly[f.newlyN++] = b;
                                f.newlyMask |= (uint32_t{1} << b);
                            }
                        }
                        foundMask |= f.newlyMask;
                        bool branchOk = matches;
                        if (branchOk && f.newlyMask != 0) {
                            for (int32_t q = 0; q < rule.premiseCount; ++q) {
                                if (q != f.pick && (premiseVarMasks[q] & f.newlyMask) != 0
                                    && (premiseVarMasks[q] & ~foundMask) == 0 && !premiseSatisfied(q)) {
                                    branchOk = false;
                                    break;
                                }
                            }
                        }
                        if (branchOk && initOrComplete()) {
                            descended = true;
                            break;
                        }
                        unwindJoinFrame(f);
                    }
                    if (!descended) {
                        --sp;
                        if (sp >= 0) unwindJoinFrame(frames[sp]);
                    }
                }
                joinOut = nullptr;
            };
            {
                RT_SCOPE_HERE("WAITING_GATED_OR_JOIN");
                runJoin(bindings);
            }
            RT_SCOPE_HERE("WAITING_GATED_OR_BINDINGS");
            // The template's and the slots' values alias `text` and the
            // registry: stable across the builds' mints.
            StrSpan matched[kDemandBuiltBoundCap];
            for (int32_t b = 0; b < boundN; ++b) matched[b] = values[b];
            const int32_t bindingN = bindings.size() / (2 * boundN);
            for (int32_t i = 0; i < bindingN; ++i) {
                ScratchScope buildFrame(strings);
                StrSpan instance[kDemandBuiltBoundCap];
                ScratchString copies[kDemandBuiltBoundCap];
                for (int32_t b = 0; b < boundN; ++b) {
                    const NameId from = static_cast<NameId>(bindings[(i * boundN + b) * 2]);
                    if (from == 0) {
                        instance[b] = matched[b];
                        continue;
                    }
                    StrSpan fromArguments[ExecutionParameters::MAX_ARITY];
                    getArgsSpans(mb.nameMap.decodeView(from), fromArguments, ExecutionParameters::MAX_ARITY);
                    // A statement read back after earlier builds minted; its
                    // polarity prefix does not move the arguments' order.
                    const StrSpan value = fromArguments[bindings[(i * boundN + b) * 2 + 1]];
                    copies[b] = copySpanToScratch(strings, value);
                    instance[b] = StrSpan(copies[b]);
                }
                int32_t missingPremise = -1;
                buildDemandedInstance(mb, rule, instance, scope, output, missingPremise);
            }
        }
    }
}

/// @brief Replay all `rejectedMap` (`!Integration`) or `rejectedMapIntegration`
///        (`Integration`) cohorts matching `visit.key` at @p parkValidity into
///        `visit.target`.
/// @details Resolves canonical template matches via `matchingCanonicalTemplates`
///          using the corresponding rejected map and canonical use index, snapshots
///          each matching run onto @p arena, and forwards every record to
///          `queueParkedExistence` with the caller's shared `ReplayVisit`.
/// @tparam Integration  True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param mb            Owning memory block.
/// @param arena         Scratch arena hosting temporary match vectors and snapshots.
/// @param parkValidity  Scope at which parked cohorts are stored.
/// @param visit         Shared per-visit replay state whose `key` and `target`
///                      name the demand key and target validity scope.
/// @return Nothing.
/// @invariant Never mutates the underlying rejected map (I-37); probes never mint (I-89).
/// @see revisitRejectedImpl, releaseAncestorRejectedImpl, queueParkedExistence.
template <bool Integration>
void RejectedSourceReplay::replayParkedScopes(Memory& mb, ScratchArena& arena, StrSpan parkValidity, ReplayVisit& visit) {
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> matches(&arena, &dirty);
    const NameId parkScope = mb.nameMap.lookup(parkValidity);
    const NameId targetScope = mb.nameMap.lookup(visit.target);
    const auto& map = selectRejectedMap<Integration>(mb);
    auto& index = Integration ? mb.lbMemory.canonicalUses.integrationParkMatches : mb.lbMemory.canonicalUses.algebraParkMatches;
    canonicalTemplates.matchingCanonicalTemplates(mb, map, index, visit.key, parkScope, targetScope, matches, arena);
    for (int32_t k = 0; k < matches.size(); ++k) {
        const auto records = snapshotRejectedRun(map, matches[k], arena);
        for (int32_t r = 0; r < records.count; ++r)
            queueParkedExistence(mb, visit.key, records.views[r], parkValidity, visit.target, Integration, visit);
    }
}

/// @brief Shared implementation of `revisitRejected2` (`Integration == false`) and
///        `revisitRejectedIntegration2` (`Integration == true`).
/// @details Defers during canonical maintenance (`queueCanonicalWake`), copies
///          @p key and @p validityName onto string scratch, initializes `ReplayVisit`
///          (wiring `route3Arena` when `Integration`), filters via
///          `hasPotentialParkedDemand` unless @p demandKnown, offers demand-built
///          instances, replays exact-scope parks, and releases compatible
///          ancestor parks via `releaseAncestorRejectedImpl<Integration>`. An
///          algebra key whose visible demand is only goal back tracking values
///          (`demandOnlyGoalBacktrack`) gets none of the three: its one replay
///          is the one `GoalBacktrack::fileAdmission` made.
/// @tparam Integration  True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param key           Bare marker-form admission template key.
/// @param mb            Owning memory block.
/// @param validityName  Target validity scope spelling.
/// @param demandKnown   True when caller already verified an admitting demand at @p validityName.
/// @return Nothing.
/// @invariant Probes never mint (I-89); consumes no admission entry.
/// @see revisitRejected2, revisitRejectedIntegration2, releaseAncestorRejectedImpl.
template <bool Integration>
void RejectedSourceReplay::revisitRejectedImpl(StrSpan key, Memory& mb, StrSpan validityName, bool demandKnown) {
    if (queueCanonicalWake(mb, key, validityName, Integration ? 2 : 1)) return;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), stringFrame(strings);
    const ScratchString ownedKey = copySpanToScratch(strings, key);
    const ScratchString ownedValidity = copySpanToScratch(strings, validityName);
    key = StrSpan(ownedKey); validityName = StrSpan(ownedValidity);
    ReplayVisit visit{key, validityName, Integration};
    if constexpr (Integration) visit.route3Arena = &arena;
    if (!demandKnown && !hasPotentialParkedDemand(mb, key, validityName, Integration, Integration ? &visit : nullptr))
        return;
    // A key whose visible demand only goal back tracking filed has had its one
    // replay (`replayFirstParkedSource`): no construction, no other park
    // replayed, no ancestor park released.
    if constexpr (!Integration) {
        if (demandOnlyGoalBacktrack(mb, key, validityName)) return;
    }
    buildDemandedInstances(mb, key, validityName);
    if (selectRejectedMap<Integration>(mb).empty()) return;
    replayParkedScopes<Integration>(mb, arena, validityName, visit);
    releaseAncestorRejectedImpl<Integration>(key, mb, validityName, &visit);
}

/// @brief Shared ancestor-scope cohort release for algebra (`Integration == false`)
///        and integration (`Integration == true`) wakes.
/// @details Exits early if the selected rejected map is empty, copies @p key and
///          @p validityName onto string scratch, initializes or reuses `ReplayVisit`
///          (wiring `route3Arena` when `Integration`), and walks owned strict-ancestor
///          scopes from `ScopeSyntax::copyStrictAncestorSpans`, forwarding each to
///          `replayParkedScopes<Integration>`.
/// @tparam Integration  True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param key           Bare marker-form admission template key.
/// @param mb            Owning memory block.
/// @param validityName  Demanding target validity scope spelling.
/// @param sharedVisit   Optional caller `ReplayVisit` shared across exact and ancestor probes.
/// @return Nothing.
/// @invariant Never mutates `rejectedMap` or `rejectedMapIntegration` (I-37);
///            when `sharedVisit != nullptr && sharedVisit->route3Arena == &arena`
///            (caller owns the scratch frame), lazy `route3ExtraMatches`
///            allocations stay valid on return for `sharedVisit`.
/// @see revisitRejectedImpl, replayParkedScopes.
template <bool Integration>
void RejectedSourceReplay::releaseAncestorRejectedImpl(StrSpan key, Memory& mb, StrSpan validityName,
    ReplayVisit* sharedVisit) {
    if (selectRejectedMap<Integration>(mb).empty()) return;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    const bool ownArenaFrame = sharedVisit == nullptr || sharedVisit->route3Arena != &arena;
    const ArenaOffset arenaMark = arena.cursor();
    ScratchScope stringFrame(strings);
    const ScratchString ownedKey = copySpanToScratch(strings, key);
    const ScratchString ownedValidity = copySpanToScratch(strings, validityName);
    key = StrSpan(ownedKey); validityName = StrSpan(ownedValidity);
    ReplayVisit localVisit{key, validityName, Integration};
    if constexpr (Integration) localVisit.route3Arena = &arena;
    ReplayVisit& visit = sharedVisit != nullptr ? *sharedVisit : localVisit;
    StrSpan scopes[ExecutionParameters::MAX_SCOPE_DEPTH];
    const int32_t count = gl::ScopeSyntax::copyStrictAncestorSpans(mb, validityName, scopes, strings);
    for (int32_t i = 0; i < count; ++i)
        replayParkedScopes<Integration>(mb, arena, scopes[i], visit);
    if (ownArenaFrame) arena.popTo(arenaMark);
}

/// @brief Wake the `rejectedMap` cohorts an admission key gain can
        ///        satisfy — the exact-scope cohort (erased, revived at the
        ///        key's scope) and every cohort parked at a strict ANCESTOR
        ///        scope (kept, released into the key's scope).
        ///
        /// @details
        /// Two paths on one key gain, both gated by the same two revival
        /// budgets (secondary-variable count and iteration depth of
        /// `markedExpr`):
        /// 1. **Exact scope.** The cohort parked under
        ///    `(markedExpr, validityName)` is snapshotted, erased, and every
        ///    record mailed on `sameIterationInternalMail` at `validityName`
        ///    through the `equality1` self-source revival door — unchanged.
        /// 2. **Ancestor scopes.** @ref releaseAncestorRejectedImpl (`Integration == false`) — a park at
        ///    a strict ancestor of `validityName` holds a product that is
        ///    valid at `validityName` too; the demand lives only here, so the
        ///    product is released INTO `validityName` and the ancestor's park
        ///    is left in place for the next scope that asks
        ///    (`D-341`).
        ///
        /// @param markedExpr   The admission template that gained a key
        ///                     (bare marker form).
        /// @param memoryBlock  The owning LB.
        /// @param validityName The key's validity scope.
        /// @return (void)
        /// @invariant Probes never mint (I-89); the ancestor path is
        ///            mail-only and cannot re-enter.
        /// @see releaseAncestorRejectedImpl, revisitRejectedIntegration2 — the
        ///      integration twin; drainAdmissionKeysAlgebra,
        ///      updateAdmissionMapRecursion, applyEquivalenceClassToAdmissionMap
        ///      and the D-243 park-side probe — the seams.
void RejectedSourceReplay::revisitRejected2(StrSpan markedExpr, Memory& memoryBlock, StrSpan validityName) {
    revisitRejectedImpl<false>(markedExpr, memoryBlock, validityName, false);
}

/// @brief Whether a source is parked under the key that
///        `revisitRejected2(markedExpr, mb, validityName)` reads, so that the
///        wake would hand it the demand
///        (D-1041).
///
/// @details
/// The read side of `revisitRejected2` (`revisitRejectedImpl<false>`)
/// without its effects. It refuses, as the wake's prefilter
/// `hasPotentialParkedDemand` does, a key whose iteration number exceeds
/// `maxIterationNumberVariable`; the prefilter's other part, a demand for the
/// key at the scope or an ancestor, is the entry its caller writes before the
/// wake, so it is not asked. Like the wake it reads nothing more when
/// `rejectedMap` is empty. It then looks the key up in `rejectedMap` exactly
/// as the wake does: through
/// `CanonicalTemplateMatcher::matchingCanonicalTemplates` over
/// `algebraParkMatches`, at the scope itself (owned there, compared there, as
/// `replayParkedScopes`), then at every strict ancestor
/// (`ScopeSyntax::copyStrictAncestorSpans`, owned at the ancestor, compared at
/// the scope, as `releaseAncestorRejectedImpl`). It answers true at the first
/// matched key whose run holds a record. A scope below @p validityName is not
/// read. The per-record checks of the replay (`queueParkedExistence`:
/// budgets, the admission probe, the deduplication of constructions) are not
/// part of the answer, and a wake that canonical maintenance defers
/// (`queueCanonicalWake`) reads the same key later.
///
/// @param markedExpr   The bare marked key (span over a stable buffer).
/// @param mb           The owning block.
/// @param validityName The key's scope, registered in the block's name map.
/// @return True iff a record is parked under the key at the scope or a strict
///         ancestor of it.
/// @invariant Replays, erases and queues nothing and writes no proof state:
///            `rejectedMap`, the admission maps, the mails, the name map and
///            the value interner are unchanged. Like the wake's own match it
///            may extend the derived match index `algebraParkMatches` (and
///            intern the canonical forms it records) when a class at the scope
///            makes the query depend on it. Allocates nothing on the heap.
/// @see revisitRejected2, revisitRejectedImpl, replayParkedScopes,
///      releaseAncestorRejectedImpl, hasPotentialParkedDemand,
///      IntegrationProcessor::markedCompoundPremiseConstruction — the caller.
bool RejectedSourceReplay::sourceParkedUnderKey(StrSpan markedExpr, Memory& mb, StrSpan validityName) {
    if (admissionPolicy.extractMaxIterationNumber(markedExpr) > parameters.maxIterationNumberVariable) return false;
    if (mb.overallHashMemory.rejectedMap.empty()) return false;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), stringFrame(strings);
    // Owned copies, as the wake takes them: the match may intern canonical
    // forms into the template interner.
    const ScratchString ownedKey = copySpanToScratch(strings, markedExpr);
    const ScratchString ownedValidity = copySpanToScratch(strings, validityName);
    const StrSpan key(ownedKey);
    const StrSpan validity(ownedValidity);
    const NameId target = mb.nameMap.lookup(validity);
    assert(target != 0 && "sourceParkedUnderKey: the key's scope is registered");
    StrSpan scopes[ExecutionParameters::MAX_SCOPE_DEPTH + 1];
    const int32_t count = collectScopeAndAncestors(mb, validity, scopes, strings);
    for (int32_t i = 0; i < count; ++i) {
        DirtyState dirty = DirtyState::Clean;
        PagedVector<int64_t> matches(&arena, &dirty);
        canonicalTemplates.matchingCanonicalTemplates(mb, mb.overallHashMemory.rejectedMap,
            mb.lbMemory.canonicalUses.algebraParkMatches, key, mb.nameMap.lookup(scopes[i]), target,
            matches, arena);
        for (int32_t k = 0; k < matches.size(); ++k) {
            const int32_t run = mb.overallHashMemory.rejectedMap.lookup(matches[k]);
            if (run != 0 && mb.overallHashMemory.rejectedMap.runLen(run) > 0) return true;
        }
    }
    return false;
}

/// @brief Whether the algebra demand a key has at a scope consists of goal
///        back tracking values only.
///
/// @details
/// Reads the `admissionMap` runs of @p markedKey at @p validityName and at
/// every strict ancestor scope, the scopes whose demand is visible there. The
/// answer is true when at least one of these runs exists and every value of
/// every one of them carries `kAdmissionGoalBacktrackFlag`: such a key asks
/// to admit the one parked source goal back tracking filed it for and
/// replayed at filing: no demand-built rule is offered it
/// (`revisitRejectedImpl`, `buildWaitingInstances`), and `revisitRejectedImpl`
/// replays no other park and releases no ancestor park for it. One ordinary value at
/// the scope or an ancestor makes the key a demand as before; a key without
/// any run there is answered false, so the other admission routes keep their
/// behaviour.
///
/// @param mb           The owning block.
/// @param markedKey    The algebra demand key in bare marker form.
/// @param validityName The demand's scope.
/// @return True iff a run of @p markedKey exists at @p validityName or a
///         strict ancestor and all values of all those runs carry the flag.
/// @invariant Mints nothing; heap-free (the ancestor spans and peeked records
///            ride this slot's scratch arenas, released on return).
/// @see admissionKeyOnlyGoalBacktrack, GoalBacktrack::fileAdmission.
bool RejectedSourceReplay::demandOnlyGoalBacktrack(Memory& mb, StrSpan markedKey, StrSpan validityName) {
    const auto& map = mb.overallHashMemory.admissionMap;
    if (map.empty()) return false;
    ScratchArena& strings = workerStringScratch();
    ScratchArena& gen = workerGenScratch();
    ScratchScope stringFrame(strings);
    StrSpan scopes[ExecutionParameters::MAX_SCOPE_DEPTH + 1];
    const int32_t scopeN = collectScopeAndAncestors(mb, validityName, scopes, strings);
    bool goalBacktrackRun = false;
    for (int32_t s = 0; s < scopeN; ++s) {
        int64_t pk = 0;
        if (!lookupTemplateKey(mb.templateInterner, mb.nameMap, markedKey, scopes[s], pk)) continue;
        const int32_t id = map.lookup(pk);
        if (id == 0 || map.runLen(id) == 0) continue;
        if (!admissionKeyOnlyGoalBacktrack(map, pk, gen)) return false;
        goalBacktrackRun = true;
    }
    return goalBacktrackRun;
}

/// @brief Replay the first source parked under exactly a key at a scope,
///        and nothing else.
///
/// @details
/// The admission goal back tracking files (`GoalBacktrack::fileAdmission`)
/// opens one parked existence: the first record of the `rejectedMap` run
/// stored under exactly (@p markedKey, @p validityName). That record is handed
/// to `queueParkedExistence` at its own scope, exactly as `replayParkedScopes`
/// hands each record of a run; the other records of the run stay parked, no
/// ancestor park is released and no demand-built rule is offered the key.
///
/// @param mb           The owning block (single-threaded seam, outside
///                     canonical maintenance: wakes are not deferred, asserted).
/// @param markedKey    The key the source is parked under (bare marker form).
/// @param validityName The park's scope, which is also the demanding scope.
/// @return Whether the replay queued new work (`queueParkedExistence`).
/// @invariant A run of at least one record is parked under the key at the
///            scope (asserted); never writes `rejectedMap` (I-37).
/// @see queueParkedExistence, replayParkedScopes, GoalBacktrack::fileAdmission.
bool RejectedSourceReplay::replayFirstParkedSource(Memory& mb, StrSpan markedKey, StrSpan validityName) {
    assert(!mb.lbMemory.canonicalUses.deferWakes
        && "replayFirstParkedSource: goal back tracking files its admission outside canonical maintenance");
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), stringFrame(strings);
    const ScratchString ownedKey = copySpanToScratch(strings, markedKey);
    const ScratchString ownedValidity = copySpanToScratch(strings, validityName);
    markedKey = StrSpan(ownedKey);
    validityName = StrSpan(ownedValidity);
    int64_t pk = 0;
    const bool interned = lookupTemplateKey(mb.templateInterner, mb.nameMap, markedKey, validityName, pk);
    assert(interned && "replayFirstParkedSource: a source is parked under the key at the scope");
    (void)interned;
    const auto& parks = mb.overallHashMemory.rejectedMap;
    const RejectedRunSnapshot records = snapshotRejectedRun(parks, pk, arena);
    assert(records.count > 0 && "replayFirstParkedSource: a source is parked under the key at the scope");
    ReplayVisit visit{markedKey, validityName, false};
    return queueParkedExistence(mb, markedKey, records.views[0], validityName, validityName, false, visit);
}

/// @brief Full per-LB registry reset for a PARKED or statement about
        ///        to be re-deposited — the ordis revival's "un-know".
        ///
        /// @details
        /// The local-statement sibling of
        /// @ref resetResentExpressionRegistries: the parked or statement was
        /// consumed flat at its first arrival and is a KNOWN (and local)
        /// statement of the LB, so a plain re-deposit would be dropped by
        /// the Site F ancestor dedup before the or consumption re-runs.
        /// This helper erases the statement's rows from every dedup
        /// registry INCLUDING the local statement vectors (which
        /// `resetResentExpressionRegistries`'s non-local contract excludes):
        /// `intStatementLevelsMap`, `intKnownStatements` (the known bit's
        /// row — the documented, maintainer-approved exception to the
        /// OR-only flag discipline of I-85, precedented by the CE
        /// teardown's full paired reset per I-58),
        /// `intEncodedStatements`, `intLocalEncodedStatements`, and
        /// `intLocalEncodedStatementsDelta`. The
        /// `intLocalEncodedStatementsSet` membership is left in place: the
        /// re-absorbed statement re-registers as local, and the set is a
        /// monotone locality index whose transient over-approximation is
        /// harmless (the row-bearing registries are the gates). History
        /// (`exprOriginMap`) is NOT touched (I-44, Rule 16).
        ///
        /// @param mb           Owning LB.
        /// @param original     The parked or statement's clean text.
        /// @param validityName The cohort parent scope.
        /// @return (void)
        /// @invariant Called only by @ref revisitRejectedOrdis2, immediately
        ///            before the mail re-deposit of the same statement.
        /// @see resetResentExpressionRegistries — the non-local sibling.
void RejectedSourceReplay::resetParkedOrStatementRegistries(Memory& mb,
    StrSpan original,
    StrSpan validityName) {
    // encode (not lookup) — mirrors resetResentExpressionRegistries: the
    // statement and scope are both interned already (the statement was
    // deposited and the cohort parked there), so these are id fetches.
    const NameId origId = mb.nameMap.encode(original);
    const NameId valId = mb.nameMap.encode(validityName);
    mb.intStatementLevelsMap.eraseSet(packStatementKey(origId, valId));
    ++mb.lbMemory.statementLevelsMutEpoch;
    const bool wasKnown =
        mb.intKnownStatements.find(StatementKey{ origId, valId }) != nullptr;
    gl::StatementRegistryOperations::eraseKnownStatementKey(mb, origId, valId);
    watchProcessor.clearNegationWatchFor(mb, origId, valId, wasKnown);
    // Stored rows are canonical-pipeline encodings, so the id pair is the
    // full identity; erase back to front to keep indices valid. The local
    // vectors are included — the parked statement is a LOCAL statement (the
    // non-local resetResentExpressionRegistries contract excludes them).
    const auto eraseByOrigVal = [&](auto& vec) {
        bool erased = false;
        for (int32_t i = vec.size(); i-- > 0; ) {
            if (vec[i].originalId == origId && vec[i].validityId == valId) {
                vec.erase(i);
                erased = true;
            }
        }
        return erased;
    };
    eraseByOrigVal(mb.intEncodedStatements);
    if (eraseByOrigVal(mb.intLocalEncodedStatements))
        mb.lbMemory.localEncodedSetStale = true;
    eraseByOrigVal(mb.intLocalEncodedStatementsDelta);
    // The external staging is a view of the registry for this burst's
    // request generation: a row whose registry entry is gone must leave
    // it too, or request generation keeps a mandatory ingredient that
    // can no longer be a premise.
    eraseByOrigVal(mb.intExternalStatements);
    // The revived statement must re-enter the door as the representative:
    // drop its processed-or row (idempotent — a second park key of the
    // same or finds it already cleared).
    caseLedger.clearProcessedOr(mb, origId, valId);
}

/// @brief Wake the or heads filed in `rejectedMapOrdis2` under one
        ///        ground-text key — the ordis2 pair's rendezvous, fired by
        ///        the demand drain (D-267).
        ///
        /// @details
        /// Wakes cohorts parked in `rejectedMapOrdis2`, pointed at the
        /// index, whose keys are eligible disjuncts' clean GROUND texts —
        /// the demand map's own key language, so the wake is a plain key
        /// rendezvous with no product-template translation. It is called by
        /// the two demand writers, `drainAdmissionKeysOrdis2` and
        /// `fileHypothesisOrDemand` (the induction hypothesis's missing
        /// expression, D-575), and by
        /// `drainCanonicalWakes` for a wake deferred during canonical
        /// maintenance. The algebra key-gain seams keep waking only the old map — different key
        /// language; a cross-probe would double-wake operator-application
        /// disjuncts whose old-map product template IS the disjunct text.
        /// Mechanics mirror the twin: non-minting template probe (a
        /// never-interned text was never filed — a defined miss), the
        /// DEDICATED `ordis2RevisitInProgress` guard, copy-before-erase
        /// snapshot onto gen-scratch, whole-key `eraseBlobIf`, per-record
        /// @ref resetParkedOrStatementRegistries un-know + mail re-deposit
        /// on `sameIterationInternalMail`, or on the running absorb's output
        /// channel (`Memory::replayMailDuringAbsorb`) when the wake comes
        /// from inside an absorb, whose own input clear would drop it (the
        /// `queueParkedExistence` routing); the absorb re-runs the FULL or
        /// consumption, whose route-(c) probe reads the freshly-drained
        /// demand and opens while preserving it for other sources. Entries
        /// under other keys stay; the cohort
        /// bootstrap guard makes stale wakes idempotent. A route-(c) probe
        /// removes a satisfied demand, and scope wipe cleans at discharge.
        /// A parked free disjunction (`DemandBuiltRuleRegistry::isFreeDisjunction`)
        /// opens only for an induction hypothesis demand
        /// (`CaseProcessor::inductionHypothesisDemandedAt`, D-727) or an
        /// open-goal rule demand (`CaseProcessor::goalRuleDemandedAt`,
        /// D-1224); without either, it
        /// stays filed under the key, verbatim, and is not re-deposited; a key
        /// holding only such ORs is left untouched.
        ///
        /// @param groundText   The demand's ground compound premise text
        ///                     (polarity verbatim, I-175).
        /// @param memoryBlock  The owning LB.
        /// @param validityName The demand key's validity scope
        ///                     (exact-validity matching, like the twin).
        /// @return (void)
        /// @invariant Never inserts into `rejectedMapOrdis2`; re-park
        ///            happens only through the re-consumption's own park
        ///            path.
        /// @see revisitRejected2 — the revival discipline;
        ///      drainAdmissionKeysOrdis2, AdmissionMemory::fileHypothesisOrDemand,
        ///      drainCanonicalWakes — the calling seams.
void RejectedSourceReplay::revisitRejectedOrdis2(StrSpan groundText,
    Memory& memoryBlock,
    StrSpan validityName, int64_t selectedKey) {
    if (selectedKey==0 && queueCanonicalWake(memoryBlock,groundText,validityName,8)) return;
    auto& rmo2 = memoryBlock.overallHashMemory.rejectedMapOrdis2;

    auto replaySelectedKey = [&](int64_t revisitPk, StrSpan replayText, StrSpan replayScope) {
        if (rmo2.lookup(revisitPk) == 0) {
            return;
        }

        // Re-entrancy guard (`ordis2RevisitInProgress`, base+67).
        if (memoryBlock.overallHashMemory.ordis2RevisitInProgress.contains(revisitPk)) {
            return;
        }
        memoryBlock.overallHashMemory.ordis2RevisitInProgress.mint(revisitPk);

        // Snapshot the filed cohort as VERBATIM blob copies on the gen scratch
        // arena — copy BEFORE erase (the eraseBlobIf restructures the blob
        // pool). Erasing the whole key
        // first also makes a legitimate re-park by the re-consumption below
        // start from a clean slate; the or's entries under OTHER disjunct keys
        // stay — a stale later wake re-deposits an
        // already-open or, which the cohort bootstrap guard turns into a no-op,
        // and scope wipe clears the rest at discharge.
        ScratchArena& gArena = workerGenScratch();
        ScratchScope snapScope(gArena);
        const RejectedOrdisRunSnapshot snap =
            snapshotRejectedOrdisRun(rmo2, revisitPk, gArena);
        // A parked free disjunction opens only for an induction hypothesis
        // demand (D-727) or an open-goal rule demand
        // (D-1224): without either,
        // route (c) would park it again, so it stays parked and only the other
        // ORs of the key wake.
        const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
        int32_t freeN = 0;
        for (int32_t r = 0; r < snap.count; ++r)
            if (registry.isFreeDisjunction(memoryBlock.valueInterner.decodeView(snap.views[r].orStatementId()), memoryBlock, &definitions))
                ++freeN;
        const bool keepFree = freeN > 0
            && !CaseProcessor::inductionHypothesisDemandedAt(memoryBlock, replayText, replayScope, gArena)
            && !CaseProcessor::goalRuleDemandedAt(memoryBlock, replayText, replayScope, gArena);
        if (keepFree && freeN == snap.count) {
            memoryBlock.overallHashMemory.ordis2RevisitInProgress.erase(revisitPk);
            return;
        }
        rmo2.eraseBlobIf([revisitPk](int64_t k) { return k == revisitPk; });
        // Inside an absorb the same-iteration channel may be the one being
        // drained, and its clear would drop the re-deposit: replay through the
        // absorb's output channel, as queueParkedExistence does.
        ColdMail& replayMail = activeReplayMail(memoryBlock);

        for (int32_t r = 0; r < snap.count; ++r) {
            const RejectedOrdisValueBlobView& v = snap.views[r];
            // decodeView is I-3-safe across the loop: the sinks below mint
            // nameMap + originInterner, never valueInterner, and the walked
            // blob bytes are gen-arena copies.
            const StrSpan parkedStmt =
                memoryBlock.valueInterner.decodeView(v.orStatementId());
            if (keepFree && registry.isFreeDisjunction(parkedStmt, memoryBlock, &definitions)) {
                insertRejectedOrdisBlobSorted(rmo2, revisitPk, v.p, v.len, memoryBlock.valueInterner, gArena);
                continue;
            }
            const int32_t lvN = v.levelCount();
            int lvRun[256];
            assert(lvN <= 256 && "filed ordis2 level run exceeds lvRun");
            for (int32_t j = 0; j < lvN; ++j) lvRun[j] = v.levelAt(j);

            // The un-know (the I-178 exception, same as the old-map wake): the
            // parked statement is a known local statement, so without this
            // reset the Site F ancestor dedup would drop the re-deposit before
            // the or consumption re-runs.
            resetParkedOrStatementRegistries(memoryBlock, parkedStmt,
                                             replayScope);

            // Re-deposit; the absorb re-runs the full or consumption, whose
            // route-(c) probe now reads the freshly-drained demand entry and
            // opens (consuming it). pre == post self-source equality1 mirrors
            // wake on `sameIterationInternalMail`.
            memoryBlock.mutatedThisBurst = true;
            insertInternalStatement(replayMail,
                memoryBlock.nameMap, parkedStmt, replayScope, lvRun, lvN);
            if (parameters.trackHistory) {
                OriginDep dep[1] = { { parkedStmt, replayScope } };
                addInternalMailOrigin(replayMail,
                    memoryBlock.originInterner, parkedStmt, replayScope,
                    OriginTag::equality1, dep, 1, maxOriginsCap());
            }
        }

        memoryBlock.overallHashMemory.ordis2RevisitInProgress.erase(revisitPk);
        // The shared demand stays available for every queued source.
        // A route-(c) probe removes it only after the fact becomes known.
    };

    // Non-minting probe — a never-interned ground text was never filed; a
    // key without a parked run is a defined miss (a demand with no supply
    // waits in admissionMapOrdis2 for a later deposit's route-(c) probe).
    if (selectedKey == 0) {
        ScratchArena& arena = workerGenScratch();
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(arena), textFrame(strings);
        const ScratchString text = copySpanToScratch(strings, groundText);
        const ScratchString scope = copySpanToScratch(strings, validityName);
        if (!rmo2.empty()) {
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matches(&arena, &dirty);
            const NameId scopeId = memoryBlock.nameMap.lookup(validityName);
            assert(scopeId != 0);
            canonicalTemplates.matchingCanonicalTemplates(memoryBlock, memoryBlock.overallHashMemory.rejectedMapOrdis2,
                memoryBlock.lbMemory.canonicalUses.ordis2ParkMatches, StrSpan(text), scopeId, scopeId, matches, arena);
            for (int32_t i = 0; i < matches.size(); ++i)
                replaySelectedKey(matches[i], StrSpan(text), StrSpan(scope));
        }
        // A deferred OR with this disjunct is built where the demand is
        // (D-597).
        buildDemandedOrCaseInstances(memoryBlock, StrSpan(text), StrSpan(scope));
        buildGatedOrCaseInstances(memoryBlock, StrSpan(text), StrSpan(scope));
        return;
    }
    replaySelectedKey(selectedKey, groundText, validityName);
}

/// @brief Revisit integration-parked existences matching @p markedKey at @p validityName.
/// @details Emits newly admitted constituents to `sameIterationInternalMail` without
/// calling `addExprToMemoryBlock` or erasing the admission key, and releases compatible
/// parked cohorts from strict ancestor scopes (`releaseAncestorRejectedImpl<true>`).
/// @param markedKey Marked integration key text.
/// @param memoryBlock Owning memory block.
/// @param validityName Target validity scope spelling.
/// @param demandKnown True when caller already confirmed a demand exists at @p validityName.
/// @return Nothing.
/// @invariant Probes never mint (I-89); consumes no admission entry (I-22).
/// @see revisitRejectedIntegration2, releaseAncestorRejectedImpl, revisitRejected2.
void RejectedSourceReplay::revisitRejectedIntegration2(StrSpan markedKey, Memory& memoryBlock, StrSpan validityName,
    bool demandKnown) {
    revisitRejectedImpl<true>(markedKey, memoryBlock, validityName, demandKnown);
}

/// @brief Wake the parked integration sources a newly filed double-marker
///        key admits (D-492).
///
/// @details
/// The double-marker twin of the revival after a new
/// `admissionMapIntegration` key. Candidates are the
/// `rejectedMapIntegration` parks with the key's predicate whose scope is
/// comparable to @p validityName. A park at that scope or below is revisited
/// at its own scope; a park at a strict ancestor is revisited at the key's
/// scope, which releases it into the key's scope
/// (`releaseAncestorRejectedImpl<true>`). A candidate is revisited only when
/// the route-5 probe (`AdmissionMemory::isAdmittedIntegrationDouble`) admits
/// its marked text at the revisit scope. Revisits run in decoded
/// (template, scope) order, each distinct pair once; the park texts are copied
/// before any probe, since the class-aware match mints templates.
///
/// @param mb           Owning block (single-threaded seam).
/// @param keyTemplate  The new key's template (`u_` form with `marker1` /
///                     `marker2`); only its predicate is read.
/// @param validityName The key's scope.
/// @return (void)
/// @invariant Writes no admission or park record itself; every wake goes
///            through `revisitRejectedIntegration2`.
/// @see AdmissionMemory::updateAdmissionMapIntegrationDouble,
///      revisitRejectedIntegration2.
void RejectedSourceReplay::revisitRejectedIntegrationDouble(Memory& mb, StrSpan keyTemplate, StrSpan validityName) {
    const auto& parks = mb.overallHashMemory.rejectedMapIntegration;
    if (parks.empty()) return;
    wakeIntegrationParksByPredicate(mb, keyTemplate, validityName, false,
        [&](NameId keyScope, StrSpan /*head*/, auto&& addWake) {
            for (int32_t id = 1; id <= parks.count(); ++id) {
                const StatementKey park = Codec<StatementKey>::decode(parks.keyAt(id));
                NameId revisitScope = 0;
                if (park.validity == keyScope || mb.nameMap.isStrictAncestor(keyScope, park.validity))
                    revisitScope = park.validity;
                else if (mb.nameMap.isStrictAncestor(park.validity, keyScope))
                    revisitScope = keyScope;
                else
                    continue;
                addWake(park.orig, revisitScope);
            }
        },
        [&](StrSpan text, StrSpan scope) {
            return admissionMemory.isAdmittedIntegrationDouble(mb, text, scope);
        });
}

/// @brief Wake the integration parks in the OR cases a scope that gained a
///        route-3 demand key serves (D-572).
///
/// @details
/// A route-3 demand is visible at its scope and at the OR cases it serves
/// (`AdmissionMemory::ancestorDemandOwner`), so a source parked in such a case
/// before the demand arrived can now be admitted there. Candidates are the
/// `rejectedMapIntegration` parks at a scope whose serving owner is
/// @p validityName and whose template has the key's predicate; each distinct
/// (template, park scope) pair whose route-3 probe at the park scope
/// (`AdmissionMemory::isAdmittedIntegration`, no commit) succeeds is revisited
/// at the park scope through `revisitRejectedIntegration2`, in decoded
/// (template, scope) order. The key's own scope and its ancestors are the
/// existing `revisitRejectedIntegration2` call's at the filing site. Park texts
/// and scopes are copied before any probe, since the class-aware match mints
/// templates.
///
/// @param mb           Owning block (single-threaded seam).
/// @param bareKey      The new key's bare marker template (no `u_` prefixes);
///                     only its predicate is read.
/// @param validityName The key's scope, registered.
/// @return (void)
/// @invariant Writes no admission or park record itself; every wake goes
///            through `revisitRejectedIntegration2`.
/// @see IntegrationProcessor::prepareIntegrationCore2,
///      EquivalenceAdmissionRewriter::applyEquivalenceClassToAdmissionMapIntegration
///      — the filing sites; revisitRejectedIntegrationDouble — the route-5 twin.
void RejectedSourceReplay::wakeDescendantIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName) {
    wakeIntegrationParksForScope(mb, bareKey, validityName, true);
}

/// @brief Collect, in park order, the integration parks whose serving owner
///        is a scope.
///
/// @details The candidate set of `wakeDescendantIntegrationParks`: every
/// `rejectedMapIntegration` key whose scope's
/// `AdmissionMemory::ancestorDemandOwner` is @p keyScope. It depends on the
/// scope tree only, so it holds while the parks are unchanged.
/// With a non-empty @p head only parks whose template starts with it are
/// listed: the template is compared before the serving owner is derived from
/// the park's scope name.
/// @param mb       Owning block.
/// @param keyScope The filing scope, a minted validity id.
/// @param head     A predicate with its `[` that every listed template starts
///                 with, or an empty span for every predicate.
/// @param out      Receives the packed park keys (appended).
/// @return Nothing.
/// @invariant Reads only; mints nothing.
/// @see wakeDescendantIntegrationParks.
void RejectedSourceReplay::collectServedIntegrationParks(const Memory& mb, NameId keyScope, StrSpan head,
                                                         PagedVector<int64_t>& out) const {
    RT_SCOPE_HERE("COLLECT_SERVED_PARKS");
    const TypedColdBlobMap<int64_t, RejectedMapIntegrationValue>& parks = mb.overallHashMemory.rejectedMapIntegration;
    for (int32_t id = 1; id <= parks.count(); ++id) {
        const int64_t key = parks.keyAt(id);
        const StatementKey park = Codec<StatementKey>::decode(key);
        if (head.len > 0 && !startsWithSpan(mb.templateInterner.decodeView(park.orig),
                head.ptr, static_cast<std::size_t>(head.len)))
            continue;
        if (admissionMemory.ancestorDemandOwner(mb, park.validity) == keyScope)
            out.push_back(key);
    }
}

/// @brief Collect, in park order, the integration parks at a scope or at a
///        strict ancestor of it.
///
/// @details The candidate set of `wakeWildcardIntegrationParks`. It depends on
/// the scope tree only, so it holds while the parks are unchanged.
/// @param mb       Owning block.
/// @param keyScope The filing scope, a minted validity id.
/// @param out      Receives the packed park keys (appended).
/// @return Nothing.
/// @invariant Reads only; mints nothing.
/// @see wakeWildcardIntegrationParks.
void RejectedSourceReplay::collectVisibleIntegrationParks(const Memory& mb, NameId keyScope,
                                                          PagedVector<int64_t>& out) const {
    const TypedColdBlobMap<int64_t, RejectedMapIntegrationValue>& parks = mb.overallHashMemory.rejectedMapIntegration;
    for (int32_t id = 1; id <= parks.count(); ++id) {
        const int64_t key = parks.keyAt(id);
        const NameId scope = Codec<StatementKey>::decode(key).validity;
        if (scope == keyScope || mb.nameMap.isStrictAncestor(scope, keyScope)) out.push_back(key);
    }
}

/// @brief `wakeDescendantIntegrationParks` over a precollected candidate list.
///
/// @details
/// The same wakes in the same order as the three-argument form when
/// @p served holds, in park order, exactly the parks whose serving owner
/// (`AdmissionMemory::ancestorDemandOwner`) is @p validityName
/// (`collectServedIntegrationParks`): the head filter, the distinct
/// (template, scope) pairs, the decoded sort and the probes are unchanged. A
/// caller that files many keys at one scope in a canonical maintenance pass,
/// whose wakes only queue and never change the parks, collects the list once.
///
/// @param mb           Owning block (single-threaded seam).
/// @param bareKey      The new key's bare marker template; only its
///                     predicate is read.
/// @param validityName The key's scope, registered.
/// @param served       Packed park keys served by that scope, in park order.
/// @return (void)
/// @invariant Every listed key is a park whose owner is the key's scope
///            (asserted).
/// @see collectServedIntegrationParks.
void RejectedSourceReplay::wakeDescendantIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName,
                                                          const PagedVector<int64_t>& served) {
    wakeCollectedIntegrationParks(mb, bareKey, validityName, served, true);
}

/// @brief Wake the parked integration sources a newly filed wildcard key
///        admits (D-586).
///
/// @details
/// The wildcard twin of the revival after a new `admissionMapIntegration` key.
/// A wildcard key spells the other open argument of its part `pi_`, so its
/// text names no park and the exact revival finds none. Candidates are the
/// `rejectedMapIntegration` parks with the key's predicate owned at the key's
/// scope or at a strict ancestor of it; each distinct park template whose
/// route-3 probe at the key's scope (`AdmissionMemory::isAdmittedIntegration`,
/// no commit, the wildcard variants included) succeeds is revisited at the
/// key's scope through `revisitRejectedIntegration2`, which also releases an
/// ancestor's park into the scope. During a canonical maintenance pass the
/// revisit only queues, as in `wakeDescendantIntegrationParks`. Revisits run in
/// decoded template order; the park texts are copied before any probe, since
/// the class-aware match mints templates. The parks in the OR cases the scope
/// serves remain `wakeDescendantIntegrationParks`'s.
///
/// @param mb           Owning block (single-threaded seam).
/// @param bareKey      The new key's bare template (no `u_` prefixes); only its
///                     predicate is read.
/// @param validityName The key's scope, registered.
/// @return (void)
/// @invariant Writes no admission or park record itself; every wake goes
///            through `revisitRejectedIntegration2`.
/// @see IntegrationProcessor::prepareIntegrationCore2 — the filing site;
///      revisitRejectedIntegrationDouble — the route-5 twin.
void RejectedSourceReplay::wakeWildcardIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName) {
    wakeIntegrationParksForScope(mb, bareKey, validityName, false);
}

/// @brief `wakeWildcardIntegrationParks` over a precollected candidate list.
///
/// @details
/// The same wakes in the same order as the three-argument form when
/// @p visible holds, in park order, exactly the parks at @p validityName or at
/// a strict ancestor of it (`collectVisibleIntegrationParks`).
///
/// @param mb           Owning block (single-threaded seam).
/// @param bareKey      The new key's bare template; only its predicate is read.
/// @param validityName The key's scope, registered.
/// @param visible      Packed park keys at that scope or above, in park order.
/// @return (void)
/// @invariant Every listed key is a park at or above the key's scope
///            (asserted).
/// @see collectVisibleIntegrationParks.
void RejectedSourceReplay::wakeWildcardIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName,
                                                        const PagedVector<int64_t>& visible) {
    wakeCollectedIntegrationParks(mb, bareKey, validityName, visible, false);
}

/// @brief Collect and wake integration parks matching @p bareKey for either descendant-served or visible-scope mode.
/// @details Early-exits on empty `rejectedMapIntegration`, asserts that @p validityName is registered, collects matching packed park keys onto temporary general-tier scratch, and delegates to `wakeCollectedIntegrationParks`.
/// @param mb           Owning memory block.
/// @param bareKey      Key template in bare marker form whose predicate filters candidates.
/// @param validityName Filing scope spelling.
/// @param descendant   True for descendant-served mode; false for visible-ancestor/self wildcard mode.
/// @return Nothing.
/// @invariant Preserves distinct mode assertions verbatim; heap-free.
void RejectedSourceReplay::wakeIntegrationParksForScope(Memory& mb, StrSpan bareKey,
        StrSpan validityName, bool descendant) {
    if (mb.overallHashMemory.rejectedMapIntegration.empty()) return;
    const NameId keyScope = mb.nameMap.lookup(validityName);
    assert(keyScope != 0
        && (descendant ? "wakeDescendantIntegrationParks: the key's scope is registered"
                       : "wakeWildcardIntegrationParks: the key's scope is registered"));
    ScratchArena& arena = workerGenScratch();
    ScratchScope frame(arena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> candidates(&arena, &dirty);
    if (descendant) {
        // The wake skips every park of another predicate, so only parks of the
        // key's predicate are tested for their serving owner.
        const StrSpan prefix = CanonicalTemplateMatcher::shapePrefixSpan(bareKey);
        assert(prefix.len < bareKey.len && "wakeDescendantIntegrationParks: a key without arguments");
        collectServedIntegrationParks(mb, keyScope, StrSpan(bareKey.ptr, prefix.len + 1), candidates);
    } else {
        collectVisibleIntegrationParks(mb, keyScope, candidates);
    }
    wakeCollectedIntegrationParks(mb, bareKey, validityName, candidates, descendant);
}

/// @brief Wake precollected @p candidates for either descendant-served or visible-scope wildcard mode.
/// @details Early-exits when @p candidates is empty, verifies mode-specific per-candidate scope invariants under `assert`, and forwards filtered candidates through `wakeIntegrationParksByPredicate`.
/// @param mb           Owning memory block.
/// @param bareKey      Key template in bare marker form whose predicate filters candidates.
/// @param validityName Filing scope spelling.
/// @param candidates   Packed candidate park keys in park order.
/// @param descendant   True for descendant-served mode; false for visible-ancestor/self wildcard mode.
/// @return Nothing.
/// @invariant Every candidate key passes the mode-appropriate ownership assertion.
void RejectedSourceReplay::wakeCollectedIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName,
        const PagedVector<int64_t>& candidates, bool descendant) {
    if (candidates.size() == 0) return;
    // During a canonical maintenance pass the revisit only queues the pair;
    // the drain probes it against the settled demands.
    const bool deferring = mb.lbMemory.canonicalUses.deferWakes;
    const StrSpan marker("marker", 6);
    wakeIntegrationParksByPredicate(mb, bareKey, validityName, !deferring,
        [&](NameId keyScope, StrSpan /*head*/, auto&& addWake) {
            for (int32_t i = 0; i < candidates.size(); ++i) {
                const StatementKey park = Codec<StatementKey>::decode(candidates[i]);
                if (descendant) {
                    assert(mb.overallHashMemory.rejectedMapIntegration.lookup(candidates[i]) != 0
                        && admissionMemory.ancestorDemandOwner(mb, park.validity) == keyScope
                        && "wakeDescendantIntegrationParks: a listed park is served by the key's scope");
                    addWake(park.orig, park.validity);
                } else {
                    assert(mb.overallHashMemory.rejectedMapIntegration.lookup(candidates[i]) != 0
                        && (park.validity == keyScope || mb.nameMap.isStrictAncestor(park.validity, keyScope))
                        && "wakeWildcardIntegrationParks: a listed park is at or above the key's scope");
                    addWake(park.orig, keyScope);
                }
            }
        },
        [&](StrSpan text, StrSpan scope) {
            return deferring || admissionMemory.probeAdmittedIntegration(mb, text, marker, text, scope);
        });
}

/// @brief Release coalesced wakes after the complete canonical maintenance pass.
/// @details Source-last matches are collected against settled demand keys.
/// Wakes run in decoded template and scope order with original kind priority;
/// the queue is detached first so ordinary arrivals can wake immediately.
/// After parked-source wakes complete, rekeyed integration keys queued via
/// `queueIntegrationKnownReplay` (bit 4) replay matching already-known flat
/// statements at the key's scope into `admissionMapIntegration`.
/// @param mb Owning block with an active maintenance pass.
/// @return Nothing.
/// @invariant Obsolete rule removal and all source/demand re-keying precede this call.
/// @see queueIntegrationKnownReplay, replayKnownStatementsForIntegrationKeys.
void RejectedSourceReplay::drainCanonicalWakes(Memory& mb) {
    auto& pending = mb.lbMemory.canonicalUses;
    assert(pending.deferWakes);
    wakeParkedExistencesAtExistingDemands(mb, pending.algebraWakeParks, pending.integrationWakeParks, false);
    pending.algebraWakeParks.resetToFresh();
    pending.integrationWakeParks.resetToFresh();
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), textFrame(strings);
    DirtyState dirty = DirtyState::Clean;
    struct Wake { int64_t key; int32_t kinds; };
    PagedVector<Wake> wakes(&arena, &dirty);
    for (int32_t i = 1; i <= pending.wakeKinds.count(); ++i) {
        const int64_t key = pending.wakeKinds.keyAt(i);
        wakes.push_back(Wake{ key, *pending.wakeKinds.find(key) });
    }
    pending.wakeKinds.resetToFresh();
    pending.deferWakes = false;
    if (wakes.empty()) return;
    PagedVector<int64_t> knownReplayKeys(&arena, &dirty);
    {
        ScopedExistenceIdCache wakeCache(mb, arena, false, !mb.existenceReplays.empty());
        forEachSortedWake(mb, arena, strings, wakes.size(),
            [&](int32_t i) { return mb.templateInterner.decodeView(Codec<StatementKey>::decode(wakes[i].key).orig); },
            [&](int32_t i) { return Codec<StatementKey>::decode(wakes[i].key).validity; },
            [&](int32_t idx, StrSpan text, StrSpan scope) {
                const Wake& wake = wakes[idx];
                const NameId scopeId = Codec<StatementKey>::decode(wake.key).validity;
                if (mb.phase3IgnoresScope(scopeId)) return;
                if (wake.kinds & 1) revisitRejected2(text, mb, scope);
                if (wake.kinds & 2) revisitRejectedIntegration2(text, mb, scope);
                if (wake.kinds & 8) revisitRejectedOrdis2(text, mb, scope);
                if ((wake.kinds & 4) != 0) {
                    const bool atIntScope = ScopeSyntax::isIntScope(mb.nameMap, scopeId);
                    const bool atTwinCase = mb.twinFirstGoalId != 0 && mb.twinCaseScopeId != 0
                        && scopeId == mb.twinCaseScopeId;
                    if (scopeId == NameMap::MAIN_ID || atIntScope || atTwinCase)
                        knownReplayKeys.push_back(wake.key);
                }
            });
    }
    if (knownReplayKeys.size() > 0) {
        const int32_t keyN = knownReplayKeys.size();
        int64_t* keyRun = allocScratchArray<int64_t>(arena, keyN);
        for (int32_t i = 0; i < keyN; ++i) keyRun[i] = knownReplayKeys[i];
        replayKnownStatementsForIntegrationKeys(mb, keyRun, keyN);
    }
}

/// @brief Replay already-known flat statements matching rekeyed integration keys into `admissionMapIntegration`.
/// @details Builds a `KnownCoreIndex` once over `mb.intKnownStatements`, filters to statements sharing each
///          key's scope, polarity, core predicate, and arity with canonically matching fixed slots and
///          consistent `marker` slots (`pi_` matches any argument), deduplicates matched statements, sorts
///          them in ascending known-statement id order, and delivers each live statement through
///          `AdmissionMemory::updateAdmissionMapIntegrationNoDrain` (or `updateAdmissionMapIntegration` when
///          no work queue is active).
/// @param mb       Owning logical block after canonical wakes detached `deferWakes`.
/// @param keyRun   Array of packed `(templateId, scopeId)` bare integration keys whose key text changed.
/// @param keyCount Number of entries in @p keyRun.
/// @return Nothing.
/// @invariant Does not modify `rejectedMapIntegration`; snapshots `StatementKey` ids before any replay write.
/// @see queueIntegrationKnownReplay, drainCanonicalWakes, KnownCoreIndex.
void RejectedSourceReplay::replayKnownStatementsForIntegrationKeys(Memory& mb,
        const int64_t* keyRun, int32_t keyCount) {
    assert(keyCount > 0 && keyRun != nullptr
        && "replayKnownStatementsForIntegrationKeys: requires a non-empty key run");
    if (mb.intKnownStatements.count() == 0 || mb.overallHashMemory.admissionMapIntegration.count() == 0)
        return;

    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope arenaScope(arena);
    DirtyState dirty = DirtyState::Clean;
    struct MatchedStmt {
        int32_t knownId;
        StatementKey key;
    };
    const KnownCoreIndex index = KnownCoreIndex::build(mb, arena);
    ColdHashSet<PodKeyStore<int64_t>> seen(&arena, &dirty);
    PagedVector<MatchedStmt> matched(&arena, &dirty);
    for (int32_t ki = 0; ki < keyCount; ++ki) {
        const StatementKey demandKey = Codec<StatementKey>::decode(keyRun[ki]);
        const NameId scopeId = demandKey.validity;
        if (mb.phase3IgnoresScope(scopeId)) continue;
        const StrSpan bareKey = mb.templateInterner.decodeView(demandKey.orig);
        const bool negated = bareKey.len > 0 && bareKey.ptr[0] == '!';
        const StrSpan innerBare = negated ? StrSpan(bareKey.ptr + 1, bareKey.len - 1) : bareKey;
        assert(innerBare.len >= 3 && innerBare.ptr[0] == '('
            && "replayKnownStatementsForIntegrationKeys: bare integration key must be parenthesised");
        const StrSpan bareCore = extractExpressionSpan(innerBare);
        StrSpan bareArgs[ExecutionParameters::MAX_ARITY];
        const int32_t bareArgN = getArgsSpans(innerBare, bareArgs, ExecutionParameters::MAX_ARITY);
        int32_t first = 0;
        int32_t end = 0;
        index.range(bareCore, negated, first, end);
        for (int32_t idx = first; idx < end; ++idx) {
            const int32_t knownId = index.idAt(idx);
            const StatementKey stmtKey = mb.intKnownStatements.decodeKey(knownId);
            if (stmtKey.validity != scopeId) continue;
            const int64_t packedStmt = packStatementKey(stmtKey.orig, stmtKey.validity);
            if (seen.lookup(packedStmt) != 0) continue;
            const StrSpan stmtText = mb.nameMap.decodeView(stmtKey.orig);
            const bool stmtNeg = stmtText.len > 0 && stmtText.ptr[0] == '!';
            if (stmtNeg != negated) continue;
            const StrSpan innerStmt = stmtNeg ? StrSpan(stmtText.ptr + 1, stmtText.len - 1) : stmtText;
            if (innerStmt.len < 3 || innerStmt.ptr[0] != '(') continue;
            if (!equalSpans(extractExpressionSpan(innerStmt), bareCore)) continue;
            StrSpan stmtArgs[ExecutionParameters::MAX_ARITY];
            const int32_t stmtArgN = getArgsSpans(innerStmt, stmtArgs, ExecutionParameters::MAX_ARITY);
            if (stmtArgN != bareArgN) continue;
            bool hasMarker = false;
            StrSpan markerCanon;
            bool argsMatch = true;
            for (int32_t a = 0; a < bareArgN; ++a) {
                if (equalSpans(bareArgs[a], StrSpan("pi_", 3))) continue;
                const StrSpan stmtCanon = canonicalTemplates.canonicalArgumentAtScope(mb, stmtArgs[a], scopeId);
                if (equalSpans(bareArgs[a], StrSpan("marker", 6))) {
                    if (!hasMarker) {
                        markerCanon = stmtCanon;
                        hasMarker = true;
                    } else if (!equalSpans(stmtCanon, markerCanon)) {
                        argsMatch = false;
                        break;
                    }
                    continue;
                }
                const StrSpan bareCanon = canonicalTemplates.canonicalArgumentAtScope(mb, bareArgs[a], scopeId);
                if (!equalSpans(stmtCanon, bareCanon)) {
                    argsMatch = false;
                    break;
                }
            }
            if (!argsMatch) continue;
            seen.mint(packedStmt);
            matched.push_back(MatchedStmt{ knownId, stmtKey });
        }
    }
    const int32_t matchN = matched.size();
    if (matchN == 0) return;
    MatchedStmt* sorted = allocScratchArray<MatchedStmt>(arena, matchN);
    for (int32_t i = 0; i < matchN; ++i) sorted[i] = matched[i];
    std::sort(sorted, sorted + matchN, [](const MatchedStmt& a, const MatchedStmt& b) {
        return a.knownId < b.knownId;
    });
    for (int32_t mi = 0; mi < matchN; ++mi) {
        const StatementKey sk = sorted[mi].key;
        if (mb.intKnownStatements.lookup(packStatementKey(sk.orig, sk.validity)) == 0) continue;
        ScratchScope rowScope(strings);
        const StrSpan origView = mb.nameMap.decodeView(sk.orig);
        const ScratchString stmtCopy = ScratchString::copyFrom(strings, origView.ptr, origView.len);
        const StrSpan validView = mb.nameMap.decodeView(sk.validity);
        const ScratchString scopeCopy = ScratchString::copyFrom(strings, validView.ptr, validView.len);
        const StrSpan stmtSpan(stmtCopy);
        const StrSpan scopeSpan(scopeCopy);
        uint64_t arrivingVariables = 0;
        uint64_t arrivingLevels = 0;
        bool arrivingNumbersOnly = true;
        bool arrivingTwinNumbersOnly = true;
        if (mb.premiseSplitFiled) {
            signatureTokenSets(stmtSpan, arrivingVariables, arrivingLevels);
            arrivingNumbersOnly = hasOnlyNumberFreeArguments(stmtSpan);
            if (mb.twinPredecessorId != 0)
                arrivingTwinNumbersOnly = hasOnlyNumberFreeArguments(stmtSpan,
                    mb.nameMap.decodeView(mb.twinPredecessorId));
        }
        if (activeWorkQueueSlot() != nullptr) {
            admissionMemory.updateAdmissionMapIntegrationNoDrain(stmtSpan, mb, scopeSpan,
                arrivingVariables, arrivingLevels, arrivingNumbersOnly, arrivingTwinNumbersOnly, &stmtSpan);
        } else {
            admissionMemory.updateAdmissionMapIntegration(stmtSpan, mb, scopeSpan,
                arrivingVariables, arrivingLevels, arrivingNumbersOnly, arrivingTwinNumbersOnly, &stmtSpan);
        }
    }
}
}
