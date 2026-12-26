/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "unary_rule_memory.hpp"
#include "rejected_source_memory.hpp"
#include "theorem_store.hpp"
#include "../memory_infra/unary_composition.hpp"
#include <cstddef>
#include <cstring>
namespace gl {
namespace {

/// @brief Extract the universal core name and signed arity tag `(2 * arity + negated)` from an atom.
/// @details Splits @p atom arguments into @p argsOut and computes the signed arity tag used for unary `heads` and `premises` indexes.
/// @param atom    Non-empty signed expression span.
/// @param core    Receives the unwrapped universal core name.
/// @param arityNeg Receives `2 * arity + (atom.ptr[0] == '!' ? 1 : 0)`.
/// @param argsOut Caller buffer of capacity `ExecutionParameters::MAX_ARITY`.
/// @return Parsed argument count of @p atom.
int32_t extractAtomSignature(StrSpan atom, StrSpan& core, int32_t& arityNeg, StrSpan* argsOut) {
    assert(atom.len > 0 && argsOut != nullptr && "extractAtomSignature: invalid atom or buffer");
    const int32_t arity = getArgsSpans(atom, argsOut, ExecutionParameters::MAX_ARITY);
    core = extractExpressionUniversalSpan(atom);
    arityNeg = 2 * arity + (atom.ptr[0] == '!' ? 1 : 0);
    return arity;
}

/// @brief Look up the unary head family id matching @p text in @p store's `heads` index.
/// @details Computes the signed signature of @p text without minting into `ruleInterner` and probes `store.heads`.
/// @param mb    Owning block holding `ruleInterner`.
/// @param store Block unary composition store.
/// @param text  Candidate target atom text.
/// @return Head bucket ordinal in `store.heads`, or `0` when absent.
int32_t lookupHeadFamily(const Memory& mb, const UnaryCompositionStore& store, StrSpan text) {
    StrSpan core;
    int32_t arityNeg = 0;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    extractAtomSignature(text, core, arityNeg, args);
    const int32_t name = mb.ruleInterner.lookup(core);
    return name == 0 ? 0 : store.heads.lookup(packInt32Pair(name, arityNeg));
}

/// @brief Promote local and shared-only ownership flags on an existing `UnaryRuleInfo` entry.
/// @details Sets `kLocal` on local installs and clears `kSharedOnly` on non-shared arrivals without ever clearing `kLocal` or setting `kSharedOnly`.
/// @param info          Existing rule or source metadata updated in place.
/// @param local         True when installed in local pools.
/// @param sharedArrival True when this support is shared-only.
/// @return `true` iff `info.local` changed.
bool promoteRuleFlags(UnaryRuleInfo& info, bool local, bool sharedArrival) {
    const uint32_t before = info.local;
    if (local) info.local |= UnaryRuleInfo::kLocal;
    if (!sharedArrival) info.local &= ~UnaryRuleInfo::kSharedOnly;
    return info.local != before;
}

/// @brief Verify shared polarity, core name, and arity of @p head and @p target and split their arguments.
/// @details Rejects mismatched sign or universal core name before parsing argument lists into @p headArgs and @p targetArgs.
/// @param head       Normalized rule head span.
/// @param target     Target demand or goal span.
/// @param headArgs   Caller buffer of capacity `ExecutionParameters::MAX_ARITY`.
/// @param targetArgs Caller buffer of capacity `ExecutionParameters::MAX_ARITY`.
/// @param arity      Receives the common argument count on success.
/// @return `true` iff sign, universal core, and arity match.
bool headsMatchCoreAndArity(StrSpan head, StrSpan target, StrSpan* headArgs, StrSpan* targetArgs, int& arity) {
    assert(head.len > 0 && target.len > 0 && headArgs != nullptr && targetArgs != nullptr);
    if ((head.ptr[0] == '!') != (target.ptr[0] == '!')
        || !equalSpans(extractExpressionUniversalSpan(head), extractExpressionUniversalSpan(target))) {
        return false;
    }
    const int count = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
    arity = getArgsSpans(target, targetArgs, ExecutionParameters::MAX_ARITY);
    return count == arity;
}

/// @brief Decide whether 0-based @p slot of @p head has a configured `(1)` definition set.
/// @details Queries `definitions.coreConfig` and inspects the 1-based definition set entry for `(slot + 1)`.
/// @param definitions Compiled definition registry.
/// @param head        Candidate rule head expression.
/// @param slot        Zero-based argument slot index.
/// @return `true` iff @p head is configured and its `(slot + 1)` definition set is `(1)`.
bool isNumberDefinitionSlot(const CompiledDefinitionRegistry& definitions, StrSpan head, int32_t slot) {
    const StaticCoreConfig* config = definitions.staticImage().coreConfig(extractExpressionUniversalSpan(head));
    if (config == nullptr) return false;
    const StaticDefSetEntry* type = gl::StaticDefinitionImage::findDefinitionSet(config, slot + 1);
    return type != nullptr && equalSpans(type->pattern, StrSpan("(1)", 3));
}

/// @brief Decide whether a normalized newline-separated premise chain holds a positive equality atom.
/// @details Scans every `\n`-delimited atom in @p normPremise without allocating or minting and checks for the exact `(=[` prefix.
/// @param normPremise Non-empty normalized premise chain text.
/// @return `true` iff at least one premise atom is a positive equality `(=[...])`.
/// @invariant Pure read; asserts @p normPremise and every delimited atom are non-empty; 0% heap.
/// @see UnaryRuleInfo::kHasPositiveEqPremise, UnaryRuleMemory::rememberUnaryImplicationPrecomputed.
bool hasPositiveEqualityPremise(StrSpan normPremise) {
    assert(normPremise.len > 0 && "hasPositiveEqualityPremise: empty premise chain");
    int32_t start = 0;
    while (start <= normPremise.len) {
        int32_t end = start;
        while (end < normPremise.len && normPremise.ptr[end] != '\n') ++end;
        const int32_t len = end - start;
        assert(len > 0 && "hasPositiveEqualityPremise: empty atom in premise chain");
        if (len >= 3 && normPremise.ptr[start] == '(' && normPremise.ptr[start + 1] == '='
            && normPremise.ptr[start + 2] == '[') {
            return true;
        }
        start = end + 1;
    }
    return false;
}

} // namespace
/// @brief Bind definitions used by unary-rule demand matching.
/// @details Source and consumer records remain in the supplied logical block.
/// @param definitions Read-only operator configurations and type metadata.
/// @return Constructed unary source-memory interface.
UnaryRuleMemory::UnaryRuleMemory(const CompiledDefinitionRegistry& definitions) : definitions(definitions) {}

/// @brief Match a unary head against an existing integration demand.
        /// @details Only the witness variable becomes u_marker in the matching
        /// view; exactly one non-u_ digit variable remains. All fixed arguments,
        /// repetitions and polarity retain their ordinary classifications.
        /// @param head Rule head with its bound variables unchanged.
        /// @param demand Stored marked integration demand.
        /// @param mapping Caller array of MAX_ARITY replacements, valid on success.
        /// @param mappingCount Receives the successful replacement count.
        /// @param witness Receives the head's witness variable on success.
        /// @return True exactly when the CNFE head conditions match.
        /// @invariant Matching does not publish a fact, rule or admission key;
        /// returned views borrow the caller's head and demand storage.
bool UnaryRuleMemory::matchUnaryAdmissionHead(StrSpan head, StrSpan demand,
        StrReplacement* mapping, int32_t& mappingCount, StrSpan& witness) {
        StrSpan args[ExecutionParameters::MAX_ARITY], demandArgs[ExecutionParameters::MAX_ARITY];
        int arity = 0;
        if (!headsMatchCoreAndArity(head, demand, args, demandArgs, arity)) return false;
        int marker = -1, markerCount = 0;
        for (int i = 0; i < arity; ++i) {
            if (equalSpans(demandArgs[i], StrSpan("marker", 6))) { marker = i; ++markerCount; }
        }
        if (markerCount != 1) return false;
        witness = args[marker];
        if (startsWithSpan(witness, "u_", 2)) return false;
        mappingCount = 0;
        int variableCount = 0, variableSlot = -1;
        for (int i = 0; i < arity; ++i) {
            const StrSpan matching = equalSpans(args[i], witness) ? StrSpan("u_marker", 8) : args[i];
            const StrSpan expected = (i == marker) ? StrSpan("u_marker", 8) : demandArgs[i];
            if (startsWithSpan(matching, "u_", 2)) {
                if (!equalSpans(matching, expected)) return false;
            } else {
                ++variableCount;
                variableSlot = i;
            }
            if (!startsWithSpan(args[i], "u_", 2)) {
                bool repeated = false;
                for (int j = 0; j < mappingCount; ++j) {
                    if (equalSpans(mapping[j].key, args[i])) {
                        repeated = true;
                        if (!equalSpans(mapping[j].value, demandArgs[i])) return false;
                    }
                }
                if (!repeated) mapping[mappingCount++] = { args[i], demandArgs[i] };
            }
        }
        return variableCount == 1 && isNumberDefinitionSlot(definitions, head, variableSlot);
    }

/// @brief Index a consumer rule for either one live integration demand or one live goal.
/// @details Shared implementation of `indexUnaryCompositionDemand` (`isGoal == false`) and
/// `indexUnaryCompositionGoal` (`isGoal == true`), preserving exact scope, head-matching, and
/// premise-indexing checks.
/// @param mb       Resident owning block.
/// @param ruleId   Existing unary composition rule ordinal.
/// @param entryKey Packed `StatementKey` in `admissionMapIntegration` or `intToBeProved`.
/// @param isGoal   True for goal enrollment; false for demand enrollment.
/// @return True when @p ruleId matched and was enrolled for @p entryKey.
bool UnaryRuleMemory::indexUnaryConsumerEntry(Memory& mb, int32_t ruleId, int64_t entryKey, bool isGoal) {
        auto& store = mb.lbMemory.unaryComposition;
        assert(ruleId > 0 && ruleId <= store.ruleInfo.size());
        assert(isGoal ? (mb.intToBeProved.lookup(entryKey) != 0)
                      : (mb.overallHashMemory.admissionMapIntegration.lookup(entryKey) != 0));
        const UnaryRuleInfo rule = store.ruleInfo[ruleId - 1];
        if (rule.premiseCount != 1) return false;
        const StatementKey entry = Codec<StatementKey>::decode(entryKey);
        if (!mb.nameMap.comparable(rule.scope, entry.validity)) return false;
        if (mb.phase3IgnoresScope(mb.nameMap.deeperOf(rule.scope, entry.validity))) return false;
        ScratchArena& arena = workerStringScratch();
        ScratchScope frame(arena);
        const StrSpan view = mb.ruleInterner.decodeView(rule.head);
        const ScratchString head = ScratchString::copyFrom(arena, view.ptr, view.len);
        bool matched = false;
        if (isGoal) {
            const StrSpan goalView = mb.nameMap.decodeView(entry.orig);
            const ScratchString goalText = ScratchString::copyFrom(arena, goalView.ptr, goalView.len);
            matched = matchUnaryGoalHead(head, goalText);
        } else {
            const StrSpan marked = mb.templateInterner.decodeView(entry.orig);
            StrReplacement mapping[ExecutionParameters::MAX_ARITY];
            int32_t count = 0;
            StrSpan witness;
            matched = matchUnaryAdmissionHead(head, marked, mapping, count, witness);
        }
        if (!matched) return false;
        auto& consumers = isGoal ? store.consumerGoals : store.consumerDemands;
        const bool first = consumers.lookup(ruleId) == 0;
        consumers.insertSorted(ruleId, entryKey);
        if (first) indexUnaryConsumerPremise(mb, ruleId);
        return true;
    }

/// @brief Enroll matching unary consumers for one newly observed demand or goal key.
/// @details Records @p key in `observedDemands` or `observedGoals` when new, resolves matching
/// head families, calls `indexUnaryConsumerEntry`, and pushes newly triggered consumers to `pending`.
/// @param mb     Resident owning block.
/// @param key    Packed demand or goal key.
/// @param isGoal True for goal wake; false for demand wake.
/// @return Nothing.
void UnaryRuleMemory::wakeUnaryConsumerKey(Memory& mb, int64_t key, bool isGoal) {
        auto& store = mb.lbMemory.unaryComposition;
        auto& observed = isGoal ? store.observedGoals : store.observedDemands;
        if (observed.lookup(key) != 0) return;
        observed.mint(key);
        const StatementKey entry = Codec<StatementKey>::decode(key);
        int32_t family = 0;
        if (isGoal) {
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            const StrSpan view = mb.nameMap.decodeView(entry.orig);
            const ScratchString text = ScratchString::copyFrom(strings, view.ptr, view.len);
            family = lookupHeadFamily(mb, store, text);
        } else {
            family = lookupHeadFamily(mb, store, mb.templateInterner.decodeView(entry.orig));
        }
        if (family == 0) return;
        for (int32_t j = 0; j < store.heads.runLen(family); ++j) {
            const int32_t rule = store.heads.valueAt(family, j);
            if (indexUnaryConsumerEntry(mb, rule, key, isGoal)) store.pending.push_back(rule);
        }
    }

/// @brief Index a rule as a consumer for one existing demand.
        /// @details Matching rules enter the consumer-premise index once; exact
        /// demand keys retain the scope needed to test a proposed composition.
        /// @param mb Resident owning block.
        /// @param ruleId Existing composition rule ordinal.
        /// @param demandKey Existing integration admission key.
        /// @return Whether this rule can serve the demand under CNFE matching.
bool UnaryRuleMemory::indexUnaryCompositionDemand(Memory& mb,int32_t ruleId,int64_t demandKey) {
        return indexUnaryConsumerEntry(mb, ruleId, demandKey, false);
    }

/// @brief Wake installed consumer rules for newly observed demands.
        /// @details The signed head index limits candidates. Removed demand
        /// receipts retire so a reintroduced demand creates a fresh wake event.
        /// @param mb Resident owning block with current admission maps.
        /// @return Nothing; eligible existing consumers enter the pending queue.
void UnaryRuleMemory::wakeUnaryCompositionDemands(Memory& mb) {
        auto& store = mb.lbMemory.unaryComposition;
        const auto& demands = mb.overallHashMemory.admissionMapIntegration;
        const int32_t demandCount = demands.count();
        const uint32_t demandEpoch = demands.inner().insertEpoch();
        if (store.demandsWoken && store.wakeDemandCount == demandCount
            && store.wakeDemandEpoch == demandEpoch) {
            return;
        }
        store.demandsWoken = true;
        store.wakeDemandCount = demandCount;
        store.wakeDemandEpoch = demandEpoch;
        store.observedDemands.eraseIf([&](int64_t key) { return demands.lookup(key) == 0; });
        for (int32_t i = 1; i <= demandCount; ++i)
            wakeUnaryConsumerKey(mb, demands.keyAt(i), false);
    }

/// @brief Register an implication with precomputed normalized composition endpoints.
/// @details Fast twin of `rememberUnaryImplication` for precompiled theorem-store arrivals, skipping `normalizeCompositionChain` and signature extraction. Records active source ownership, inserts new rules into `store.heads`, and indexes qualifying unary rules against open entries in `admissionMapIntegration` (`store.consumerDemands`, `store.premises`) and `intToBeProved` (`store.consumerGoals`, `store.premises`).
/// @param mb              Owning block.
/// @param normPremise     Pre-normalized premise text.
/// @param premiseCount    Premise count.
/// @param normHead        Pre-normalized head text.
/// @param headSigCore     Normalized head universal core name.
/// @param headSigArityNeg Packed head `(2 * arity + negated)`.
/// @param premSigCore     Normalized sole premise universal core name (or empty).
/// @param proof           Exact copy expression text.
/// @param parent          Exact owning rule text before multiplication.
/// @param scope           Original validity scope.
/// @param levels          Sorted supporting levels.
/// @param levelCount      Number of supporting levels.
/// @param local           Whether installation belongs to local rule pools.
/// @param sharedArrival   Whether support is an index-free shared-source arrival.
/// @return Nothing.
void UnaryRuleMemory::rememberUnaryImplicationPrecomputed(Memory& mb, StrSpan normPremise,
        int premiseCount, StrSpan normHead, StrSpan headSigCore, int32_t headSigArityNeg,
        StrSpan premSigCore, StrSpan proof, StrSpan parent, StrSpan scope,
        const int* levels, int32_t levelCount, bool local, bool sharedArrival) {
        auto& store = mb.lbMemory.unaryComposition;
        if (store.rebuilding) return;
        assert(levelCount >= 0 && levelCount <= 256);
        const uint32_t eqFlag = hasPositiveEqualityPremise(normPremise)
            ? UnaryRuleInfo::kHasPositiveEqPremise : 0u;
        const UnaryRuleInfo info{mb.ruleInterner.encode(normPremise),
            mb.ruleInterner.encode(normHead), mb.ruleInterner.encode(proof), mb.nameMap.encode(scope),
            (local ? UnaryRuleInfo::kLocal : 0u) | (sharedArrival ? UnaryRuleInfo::kSharedOnly : 0u) | eqFlag,
            premiseCount};
        int32_t key[260];
        key[0] = info.premise; key[1] = info.head; key[2] = info.scope; key[3] = levelCount;
        for (int32_t i = 0; i < levelCount; ++i) key[4+i] = levels[i];
        const StrSpan keyBytes(reinterpret_cast<const char*>(key), (4+levelCount)*4);
        const int32_t parentId = mb.ruleInterner.encode(parent);
        int32_t source = 0;
        if (!store.publishing || store.publishingOwner != packRuleOwner(parentId, info.scope)) {
            const int32_t canonicalPremiseId = key[0], canonicalHeadId = key[1];
            key[0] = parentId; key[1] = info.proof;
            source = store.sources.lookup(keyBytes);
            if (source == 0) {
                source = store.sources.mint(keyBytes);
                assert(source == store.sourceInfo.size()+1);
                store.sourceInfo.push_back(info);
                store.sourceActive.push_back(1);
            } else {
                store.sourceActive.setAt(source-1, 1);
                UnaryRuleInfo promoted = store.sourceInfo[source - 1];
                if (promoteRuleFlags(promoted, local, sharedArrival))
                    store.sourceInfo.setAt(source - 1, promoted);
            }
            key[0] = canonicalPremiseId; key[1] = canonicalHeadId;
        }
        const int32_t existingRule = store.rules.lookup(keyBytes);
        if (existingRule != 0) {
            UnaryRuleInfo supported = store.ruleInfo[existingRule - 1];
            if (promoteRuleFlags(supported, local, sharedArrival))
                store.ruleInfo.setAt(existingRule - 1, supported);
            if (mb.theoremStore != nullptr && mb.theoremStore->hasWithdrawals()) {
                // An equivalent new support can reactivate a cached shared-only rule.
                store.pending.push_back(existingRule);
                store.transferWalked = false;
            }
            if (mb.theoremStoreBlock) {
                if (StoreArrivalCapture* cap = TheoremStore::activeArrivalCapture()) {
                    cap->noteUnaryTouch(existingRule, source, premiseCount > 1 && eqFlag != 0);
                }
            }
            return;
        }
        const int32_t rule = store.rules.mint(keyBytes);
        assert(rule == store.ruleInfo.size()+1);
        store.ruleInfo.push_back(info);
        if (mb.theoremStoreBlock) {
            if (StoreArrivalCapture* cap = TheoremStore::activeArrivalCapture()) {
                cap->noteUnaryTouch(rule, source, premiseCount > 1 && eqFlag != 0);
            }
        }
        store.pending.push_back(rule);
        store.heads.insertSorted(
            packInt32Pair(mb.ruleInterner.encode(headSigCore), headSigArityNeg), rule);
        if (premiseCount == 1) {
            (void)mb.ruleInterner.encode(premSigCore);
            for(int32_t i=1;i<=mb.overallHashMemory.admissionMapIntegration.count();++i)
                indexUnaryConsumerEntry(mb, rule, mb.overallHashMemory.admissionMapIntegration.keyAt(i), false);
            for(int32_t i=1;i<=mb.intToBeProved.count();++i)
                indexUnaryConsumerEntry(mb, rule, mb.intToBeProved.keyAt(i), true);
        }
    }

/// @brief Register an actual implication as a composition producer or consumer.
/// @details Normalizes the ordered premise chain and head, extracts signed head and premise signatures, and forwards to `rememberUnaryImplicationPrecomputed`. Canonical endpoint identity remains distinct from its exact proof citation.
/// @param mb            Owning block.
/// @param premises      Registered ordered premise run.
/// @param premiseCount  Number of registered premises.
/// @param head          Registered head atom span.
/// @param proof         Exact installed copy expression.
/// @param parent        Exact owning rule before multiplication.
/// @param scope         Original validity scope.
/// @param levels        Sorted supporting levels.
/// @param levelCount    Number of supporting levels.
/// @param local         Whether installation belongs to local rule pools.
/// @param sharedArrival Whether support is owned by a shared theorem source.
/// @return Nothing.
void UnaryRuleMemory::rememberUnaryImplication(Memory& mb, const StrSpan* premises, int premiseCount,
        StrSpan head, StrSpan proof, StrSpan parent, StrSpan scope,
        const int* levels, int32_t levelCount, bool local, bool sharedArrival) {
        if (mb.lbMemory.unaryComposition.rebuilding) return;
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        ScratchString normalizedPremise, normalizedHead;
        normalizeCompositionChain(strings, premises, premiseCount, head, normalizedPremise, normalizedHead);
        StrSpan headCore, premCore;
        int32_t headArityNeg = 0, premArityNeg = 0;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        extractAtomSignature(normalizedHead, headCore, headArityNeg, args);
        if (premiseCount == 1) extractAtomSignature(normalizedPremise, premCore, premArityNeg, args);
        rememberUnaryImplicationPrecomputed(mb, StrSpan(normalizedPremise), premiseCount,
            StrSpan(normalizedHead), headCore, headArityNeg, premCore,
            proof, parent, scope, levels, levelCount, local, sharedArrival);
    }

/// @brief Qualify a unary cache entry against current shared ownership.
/// @details Withdrawal leaves local derived state and history intact. Only a
/// shared-only input without a surviving equivalent support becomes unavailable
/// for new composition or admission transfer. Alternate support keeps the
/// established proof citation and requires identical scope and supporting levels.
/// @param mb Resident owning block.
/// @param ruleId Existing normalized unary-rule ordinal.
/// @return Whether a currently usable support exists.
/// @invariant No mutation, allocation or proof-history read.
bool UnaryRuleMemory::unaryRuleAvailable(const Memory& mb, int32_t ruleId) const {
    const auto& unary = mb.lbMemory.unaryComposition;
    assert(ruleId > 0 && ruleId <= unary.ruleInfo.size()
        && "unary availability requires an existing rule");
    const UnaryRuleInfo rule = unary.ruleInfo[ruleId - 1];
    if ((rule.local & UnaryRuleInfo::kSharedOnly) == 0) return true;
    assert(mb.theoremStore != nullptr && mb.theoremStoreStream != nullptr
        && "shared unary availability requires a source binding");
    const TheoremStore& source = *mb.theoremStore;
    if (!source.hasWithdrawals()) return true;
    if (source.hasActiveRule(*mb.theoremStoreStream, mb.ruleInterner.decodeView(rule.proof))) return true;
    const StrSpan normalizedKey = unary.rules.keyAt(ruleId);
    assert(normalizedKey.len >= 16);
    for (int32_t id = 1; id <= unary.sources.count(); ++id) {
        if (!unary.sourceActive[id - 1]) continue;
        const UnaryRuleInfo other = unary.sourceInfo[id - 1];
        if (other.premise != rule.premise || other.head != rule.head || other.scope != rule.scope
            || other.premiseCount != rule.premiseCount) continue;
        const StrSpan sourceKey = unary.sources.keyAt(id);
        if (sourceKey.len != normalizedKey.len || std::memcmp(sourceKey.ptr + 12,
            normalizedKey.ptr + 12, static_cast<size_t>(sourceKey.len - 12)) != 0) continue;
        if ((other.local & UnaryRuleInfo::kSharedOnly) == 0
            || source.hasActiveRule(*mb.theoremStoreStream, mb.ruleInterner.decodeView(other.proof)))
            return true;
    }
    return false;
}

/// @brief Retire the roots owned by a removed implication.
        /// @details The next drain rebuilds derived closure from remaining roots.
        /// @param mb Owning block.
        /// @param parent Removed owning rule.
        /// @param scope Its exact validity.
        /// @return Nothing.
void UnaryRuleMemory::forgetUnaryImplication(Memory& mb, StrSpan parent, StrSpan scope) {
        auto& store = mb.lbMemory.unaryComposition;
        if (store.rebuilding) return;
        const int32_t parentId = mb.ruleInterner.lookup(parent), scopeId = mb.nameMap.lookup(scope);
        for (int32_t i = 1; i <= store.sources.count(); ++i) {
            const StrSpan bytes = store.sources.keyAt(i);
            int32_t header[4];
            assert(bytes.len >= 16);
            std::memcpy(header, bytes.ptr, 16);
            if (header[0] == parentId && header[2] == scopeId && store.sourceActive[i-1]) {
                store.sourceActive.setAt(i-1, 0);
                if (store.rebuild.empty()) store.rebuild.push_back(1);
            }
        }
    }
/// @brief Enter an enrolled unary consumer into the premise join index.
        /// @details The key is the premise's signed operator signature, the
        /// value the rule id; runs are sorted and unique, so a consumer
        /// enrolled by both a demand and a goal is indexed once.
        /// @param mb Resident owning block.
        /// @param ruleId Existing unary composition rule ordinal.
        /// @return Nothing.
        /// @invariant The rule has exactly one premise.
void UnaryRuleMemory::indexUnaryConsumerPremise(Memory& mb, int32_t ruleId) {
        auto& store = mb.lbMemory.unaryComposition;
        assert(ruleId > 0 && ruleId <= store.ruleInfo.size());
        const UnaryRuleInfo rule = store.ruleInfo[ruleId - 1];
        assert(rule.premiseCount == 1);
        ScratchArena& arena = workerStringScratch();
        ScratchScope frame(arena);
        const StrSpan premiseView = mb.ruleInterner.decodeView(rule.premise);
        const ScratchString premise = ScratchString::copyFrom(arena, premiseView.ptr, premiseView.len);
        StrSpan core;
        int32_t arityNeg = 0;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        extractAtomSignature(premise, core, arityNeg, args);
        store.premises.insertSorted(packInt32Pair(mb.ruleInterner.encode(core), arityNeg), ruleId);
    }

/// @brief Match a unary head against an open goal the way CNFE does.
        /// @details Same sign, operator and arity; every fixed `u_` argument
        /// equals the goal's argument at its position; exactly one bound
        /// variable, at a `(1)` definition slot.
        /// @param head Rule head with its bound variables unchanged.
        /// @param goal Goal statement as registered, without `u_` prefixes.
        /// @return Whether the head can establish the goal up to its constant.
        /// @invariant Pure predicate; creates nothing.
        /// @see checkNecessityForEquality.
bool UnaryRuleMemory::matchUnaryGoalHead(StrSpan head, StrSpan goal) {
        StrSpan args[ExecutionParameters::MAX_ARITY], goalArgs[ExecutionParameters::MAX_ARITY];
        int arity = 0;
        if (!headsMatchCoreAndArity(head, goal, args, goalArgs, arity)) return false;
        int variableCount = 0, variableSlot = -1;
        for (int i = 0; i < arity; ++i) {
            if (!startsWithSpan(args[i], "u_", 2)) { ++variableCount; variableSlot = i; continue; }
            if (!equalSpans(StrSpan(args[i].ptr + 2, args[i].len - 2), goalArgs[i])) return false;
        }
        return variableCount == 1 && isNumberDefinitionSlot(definitions, head, variableSlot);
    }

/// @brief Enroll a consumer whose head can establish an open goal.
        /// @details The goal-side twin of `indexUnaryCompositionDemand`
        /// (D-469): the rule's premise enters the join
        /// index once and the goal key stays with the rule for the open-goal
        /// check of each proposed composition.
        /// @param mb Resident owning block.
        /// @param ruleId Existing composition rule ordinal.
        /// @param goalKey Packed key of an open goal in `intToBeProved`.
        /// @return Whether CNFE matching and comparable scopes permit it.
        /// @see matchUnaryGoalHead.
bool UnaryRuleMemory::indexUnaryCompositionGoal(Memory& mb, int32_t ruleId, int64_t goalKey) {
        return indexUnaryConsumerEntry(mb, ruleId, goalKey, true);
    }

/// @brief Wake installed consumer rules for newly observed goals.
        /// @details Goals are walked in sorted order; a removed goal's receipt
        /// retires, so a goal registered again wakes its consumers again.
        /// @param mb Resident owning block with its current goal registry.
        /// @return Nothing; eligible existing consumers enter the pending queue.
void UnaryRuleMemory::wakeUnaryCompositionGoals(Memory& mb) {
        auto& store = mb.lbMemory.unaryComposition;
        const auto& goals = mb.intToBeProved;
        const int32_t goalCountCur = goals.count();
        const uint32_t goalEpochCur = goals.inner().insertEpoch();
        if (store.goalsWoken && store.wakeGoalCount == goalCountCur
            && store.wakeGoalEpoch == goalEpochCur) {
            return;
        }
        store.goalsWoken = true;
        store.wakeGoalCount = goalCountCur;
        store.wakeGoalEpoch = goalEpochCur;
        store.observedGoals.eraseIf([&](int64_t key) { return goals.lookup(key) == 0; });
        ScratchArena& pages = workerGenScratch();
        ScratchScope pageFrame(pages);
        int32_t goalCount = 0;
        const int64_t* keys = sortToBeProvedKeys(goals, mb.nameMap, pages, goalCount);
        for (int32_t i = 0; i < goalCount; ++i)
            wakeUnaryConsumerKey(mb, keys[i], true);
    }

/// @brief Whether a consumer rule still serves an open demand or goal at a compatible scope.
/// @details Checks that at least one enrolled demand (`!isGoal`) or goal (`isGoal`) in the
/// consumer's run remains live in `admissionMapIntegration` or `intToBeProved`, with a scope
/// comparable to @p scopeId whose deeper end phase 3 does not ignore.
/// @param mb      Resident owning block.
/// @param ruleId  Consumer rule ordinal.
/// @param scopeId Scope of the proposed composition.
/// @param isGoal  True to inspect open goals; false to inspect open integration demands.
/// @return True iff at least one open matching demand or goal remains active.
/// @invariant Read-only; allocates and mints nothing.
/// @see unaryCompositionGoalOpen, UnaryIntegrationProcessor::drainUnaryComposition.
bool UnaryRuleMemory::unaryConsumerHasOpenEntry(const Memory& mb, int32_t ruleId, NameId scopeId, bool isGoal) {
        const auto& store = mb.lbMemory.unaryComposition;
        const auto& consumers = isGoal ? store.consumerGoals : store.consumerDemands;
        const int32_t row = consumers.lookup(ruleId);
        if (row == 0) return false;
        for (int32_t i = 0; i < consumers.runLen(row); ++i) {
            const int64_t key = consumers.valueAt(row, i);
            const StatementKey entry = Codec<StatementKey>::decode(key);
            const bool isLive = isGoal ? (mb.intToBeProved.lookup(key) != 0)
                                       : (mb.overallHashMemory.admissionMapIntegration.lookup(key) != 0);
            if (isLive && mb.nameMap.comparable(scopeId, entry.validity)
                && !mb.phase3IgnoresScope(mb.nameMap.deeperOf(scopeId, entry.validity))) {
                return true;
            }
        }
        return false;
    }

/// @brief Whether a goal-enrolled consumer still serves an open goal.
        /// @details One of its goals must still be registered, with a scope
        /// comparable to the composition scope whose deeper end phase 3 does
        /// not ignore.
        /// @param mb Resident owning block.
        /// @param ruleId Consumer rule ordinal.
        /// @param scopeId Scope of the proposed composition.
        /// @return Whether the composition serves at least one open goal.
bool UnaryRuleMemory::unaryCompositionGoalOpen(Memory& mb, int32_t ruleId, NameId scopeId) {
        return unaryConsumerHasOpenEntry(mb, ruleId, scopeId, true);
    }

}
