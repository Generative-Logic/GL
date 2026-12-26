/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "unary_integration_processor.hpp"
#include "../memory_infra/unary_composition.hpp"
#include "rejected_source_memory.hpp"
#include "theorem_store.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
namespace gl {
namespace {

/// @brief Copy an interned rule or scope string into @p arena.
/// @details Decodes @p id through `decodeView` and materializes an owned `ScratchString` copy so later interning or scratch work cannot invalidate the caller's span.
/// @tparam Interner Interner type exposing `decodeView(int32_t)`.
/// @param arena    Destination string scratch arena.
/// @param interner Source string interner.
/// @param id       Non-zero interned ordinal.
/// @return Owned `ScratchString` copy inside @p arena.
template<class Interner>
ScratchString copyInterned(ScratchArena& arena, const Interner& interner, int32_t id) {
    assert(id != 0 && "copyInterned: invalid interner id");
    const StrSpan view = interner.decodeView(id);
    return ScratchString::copyFrom(arena, view.ptr, view.len);
}

/// @brief Resolve the provenance origin cap for unary composition and transfer writes.
/// @details Selects compressor-mode provenance cap when `parameters.compressor_mode` is active, otherwise returns `parameters.max_origin_per_expr`.
/// @param parameters Active prover parameters.
/// @return Active maximum origins per expression.
int unaryOriginCap(const ProverParameters& parameters) {
    return parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr;
}

/// @brief Unpack the trailing supporting level array stored in a unary rule or source key.
/// @details Reads the 4-byte level count at offset 12 of the binary key blob and copies any level integers into @p out.
/// @param map Unary `sources` or `rules` key set.
/// @param id  1-based ordinal in @p map.
/// @param out Caller buffer of capacity `256`.
/// @return Level count stored at `id`.
int32_t readRuleLevels(const ColdHashSet<BytesKeyStore>& map, int32_t id, int* out) {
    assert(id > 0 && out != nullptr && "readRuleLevels: invalid key id or buffer");
    const StrSpan key = map.keyAt(id);
    int32_t count = 0;
    assert(key.len >= 16);
    std::memcpy(&count, key.ptr + 12, 4);
    assert(count >= 0 && count <= 256 && key.len == 16 + 4 * count);
    if (count > 0) std::memcpy(out, key.ptr + 16, static_cast<size_t>(count) * 4);
    return count;
}

/// @brief Compute packed `(nameId, 2 * arity + negated)` signature of @p atom in `mb.ruleInterner`.
/// @details Uses non-minting `ruleInterner.lookup` on the universal core of @p atom so read-only matching never mutates interner tables.
/// @param mb        Owning block.
/// @param atom      Signed expression span.
/// @param mustExist Asserts `ruleInterner` already contains the core when true.
/// @return Packed signature, or `0` when @p mustExist is false and the core is absent.
int64_t atomSignatureIn(const Memory& mb, StrSpan atom, bool mustExist) {
    assert(atom.len > 0 && "atomSignatureIn: empty atom");
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t arity = getArgsSpans(atom, args, ExecutionParameters::MAX_ARITY);
    const int32_t name = mb.ruleInterner.lookup(extractExpressionUniversalSpan(atom));
    assert((!mustExist || name != 0) && "atomSignatureIn: expected interned expression core");
    return name == 0 ? 0 : packInt32Pair(name, 2 * arity + (atom.ptr[0] == '!' ? 1 : 0));
}

/// @brief Collect active multi-premise shared producers matching `(coreName, arityNeg)` from @p storeBlock.
/// @details Probes `storeBlock.lbMemory.unaryComposition.heads` and filters by premise count `> 1` and active segment eligibility under `mb.theoremStoreCursor`.
/// @param mb                Reader block holding theorem-store stream binding.
/// @param storeBlock        Shared theorem-store block.
/// @param coreName          Universal core name to look up in @p storeBlock.
/// @param arityNeg          Packed `(2 * arity + negated)` key part.
/// @param minSegExclusive   When non-negative, restricts to active segment range `(minSegExclusive, cursor]`; otherwise inspects `segment <= cursor`.
/// @param out               Destination vector receiving active shared producer ordinals.
/// @return Nothing.
void collectSharedProducers(const Memory& mb, const Memory& storeBlock, StrSpan coreName,
                            int32_t arityNeg, int32_t minSegExclusive, PagedVector<int32_t>& out) {
    const int32_t storeCoreId = storeBlock.ruleInterner.lookup(coreName);
    if (storeCoreId == 0) return;
    const auto& sharedUnary = storeBlock.lbMemory.unaryComposition;
    const int32_t sharedFamily = sharedUnary.heads.lookup(packInt32Pair(storeCoreId, arityNeg));
    if (sharedFamily == 0) return;
    for (int32_t i = 0; i < sharedUnary.heads.runLen(sharedFamily); ++i) {
        const int32_t sid = sharedUnary.heads.valueAt(sharedFamily, i);
        if (sharedUnary.ruleInfo[sid - 1].premiseCount <= 1) continue;
        const bool active = minSegExclusive >= 0
            ? mb.theoremStore->storeUnaryRuleActiveInSegmentRange(
                *mb.theoremStoreStream, sid, minSegExclusive, mb.theoremStoreCursor)
            : (mb.theoremStore->storeUnaryRuleSegment(*mb.theoremStoreStream, sid)
                <= mb.theoremStoreCursor);
        if (active) out.push_back(sid);
    }
}

/// @brief Decompose and install a composed or rebuilt unary rule into @p pools and mark `expandedImplications`.
/// @details Calls `decomposeImplicationForInstall` once, inserts the normalized rule into each requested `JoinRuleStore` pool bit, and records the `(rule, scope)` receipt in `mb.expandedImplications`.
/// @param installer         Hash rule installer.
/// @param parameters        Active prover parameters.
/// @param mb                Target block.
/// @param strings           String scratch arena.
/// @param rule              Implication text to decompose and install.
/// @param scope             Validity scope text.
/// @param levels            Supporting levels array.
/// @param levelCount        Number of entries in @p levels.
/// @param expectedPremises  Asserted premise count (`> 0` to assert exact match, `0` to skip).
/// @param pools             Array of `JoinRuleStore` pool bits to receive the rule.
/// @param poolCount         Number of entries in @p pools.
/// @return Nothing.
void installUnaryRuleIntoPools(HashRuleInstaller& installer, const ProverParameters& parameters,
                               Memory& mb, ScratchArena& strings, StrSpan rule, StrSpan scope,
                               const int* levels, int32_t levelCount, int expectedPremises,
                               const int32_t* pools, int32_t poolCount) {
    assert(pools != nullptr && poolCount > 0 && "installUnaryRuleIntoPools: target pools required");
    StrSpan premiseRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    StrSpan remaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    StrSpan head;
    int premiseCount = 0, remainingCount = 0;
    installer.decomposeImplicationForInstall(rule, strings, premiseRun, premiseCount,
        head, remaining, remainingCount);
    assert(expectedPremises == 0 || premiseCount == expectedPremises);
    for (int32_t pi = 0; pi < poolCount; ++pi) {
        installer.addToHashMemory(premiseRun, premiseCount, head, remaining, remainingCount, mb,
            pools[pi], levels, levelCount, rule, parameters.maxIterationNumberVariable,
            parameters.standardMaxSecondaryNumber, false, parameters.minNumOperatorsKey,
            StrSpan("implication", 11), true, rule, scope);
    }
    mb.expandedImplications.mint(LbStatePairKey{
        mb.lbStateInterner.encode(rule), mb.lbStateInterner.encode(scope) });
}

} // namespace
/// @brief Bind inputs for unary integration processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param unaryMemory Borrowed UnaryRuleMemory interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param integrationProcessor Existing shared state or operation interface, borrowed for this component lifetime.
/// @param definitions Borrowed compiled-definition registry; must outlive this component.
/// @return None; construction binds the supplied references.
UnaryIntegrationProcessor::UnaryIntegrationProcessor(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const ProverParameters& parameters, UnaryRuleMemory& unaryMemory, HashRuleInstaller& hashRuleInstaller, RejectedSourceReplay& rejectedSourceReplay, IntegrationProcessor& integrationProcessor, const CompiledDefinitionRegistry& definitions) : integrationProcessor(integrationProcessor), definitions(definitions), canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), parameters(parameters), unaryMemory(unaryMemory), hashRuleInstaller(hashRuleInstaller), rejectedSourceReplay(rejectedSourceReplay) {}

/// @brief Compose producer chains with demanded unary consumers.
    /// @details New rules and newly observed demands enqueue both join roles;
    /// only eligible consumers enter the premise index. New
    /// results enter normal hash-rule installation, then participate in further
    /// joins. Removed roots invalidate the derived closure as a whole; rebuilding
    /// from live independent roots prevents cyclic support from becoming an axiom.
    /// Closure installs share one rule-index staging window. The independent
    /// composition indexes expose each new rule immediately; hash indexes are
    /// flushed once before returning to admission transfer or inference.
    /// A composed implication that is the compact of an open implication
    /// subproof also becomes that compact statement (`publishSubproofCompact`).
    /// @param mb Resident claimed block with flushed rule indexes.
    /// @param output The processing call's internal-mail output channel; a
    ///        published compact statement and its history travel there.
    /// @return Nothing.
void UnaryIntegrationProcessor::drainUnaryComposition(Memory& mb, ColdMail& output) {
        auto& store = mb.lbMemory.unaryComposition;
        assert(!store.publishing && !store.rebuilding);
        ScratchArena& strings = workerStringScratch();
        ScratchArena& pages = workerGenScratch();
        ScratchScope stringFrame(strings);
        if (!store.rebuild.empty()) {
            store.rebuilding = true;
            LbArena removalArena(&staticMemory());
            DirtyState dirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> visited(&removalArena, &dirty);
            const int32_t allPools[] = {JoinRuleStore::kPoolAll, JoinRuleStore::kPoolLocal,
                JoinRuleStore::kPoolNewLocal, JoinRuleStore::kPoolMailed};
            for (int32_t i = 1; i <= store.generated.count(); ++i) {
                ScratchScope row(strings);
                const auto owner = Codec<StatementKey>::decode(store.generated.keyAt(i));
                const ScratchString proof = copyInterned(strings, mb.ruleInterner, owner.orig);
                const ScratchString scope = copyInterned(strings, mb.nameMap, owner.validity);
                for (const int32_t pool : allPools)
                    hashRuleInstaller.removeRuleFromHashMemory(mb, pool, proof, scope, visited, true);
                mb.expandedImplications.erase(LbStatePairKey{
                    mb.lbStateInterner.lookup(proof), mb.lbStateInterner.lookup(scope)});
            }
            gl::HashRuleInstaller::finishRuleRemovals(mb, pages);
            // An independently installed rule may have exactly the same owner
            // text as a generated rule. Restore its active supports after the
            // shared owner was removed, preserving local versus mail routing.
            const int32_t localPools[] = {JoinRuleStore::kPoolAll, JoinRuleStore::kPoolLocal,
                JoinRuleStore::kPoolNewLocal};
            const int32_t mailedPools[] = {JoinRuleStore::kPoolAll, JoinRuleStore::kPoolMailed};
            for (int32_t i = 1; i <= store.sources.count(); ++i) {
                if (!store.sourceActive[i-1]) continue;
                ScratchScope row(strings);
                int32_t parentId;
                std::memcpy(&parentId, store.sources.keyAt(i).ptr, 4);
                const UnaryRuleInfo source = store.sourceInfo[i-1];
                if (store.generated.lookup(packRuleOwner(parentId, source.scope)) == 0) continue;
                const ScratchString proof = copyInterned(strings, mb.ruleInterner, parentId);
                const ScratchString scope = copyInterned(strings, mb.nameMap, source.scope);
                // A closed theorem's rule lives in the block's stream store and
                // is never reinstalled into the block (D-663).
                if ((source.local & UnaryRuleInfo::kSharedOnly) != 0) {
                    assert(theoremStoreMode() == 1 && mb.theoremStore != nullptr
                        && mb.theoremStore->holdsRule(*mb.theoremStoreStream,
                            mb.ruleInterner.decodeView(source.proof))
                        && "shared unary support requires its source ownership catalog");
                    continue;
                }
                int levels[256];
                const int levelCount = readRuleLevels(store.sources, i, levels);
                const bool isLocal = (source.local & UnaryRuleInfo::kLocal) != 0;
                installUnaryRuleIntoPools(hashRuleInstaller, parameters, mb, strings, proof, scope,
                    levels, levelCount, 0, isLocal ? localPools : mailedPools, isLocal ? 3 : 2);
            }
            store.resetDerived();
            store.publishing = true;
            for (int32_t i = 1; i <= store.sources.count(); ++i) {
                if (!store.sourceActive[i-1]) continue;
                ScratchScope row(strings);
                const UnaryRuleInfo source = store.sourceInfo[i-1];
                const ScratchString premise = copyInterned(strings, mb.ruleInterner, source.premise);
                const ScratchString head = copyInterned(strings, mb.ruleInterner, source.head);
                const ScratchString proof = copyInterned(strings, mb.ruleInterner, source.proof);
                const ScratchString scope = copyInterned(strings, mb.nameMap, source.scope);
                int levels[256];
                const int n = readRuleLevels(store.sources, i, levels);
                store.publishingOwner = packRuleOwner(source.proof, source.scope);
                StrSpan premiseRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                const int premiseCount=splitByCharSpans(premise,'\n',premiseRun,ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
                assert(premiseCount==source.premiseCount);
                unaryMemory.rememberUnaryImplication(mb, premiseRun, premiseCount, head, proof, proof, scope, levels, n,
                    (source.local & UnaryRuleInfo::kLocal) != 0,
                    (source.local & UnaryRuleInfo::kSharedOnly) != 0);
            }
            store.publishing = false;
            store.publishingOwner = 0;
        }
        unaryMemory.wakeUnaryCompositionDemands(mb);
        unaryMemory.wakeUnaryCompositionGoals(mb);
        const bool readsSharedMultiPremise = theoremStoreMode() == 1
            && mb.theoremStore != nullptr && mb.theoremStoreStream != nullptr
            && !mb.theoremStore->hasCompressionExclusion()
            && mb.theoremStoreCursor > 0;
        const Memory* storeBlock = readsSharedMultiPremise
            ? mb.theoremStore->storeBlock(*mb.theoremStoreStream) : nullptr;
        const bool needsSharedSegmentWalk = readsSharedMultiPremise && storeBlock != nullptr
            && mb.theoremStoreCursor > store.walkedStoreSegment;
        if (store.pending.empty() && !needsSharedSegmentWalk) return;
        RT_SCOPE_HERE("UNARY_COMPOSITION");
        assert(mb.ruleStagingArmDepth == 0);
        ScratchScope stagingFrame(pages);
        ++mb.ruleStagingArmDepth;
        int32_t installed = 0;
        const auto composeEndpoints = [&](StrSpan a, int32_t leftPremiseCount, StrSpan b,
                StrSpan leftProof, NameId leftScopeId, StrSpan leftScope,
                const int* leftLevels, int32_t leftLevelCount, int32_t rightId) {
            const UnaryRuleInfo right = store.ruleInfo[rightId-1];
            assert(right.premiseCount==1);
            if (!mb.nameMap.comparable(leftScopeId, right.scope)) return;
            const NameId scopeId = mb.nameMap.deeperOf(leftScopeId, right.scope);
            if (mb.phase3IgnoresScope(scopeId)) return;
            if (!UnaryRuleMemory::unaryConsumerHasOpenEntry(mb, rightId, scopeId, false)
                && !UnaryRuleMemory::unaryConsumerHasOpenEntry(mb, rightId, scopeId, true)) return;
            const ScratchString c = copyInterned(strings, mb.ruleInterner, right.premise);
            const ScratchString d = copyInterned(strings, mb.ruleInterner, right.head);
            ScratchString premise, head;
            StrSpan producerPremises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            const int producerCount=splitByCharSpans(a,'\n',producerPremises,ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
            assert(producerCount==leftPremiseCount);
            if (composeImplicationChain(strings,producerPremises,producerCount,b,c,d,premise,head)==UnaryCompositionMatch::incompatible) return;
            if (equalSpans(premise,head)) return;
            int levelRun[256], otherLevels[256];
            int levelCount = leftLevelCount;
            for (int32_t i = 0; i < leftLevelCount; ++i) levelRun[i] = leftLevels[i];
            const int otherCount = readRuleLevels(store.rules, rightId, otherLevels);
            for(int i=0;i<otherCount;++i) levelCount=insertLevelSorted(levelRun,levelCount,otherLevels[i],256);
            int32_t key[260]={mb.ruleInterner.encode(premise),mb.ruleInterner.encode(head),scopeId,levelCount};
            for(int i=0;i<levelCount;++i)key[4+i]=levelRun[i];
            if(store.rules.lookup(StrSpan(reinterpret_cast<const char*>(key),(4+levelCount)*4))!=0)return;

            StrSpan resultPremises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            const int resultCount=splitByCharSpans(premise,'\n',resultPremises,ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
            assert(resultCount==producerCount);
            const ScratchString resultStorage=gl::ImplicationBuilder::reconstructImplicationFullBindScratch(strings,resultPremises,resultCount,head);
            const StrSpan result(resultStorage);
            const ScratchString scope = copyInterned(strings, mb.nameMap, scopeId);
            const ScratchString rightProof = copyInterned(strings, mb.ruleInterner, right.proof);
            const ScratchString rightScope = copyInterned(strings, mb.nameMap, right.scope);
            if(parameters.trackHistory) {
                const OriginDep dependencies[2]={{leftProof,leftScope},{rightProof,rightScope}};
                const int originCap = unaryOriginCap(parameters);
                addOriginEncoded(mb.exprOriginMap,mb.originInterner,result,scope,
                    OriginTag::implicationComposition,dependencies,2,originCap);
                // Installed rules do not enter the statement delta. Their
                // proof rows must ship directly with the derived facts' mail
                // so a recipient can resolve the cited rule (I-64).
                mb.addMailOutOrigin(result,scope,OriginTag::implicationComposition,
                    dependencies,2,originCap);
            }
            store.generated.mint(packRuleOwner(mb.ruleInterner.encode(result),scopeId));
            store.publishing=true;
            store.publishingOwner=packRuleOwner(mb.ruleInterner.encode(result),scopeId);
            const int32_t pools[] = {JoinRuleStore::kPoolAll, JoinRuleStore::kPoolLocal, JoinRuleStore::kPoolNewLocal};
            installUnaryRuleIntoPools(hashRuleInstaller, parameters, mb, strings, result, scope,
                levelRun, levelCount, producerCount, pools, 3);
            store.publishing=false;
            store.publishingOwner=0;
            ++installed;
            publishSubproofCompact(mb,output,result,scopeId,levelRun,levelCount);
        };
        const auto compose = [&](int32_t leftId, int32_t rightId) {
            ScratchScope pairFrame(strings);
            if (!unaryMemory.unaryRuleAvailable(mb, leftId)
                || !unaryMemory.unaryRuleAvailable(mb, rightId)) return;
            const UnaryRuleInfo left = store.ruleInfo[leftId-1];
            int leftLevels[256];
            const int leftLevelCount = readRuleLevels(store.rules, leftId, leftLevels);
            const ScratchString a = copyInterned(strings, mb.ruleInterner, left.premise);
            const ScratchString b = copyInterned(strings, mb.ruleInterner, left.head);
            const ScratchString leftProof = copyInterned(strings, mb.ruleInterner, left.proof);
            const ScratchString leftScope = copyInterned(strings, mb.nameMap, left.scope);
            composeEndpoints(StrSpan(a), left.premiseCount, StrSpan(b),
                StrSpan(leftProof), left.scope, StrSpan(leftScope),
                leftLevels, leftLevelCount, rightId);
        };
        const auto composeSharedLeft = [&](int32_t sharedLeftId, int32_t rightId) {
            assert(storeBlock != nullptr);
            ScratchScope pairFrame(strings);
            int32_t activeProofId = 0;
            if (!mb.theoremStore->storeUnaryRuleAvailable(*mb.theoremStoreStream, sharedLeftId,
                    mb.theoremStoreCursor, &activeProofId)
                || !unaryMemory.unaryRuleAvailable(mb, rightId)) {
                return;
            }
            assert(activeProofId > 0 && "composeSharedLeft: active proof id required");
            const auto& sharedUnary = storeBlock->lbMemory.unaryComposition;
            const UnaryRuleInfo left = sharedUnary.ruleInfo[sharedLeftId - 1];
            assert(left.premiseCount > 1 && left.scope == NameMap::MAIN_ID);
            const ScratchString a = copyInterned(strings, storeBlock->ruleInterner, left.premise);
            const ScratchString b = copyInterned(strings, storeBlock->ruleInterner, left.head);
            const ScratchString leftProof = copyInterned(strings, storeBlock->ruleInterner, activeProofId);
            const StrSpan sKey = sharedUnary.rules.keyAt(sharedLeftId);
            int32_t leftLevelCount = 0;
            assert(sKey.len >= 16);
            std::memcpy(&leftLevelCount, sKey.ptr + 12, 4);
            assert(leftLevelCount == 0 && sKey.len == 16);
            composeEndpoints(StrSpan(a), left.premiseCount, StrSpan(b),
                StrSpan(leftProof), NameMap::MAIN_ID, StrSpan("main", 4),
                nullptr, 0, rightId);
        };
        if (needsSharedSegmentWalk) {
            if (!store.premises.empty()) {
                const int32_t keyN = store.premises.inner().count();
                DirtyState keyDirty = DirtyState::Clean;
                PagedVector<int64_t> sigKeys(&pages, &keyDirty);
                for (int32_t i = 1; i <= keyN; ++i)
                    sigKeys.push_back(store.premises.keyAt(i));
                const auto keyLess = [&](int32_t a, int32_t b) {
                    const uint64_t ka = static_cast<uint64_t>(sigKeys[a]);
                    const uint64_t kb = static_cast<uint64_t>(sigKeys[b]);
                    const StrSpan ca = mb.ruleInterner.decodeView(static_cast<int32_t>(ka >> 32));
                    const StrSpan cb = mb.ruleInterner.decodeView(static_cast<int32_t>(kb >> 32));
                    const int cmp = compareSpans(ca, cb);
                    if (cmp != 0) return cmp < 0;
                    return static_cast<int32_t>(static_cast<uint32_t>(ka))
                         < static_cast<int32_t>(static_cast<uint32_t>(kb));
                };
                ChunkSortedOrdinals<decltype(keyLess)> keyOrder(pages, keyN, 0, keyLess);
                for (int32_t ki = 0; ki < keyN; ++ki) {
                    const int64_t sigKey = sigKeys[keyOrder.next()];
                    const uint64_t usig = static_cast<uint64_t>(sigKey);
                    const int32_t localCoreId = static_cast<int32_t>(usig >> 32);
                    const int32_t arityNeg = static_cast<int32_t>(static_cast<uint32_t>(usig));
                    const int32_t localRow = store.premises.lookup(sigKey);
                    assert(localRow != 0);
                    PagedVector<int32_t> sharedProducers(&pages, &keyDirty), consumers(&pages, &keyDirty);
                    collectSharedProducers(mb, *storeBlock, mb.ruleInterner.decodeView(localCoreId),
                        arityNeg, store.walkedStoreSegment, sharedProducers);
                    if (sharedProducers.empty()) continue;
                    for (int32_t j = 0; j < store.premises.runLen(localRow); ++j)
                        consumers.push_back(store.premises.valueAt(localRow, j));
                    for (int32_t pi = 0; pi < sharedProducers.size(); ++pi)
                        for (int32_t ci = 0; ci < consumers.size(); ++ci)
                            composeSharedLeft(sharedProducers[pi], consumers[ci]);
                }
            }
            store.walkedStoreSegment = mb.theoremStoreCursor;
        }
        for(int32_t at=0;at<store.pending.size();++at) {
            const int32_t id=store.pending[at];
            const UnaryRuleInfo info=store.ruleInfo[id-1];
            const bool consumer=store.consumerDemands.lookup(id)!=0 || store.consumerGoals.lookup(id)!=0;
            const int32_t producerKey = consumer
                ? store.heads.lookup(atomSignatureIn(mb, mb.ruleInterner.decodeView(info.premise), true)) : 0;
            const int32_t consumerKey = store.premises.lookup(
                atomSignatureIn(mb, mb.ruleInterner.decodeView(info.head), true));
            DirtyState dirty=DirtyState::Clean;
            PagedVector<int32_t> producers(&pages,&dirty),consumers(&pages,&dirty),sharedProducers(&pages,&dirty);
            if(producerKey) for(int32_t i=0;i<store.heads.runLen(producerKey);++i)
                producers.push_back(store.heads.valueAt(producerKey,i));
            if(consumerKey) for(int32_t i=0;i<store.premises.runLen(consumerKey);++i)
                consumers.push_back(store.premises.valueAt(consumerKey,i));
            if (consumer && readsSharedMultiPremise && storeBlock != nullptr) {
                const StrSpan premAtom = mb.ruleInterner.decodeView(info.premise);
                StrSpan argsBuf[ExecutionParameters::MAX_ARITY];
                const int32_t pArity = getArgsSpans(premAtom, argsBuf, ExecutionParameters::MAX_ARITY);
                collectSharedProducers(mb, *storeBlock, extractExpressionUniversalSpan(premAtom),
                    2 * pArity + (premAtom.ptr[0] == '!' ? 1 : 0), -1, sharedProducers);
            }
            for(int32_t i=0;i<producers.size();++i)compose(producers[i],id);
            for(int32_t i=0;i<sharedProducers.size();++i)composeSharedLeft(sharedProducers[i],id);
            for(int32_t i=0;i<consumers.size();++i)compose(id,consumers[i]);
        }
        store.pending.clear();
        assert(mb.ruleStagingArmDepth == 1);
        --mb.ruleStagingArmDepth;
        gl::HashRuleIndex::closeRuleIndexStaging(mb);
        // Composed rules can conclude an open goal; CNFE visits them for every
        // goal now, as the door does after its own implication installs.
        if (installed > 0) {
            RT_SCOPE_HERE("UNARY_COMPOSITION_GOAL_RESCAN");
            integrationProcessor.rescanGoalsAgainstNewChains(mb);
        }
    }

/// @brief Publish the compact statement of an open implication subproof that a
///        composed implication proves.
    /// @details
    /// A composed implication lives as hash-memory rules only, and a goal
    /// closes only from a statement. When the composed implication is, byte
    /// for byte, the rule-form expansion of the compact `(implication<N>[...])`
    /// of an open implication subproof (a bare payload or the bare part of a
    /// goal-driven `<goal>_subproof_<bare>` payload) whose parent scope is the
    /// composition's scope or lies inside it, that compact is published at the
    /// composition's scope: a `compilation` history row citing the composed
    /// implication, the composition's levels, the statement on the internal
    /// output channel. The absorb registers it; the subproof's known-part
    /// retirement then wipes the subproof (`retireSettledImplicationSubproofs`),
    /// and the compact's consumers cite the compilation. One compact is
    /// published per composed implication; without a matching open subproof
    /// nothing is published. Heap-free: the scope and compact copies and the
    /// expansion ride the string tier, reclaimed at return.
    /// @param mb Resident claimed block that installed the composed implication.
    /// @param output The processing call's internal-mail output channel.
    /// @param composed The composed implication in rule form (`u_`-prefixed fixed
    ///        arguments, every other variable bound at its first premise).
    /// @param scopeId The composition's scope.
    /// @param levels Ascending supporting levels of the composition.
    /// @param levelCount Number of supporting levels.
    /// @return Nothing.
    /// @invariant Every prepared implication payload has its compiled entity of
    ///            category `implication` (asserted).
void UnaryIntegrationProcessor::publishSubproofCompact(Memory& mb, ColdMail& output, StrSpan composed,
    NameId scopeId, const int* levels, int32_t levelCount) {
    if (mb.integrationPrepared.count() == 0) return;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    ImplicationSubproofs::forEachPreparedImplicationSubproof(mb, strings, /*wantOpen=*/true, /*bareOnly=*/false,
        [&](NameId, NameId parent, StrSpan bare, StrSpan, StrSpan) {
            ScratchScope row(strings);
            // The composed implication holds at the subproof's parent.
            if (!mb.nameMap.comparable(scopeId, parent) || mb.nameMap.deeperOf(scopeId, parent) != parent)
                return true;
            // The compact's expansion in rule form, built as the composition
            // builds its result: fixed arguments `u_`-prefixed, bound variables
            // renamed by first occurrence (`normalizeCompositionChain`).
            const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(bare));
            assert(entity != nullptr && entity->category == EntityCategory::Implication && entity->elements.size() >= 2
                && "a prepared implication subproof names a compiled implication");
            const int32_t elementCount = entity->elements.size();
            // A composition holds at most the storage cap of premises and its
            // head; a longer implication is a different implication.
            if (elementCount > ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS) return true;
            const ScratchString compactU = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings, bare);
            StrSpan formal[ExecutionParameters::MAX_ARITY], actual[ExecutionParameters::MAX_ARITY];
            const int32_t arity = getArgsSpans(entity->signature, formal, ExecutionParameters::MAX_ARITY);
            assert(getArgsSpans(StrSpan(compactU), actual, ExecutionParameters::MAX_ARITY) == arity);
            StrReplacement mapping[ExecutionParameters::MAX_ARITY];
            for (int32_t i = 0; i < arity; ++i) mapping[i] = {formal[i], actual[i]};
            StrSpan elements[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
            for (int32_t i = 0; i < elementCount; ++i)
                elements[i] = replaceKeysScratch(strings, entity->elements[i], mapping, arity);
            ScratchString chain, head;
            normalizeCompositionChain(strings, elements, elementCount - 1, elements[elementCount - 1], chain, head);
            StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            const int32_t premiseCount = splitByCharSpans(StrSpan(chain), '\n', premises,
                ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
            assert(premiseCount == elementCount - 1);
            const ScratchString expansion = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                strings, premises, premiseCount, StrSpan(head));
            if (!equalSpans(StrSpan(expansion), composed)) return true;
            // Copies before the NameMap and origin mints below.
            const StrSpan scopeView = mb.nameMap.decodeView(scopeId);
            const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            const ScratchString compact = ScratchString::copyFrom(strings, bare.ptr, bare.len);
            if (parameters.trackHistory) {
                const int cap = unaryOriginCap(parameters);
                const OriginDep dependency{composed, StrSpan(scope)};
                addOriginEncoded(mb.exprOriginMap, mb.originInterner, StrSpan(compact), StrSpan(scope),
                    OriginTag::compilation, &dependency, 1, cap);
                mb.addMailOutOrigin(StrSpan(compact), StrSpan(scope), OriginTag::compilation, &dependency, 1, cap);
                addInternalMailOrigin(output, mb.originInterner, StrSpan(compact), StrSpan(scope),
                    OriginTag::compilation, &dependency, 1, cap);
            }
            insertInternalStatement(output, mb.nameMap, StrSpan(compact), StrSpan(scope), levels, levelCount);
            setInternalDisintegrationSignal(output, mb.nameMap, StrSpan(compact), StrSpan(scope),
                false, false, 0, false, false, false, true);
            mb.mutatedThisBurst = true;
            mb.hasWork = true;
            return false;
        });
}

/// @brief Emit demanded variable-copy equalities for positive equality premises in a matching rule.
/// @details Scans every `\n`-delimited premise atom of @p premise under Hash mode, substitutes @p mapping, and for each positive `(=[marker, u_term])` or `(=[u_term, marker])` lacking an existing non-singleton class at @p scopeId (skipping anchor arguments on shared premise blocks at `main`) mails `(=[term, term_copy])` into `mb.sameIterationInternalMail` with `OriginTag::variableCopy` history when tracked.
/// @param mb                   Owning reader block.
/// @param strings              String scratch arena owned by the caller.
/// @param pages                Page scratch arena owned by the caller.
/// @param premise              Normalized `\n`-separated premise chain.
/// @param expectedPremiseCount Asserted premise count matching `rule.premiseCount`.
/// @param scopeId              Target deepest compatible validity scope id.
/// @param scope                Copied spelling of @p scopeId on @p strings.
/// @param mapping              Substitution bindings produced by `matchUnaryAdmissionHead`.
/// @param mappingCount         Number of entries in @p mapping.
/// @return Nothing.
/// @invariant Zero heap allocation; @p scope must stay alive across NameMap mints.
/// @see transferUnaryIntegrationDemands, UnaryRuleInfo::kHasPositiveEqPremise.
void UnaryIntegrationProcessor::requestEqualityAliasesForDemand(Memory& mb,
        ScratchArena& strings, ScratchArena& pages, StrSpan premise,
        int32_t expectedPremiseCount, NameId scopeId, StrSpan scope,
        const StrReplacement* mapping, int32_t mappingCount) {
        StrSpan premiseRun[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        const int chainCount = splitByCharSpans(premise, '\n', premiseRun, ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        assert(chainCount == expectedPremiseCount);
        // A join batch requests no alias: the join binds two variables
        // to one name (D-863).
        for (int pi = 0; parameters.inference_engine == InferenceEngine::hash && pi < chainCount; ++pi) {
            if (premiseRun[pi].ptr[0] == '!' || !equalSpans(
                extractExpressionUniversalSpan(premiseRun[pi]), StrSpan("=", 1))) continue;
            const ScratchString equality = replaceKeysScratch(strings, premiseRun[pi], mapping, mappingCount);
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            assert(getArgsSpans(equality, arguments, ExecutionParameters::MAX_ARITY) == 2);
            const bool firstMarker = equalSpans(arguments[0], StrSpan("marker", 6));
            const bool secondMarker = equalSpans(arguments[1], StrSpan("marker", 6));
            if (firstMarker == secondMarker) continue;
            const StrSpan fixed = arguments[firstMarker ? 1 : 0];
            if (!startsWithSpan(fixed, "u_", 2)) continue;
            assert(fixed.len > 2);
            // Fixed source parameters are available at the source
            // scope; substituted demand parameters at the demand scope.
            // Their deeper compatible scope contains both contexts.
            const StrSpan term(fixed.ptr + 2, fixed.len - 2);
            if (mb.sharedPremiseBlock && scopeId == NameMap::MAIN_ID
                && isBlockAnchorArgument(mb, term)) {
                continue;
            }
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            const NameId termId = mb.nameMap.lookup(term);
            const int bucket = mb.canonicalEquivalenceClassesMap.lookup(scopeId);
            bool hasEquality = false;
            if (termId != 0 && bucket != 0) {
                for (int ci = 0; ci < mb.canonicalEquivalenceClassesMap.runLen(bucket); ++ci) {
                    ScratchScope viewFrame(pages);
                    int length = 0;
                    const char* bytes = mb.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, ci, length, pages);
                    const EquivalenceClassView view{bytes, length};
                    if (classHasMember(view, termId)) {
                        assert(view.memberCount() > 1);
                        hasEquality = true;
                        break;
                    }
                }
            }
            if (hasEquality) continue;
            const ScratchString copy = concatScratch(strings,
                { StrSpan("(=[", 3), term, StrSpan(",", 1), term, StrSpan("_copy])", 7) });
            const int levels[] = { mb.level };
            insertInternalStatement(mb.sameIterationInternalMail, mb.nameMap, copy, scope, levels, 1);
            if (parameters.trackHistory) {
                const int cap = unaryOriginCap(parameters);
                addInternalMailOrigin(mb.sameIterationInternalMail, mb.originInterner, copy, scope,
                    OriginTag::variableCopy, nullptr, 0, cap);
            }
            mb.mutatedThisBurst = true;
            mb.hasWork = true;
        }
    }

/// @brief Transfer unary witness demands and request demanded equality copies.
    /// @details The marked head argument becomes u_marker for matching; exactly
    /// one other non-u_ digit argument remains. A successful substitution must
    /// determine every premise argument and preserve the same marked witness.
    /// Complete producer chains additionally request an existing fixed argument's
    /// alias when a positive equality connects it to the demanded marker. Other
    /// premises remain firing obligations. Copies use the deepest compatible
    /// scope and the ordinary variable-copy mail and provenance contract.
    /// In a join batch no alias is requested: the join
    /// binds two variables to one name (D-863).
    /// Receipts process each rule/demand pair once and are cleared with closure
    /// invalidation. The original integration instruction is never modified.
    /// Every effect follows a receipt mint, and a walk mints a receipt for each
    /// pair it can match. A walk is therefore skipped while the demand key set
    /// and the rule registry (whose reset also clears the receipts) have gained
    /// no key since the previous walk started: it would visit receipted pairs
    /// only. Erased demands only shrink that pair set.
    /// @param mb Owning block with current rule and instruction registries.
    /// @return Nothing.
void UnaryIntegrationProcessor::transferUnaryIntegrationDemands(Memory& mb) {
        if (parameters.ban_disintegration || mb.overallHashMemory.admissionMapIntegration.empty()) return;
        auto& store=mb.lbMemory.unaryComposition;
        const bool hashMode = parameters.inference_engine == InferenceEngine::hash;
        const bool readsSharedMultiPremise = theoremStoreMode() == 1
            && mb.theoremStore != nullptr && mb.theoremStoreStream != nullptr
            && !mb.theoremStore->hasCompressionExclusion()
            && mb.theoremStoreCursor > 0;
        const bool hashReadsSharedEq = readsSharedMultiPremise && hashMode;
        const int32_t storeSeg = hashReadsSharedEq ? mb.theoremStoreCursor : 0;
        const bool newSharedEq = hashReadsSharedEq
            && mb.theoremStore->hasPositiveEqMultiPremiseAfter(
                *mb.theoremStoreStream, store.transferStoreSegment, storeSeg);
        const uint32_t demandEpoch=mb.overallHashMemory.admissionMapIntegration.inner().insertEpoch();
        const uint32_t ruleEpoch=store.rules.insertEpoch();
        if (store.transferWalked && demandEpoch == store.transferDemandEpoch && !newSharedEq) {
            if (ruleEpoch == store.transferRuleEpoch) {
                store.transferStoreSegment = storeSeg;
                return;
            }
            if (mb.theoremStore == nullptr || !mb.theoremStore->hasWithdrawals()) {
                bool anyRelevant = false;
                const int32_t totalRules = store.ruleInfo.size();
                for (int32_t r = store.transferRuleCount; r < totalRules; ++r) {
                    const UnaryRuleInfo& ri = store.ruleInfo[r];
                    if (ri.premiseCount == 1
                        || (hashMode && (ri.local & UnaryRuleInfo::kHasPositiveEqPremise) != 0)) {
                        anyRelevant = true;
                        break;
                    }
                }
                if (!anyRelevant) {
                    store.transferRuleEpoch = ruleEpoch;
                    store.transferRuleCount = totalRules;
                    store.transferStoreSegment = storeSeg;
                    return;
                }
            }
        }
        store.transferWalked=true;
        store.transferDemandEpoch=demandEpoch;
        store.transferRuleEpoch=ruleEpoch;
        store.transferRuleCount=store.ruleInfo.size();
        store.transferStoreSegment=storeSeg;
        const bool checkSharedEq = hashReadsSharedEq
            && mb.theoremStore->hasPositiveEqMultiPremiseAfter(*mb.theoremStoreStream, 0, storeSeg);
        const Memory* storeBlock = checkSharedEq
            ? mb.theoremStore->storeBlock(*mb.theoremStoreStream) : nullptr;
        ScratchArena& strings = workerStringScratch();
        ScratchArena& pages = workerGenScratch();
        RT_SCOPE_HERE("CNFE_ADMISSION_TRANSFER");
        const int32_t demandCount=mb.overallHashMemory.admissionMapIntegration.count();
        for(int32_t demandId=1;demandId<=demandCount;++demandId) {
            ScratchScope demandFrame(strings);
            const int64_t demandKey=mb.overallHashMemory.admissionMapIntegration.keyAt(demandId);
            const StatementKey demand=Codec<StatementKey>::decode(demandKey);
            const ScratchString demandText = copyInterned(strings, mb.templateInterner, demand.orig);
            const StrSpan demandSpan(demandText);
            assert(demandSpan.len > 0 && "transferUnaryIntegrationDemands: empty demand");
            StrSpan demandArgs[ExecutionParameters::MAX_ARITY];
            const int32_t demandArity = getArgsSpans(demandSpan, demandArgs, ExecutionParameters::MAX_ARITY);
            const StrSpan demandCore = extractExpressionUniversalSpan(demandSpan);
            const int32_t demandArityNeg = 2 * demandArity + (demandSpan.ptr[0] == '!' ? 1 : 0);

            const int32_t localCoreId = mb.ruleInterner.lookup(demandCore);
            const int32_t family = localCoreId == 0 ? 0
                : store.heads.lookup(packInt32Pair(localCoreId, demandArityNeg));
            if (family != 0) {
                const int32_t candidateCount=store.heads.runLen(family);
                for(int32_t candidate=0;candidate<candidateCount;++candidate) {
                    ScratchScope candidateFrame(strings);
                    const int32_t id=store.heads.valueAt(family,candidate);
                    if (!unaryMemory.unaryRuleAvailable(mb, id)) continue;
                    char receipt[12];std::memcpy(receipt,&demandKey,8);std::memcpy(receipt+8,&id,4);
                    if(store.admissionTransfers.lookup(StrSpan(receipt,12))!=0)continue;
                    store.admissionTransfers.mint(StrSpan(receipt,12));
                    const UnaryRuleInfo rule=store.ruleInfo[id-1];
                    if(!mb.nameMap.comparable(rule.scope,demand.validity))continue;
                    const NameId scopeId=mb.nameMap.deeperOf(rule.scope,demand.validity);
                    if(mb.phase3IgnoresScope(scopeId))continue;
                    const ScratchString head = copyInterned(strings, mb.ruleInterner, rule.head);
                    StrReplacement mapping[ExecutionParameters::MAX_ARITY];int32_t mappingCount=0;StrSpan witness;
                    if(!unaryMemory.matchUnaryAdmissionHead(head,demandText,mapping,mappingCount,witness))continue;
                    const bool needsAliases = hashMode && (rule.local & UnaryRuleInfo::kHasPositiveEqPremise) != 0;
                    if (!needsAliases && rule.premiseCount != 1) continue;
                    const ScratchString premise = copyInterned(strings, mb.ruleInterner, rule.premise);
                    const ScratchString scope = copyInterned(strings, mb.nameMap, scopeId);
                    if (needsAliases) {
                        requestEqualityAliasesForDemand(mb, strings, pages, StrSpan(premise), rule.premiseCount,
                            scopeId, StrSpan(scope), mapping, mappingCount);
                    }
                    if(rule.premiseCount!=1)continue;
                    const ScratchString instantiated=replaceKeysScratch(strings,premise,mapping,mappingCount);
                    StrSpan premiseArgs[ExecutionParameters::MAX_ARITY];
                    const int premiseCount=getArgsSpans(instantiated,premiseArgs,ExecutionParameters::MAX_ARITY);
                    bool hasMarker=false,determined=true;
                    for(int i=0;i<premiseCount;++i) {
                        const bool isMarker=equalSpans(premiseArgs[i],StrSpan("marker",6));
                        hasMarker|=isMarker;
                        determined&=isMarker || startsWithSpan(premiseArgs[i],"u_",2);
                    }
                    if(!hasMarker || !determined)continue;
                    // The admission key is marked, but its value retains an
                    // ordinary rule premise: a numeric free placeholder and the
                    // explicit fixed-argument run consumed by witness replay.
                    const StrReplacement restoreWitness[1]={{StrSpan("marker",6),witness}};
                    const ScratchString bindingPremise=replaceKeysScratch(strings,instantiated,restoreWitness,1);
                    const StrSpan bindingChain[1]={bindingPremise};
                    StrSpan fixed[ExecutionParameters::MAX_ADMISSION_REM_ARGS];int fixedCount=0;
                    const int bindingCount=getArgsSpans(bindingPremise,premiseArgs,ExecutionParameters::MAX_ARITY);
                    for(int i=0;i<bindingCount;++i)if(startsWithSpan(premiseArgs[i],"u_",2)) {
                        const StrSpan value(premiseArgs[i].ptr+2,premiseArgs[i].len-2);
                        bool repeated=false;
                        for(int j=0;j<fixedCount;++j)repeated|=equalSpans(fixed[j],value);
                        if(!repeated){assert(fixedCount<ExecutionParameters::MAX_ADMISSION_REM_ARGS);fixed[fixedCount++]=value;}
                    }
                    std::sort(fixed,fixed+fixedCount,[](StrSpan a,StrSpan b){return compareSpans(a,b)<0;});
                    StrSpan normalized[1], normalizedFixed[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                    bool excludedAnchor=false;
                    const int normalizedFixedCount=canonicalTemplates.canonicalAdmissionChain(mb,bindingChain,1,fixed,fixedCount,
                        scopeId,strings,normalized,normalizedFixed,excludedAnchor);
                    const int normalizedCount=getArgsSpans(normalized[0],premiseArgs,ExecutionParameters::MAX_ARITY);
                    StrSpan freeWitness;int freeCount=0;
                    for(int i=0;i<normalizedCount;++i) {
                        bool isFixed=false;
                        for(int j=0;j<normalizedFixedCount;++j)isFixed|=equalSpans(premiseArgs[i],normalizedFixed[j]);
                        if(isFixed)continue;
                        if(freeCount==0){freeWitness=premiseArgs[i];freeCount=1;}
                        else assert(equalSpans(freeWitness,premiseArgs[i]) && "unary admission has multiple undetermined arguments");
                    }
                    assert(freeCount==1 && "unary admission lost its witness placeholder");
                    const StrReplacement markWitness[1]={{freeWitness,StrSpan("marker",6)}};
                    const ScratchString marked=replaceKeysScratch(strings,normalized[0],markWitness,1);
                    const int64_t key=mintTemplateKey(mb.templateInterner,mb.nameMap,marked,scope);
                    const int32_t oldId=mb.overallHashMemory.admissionMap.lookup(key);
                    const int32_t oldCount=oldId==0 ? 0:mb.overallHashMemory.admissionMap.runLen(oldId);
                    const int32_t premiseId=mb.valueInterner.encode(normalized[0]);
                    int32_t fixedIds[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
                    for(int i=0;i<normalizedFixedCount;++i)fixedIds[i]=mb.valueInterner.encode(normalizedFixed[i]);
                    insertAdmissionIdsBlob(mb.overallHashMemory.admissionMap,key,
                        parameters.maxIterationNumberVariable,parameters.standardMaxSecondaryNumber,uint8_t(0),
                        &premiseId,1,fixedIds,normalizedFixedCount,mb.valueInterner,pages);
                    if(mb.overallHashMemory.admissionMap.runLen(mb.overallHashMemory.admissionMap.lookup(key))==oldCount)continue;
                    mb.lbMemory.canonicalUses.algebraDemands.changed(key);
                    rejectedSourceReplay.revisitRejected2(marked,mb,scope);
                }
            }

            if (checkSharedEq && storeBlock != nullptr) {
                const int32_t storeCoreId = storeBlock->ruleInterner.lookup(demandCore);
                if (storeCoreId != 0) {
                    const auto& sharedUnary = storeBlock->lbMemory.unaryComposition;
                    const int32_t sharedFamily = sharedUnary.heads.lookup(
                        packInt32Pair(storeCoreId, demandArityNeg));
                    if (sharedFamily != 0) {
                        const int32_t sharedCount = sharedUnary.heads.runLen(sharedFamily);
                        for (int32_t ci = 0; ci < sharedCount; ++ci) {
                            ScratchScope candidateFrame(strings);
                            const int32_t sid = sharedUnary.heads.valueAt(sharedFamily, ci);
                            assert(sid > 0 && "transferUnaryIntegrationDemands: shared rule ordinal must be positive");
                            const UnaryRuleInfo srule = sharedUnary.ruleInfo[sid - 1];
                            if (srule.premiseCount <= 1
                                || (srule.local & UnaryRuleInfo::kHasPositiveEqPremise) == 0) continue;
                            if (!mb.theoremStore->storeUnaryRuleAvailable(*mb.theoremStoreStream, sid,
                                    mb.theoremStoreCursor, nullptr)) continue;
                            assert(srule.scope == NameMap::MAIN_ID
                                && "transferUnaryIntegrationDemands: store unary rule scope must be main");
                            if (!mb.nameMap.comparable(NameMap::MAIN_ID, demand.validity)) continue;
                            const NameId scopeId = mb.nameMap.deeperOf(NameMap::MAIN_ID, demand.validity);
                            if (mb.phase3IgnoresScope(scopeId)) continue;
                            const ScratchString head = copyInterned(strings, storeBlock->ruleInterner, srule.head);
                            StrReplacement mapping[ExecutionParameters::MAX_ARITY];
                            int32_t mappingCount = 0;
                            StrSpan witness;
                            if (!unaryMemory.matchUnaryAdmissionHead(head, demandText, mapping, mappingCount, witness)) continue;
                            const ScratchString premise = copyInterned(strings, storeBlock->ruleInterner, srule.premise);
                            // Key shared receipts by demandKey + zero sentinel + normalized text so
                            // foreign store rule ordinals never enter block state (I-370) and keys
                            // stay disjoint from 12-byte local receipts (whose rule id is >= 1).
                            char prefix[12];
                            const int32_t zeroId = 0;
                            std::memcpy(prefix, &demandKey, 8);
                            std::memcpy(prefix + 8, &zeroId, 4);
                            const ScratchString receipt = concatScratch(strings,
                                { StrSpan(prefix, 12), StrSpan(head), StrSpan("\0", 1), StrSpan(premise) });
                            if (store.admissionTransfers.lookup(StrSpan(receipt)) != 0) continue;
                            store.admissionTransfers.mint(StrSpan(receipt));
                            const ScratchString scope = copyInterned(strings, mb.nameMap, scopeId);
                            requestEqualityAliasesForDemand(mb, strings, pages, StrSpan(premise), srule.premiseCount,
                                scopeId, StrSpan(scope), mapping, mappingCount);
                        }
                    }
                }
            }
        }
    }
}
