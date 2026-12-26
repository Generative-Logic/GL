/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "hash_key_builder.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/logic_block_identity.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include <algorithm>
namespace gl {
class BracketOpeningProcessor;
class IfScopeIdentity;
/// @brief Citation strings shared by the firing records of one block's join
///        in one burst.
///
/// @details
/// The original and scope of each row are sealed onto the burst's page set
/// once, on the first record that cites the row; the rule being joined has
/// one cell until the join moves to the next rule, and so has a marker rule's
/// sorted remaining arguments; the scope `main` and the tag `implication` are
/// sealed once. A record owns its dependency array and
/// refers to string bytes on the same page set, which outlives every record
/// (D-874). Only the join fills a premise set's
/// cache pointer; the hash engine seals every record's strings itself.
struct JoinCitationCache {
    SealedExpressionWithValidity* rows = nullptr;  ///< one cell per block row, empty until sealed
    const int32_t* rowOf = nullptr;                ///< per rule premise, its row (the current binding)
    SealedExpressionWithValidity rule;             ///< the current rule's citation, empty until sealed
    SealedSpan<SealedString> remaining;            ///< the current marker rule's sorted remaining arguments
    bool remainingSealed = false;                  ///< whether `remaining` holds the current rule's
    SealedString mainScope;                        ///< the scope `main`, empty until sealed
    SealedString implicationTag;                   ///< the tag `implication`, empty until sealed
};

struct FiringRecord;

struct ChunkHeadEntry {
    SealedSpan<int> bestLevels;
    uint64_t bestLevelMask = 0;
    int32_t bestIteration = -1;
    int32_t chunk = -1;                ///< join chunk that owns `recordPtr` (never mutate earlier chunks)
    FiringRecord* recordPtr = nullptr; ///< mutable plain-head record in `SealedPageSet` when `chunk == currentChunk`
    bool bestLevelMaskValid = false;
    bool bestDnd = true;
    bool bestAod = false;
    bool bestForced = false;
};

/// @brief Monotonic per-part producer-side firing deduplication state for one block's join.
///
/// @details
/// Each worker part processes chunks in monotonically non-decreasing order
/// (`chunk >= currentChunk`, asserted). Because `applyFiringRecords` consumes all records
/// up to `lastJoinChunk` in ascending `joinChunk` order and deduplicates plain heads,
/// known heads, markers, and demands across the whole burst, keeping `headKeys`,
/// `knownHeadKeys`, `markerKeys`, and `demandKeys` monotonic across ascending chunks within
/// one part preserves [I-406] chunk-split invariance provided records from earlier chunks
/// (`entry.chunk < chunk`) are never mutated in place — cross-chunk upgrades append a new
/// record in `chunk` instead. `gatedHeadKeys` resets per chunk. All cold containers allocate
/// strictly from @p genArena's page tier, so inner byte-bump `popTo` marks inside `BlockJoin`
/// never disturb this state.
struct JoinChunkDedup {
    DirtyState dirty = DirtyState::Clean;
    ColdHashSet<BytesKeyStore> headKeys;
    PagedVector<ChunkHeadEntry> headEntries;
    ColdHashSet<BytesKeyStore> gatedHeadKeys;
    PagedVector<ChunkHeadEntry> gatedHeadEntries;
    ColdHashSet<BytesKeyStore> knownHeadKeys;
    ColdHashSet<BytesKeyStore> markerKeys;
    ColdHashSet<BytesKeyStore> demandKeys;
    int32_t currentChunk = -1;

    /// @brief Bind the per-part dedup sets and vectors to @p genArena.
    /// @param genArena Worker's request-generation scratch arena (page tier).
    explicit JoinChunkDedup(ScratchArena* genArena)
        : headKeys(genArena, &dirty),
          headEntries(genArena, &dirty),
          gatedHeadKeys(genArena, &dirty),
          gatedHeadEntries(genArena, &dirty),
          knownHeadKeys(genArena, &dirty),
          markerKeys(genArena, &dirty),
          demandKeys(genArena, &dirty) {}

    JoinChunkDedup(const JoinChunkDedup&) = delete;
    JoinChunkDedup& operator=(const JoinChunkDedup&) = delete;

    /// @brief Advance the active chunk watermark monotonically and reset per-chunk gated-head state.
    /// @details Asserts non-decreasing chunk progression (`chunk >= currentChunk`) and retains
    ///          `headKeys`/`headEntries`, `knownHeadKeys`, `markerKeys`, and `demandKeys`
    ///          across chunks of the same worker part under [I-406].
    /// @param chunk Current join chunk ordinal.
    /// @return Nothing.
    void beginChunk(int32_t chunk) {
        if (chunk == currentChunk) return;
        assert(chunk >= currentChunk
            && "JoinChunkDedup::beginChunk: chunk ordinal must be monotonically non-decreasing");
        if (gatedHeadKeys.count() > 0) { gatedHeadKeys.resetToFresh(); gatedHeadEntries.clear(); }
        currentChunk = chunk;
    }
};

/// @brief The premises of one firing and what the firing gates derive from
///        them.
///
/// @details
/// Filled by `HashRuleEvaluator::prepareFiringPremises` for one request of
/// the hash engine or one complete binding of the join engine, and read by
/// `HashRuleEvaluator::fireRuleRecord` for every rule record fired on these
/// premises. `premise` holds one pointer per rule premise in the caller's
/// order; one statement may stand for two premises. `combinedLevels` points
/// into the caller's gen-scratch arena and lives until the caller pops it.
/// The premises' sealed texts (`sealed`, in the origin order of a head
/// record) are made on the first head record (`premisesSealed`).
struct FiringPremises {
    static constexpr int32_t kMaxPremises = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    const IntEncodedExpr* premise[kMaxPremises];
    int32_t count = 0;
    NameId consensusValidityId = 0;
    StrSpan validityView;
    bool pure = false;
    int32_t iteration = 0;
    const int* combinedLevels = nullptr;
    int32_t combinedCount = 0;
    bool premisesSealed = false;
    int32_t sealedCount = 0;
    SealedExpressionWithValidity sealed[kMaxPremises];
    JoinCitationCache* citations = nullptr;  ///< the join's shared citations; nullptr in the hash engine
    int32_t joinChunk = 0;                   ///< the join's chunk of the binding, copied into every record it fires
    bool skipKnownHead = false;              ///< the join's rule: a head known at `main` is not recorded
    bool dropKnownHead = false;              ///< a main batch's join: a head known at its scope is not recorded, apart from the kept heads (`knownHeadKept`)
    /// Optional monotonic per-part producer dedup (null when disabled).
    JoinChunkDedup* chunkDedup = nullptr;
    /// `-2` = unresolved; `>= 0` = `GatedOrCopyRegistry` index; `-1` = not a gated copy.
    int32_t gatedEntry = -2;
    /// Pre-looked-up `NameId` of `prebuiltHead` in the block's `NameMap` when `prebuiltHeadIdKnown` is true.
    NameId prebuiltHeadId = 0;
    /// Precomputed deposit scope from `JoinScopeTable` (`0` = compute via `joinFactScopes`).
    NameId prebuiltHitValidityId = 0;
    /// Cached `BracketLemmaRegistry` match when `gatedEntry != -2`.
    bool isBracketRule = false;
    /// Precomputed 64-bit bitmask of non-negative premise levels (`0..63`) when `levelMaskReady` is true.
    uint64_t levelMask = 0;
    /// Precomputed 64-bit bitmask of non-negative rule levels (`0..63`) when `ruleLevelMaskReady` is true.
    uint64_t ruleLevelMask = 0;
    /// Inline unpacked buffer for `levelMask` (`combinedLevels == levelMaskBuf`).
    int levelMaskBuf[64]{};
    /// Index into `chunkDedup->headEntries` written by `fireRuleRecord` for in-place plain heads (`-1` if none).
    int32_t lastPlainHeadEntryIdx = -1;
    /// True when `levelMask` holds the exact premise level set (every premise level `< 64`).
    bool levelMaskReady = false;
    /// True when `ruleLevelMask` holds the exact rule level set (every rule level `< 64`).
    bool ruleLevelMaskReady = false;
    /// True when `hasLocalPremise` already summarizes `intLocalEncodedStatementsSet` membership across premises.
    bool hasLocalPremiseKnown = false;
    /// Cached premise membership in `intLocalEncodedStatementsSet` when `hasLocalPremiseKnown` is true.
    bool hasLocalPremise = false;
    /// True once `combinedLevels`/`combinedCount` have been populated by `ensureFiringLevels`.
    bool levelsReady = false;
    /// True when `prebuiltHeadId` already holds `body.nameMap.lookup(prebuiltHead)`.
    bool prebuiltHeadIdKnown = false;
    /// True when `BlockJoin::complete` already evaluated `ancestorKnown` and `sharedFactStore` for `prebuiltHead`.
    bool prebuiltKnownChecked = false;
    /// Cached `alreadyKnown` result when `prebuiltKnownChecked` is true.
    bool prebuiltAlreadyKnown = false;
};
/// @brief Evaluate hash rules and apply their ordered firing records.
/// @details Owns this algorithm boundary; logical blocks retain their physical stores.
class HashRuleEvaluator {
public:
/// @brief Bind HashRuleEvaluator inputs.
/// @details Binds the existing inputs without performing proof work or moving storage.
/// @param parameters Existing parameters interface or settings.
/// @param definitions Existing definitions interface or settings.
/// @param admissionPolicy Existing admissionPolicy interface or settings.
/// @param blockIdentity Existing blockIdentity interface or settings.
/// @param ifScopeIdentity The `_if_` scope identity the firing drain refuses
///        a repeated hypothesis instance with (D-724).
/// @param bracketOpening The bracket opening the firing drain asks whether a
///        bracket lemma's head is forced (D-881).
/// @return None; construction binds the supplied references.
HashRuleEvaluator(const ProverParameters& parameters, const CompiledDefinitionRegistry& definitions, AdmissionPolicy& admissionPolicy, const LogicBlockIdentity& blockIdentity, const IfScopeIdentity& ifScopeIdentity, BracketOpeningProcessor& bracketOpening);

/// @brief Allocate an aligned transient array of @p count elements from @p arena.
/// @details Centralizes aligned byte allocation and pointer resolution on worker scratch
///          arenas without heap allocation; returns `nullptr` when @p count is zero.
/// @tparam ElementType Trivially managed element type stored in @p arena.
/// @param arena Scratch arena receiving the allocation.
/// @param count Number of elements to allocate (asserted non-negative).
/// @return Pointer into @p arena, or `nullptr` when @p count is zero.
/// @invariant Zero heap allocations; caller owns the surrounding scratch rewind mark.
template <typename ElementType>
GL_FORCEINLINE static ElementType* allocArenaArray(ScratchArena& arena, int32_t count) {
    assert(count >= 0 && "allocArenaArray: count must be non-negative");
    if (count == 0) return nullptr;
    return reinterpret_cast<ElementType*>(arena.resolve(arena.alloc(
        count * static_cast<int32_t>(sizeof(ElementType)),
        static_cast<int32_t>(alignof(ElementType)))));
}

/// @brief Check whether @p scopeId or any ancestor appears in `intValidityNamesToFilter`.
/// @details Short-circuits when the block's closed-scope filter is empty and otherwise
///          walks `memoryBlock.nameMap`'s ancestor chain for @p scopeId.
/// @param memoryBlock Logical block supplying the closed-scope filter and name map.
/// @param scopeId Minted scope identifier to test (asserted positive).
/// @return True iff @p scopeId or one of its ancestors is filtered out.
/// @invariant Read-only; allocates and mints nothing.
GL_FORCEINLINE static bool isScopeFiltered(const Memory& memoryBlock, NameId scopeId) {
    assert(scopeId > 0 && "isScopeFiltered: scope id must be minted");
    if (memoryBlock.intValidityNamesToFilter.empty()) return false;
    const NameMap& nameMap = memoryBlock.nameMap;
    for (int32_t ancestorIndex = 0, ancestorCount = nameMap.ancLen(scopeId);
         ancestorIndex < ancestorCount; ++ancestorIndex) {
        if (memoryBlock.intValidityNamesToFilter.contains(nameMap.ancAt(scopeId, ancestorIndex)))
            return true;
    }
    return false;
}

/// @brief Populate the premise pointers and gate-derived metadata fields on @p fp.
/// @details Shared by `prepareFiringPremises` and `populateVerifiedFiringPremises`,
///          leaving `combinedLevels` deferred until `ensureFiringLevels` runs and
///          leaving `premisesSealed` false until `sealFiringPremises` runs.
/// @param fp Destination `FiringPremises` structure.
/// @param premises Verified premise pointers (`1..FiringPremises::kMaxPremises`).
/// @param count Number of premises.
/// @param consensusValidityId Consensus scope identifier for the firing.
/// @param validityView Decoded view of @p consensusValidityId.
/// @param pure Purity verdict across all premises.
/// @param maxIteration Maximum `maxIteration` across all premises (`-1` if none).
/// @return Nothing.
/// @invariant Zero allocations; asserts valid bounds via callers.
GL_FORCEINLINE static void fillFiringPremises(
    FiringPremises& fp, const IntEncodedExpr* const* premises, int32_t count,
    NameId consensusValidityId, StrSpan validityView, bool pure, int32_t maxIteration) {
    for (int32_t index = 0; index < count; ++index) fp.premise[index] = premises[index];
    fp.count = count;
    fp.consensusValidityId = consensusValidityId;
    fp.validityView = validityView;
    fp.pure = pure;
    fp.iteration = maxIteration + 1;
    fp.combinedLevels = nullptr;
    fp.combinedCount = 0;
    fp.levelsReady = false;
    fp.premisesSealed = false;
    fp.sealedCount = 0;
}

/// @brief Format a reflexive equality premise `(<name>[<val>,<val>])` on @p strings.
/// @details Shared by `sealFiringPremises` and gated-OR premise matching for synthetic
///          reflexive premises that carry `originalId == 0`.
/// @param strings Worker string scratch arena owning the formatted bytes.
/// @param nameMap Name map decoding the predicate and repeated argument identifiers.
/// @param premise Reflexive premise (asserted binary, positive, and equal arguments).
/// @return Span referencing the formatted text in @p strings.
/// @invariant Zero heap allocations; bytes live until the caller rewinds @p strings.
GL_FORCEINLINE static StrSpan formatReflexiveEqualityScratch(
    ScratchArena& strings, const NameMap& nameMap, const IntEncodedExpr& premise) {
    assert(premise.arity == 2 && premise.negation == 0 && premise.argFullId[0] == premise.argFullId[1]
        && "formatReflexiveEqualityScratch: expected a positive reflexive equality premise");
    const StrSpan predicateName = nameMap.decodeView(premise.nameId);
    const StrSpan argumentValue = nameMap.decodeView(premise.argFullId[0]);
    const int32_t length = 1 + predicateName.len + 1 + argumentValue.len + 1 + argumentValue.len + 2;
    char* bytes = strings.allocBytes(length);
    int32_t offset = 0;
    bytes[offset++] = '(';
    std::memcpy(bytes + offset, predicateName.ptr, static_cast<std::size_t>(predicateName.len));
    offset += predicateName.len;
    bytes[offset++] = '[';
    std::memcpy(bytes + offset, argumentValue.ptr, static_cast<std::size_t>(argumentValue.len));
    offset += argumentValue.len;
    bytes[offset++] = ',';
    std::memcpy(bytes + offset, argumentValue.ptr, static_cast<std::size_t>(argumentValue.len));
    offset += argumentValue.len;
    bytes[offset++] = ']';
    bytes[offset++] = ')';
    assert(offset == length);
    return StrSpan(bytes, length);
}

/// @brief Check whether firing @p head at @p scopeId deactivates the logical block at `main`.
/// @details Returns true when @p scopeId is `main` and either @p checkSoleGoal is enabled
///          and @p head matches the sole remaining `intToBeProved` goal, or the block is
///          primed for contradiction or part of recursion and the negation of @p head is
///          already known at `main`. Guards `negationId != 0` before probing
///          `intKnownStatements`. Resolves `workerStringScratch()` lazily only when the
///          negation probe runs and @p scratchArena is null. Defined out of line to keep
///          unwind state out of `fireRuleRecord`'s hot frame.
/// @param memoryBlock Logical block inspected read-only.
/// @param head Fired head text.
/// @param headId Pre-looked-up head identifier, or `0` when absent or not looked up.
/// @param scopeId Deposit scope identifier.
/// @param scratchArena Optional worker string scratch arena for negation formatting (`nullptr` resolves lazily).
/// @param checkSoleGoal True to check the sole-remaining-goal deactivation reason.
/// @param lookupMissingGoalHeadId True to look up @p head when @p headId is `0` inside the sole-goal check.
/// @return True iff @p head triggers deactivation at `main`.
/// @invariant Read-only; never mints in `memoryBlock.nameMap`.
static bool headDeactivatesAtMain(
    const Memory& memoryBlock, StrSpan head, NameId headId, NameId scopeId,
    ScratchArena* scratchArena = nullptr, bool checkSoleGoal = true,
    bool lookupMissingGoalHeadId = false);

/// @brief Append all non-negative derivation levels of `(statementId, scopeId)` into @p outputLevels.
/// @details Returns immediately when either identifier is zero or absent from
///          `intStatementLevelsMap`, skips `-1` non-derived markers, and asserts strict
///          buffer bounds against @p capacity.
/// @param memoryBlock Logical block supplying `intStatementLevelsMap`.
/// @param statementId Original statement identifier.
/// @param scopeId Validity scope identifier.
/// @param outputLevels Caller buffer receiving non-negative levels.
/// @param levelCount Current write offset updated in place.
/// @param capacity Maximum number of entries allowed in @p outputLevels.
/// @return Nothing.
/// @invariant Read-only on @p memoryBlock; zero heap allocations.
GL_FORCEINLINE static void appendNonNegativeLevels(
    const Memory& memoryBlock, NameId statementId, NameId scopeId,
    int* outputLevels, int& levelCount, int capacity) {
    if (statementId == 0 || scopeId == 0) return;
    const int32_t runId = memoryBlock.intStatementLevelsMap.lookup(packStatementKey(statementId, scopeId));
    if (runId == 0) return;
    const int32_t runLength = memoryBlock.intStatementLevelsMap.runLen(runId);
    for (int32_t index = 0; index < runLength; ++index) {
        const int level = memoryBlock.intStatementLevelsMap.valueAt(runId, index);
        if (level < 0) continue;
        assert(levelCount < capacity && "appendNonNegativeLevels: level run exceeds capacity");
        outputLevels[levelCount++] = level;
    }
}

/// @brief Sort and deduplicate an integer level run in place.
/// @details Fast-paths counts of zero, one, and two before falling back to
///          `std::sort` and `std::unique`.
/// @param levels Level array sorted and deduplicated in place (may be null when @p count is zero).
/// @param count Number of input elements (non-negative).
/// @return Number of unique sorted levels retained at the front of @p levels.
/// @invariant Pure apart from reordering @p levels; zero allocations.
GL_FORCEINLINE static int sortAndUniqueLevels(int* levels, int count) {
    if (count <= 1) return count;
    if (count == 2) {
        if (levels[0] > levels[1]) std::swap(levels[0], levels[1]);
        return (levels[0] == levels[1]) ? 1 : 2;
    }
    std::sort(levels, levels + count);
    return static_cast<int>(std::unique(levels, levels + count) - levels);
}

/// @brief Produce the sorted-unique level run combining `fp.combinedLevels` with @p lmv's levels.
/// @details Fast-paths rules carrying no levels by returning `fp.combinedLevels` without
///          allocating. Otherwise allocates a merged buffer on @p genArena, optionally
///          asserts that every rule level is non-negative, and runs `sortAndUniqueLevels`.
/// @param fp Firing premises whose `combinedLevels` are already materialized.
/// @param lmv Rule blob view contributing zero or more rule-side levels.
/// @param genArena Worker generation scratch arena receiving the merged buffer when needed.
/// @param assertNonNegative True on plain-head firing to assert rule levels are non-negative.
/// @param outLevels Output pointer to the sorted-unique level array.
/// @param outCount Output count of levels in @p outLevels.
/// @return Nothing.
/// @invariant Caller owns the surrounding @p genArena rewind mark; zero heap allocations.
GL_FORCEINLINE static void mergeRuleLevels(
    const FiringPremises& fp, const LmvBlobView& lmv, ScratchArena& genArena,
    bool assertNonNegative, const int*& outLevels, int& outCount) {
    outLevels = fp.combinedLevels;
    outCount = fp.combinedCount;
    const int32_t ruleLevelCount = lmv.levelCount();
    if (ruleLevelCount <= 0) return;
    int* merged = allocArenaArray<int>(genArena, fp.combinedCount + ruleLevelCount);
    int writeCount = 0;
    for (int index = 0; index < fp.combinedCount; ++index)
        merged[writeCount++] = fp.combinedLevels[index];
    for (int32_t index = 0; index < ruleLevelCount; ++index) {
        const int level = lmv.levelAt(index);
        assert((!assertNonNegative || level >= 0) && "rule level set carries the non-derived tier");
        merged[writeCount++] = level;
    }
    outCount = sortAndUniqueLevels(merged, writeCount);
    outLevels = merged;
}

/// @brief Instantiate a rule template text by replacing bound variable keys and stripping `u_`.
/// @details Calls `replaceKeysScratch` followed by `replaceUSubstringsScratch` on
///          @p scratchArena and returns a view referencing the active scratch frame.
/// @param scratchArena Worker string scratch arena owning the resulting bytes.
/// @param source Template span to instantiate.
/// @param replacementPairs Variable replacement pairs.
/// @param replacementCount Number of entries in @p replacementPairs.
/// @return Instantiated span residing in @p scratchArena.
/// @invariant Zero heap allocations; bytes stay valid until the caller rewinds @p scratchArena.
GL_FORCEINLINE static StrSpan instantiateTemplateScratch(
    ScratchArena& scratchArena, StrSpan source,
    const StrReplacement* replacementPairs, NameId replacementCount) {
    const ScratchString replaced = replaceKeysScratch(scratchArena, source, replacementPairs, replacementCount);
    const ScratchString stripped = replaceUSubstringsScratch(scratchArena, StrSpan(replaced));
    return StrSpan(stripped);
}

/// @brief Check whether a non-equality statement already has at least one recorded origin.
/// @details Skips equality statements `(=[...])`, looks up the origin interner key for
///          `(expression, validity)`, and checks whether `exprOriginMap` already holds a
///          non-empty origin run.
/// @param memoryBlock Logical block supplying `originInterner` and `exprOriginMap`.
/// @param expression Statement text.
/// @param validity Scope text.
/// @return True iff @p expression is non-equality and already has a recorded origin run.
/// @invariant Read-only; allocates and mints nothing.
GL_FORCEINLINE static bool hasSingleNonEqOrigin(
    const Memory& memoryBlock, StrSpan expression, StrSpan validity) {
    if (expression.len >= 3 && expression.ptr[0] == '('
        && expression.ptr[1] == '=' && expression.ptr[2] == '[') {
        return false;
    }
    int64_t existingKey = 0;
    if (!lookupOriginKey(memoryBlock.originInterner, expression, validity, existingKey))
        return false;
    const int32_t originId = memoryBlock.exprOriginMap.lookup(existingKey);
    return originId != 0 && memoryBlock.exprOriginMap.runLen(originId) >= 1;
}

/// @brief Seal and cache the `"implication"` origin tag on @p sealedPages.
/// @details Reuses `fp.citations->implicationTag` when a join citation cache is attached.
/// @param fp Firing premises holding an optional citation cache.
/// @param sealedPages Destination sealed page set.
/// @return Sealed `"implication"` tag string.
/// @invariant Zero heap allocations; seals the tag at most once per burst when cached.
GL_FORCEINLINE static SealedString sealImplicationTag(
    FiringPremises& fp, SealedPageSet& sealedPages) {
    const StrSpan tag("implication", 11);
    if (fp.citations == nullptr) return SealedString::copyFrom(sealedPages, tag.ptr, tag.len);
    if (fp.citations->implicationTag.empty())
        fp.citations->implicationTag = SealedString::copyFrom(sealedPages, tag.ptr, tag.len);
    return fp.citations->implicationTag;
}

/// @brief Seal and cache the current rule's origin citation on @p sealedPages.
/// @details Reuses `fp.citations->rule` when already sealed for the active rule in the join.
/// @param fp Firing premises holding an optional citation cache.
/// @param sealedPages Destination sealed page set.
/// @param ruleText Rule text to cite when not cached.
/// @param ruleScope Rule scope text to cite when not cached.
/// @return Sealed rule origin entry.
/// @invariant Zero heap allocations; seals the citation once per rule when cached.
GL_FORCEINLINE static SealedExpressionWithValidity sealRuleCitation(
    FiringPremises& fp, SealedPageSet& sealedPages, StrSpan ruleText, StrSpan ruleScope) {
    if (fp.citations != nullptr && !fp.citations->rule.original.empty())
        return fp.citations->rule;
    const SealedExpressionWithValidity citation{
        SealedString::copyFrom(sealedPages, ruleText.ptr, ruleText.len),
        SealedString::copyFrom(sealedPages, ruleScope.ptr, ruleScope.len) };
    if (fp.citations != nullptr) fp.citations->rule = citation;
    return citation;
}

/// @brief Resolve a rule's source identifier in the firing block's rule interner.
/// @details Returns @p originalImplicationId directly for local rules. For store rules,
///          looks up the rule text in `memoryBlock.ruleInterner` and returns `-originalImplicationId`
///          only when lazy history-free join arrival omitted eager interning (asserted).
/// @param memoryBlock Firing block supplying `ruleInterner`.
/// @param parameters Prover parameters checked by the lazy-resolution assertion.
/// @param ruleInterner Interner owning @p originalImplicationId.
/// @param fromStore True when @p originalImplicationId addresses the theorem store.
/// @param originalImplicationId Positive rule identifier inside @p ruleInterner.
/// @return Positive block rule identifier, or negative store rule identifier for lazy resolution.
/// @invariant Read-only; allocates and mints nothing.
GL_FORCEINLINE static int32_t resolveBlockRuleId(
    const Memory& memoryBlock, const ProverParameters& parameters,
    const ValueInterner& ruleInterner, bool fromStore, int32_t originalImplicationId) {
    if (!fromStore) return originalImplicationId;
    assert(originalImplicationId > 0 && "resolveBlockRuleId: store rule id must be positive");
    const int32_t blockId = memoryBlock.ruleInterner.lookup(ruleInterner.decodeView(originalImplicationId));
    if (blockId != 0) return blockId;
    assert(!parameters.trackHistory && parameters.inference_engine == InferenceEngine::join
        && "resolveBlockRuleId: a store rule's copy text was never minted in the block");
    return -originalImplicationId;
}

/// @brief Determine whether a fired rule is one of @p memoryBlock's induction-hypothesis rules.
/// @details Delegates to `memoryBlock.isInductionHypothesisRule` for block rules; for theorem-store
///          rules asserts that the rule text never matches any induction or partner implication
///          identifier and returns `false`.
/// @param memoryBlock Firing block supplying induction implication identifiers.
/// @param ruleInterner Interner owning @p originalImplicationId.
/// @param fromStore True when @p originalImplicationId addresses the theorem store.
/// @param originalImplicationId Rule identifier inside @p ruleInterner.
/// @return True iff the fired rule is an induction-hypothesis rule of @p memoryBlock.
/// @invariant Read-only; allocates and mints nothing.
GL_FORCEINLINE static bool isRuleInductionHypothesis(
    const Memory& memoryBlock, const ValueInterner& ruleInterner,
    bool fromStore, int32_t originalImplicationId) {
    if (!fromStore) return memoryBlock.isInductionHypothesisRule(originalImplicationId);
    const StrSpan ruleText = ruleInterner.decodeView(originalImplicationId);
    assert((memoryBlock.recursionAuxyImplId == 0
            || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionAuxyImplId), ruleText))
        && (memoryBlock.recursionProductImplId == 0
            || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionProductImplId), ruleText))
        && (memoryBlock.recursionPartnerImplIds[0] == 0
            || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[0]), ruleText))
        && (memoryBlock.recursionPartnerImplIds[1] == 0
            || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[1]), ruleText))
        && (memoryBlock.recursionPartnerImplIds[2] == 0
            || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[2]), ruleText))
        && (memoryBlock.recursionPartnerImplIds[3] == 0
            || !equalSpans(memoryBlock.ruleInterner.decodeView(memoryBlock.recursionPartnerImplIds[3]), ruleText))
        && "isRuleInductionHypothesis: a store rule is an induction implication");
    (void)ruleText;
    return false;
}

/// @brief Populate the common head fields of a `FiringRecord` onto @p record.
/// @details Centralizes head-record field initialization shared by gated-OR and plain/hypothesis
///          firing branches without creating an outlined capturing lambda.
/// @param fp Firing premises holding optional citation cache and join chunk ordinal.
/// @param sealedPages Destination sealed page set owning the sealed strings.
/// @param head Instantiated head text.
/// @param validity Scope text corresponding to @p validityId.
/// @param levelsSpan Sealed derivation level run.
/// @param doNotDisintegrate True when disintegration is disallowed.
/// @param recursionHead True for induction-hypothesis rules.
/// @param allowOrDisintegration True when OR disintegration is permitted.
/// @param alreadyKnown True when the head is already known at @p validityId.
/// @param forceExistence True when primed contradiction forces existence opening.
/// @param iteration Derivation iteration stamp.
/// @param isBracketHead True for bracket-lemma rules.
/// @param validityId Target scope identifier.
/// @param knownHeadId Pre-looked-up head identifier, or `0`.
/// @param record Destination `FiringRecord` updated in place.
/// @return Nothing.
/// @invariant Zero heap allocations; leaves `originDeps` to the caller.
GL_FORCEINLINE static void populateHeadFiringRecord(
    FiringPremises& fp, SealedPageSet& sealedPages, StrSpan head, StrSpan validity,
    SealedSpan<int> levelsSpan, bool doNotDisintegrate, bool recursionHead,
    bool allowOrDisintegration, bool alreadyKnown, bool forceExistence,
    int32_t iteration, bool isBracketHead, NameId validityId, NameId knownHeadId,
    FiringRecord& record) {
    record.isMarker = false;
    record.rplExpr2 = SealedString::copyFrom(sealedPages, head.ptr, head.len);
    if (fp.citations == nullptr || validityId != NameMap::MAIN_ID) {
        record.validityName = SealedString::copyFrom(sealedPages, validity.ptr, validity.len);
    } else {
        if (fp.citations->mainScope.empty())
            fp.citations->mainScope = SealedString::copyFrom(sealedPages, validity.ptr, validity.len);
        record.validityName = fp.citations->mainScope;
    }
    record.levels = levelsSpan;
    record.originTag = sealImplicationTag(fp, sealedPages);
    record.doNotDisintegrate = doNotDisintegrate;
    record.recursionHead = recursionHead;
    record.allowOrDisintegration = allowOrDisintegration;
    record.alreadyKnown = alreadyKnown;
    record.forceExistence = forceExistence;
    record.iteration = iteration;
    record.joinChunk = fp.joinChunk;
    record.gatedChecked = true;
    record.isBracketHead = isBracketHead;
    record.validityId = validityId;
    record.knownHeadId = knownHeadId;
}

/// @brief Build a transient `(validity, demandSourceImplId, expression)` key and mint it into @p keys.
/// @details Uses @p keyArena inside a scoped rewind frame to serialize the exact byte layout
///          `[int32 validity.len][validity bytes][int32 demandSourceImplId][expression bytes]`,
///          returning `true` only when the key was newly inserted.
/// @param keyArena Worker string scratch arena holding the transient key bytes.
/// @param keys Destination deduplication set (`catchKeys` or `markerPrepKeys`).
/// @param validity Scope text.
/// @param demandSourceImplId Positive block rule identifier.
/// @param expression Marker expression text.
/// @return True when @p keys did not yet contain the key and it was minted; false on duplicate.
/// @invariant Zero heap allocations; leaves @p keyArena rewound on return.
GL_FORCEINLINE static bool mintScopedRuleDedupKey(
    ScratchArena& keyArena, ColdHashSet<BytesKeyStore>& keys,
    StrSpan validity, int32_t demandSourceImplId, StrSpan expression) {
    ScratchScope keyScope(keyArena);
    const int32_t capacity = 8 + validity.len + expression.len;
    char* buffer = keyArena.allocBytes(capacity);
    int32_t offset = 0;
    const int32_t validityLength = validity.len;
    std::memcpy(buffer + offset, &validityLength, sizeof(validityLength));
    offset += static_cast<int32_t>(sizeof(validityLength));
    if (validity.len > 0) {
        std::memcpy(buffer + offset, validity.ptr, static_cast<std::size_t>(validity.len));
        offset += validity.len;
    }
    std::memcpy(buffer + offset, &demandSourceImplId, sizeof(demandSourceImplId));
    offset += static_cast<int32_t>(sizeof(demandSourceImplId));
    if (expression.len > 0) {
        std::memcpy(buffer + offset, expression.ptr, static_cast<std::size_t>(expression.len));
        offset += expression.len;
    }
    assert(offset == capacity && "mintScopedRuleDedupKey: exact capacity mismatch");
    const StrSpan key(buffer, offset);
    if (keys.contains(key)) return false;
    keys.mint(key);
    return true;
}

/// @brief Emit the internal-mail disintegration signal for a freshly deposited head @p record.
/// @details Computes `impliedRefusable` from `record.originTag == "implication"` and forwards
///          all disintegration flags to `setInternalDisintegrationSignal`.
/// @param memoryBlock Destination logical block owning `sameIterationInternalMail` and `nameMap`.
/// @param record Firing record supplying disintegration flags and origin tag.
/// @param expression Head statement text.
/// @param validity Target scope text.
/// @param forced True when bracket-lemma forcing or `record.forceExistence` applies.
/// @return Nothing.
/// @invariant Zero heap allocations; preserves exact `setInternalDisintegrationSignal` semantics.
GL_FORCEINLINE static void emitInternalHeadSignal(
    Memory& memoryBlock, const FiringRecord& record, StrSpan expression, StrSpan validity, bool forced) {
    const bool impliedRefusable =
        equalSpans(StrSpan(record.originTag), StrSpan("implication", 11));
    setInternalDisintegrationSignal(
        memoryBlock.sameIterationInternalMail, memoryBlock.nameMap, expression, validity,
        record.doNotDisintegrate, record.allowOrDisintegration,
        record.iteration, record.recursionHead, /*orSource=*/false, forced, impliedRefusable);
}

/// @brief Phase-2 early-exit predicate: does this freshly-fired head
        ///        prove the LB is doomed, so its hashburst can stop now?
        ///
        /// @details
        /// The join (`JoinFiring::fireBlock`, run by `performElem2`) fires a
        /// block's bindings one at a time. Contradiction / induction-goal LBs
        /// become determinably doomed the moment a single head fires;
        /// continuing to fire the rest of their bindings is the incubator's
        /// dominant wasted runtime. Run on each non-marker head `FiringRecord`
        /// a binding just produced, this predicate reports whether the LB is
        /// now doomed so the join can lower the LB's external doom line and
        /// the burst stops.
        ///
        /// It is a pure detection mirror of the phase-3 discharge sites — it
        /// emits nothing and mutates nothing. The reasons match
        /// `dischargeContradiction` (contradiction, vacuous truth) and
        /// `dischargeToBeProved` (toBeProved reached) exactly, so
        /// a `true` here
        /// is always confirmed by the authoritative phase-3 discharge: the
        /// triggering head — appended to the task's sealed-page record chain
        /// before this runs — is
        /// deposited by the still-`isActive` finalize and found by phase 3.
        ///
        /// Read-only on `body` and on the shared `NameMap`: it uses
        /// `NameMap::lookup` (never the minting `encode`) and only reads
        /// `intKnownStatements` / `intToBeProved`, so it is safe to call from the
        /// parallel part-threads sharing one LB (D-116).
        /// No member of `body` is written.
        ///
        /// @param body The LB whose part is firing. Inspected read-only:
        ///        `primedForContradiction`, `isPartOfRecursion`, `nameMap`,
        ///        `intKnownStatements`, `toBeProved`.
        /// @param fr The head firing record just produced. Must be a head
        ///        (`!fr.isMarker && !fr.isOrdis2Demand`); markers and
        ///        ordis2-demand records never deactivate (a demand's
        ///        `rplExpr2` is a demanded premise text, not a deposit).
        /// @return `true` iff one of the deactivation reasons holds for
        ///         `fr` (the LB is doomed); `false` otherwise.
        /// @invariant Mutates nothing; never mints in the `NameMap`.
        /// @see `dischargeContradiction` / `dischargeToBeProved` — the phase-3
        ///      sites this predicate mirrors and that perform the real discharge.
        /// @see `JoinFiring::fireBlock` — the phase-2 caller that, on a hit,
        ///      lowers the external per-LB doom line so the burst stops.
bool burstDeactivates(const Memory& body, const FiringRecord& fr) {
            assert(!fr.isMarker && !fr.isOrdis2Demand
                && "burstDeactivates inspects head records only");

            const bool atMain = fr.validityId != 0
                ? (fr.validityId == NameMap::MAIN_ID)
                : equalSpans(StrSpan(fr.validityName), StrSpan("main", 4));
            if (!atMain) return false;
            return headDeactivatesAtMain(
                body, StrSpan(fr.rplExpr2), fr.knownHeadId, NameMap::MAIN_ID,
                nullptr, !parameters.compressor_mode, true);
        }

/// @brief Check one premise set against the firing gates and gather what
///        every rule record fired on it reads.
///
/// @details
/// The prelude of a firing of the join engine's complete bindings: the
/// consensus scope (the firing
/// join of the premises' scopes, D-732), the closed-scope
/// filter, purity, the witness-generation stamp and the premises' sorted
/// level run.
///
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param premises    One pointer per premise; a statement may stand for
///                    two premises.
/// @param count       How many premises there are (1 to
///                    `FiringPremises::kMaxPremises`).
/// @param genArena    The slot's gen-scratch arena: the level run is
///                    allocated there, only when the gates pass.
/// @param fp          Receives the premises and what the gates derive.
/// @param eagerLevels When true (default), computes `fp.combinedLevels` immediately;
///                    when false, defers `intStatementLevelsMap` lookups to `ensureFiringLevels`.
/// @return True when the premises may fire; false when a gate rejects them
///         (nothing allocated then).
/// @see fireRuleRecord, ensureFiringLevels.
bool prepareFiringPremises(const Memory& memoryBlock,
            const IntEncodedExpr* const* premises, int32_t count,
            ScratchArena& genArena, FiringPremises& fp,
            bool eagerLevels = true) const;

/// @brief Populate @p fp from premises already verified by join-side scope and
///        purity checks, storing a precomputed 64-bit premise level bitmask when
///        all premise levels lie in `[0, 63]`.
///
/// @details
/// Precondition: the caller has already established `consensusValidityId` via
/// the join's scope fold, confirmed the consensus passes the closed-scope filter,
/// and computed `pure`, `maxIteration`, and
/// `(levelMask, levelMaskReady)` incrementally during join descent. When
/// `levelMaskReady` is true, `ensureFiringLevels` unpacks `levelMask` in place
/// without touching `intStatementLevelsMap` or `genArena`; otherwise it falls
/// back to the full `intStatementLevelsMap` union.
///
/// @param memoryBlock         The firing block (read-only, Phase 2).
/// @param premises            Verified premise pointers (`1..FiringPremises::kMaxPremises`).
/// @param count               Number of premises.
/// @param consensusValidityId Pre-validated consensus scope identifier.
/// @param pure                Precomputed purity verdict across all premises.
/// @param maxIteration        Maximum `maxIteration` across all premises (`-1` if none).
/// @param fp                  Receives the populated `FiringPremises`.
/// @param levelMask           64-bit bitmask of non-negative premise levels in `[0, 63]`.
/// @param levelMaskReady      True iff all premise levels fit in @p levelMask.
/// @return Nothing.
/// @see prepareFiringPremises, ensureFiringLevels.
static void populateVerifiedFiringPremises(const Memory& memoryBlock,
            const IntEncodedExpr* const* premises, int32_t count,
            NameId consensusValidityId, bool pure, int32_t maxIteration,
            FiringPremises& fp, uint64_t levelMask = 0, bool levelMaskReady = false);

/// @brief Report whether @p memoryBlock is an anchor logic block.
///
/// @details
/// Forwards read-only to `LogicBlockIdentity::isAnchorLb` so `JoinFiring`
/// mirrors `HashRuleEvaluator::fireRuleRecord`'s incubator disintegration gate
/// without duplicating anchor-key prefix parsing.
///
/// @param memoryBlock Logic block to classify (read-only).
/// @return True iff @p memoryBlock carries the batch's anchor prefix.
/// @invariant Pure; reads only `blockIdentity` and `memoryBlock.exprKeyView()`.
/// @see LogicBlockIdentity::isAnchorLb.
bool isAnchorBlock(const Memory& memoryBlock) const {
    return blockIdentity.isAnchorLb(memoryBlock);
}
/// @brief Materialize the deduplicated sorted union of premise derivation levels on @p fp.
/// @details Scans `memoryBlock.intStatementLevelsMap` for each premise in `fp.premise`
///          carrying a nonzero `originalId` (skipping reflexive `=` premises and `-1`
///          non-derived levels), allocates on @p genArena only when at least one level is
///          present, sorts/deduplicates, and marks `fp.levelsReady = true`.
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param genArena    The slot's gen-scratch arena receiving `fp.combinedLevels`.
/// @param fp          Premise set previously populated by `prepareFiringPremises`.
/// @return Nothing.
static void ensureFiringLevels(const Memory& memoryBlock, ScratchArena& genArena,
            FiringPremises& fp);
/// @brief Seal the premises' texts onto a task's pages in the origin order
///        of a head record.
///
/// @details
/// Sorted by decoded text, then decoded scope; a premise standing for two
/// rule premises is cited twice. Called once per premise set, on its first
/// head record.
///
/// @param memoryBlock The firing block (its name map decodes the texts).
/// @param fp          The premise set; its sealed texts are filled.
/// @param sealedPages The task's page set the texts are sealed onto.
static void sealFiringPremises(const Memory& memoryBlock, FiringPremises& fp,
            SealedPageSet& sealedPages);
/// @brief Whether a fired head the block already knows is still recorded
///        when the join drops known heads.
///
/// @details
/// The join of a main batch drops a binding whose head the block knows at
/// the head's scope or an ancestor (`join_drop_known_heads`, D-796). Kept:
/// the head of an
/// induction-hypothesis rule, an application of the anchor, a firing of a
/// gated OR copy, and a head that ends the block's burst (at `main`, the
/// sole remaining goal, or a head whose negation is known at `main` in a
/// primed or recursion block).
///
/// @param memoryBlock   The firing block (read-only, phase 2).
/// @param head          The fired head's text.
/// @param headId        The head's name id in the block, 0 when the block
///                      knows the head without holding its name.
/// @param scopeId       The scope the head is fired at.
/// @param recursionHead The rule is an induction-hypothesis rule of the
///                      block.
/// @param ruleText      The fired rule's text as installed.
/// @param scratchArena  The worker's scratch arena, for the negated head's
///                      bytes (released on return).
/// @return True when the record is kept; false when it is dropped.
/// @invariant Mutates nothing; never mints in the `NameMap`; a compressor
///            batch keeps every derivation (asserted).
/// @see fireRuleRecord, burstDeactivates.
bool knownHeadKept(const Memory& memoryBlock, StrSpan head, NameId headId, NameId scopeId,
            bool recursionHead, StrSpan ruleText, ScratchArena& scratchArena) const;
/// @brief Fire one rule record on one premise set.
///
/// @details
/// The record half of a firing, shared by the hash engine and the join
/// engine: the head template instantiated through @p brPairs, the deposit
/// scope (I-38), and the demand, head or marker record with its gates,
/// appended to @p sealedPages; nothing when a gate of the record rejects
/// it.
///
/// @param memoryBlock The firing block (read-only, phase 2).
/// @param fp          The premise set (`prepareFiringPremises`).
/// @param lmv         The rule record's data.
/// @param ruleIn      The interner of the record's ids (the block's, or the
///                    theorem store's for a store rule).
/// @param fromStore   The record is a theorem store rule (D-663).
/// @param brPairs     Per variable, its decimal and its name.
/// @param numNormVars How many variables @p brPairs holds.
/// @param coreId      The worker's scratch slot.
/// @param sealedPages The task's page set the record is appended to.
/// @param localRule    The record is one of the block's own rules (a record of
///                     the block's store in the pool of the local or the new
///                     local rules, whatever pool fires the binding). In an
///                     incubator block such a firing disintegrates its head
///                     also without a local premise
///                     (D-916); in a block
///                     primed for contradiction its positive existence head
///                     is recorded as forced
///                     (D-917).
/// @param prebuiltHead Optional pre-instantiated flat head text on the caller's
///                     scratch arena for plain heads and flat `ordis2Demand` rules
///                     (`len > 0` skips template key substitution and `u_` stripping).
/// @see prepareFiringPremises, applyFiringRecords.
void fireRuleRecord(const Memory& memoryBlock, FiringPremises& fp,
            const LmvBlobView& lmv, const ValueInterner& ruleIn, bool fromStore,
            const StrReplacement* brPairs, NameId numNormVars, unsigned coreId,
            SealedPageSet& sealedPages, bool localRule = false,
            StrSpan prebuiltHead = StrSpan());

/// @brief Compare two ascending-unique integer level runs in strict lexicographical order.
/// @param a  First sorted-unique level array (may be null iff @p an == 0).
/// @param an Length of @p a.
/// @param b  Second sorted-unique level array (may be null iff @p bn == 0).
/// @param bn Length of @p b.
/// @return True iff @p a is strictly lexicographically less than @p b.
static bool levelsLexLess(const int* a, int32_t an, const int* b, int32_t bn) {
    const int32_t mn = an < bn ? an : bn;
    for (int32_t i = 0; i < mn; ++i) {
        if (a[i] != b[i]) return a[i] < b[i];
    }
    return an < bn;
}

/// @brief Compare two sorted-unique level sets over `[0, 63]` represented as 64-bit
///        bitmasks in strict lexicographical order, matching `levelsLexLess` identically.
///
/// @details
/// Locates the lowest bit position `k` where @p a and @p b differ (`lowestBit = diff & (~diff + 1)`).
/// Every level `< k` is identical in both sets. If `k` is in @p a (and absent from @p b),
/// @p a is lexicographically smaller iff @p b has some level `> k`; otherwise @p a is smaller
/// iff @p a has no level `> k` (so @p a is a strict prefix of @p b).
///
/// @param a First 64-bit level bitmask (`bit i` set iff level `i` is present).
/// @param b Second 64-bit level bitmask (`bit i` set iff level `i` is present).
/// @return True iff the ascending level run of @p a is strictly lexicographically less than @p b's.
/// @invariant Pure, branch-minimal, O(1), exact twin of `levelsLexLess` on `[0, 63]`.
/// @see levelsLexLess.
static constexpr bool levelMaskLexLess(uint64_t a, uint64_t b) noexcept {
    const uint64_t diff = a ^ b;
    if (diff == 0) return false;
    const uint64_t lowestBit = diff & (~diff + uint64_t{ 1 });
    const uint64_t higherMask = ~(lowestBit | (lowestBit - uint64_t{ 1 }));
    return ((a & lowestBit) != 0) ? ((b & higherMask) != 0) : ((a & higherMask) == 0);
}

public:
/// @brief Merge one burst's firing records in canonical chunk order,
        ///        deduplicate redundant deposits, and apply them to the LB.
        ///
        /// @details
        /// Consumer of the `FiringRecord`s of one block's Phase 2 — written by
        /// `fireRuleRecord` — handed in as the LB's sealed part sets in part order, each
        /// carrying its records in ascending `joinChunk` append order. Rather than
        /// sorting all records by string keys, this performs an O(N log P) k-way merge
        /// over `parts[0..partCount-1]` in canonical chunk order (O(N) zero-sort pass
        /// when `partCount == 1`) paired with burst-wide hash deduplication for plain
        /// heads (picking the lexicographically minimal level run together with its
        /// firing origin, while merging `doNotDisintegrate`, `allowOrDisintegration`,
        /// `forceExistence`, and `iteration`), known-head origins, markers (by
        /// integration prep key and algebra key), catch permissions, and demands.
        /// Induction hypothesis firings (dropped at or below `_if_` scopes and
        /// positive-product contradiction scopes), bracket lemma heads (canonically sorted
        /// before `forceBracketHead`), and `compressor_mode` keep their full
        /// per-firing application path.
        ///
        /// @param memoryBlock LB whose containers receive the deposits.
        /// @param parts     The LB's sealed part sets in part order; each set's
        ///                  record chain is read in append order (never mutated).
        /// @param partCount Number of part sets (`>= 0`; 0 deposits nothing).
        /// @param lastJoinChunk The last chunk of the join's enumeration whose
        ///                  records are applied: a record with a higher
        ///                  `FiringRecord::joinChunk` is left out.
        /// @see `fireRuleRecord` — the records' producer.
        /// @see `FiringRecord` — the record shape.
        /// @see `D-117`.
void applyFiringRecords(Memory& memoryBlock,
            SealedPageSet* const* parts, int32_t partCount,
            int32_t lastJoinChunk = INT32_MAX);
private:
const ProverParameters& parameters;
const CompiledDefinitionRegistry& definitions;
AdmissionPolicy& admissionPolicy;
const LogicBlockIdentity& blockIdentity;
const IfScopeIdentity& ifScopeIdentity;
BracketOpeningProcessor& bracketOpening;
};
}
