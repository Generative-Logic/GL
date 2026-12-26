/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "compiled_definition_registry.hpp"
#include "../compilation_state.hpp"
#include "../proof/worker_context.hpp"

#include <algorithm>
#include <array>
#include <cassert>

namespace gl {
/// @brief Install configured source definitions and classify operators.
/// @details This runs after loading prior compiled definitions and before source compilation.
/// @param configurations Source configuration map.
/// @return None.
void CompiledDefinitionRegistry::configure(ce::CoreExpressionMap configurations) {
coreExpressionMap = std::move(configurations);
operators.clear();
    for (const auto& kv : coreExpressionMap) {
        // Python equivalent: if input_args and output_args
        if (!kv.second.inputArgs.empty() && !kv.second.outputArgs.empty()) {
            operators.insert(kv.first);
        }
    }
    markStaticImageDirty();
}

/// @brief Decide whether an incubator theorem with @p chain and @p head may
///        broadcast rules and existence reformulations to other blocks.
///
/// @details
/// Extracts the head predicate with `extractExpressionUniversalSpan` (handling
/// positive and negated atoms; compound non-atoms yield a defined `nullptr`
/// miss in `coreConfig`) and returns `false` when `coreConfig` sets
/// `incubatorBroadcast == false`. When the head predicate is equality `'='`
/// (`=` or `!=`) and `chain.size() >= 2`, checks whether the trailing
/// premise in @p chain is positive (`!chain.back().empty() && chain.back()[0] == '('`,
/// ignoring negated premises `!(op[...])`), extracts its predicate with
/// `extractExpressionUniversalSpan`, and if it is a configured operator
/// (`!outputIndices.empty()`) with `incubatorBroadcast == false`, returns
/// `false`. When the head predicate is a compiler-generated numbered compound
/// entity (`isNumberedCompilationName`: `existence<N>`, `implication<N>`,
/// `and<N>`, or `or<N>`), iteratively traverses its `elements` with a bounded
/// stack-allocated worklist (zero heap allocation, zero recursion), even when
/// `StructuralCompiler::extendCoreExpressionMap` or
/// `OrRuleCompiler::findOrMintOrOperator` registered a synthetic default
/// `coreExpressionMap` entry for it: any element whose `coreConfig` sets
/// `incubatorBroadcast == false` returns `false`, public/named MPLs
/// (configured or inherited) are authoritative boundaries and are never
/// descended into, and nested numbered compound entities are queued once each.
/// Otherwise returns `true`.
///
/// @param chain Disintegrated premise strings of the theorem.
/// @param head  Implication head string (positive or negated, non-empty).
/// @return `true` iff broadcast and theorem reformulation are allowed in
///         incubator mode.
/// @invariant `@p head` is non-empty and compound traversal stays within its
///            256-node stack bound (both asserted); pure read over
///            `coreExpressionMap` and `compiledExpressions`, missing entries
///            default to `true`.
/// @see TheoremPublisher::updateGlobalSingleChapter,
///      TheoremPublisher::updateGlobal,
///      OrEliminationBuilder::constructOrEliminationInRun,
///      OrTheoremBuilder::constructOrTheoremsInRun,
///      BlockMailProcessor::filterBroadcastableIncubatorProvedTheorems.
bool CompiledDefinitionRegistry::allowsIncubatorBroadcast(
    const std::vector<std::string>& chain,
    const std::string& head) const {
    assert(!head.empty() && "allowsIncubatorBroadcast: empty theorem head");
    const StrSpan headPred = extractExpressionUniversalSpan(StrSpan(head));
    const ce::CoreExpressionConfig* headCfg = this->coreConfig(headPred);
    if (headCfg != nullptr && !headCfg->incubatorBroadcast) return false;
    if (equalSpans(headPred, StrSpan("=", 1)) && chain.size() >= 2
        && !chain.back().empty() && chain.back()[0] == '(') {
        const StrSpan lastPred = extractExpressionUniversalSpan(StrSpan(chain.back()));
        const ce::CoreExpressionConfig* lastCfg = this->coreConfig(lastPred);
        if (lastCfg != nullptr && !lastCfg->outputIndices.empty() && !lastCfg->incubatorBroadcast) {
            return false;
        }
    }
    const LogicalEntity* headEntity = this->compiledEntity(headPred);
    if (headEntity != nullptr
        && isNumberedCompilationName(headPred, StrSpan(headEntity->category))) {
        constexpr std::size_t kMaxCompoundWalkNodes = 256;
        std::array<const LogicalEntity*, kMaxCompoundWalkNodes> stack{};
        std::array<const LogicalEntity*, kMaxCompoundWalkNodes> visited{};
        std::size_t stackSize = 0;
        std::size_t visitedCount = 0;
        stack[stackSize++] = headEntity;
        visited[visitedCount++] = headEntity;
        while (stackSize > 0) {
            const LogicalEntity* cur = stack[--stackSize];
            for (const std::string& elem : cur->elements) {
                const StrSpan elemPred = extractExpressionUniversalSpan(StrSpan(elem));
                const ce::CoreExpressionConfig* elemCfg = this->coreConfig(elemPred);
                if (elemCfg != nullptr && !elemCfg->incubatorBroadcast) return false;
                const LogicalEntity* sub = this->compiledEntity(elemPred);
                if (sub == nullptr
                    || !isNumberedCompilationName(elemPred, StrSpan(sub->category))) {
                    continue;
                }
                bool seen = false;
                for (std::size_t i = 0; i < visitedCount; ++i) {
                    if (visited[i] == sub) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    assert(visitedCount < kMaxCompoundWalkNodes
                        && "allowsIncubatorBroadcast: compound walk exceeded node bound");
                    assert(stackSize < kMaxCompoundWalkNodes
                        && "allowsIncubatorBroadcast: compound walk stack overflow");
                    visited[visitedCount++] = sub;
                    stack[stackSize++] = sub;
                }
            }
        }
    }
    return true;
}

/// @brief Whether incubator mode spawns a negated-head contradiction LB for
///        conjectures whose conclusion head is @p head.
///
/// @details
/// Extracts the head predicate with `extractExpressionUniversalSpan` (covering
/// both positive `(pred[...])` and negated `!(pred[...])` atoms; compound
/// non-atoms yield a defined `nullptr` miss in `coreConfig`) and returns
/// `true` iff `coreConfig` sets `incubatorNegatedHeadContradiction == true`.
/// Allows selective negated-head contradiction in incubator batches (for
/// example direct anchor-level unary predicates like `prime`) without
/// spawning complementary contradiction LBs across the entire batch.
///
/// @param head Conjecture implication head string (non-empty).
/// @return `true` iff the head predicate opts in via
///         `incubator_negated_head_contradiction`.
/// @invariant `@p head` is non-empty (asserted); pure read over
///            `coreExpressionMap`, missing entries default to `false`.
/// @see ProofGridBuilder::recordTheoremSeeding.
bool CompiledDefinitionRegistry::allowsIncubatorNegatedHeadContradiction(
    const std::string& head) const {
    assert(!head.empty() && "allowsIncubatorNegatedHeadContradiction: empty conjecture head");
    const StrSpan headPred = extractExpressionUniversalSpan(StrSpan(head));
    const ce::CoreExpressionConfig* headCfg = this->coreConfig(headPred);
    return headCfg != nullptr && headCfg->incubatorNegatedHeadContradiction;
}
/// @brief Record that the uniqueness probe found a slot of a configured
///        definition single-valued (D-891).
///
/// @details
/// Inserts @p slot into the entity's ascending `singleValuedSlots` and
/// appends (name, slot) to the flat list `singleValuedSlotList`. Called at
/// the prover's start (`Prover::markSingleValuedSlots`), a single-threaded
/// seam before any burst.
///
/// @param name The configured definition's name.
/// @param slot The zero-based slot.
/// @return None.
/// @invariant The definition is configured and has a compiled entity, @p slot
///            lies within its arity and is typed `P(x(1)(1))`, and each slot
///            is recorded once (all asserted).
/// @see LogicalEntity::singleValuedSlots.
void CompiledDefinitionRegistry::recordSingleValuedSlot(const std::string& name, int32_t slot) {
    assert(expressionsFromConfig.count(name) != 0
        && "recordSingleValuedSlot: the definition is configured");
    const auto config = coreExpressionMap.find(name);
    assert(config != coreExpressionMap.end() && slot >= 0 && slot < config->second.arity
        && "recordSingleValuedSlot: the slot lies within the definition's arity");
    const auto set = config->second.definitionSets.find(std::to_string(slot + 1));
    assert(set != config->second.definitionSets.end() && set->second.first == "P(x(1)(1))"
        && "recordSingleValuedSlot: the slot is typed as a binary relation");
    (void)set;
    const auto entity = compiledExpressions.find(name);
    assert(entity != compiledExpressions.end()
        && "recordSingleValuedSlot: the definition has a compiled entity");
    std::vector<int32_t>& slots = entity->second.singleValuedSlots;
    const auto at = std::lower_bound(slots.begin(), slots.end(), slot);
    assert((at == slots.end() || *at != slot) && "recordSingleValuedSlot: a slot is recorded once");
    slots.insert(at, slot);
    singleValuedSlots.emplace_back(name, slot);
    markEntityDirty(name);
    markSingleValuedSlotsDirty();
}

/// @brief Whether a statement is a finite table fact.
///
/// @details
/// The statement's operator must resolve to a compiled `or` entity with at
/// least two alternatives. Every alternative must be positive and either an
/// equality itself or a compiled `and` entity whose elements are all positive
/// equalities; the first other shape ends the test with "no"
/// (D-807).
///
/// @param statement The statement's text, every argument fixed.
/// @return True exactly for a finite table fact.
/// @invariant Heap-free; at most one registry probe per alternative.
/// @see tableJoin.
bool CompiledDefinitionRegistry::isFiniteTable(StrSpan statement) const {
    if (statement.len < 3 || statement[0] != '(') return false;
    const LogicalEntity* table = compiledEntity(extractExpressionSpan(statement));
    if (table == nullptr || table->category != "or" || table->elements.size() < 2) return false;
    for (const std::string& alternative : table->elements) {
        const StrSpan row(alternative);
        if (row.len < 3 || row[0] != '(') return false;
        if (startsWithSpan(row, "(=[", 3)) continue;
        const LogicalEntity* conjunction = compiledEntity(extractExpressionSpan(row));
        if (conjunction == nullptr || conjunction->category != "and" || conjunction->elements.size() < 2) return false;
        for (const std::string& member : conjunction->elements)
            if (!startsWithSpan(StrSpan(member), "(=[", 3)) return false;
    }
    return true;
}

/// @brief Read the joined table compiled for a group key.
///
/// @details One transparent map lookup; a miss is the defined answer "not
/// compiled yet" (D-807).
///
/// @param key The group key.
/// @return The entry, or `nullptr` when the key was never compiled.
/// @invariant Zero allocation.
/// @see requestTableJoin.
const CompiledDefinitionRegistry::TableJoinEntry* CompiledDefinitionRegistry::tableJoin(StrSpan key) const {
    const auto found = tableJoins.find(std::string_view(key.ptr, static_cast<std::size_t>(key.len)));
    return found == tableJoins.end() ? nullptr : &found->second;
}

/// @brief Ask the next barrier to compile the joined table of a group key.
///
/// @details Under the request mutex: a key already in the pool is left
/// alone, a new key is copied into the next free slot
/// (D-807).
///
/// @param key The group key.
/// @return None.
/// @invariant The key fits a slot and a slot is free (asserted); heap-free.
/// @see takeTableJoinRequests.
void CompiledDefinitionRegistry::requestTableJoin(StrSpan key) const {
    assert(key.len > 0 && key.len <= kMaxTableJoinKeyBytes
        && "requestTableJoin: a table-join key longer than kMaxTableJoinKeyBytes");
    std::lock_guard<std::mutex> lock(tableJoinRequestPool_.mutex.mutex);
    tableJoinRequestPool_.ensureAllocated();
    const auto keyBytes = static_cast<std::size_t>(kMaxTableJoinKeyBytes);
    for (int32_t i = 0; i < tableJoinRequestPool_.count; ++i) {
        const char* slot = tableJoinRequestPool_.bytes + static_cast<std::size_t>(i) * keyBytes;
        if (tableJoinRequestPool_.lens[i] == key.len
            && std::memcmp(slot, key.ptr, static_cast<std::size_t>(key.len)) == 0) return;
    }
    assert(tableJoinRequestPool_.count < kMaxTableJoinRequests
        && "requestTableJoin: more than kMaxTableJoinRequests table-join keys requested in one burst");
    char* dst = tableJoinRequestPool_.bytes + static_cast<std::size_t>(tableJoinRequestPool_.count) * keyBytes;
    std::memcpy(dst, key.ptr, static_cast<std::size_t>(key.len));
    tableJoinRequestPool_.lens[tableJoinRequestPool_.count] = key.len;
    ++tableJoinRequestPool_.count;
}

/// @brief Take every waiting table-join key and empty the request pool.
///
/// @details Copies the pool's keys out under the request mutex, resets the
/// pool and sorts the keys (D-807). Returns an empty vector without allocating
/// the pool when no keys are waiting.
///
/// @return The waiting keys in ascending text order.
/// @invariant Single-threaded seam only.
/// @see requestTableJoin.
std::vector<std::string> CompiledDefinitionRegistry::takeTableJoinRequests() const {
    std::vector<std::string> keys;
    {
        std::lock_guard<std::mutex> lock(tableJoinRequestPool_.mutex.mutex);
        if (tableJoinRequestPool_.count == 0) return keys;
        assert(tableJoinRequestPool_.bytes != nullptr && tableJoinRequestPool_.lens != nullptr
            && "takeTableJoinRequests: non-zero count with unallocated request pool");
        keys.reserve(static_cast<std::size_t>(tableJoinRequestPool_.count));
        const auto keyBytes = static_cast<std::size_t>(kMaxTableJoinKeyBytes);
        for (int32_t i = 0; i < tableJoinRequestPool_.count; ++i) {
            const char* slot = tableJoinRequestPool_.bytes + static_cast<std::size_t>(i) * keyBytes;
            keys.emplace_back(slot, static_cast<std::size_t>(tableJoinRequestPool_.lens[i]));
        }
        tableJoinRequestPool_.count = 0;
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

/// @brief Begin deferring `syncStaticImage()` calls on @p registry.
/// @details Asserts single-threaded execution and increments `deferSyncDepth`.
/// @param registry Registry whose static image rebuilds are coalesced.
/// @return Constructed guard.
CompiledDefinitionRegistry::StaticImageSyncDeferGuard::StaticImageSyncDeferGuard(
    const CompiledDefinitionRegistry& registry)
    : registry_(registry) {
    assert(!WorkerContext::inParallelWorkerPhase()
        && "StaticImageSyncDeferGuard: must run at a single-threaded seam");
    ++registry_.staticImageHolder_.deferSyncDepth;
}

/// @brief End deferring `syncStaticImage()` calls and sync if outermost.
/// @details Asserts single-threaded execution and `deferSyncDepth > 0`;
///          rebuilds the snapshot once when `deferSyncDepth` returns to `0`.
/// @return Nothing.
CompiledDefinitionRegistry::StaticImageSyncDeferGuard::~StaticImageSyncDeferGuard() {
    assert(!WorkerContext::inParallelWorkerPhase()
        && "StaticImageSyncDeferGuard: must exit at a single-threaded seam");
    assert(registry_.staticImageHolder_.deferSyncDepth > 0
        && "StaticImageSyncDeferGuard: unmatched exit");
    --registry_.staticImageHolder_.deferSyncDepth;
    if (registry_.staticImageHolder_.deferSyncDepth == 0) {
        registry_.syncStaticImage();
    }
}

/// @brief Mark one compiled entity entry out of date in `StaticDefinitionImage`.
/// @details Records @p name for O(delta) `applyIncremental()` unless a full
///          rebuild is already queued.
/// @param name Core expression name in `compiledExpressions`.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void CompiledDefinitionRegistry::markEntityDirty(const std::string& name) {
    staticImageHolder_.dirty = true;
    if (!staticImageHolder_.fullRebuildNeeded) {
        staticImageHolder_.dirtyEntities.push_back(name);
    }
}

/// @brief Mark one core configuration entry out of date in `StaticDefinitionImage`.
/// @details Records @p name for O(delta) `applyIncremental()` unless a full
///          rebuild is already queued.
/// @param name Core expression name in `coreExpressionMap`.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void CompiledDefinitionRegistry::markCoreConfigDirty(const std::string& name) {
    staticImageHolder_.dirty = true;
    if (!staticImageHolder_.fullRebuildNeeded) {
        staticImageHolder_.dirtyCoreConfigs.push_back(name);
    }
}

/// @brief Mark the compiled-OR index out of date after an append via `indexCompiledOr`.
/// @details Defers copying the appended entry and shape table until the next sync.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see indexCompiledOr, syncStaticImageNow.
void CompiledDefinitionRegistry::markOrIndexDirty() {
    staticImageHolder_.dirty = true;
    if (!staticImageHolder_.fullRebuildNeeded) {
        staticImageHolder_.dirtyOrIndex = true;
    }
}

/// @brief Mark one table-join entry out of date in `StaticDefinitionImage`.
/// @details Records @p key for O(delta) `applyIncremental()` unless a full
///          rebuild is already queued.
/// @param key Group key in `tableJoins`.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void CompiledDefinitionRegistry::markTableJoinDirty(const std::string& key) {
    staticImageHolder_.dirty = true;
    if (!staticImageHolder_.fullRebuildNeeded) {
        staticImageHolder_.dirtyTableJoins.push_back(key);
    }
}

/// @brief Mark `typedEqualityEntities` out of date after an append.
/// @details Defers copying appended typed-equality records until the next sync.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see syncStaticImageNow, markStaticImageDirty.
void CompiledDefinitionRegistry::markTypedEqDirty() {
    staticImageHolder_.dirty = true;
    if (!staticImageHolder_.fullRebuildNeeded) {
        staticImageHolder_.dirtyTypedEq = true;
    }
}

/// @brief Mark `singleValuedSlots` out of date after an append.
/// @details Defers copying appended single-valued slot marks until the next sync.
/// @return Nothing.
/// @invariant Single-threaded compilation seams only.
/// @see recordSingleValuedSlot, syncStaticImageNow.
void CompiledDefinitionRegistry::markSingleValuedSlotsDirty() {
    staticImageHolder_.dirty = true;
    if (!staticImageHolder_.fullRebuildNeeded) {
        staticImageHolder_.dirtySingleValuedSlots = true;
    }
}

/// @brief Rebuild or incrementally sync the frozen `StaticDefinitionImage` snapshot immediately.
/// @details Single-threaded seam only (asserts `!WorkerContext::inParallelWorkerPhase()`).
///          Ignores active `StaticImageSyncDeferGuard` scopes so compiler helpers that
///          must read `staticImage()` synchronously stay clean without weakening the
///          strict `staticImage()` assertion (Rule 19). Runs full `rebuild()` when
///          unsynced, flagged `fullRebuildNeeded`, or above `kCompactDeadBytesThreshold`;
///          otherwise sorts and deduplicates dirty key lists and patches only dirty
///          entries via `applyIncremental()`. Returns in O(1) when clean and synced.
/// @return Nothing.
void CompiledDefinitionRegistry::syncStaticImageNow() const {
    assert(!WorkerContext::inParallelWorkerPhase()
        && "CompiledDefinitionRegistry::syncStaticImageNow: must run at a single-threaded seam");
    if (!staticImageHolder_.dirty && staticImageHolder_.image.synced()) return;
    if (staticImageHolder_.fullRebuildNeeded
        || !staticImageHolder_.image.synced()
        || staticImageHolder_.image.deadBytes() > StaticDefinitionImage::kCompactDeadBytesThreshold) {
        staticImageHolder_.image.rebuild(*this);
        staticImageHolder_.clearDirty();
        return;
    }

    auto collectSpans = [](std::vector<std::string>& names, std::vector<StrSpan>& out) {
        if (names.empty()) return;
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        out.reserve(names.size());
        for (const std::string& s : names) {
            out.emplace_back(s.data(), static_cast<int32_t>(s.size()));
        }
    };
    std::vector<StrSpan> coreSpans;
    std::vector<StrSpan> entitySpans;
    std::vector<StrSpan> tableJoinSpans;
    collectSpans(staticImageHolder_.dirtyCoreConfigs, coreSpans);
    collectSpans(staticImageHolder_.dirtyEntities, entitySpans);
    collectSpans(staticImageHolder_.dirtyTableJoins, tableJoinSpans);

    staticImageHolder_.image.applyIncremental(
        *this,
        coreSpans.data(), static_cast<int32_t>(coreSpans.size()),
        entitySpans.data(), static_cast<int32_t>(entitySpans.size()),
        staticImageHolder_.dirtyOrIndex,
        tableJoinSpans.data(), static_cast<int32_t>(tableJoinSpans.size()),
        staticImageHolder_.dirtyTypedEq,
        staticImageHolder_.dirtySingleValuedSlots);
    staticImageHolder_.clearDirty();
}

/// @brief Rebuild the frozen `StaticDefinitionImage` snapshot if dirty or unsynced.
/// @details Single-threaded seam only (asserts `!WorkerContext::inParallelWorkerPhase()`).
///          Returns immediately in O(1) when already clean and synced, or when a
///          `StaticImageSyncDeferGuard` scope is active on this registry.
/// @return Nothing.
void CompiledDefinitionRegistry::syncStaticImage() const {
    assert(!WorkerContext::inParallelWorkerPhase()
        && "CompiledDefinitionRegistry::syncStaticImage: must run at a single-threaded seam");
    if (staticImageHolder_.deferSyncDepth > 0) return;
    syncStaticImageNow();
}

/// @brief Return pool blocks currently held by the lazy table-join request pool.
/// @details Returns `0` until the first `requestTableJoin` allocates the pool or
///          after `releaseTableJoinRequestPool()`.
/// @return Held block count from `staticMemory()` / `runMemory()`.
int64_t CompiledDefinitionRegistry::tableJoinRequestPoolBlocksHeld() const {
    std::lock_guard<std::mutex> lock(tableJoinRequestPool_.mutex.mutex);
    return tableJoinRequestPool_.arena.blocksHeld();
}

/// @brief Release the lazy table-join request pool's arena blocks back to `staticMemory()`.
/// @details Resets count and pointers under the pool mutex; subsequent requests
///          re-allocate lazily. Safe at single-threaded seams and unit tests.
/// @return Nothing.
void CompiledDefinitionRegistry::releaseTableJoinRequestPool() const {
    tableJoinRequestPool_.release();
}

namespace {

/// @brief Build one flattened `CompiledOrEntry` from a registered OR entity.
///
/// @details Flattens nested OR children recursively using the same signature-to-instance
/// token substitution walk as `flattenRegistryOrLeaves`, then pre-parses each flattened
/// leaf into prefix, argument tokens, signature slot mappings, and shape hash.
/// @param name Core entity name of the compiled OR.
/// @param rootLe Registered `LogicalEntity` (`category == "or"`).
/// @param compiledExpressions Registry map used to resolve nested OR children.
/// @return Populated `CompiledOrEntry` stored by value.
CompiledDefinitionRegistry::CompiledOrEntry buildCompiledOrEntry(
    const std::string& name,
    const LogicalEntity& rootLe,
    const CompiledExpressionMap& compiledExpressions) {
    assert(rootLe.category == "or"
        && "buildCompiledOrEntry: entity must be or-category");
    CompiledDefinitionRegistry::CompiledOrEntry entry;
    entry.name = name;
    entry.sigArgs = ce::getArgs(rootLe.signature);
    entry.arity = static_cast<int32_t>(entry.sigArgs.size());

    std::vector<std::string> flattened;
    const auto walk = [&](const LogicalEntity& node, const std::string& instance,
                          const auto& self) -> void {
        const std::vector<std::string> sigArgs = ce::getArgs(node.signature);
        const std::vector<std::string> instArgs = ce::getArgs(instance);
        assert(sigArgs.size() == instArgs.size()
            && "buildCompiledOrEntry: instance arity differs from compiled or");
        std::map<std::string, std::string> rep;
        for (std::size_t a = 0; a < sigArgs.size(); ++a) {
            rep[sigArgs[a]] = instArgs[a];
        }
        for (const std::string& rawElem : node.elements) {
            const std::string subst = ce::replaceKeysInString(rawElem, rep);
            if (!subst.empty() && subst[0] == '(') {
                const StrSpan core = extractExpressionUniversalSpan(StrSpan(subst));
                const auto childIt = compiledExpressions.find(
                    std::string_view(core.ptr, static_cast<std::size_t>(core.len)));
                if (childIt != compiledExpressions.end() && childIt->second.category == "or") {
                    self(childIt->second, subst, self);
                    continue;
                }
            }
            flattened.push_back(subst);
        }
    };
    walk(rootLe, rootLe.signature, walk);
    assert(flattened.size() >= 2
        && "buildCompiledOrEntry: or entity flattens to fewer than two leaves");

    const auto isTokenOnly = [](const std::string& tok) -> bool {
        if (tok.empty()) return false;
        for (const unsigned char ch : tok) {
            const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
                || (ch >= '0' && ch <= '9') || ch == '_';
            if (!ok) return false;
        }
        return true;
    };

    entry.leafCount = static_cast<int32_t>(flattened.size());
    entry.leaves.reserve(flattened.size());
    entry.leafShapeSum = 0;

    for (std::string& raw : flattened) {
        CompiledDefinitionRegistry::CompiledOrLeaf leaf;
        leaf.sigSlot.fill(-1);
        leaf.sigTokIdx.fill(0);
        leaf.rawText = std::move(raw);
        const StrSpan full(leaf.rawText);
        leaf.negated = (full.len > 0 && full.ptr[0] == '!');
        const StrSpan body = leaf.negated
            ? StrSpan(full.ptr + 1, full.len - 1) : full;
        int32_t lb = -1;
        for (int32_t i = 0; i < body.len; ++i) {
            if (body.ptr[i] == '[') {
                lb = i;
                break;
            }
        }
        if (lb < 0) {
            leaf.hasBrackets = false;
            leaf.headPrefix = body.toStdString();
            leaf.arity = 0;
            leaf.simpleAtom = false;
        } else {
            leaf.hasBrackets = true;
            leaf.headPrefix = StrSpan(body.ptr, lb).toStdString();
            StrSpan args[ExecutionParameters::MAX_ARITY];
            leaf.arity = getArgsSpans(body, args, ExecutionParameters::MAX_ARITY);
            leaf.argTexts.reserve(static_cast<std::size_t>(leaf.arity));
            std::string rebuilt = leaf.negated ? "!" : "";
            rebuilt += leaf.headPrefix;
            rebuilt += '[';
            bool tokenSafe = true;
            for (int32_t a = 0; a < leaf.arity; ++a) {
                std::string argStr = args[a].toStdString();
                if (!isTokenOnly(argStr)) tokenSafe = false;
                for (int32_t s = 0; s < entry.arity; ++s) {
                    if (argStr == entry.sigArgs[static_cast<std::size_t>(s)]) {
                        leaf.sigSlot[static_cast<std::size_t>(a)] = s;
                        break;
                    }
                }
                int32_t idx = 0;
                bool isTok = (argStr.size() >= 3 && argStr[0] == 'u' && argStr[1] == '_');
                for (std::size_t d = 2; d < argStr.size() && isTok; ++d) {
                    isTok = (argStr[d] >= '0' && argStr[d] <= '9');
                    if (isTok) idx = idx * 10 + (argStr[d] - '0');
                }
                if (isTok && idx >= 1 && idx <= ExecutionParameters::MAX_ARITY) {
                    leaf.sigTokIdx[static_cast<std::size_t>(a)] = idx;
                }
                if (a > 0) rebuilt += ',';
                rebuilt += argStr;
                leaf.argTexts.push_back(std::move(argStr));
            }
            rebuilt += "])";
            leaf.simpleAtom = tokenSafe && (rebuilt == leaf.rawText);
        }
        leaf.shapeHash = CompiledDefinitionRegistry::orLeafShapeHash(
            leaf.negated, leaf.hasBrackets, leaf.arity, StrSpan(leaf.headPrefix));
        entry.leafShapeSum += leaf.shapeHash;
        entry.leaves.push_back(std::move(leaf));
    }
    return entry;
}

} // namespace

/// @brief Incrementally add a newly compiled OR entity to the pre-flattened shape index.
///
/// @details Asserts that @p name exists in `compiledExpressions` with category `"or"`.
/// If @p name is already indexed, falls back to `rebuildCompiledOrIndex()` so no stale
/// nested entry survives; otherwise appends the flattened `CompiledOrEntry` and updates
/// `compiledOrByName` and `compiledOrByShape`.
/// @param name Core name of the compiled OR entity.
/// @return None.
/// @invariant Single-threaded compilation seams only.
/// @see rebuildCompiledOrIndex, compiledOrIndexSynced.
void CompiledDefinitionRegistry::indexCompiledOr(const std::string& name) {
    const auto it = compiledExpressions.find(name);
    assert(it != compiledExpressions.end() && it->second.category == "or"
        && "indexCompiledOr: target is not a compiled or in compiledExpressions");
    if (compiledOrByName.find(name) != compiledOrByName.end()) {
        rebuildCompiledOrIndex();
        return;
    }
    const int32_t idx = static_cast<int32_t>(compiledOrEntries.size());
    CompiledOrEntry entry = buildCompiledOrEntry(name, it->second, compiledExpressions);
    const int32_t leafCount = entry.leafCount;
    const uint64_t shapeSum = entry.leafShapeSum;
    compiledOrEntries.push_back(std::move(entry));
    compiledOrByName.emplace(name, idx);
    if (leafCount <= ExecutionParameters::kMaxReducedOrLeaves) {
        const CompiledOrShapeKey key{ leafCount, shapeSum, idx };
        const auto less = [](const CompiledOrShapeKey& a, const CompiledOrShapeKey& b) {
            if (a.leafCount != b.leafCount) return a.leafCount < b.leafCount;
            if (a.leafShapeSum != b.leafShapeSum) return a.leafShapeSum < b.leafShapeSum;
            return a.entryIdx < b.entryIdx;
        };
        const auto pos = std::lower_bound(compiledOrByShape.begin(), compiledOrByShape.end(), key, less);
        compiledOrByShape.insert(pos, key);
    }
    markOrIndexDirty();
}

/// @brief Rebuild the pre-flattened compiled OR index from `compiledExpressions`.
///
/// @details Clears `compiledOrEntries`, `compiledOrByName`, and `compiledOrByShape`, then
/// flattens and indexes every `"or"` entry in `compiledExpressions` and sorts
/// `compiledOrByShape` deterministically.
/// @return None.
/// @invariant Single-threaded compilation seams only; every indexed entry matches
///            `compiledExpressions`.
/// @see indexCompiledOr, compiledOrIndexSynced.
void CompiledDefinitionRegistry::rebuildCompiledOrIndex() {
    compiledOrEntries.clear();
    compiledOrByName.clear();
    compiledOrByShape.clear();
    for (const auto& [name, le] : compiledExpressions) {
        if (le.category != "or") continue;
        const int32_t idx = static_cast<int32_t>(compiledOrEntries.size());
        CompiledOrEntry entry = buildCompiledOrEntry(name, le, compiledExpressions);
        if (entry.leafCount <= ExecutionParameters::kMaxReducedOrLeaves) {
            compiledOrByShape.push_back(CompiledOrShapeKey{
                entry.leafCount, entry.leafShapeSum, idx });
        }
        compiledOrByName.emplace(name, idx);
        compiledOrEntries.push_back(std::move(entry));
    }
    std::sort(compiledOrByShape.begin(), compiledOrByShape.end(),
        [](const CompiledOrShapeKey& a, const CompiledOrShapeKey& b) {
            if (a.leafCount != b.leafCount) return a.leafCount < b.leafCount;
            if (a.leafShapeSum != b.leafShapeSum) return a.leafShapeSum < b.leafShapeSum;
            return a.entryIdx < b.entryIdx;
        });
    markStaticImageDirty();
}

/// @brief Check whether the pre-flattened compiled OR index matches `compiledExpressions`.
///
/// @details Verifies bijection between `"or"` entries in `compiledExpressions` and
/// `compiledOrEntries` / `compiledOrByName`, plus sortedness of `compiledOrByShape`.
/// @return `true` iff every compiled OR entity is indexed once with no stale entries.
/// @invariant Read-only; deterministic.
/// @see rebuildCompiledOrIndex, indexCompiledOr.
bool CompiledDefinitionRegistry::compiledOrIndexSynced() const {
    std::size_t orCount = 0;
    std::size_t shapeEligibleCount = 0;
    for (const auto& [name, le] : compiledExpressions) {
        if (le.category != "or") continue;
        ++orCount;
        const auto byName = compiledOrByName.find(name);
        if (byName == compiledOrByName.end()) return false;
        const int32_t idx = byName->second;
        if (idx < 0 || static_cast<std::size_t>(idx) >= compiledOrEntries.size()) return false;
        const CompiledOrEntry& stored = compiledOrEntries[static_cast<std::size_t>(idx)];
        if (stored.name != name) return false;
        const CompiledOrEntry expected = buildCompiledOrEntry(name, le, compiledExpressions);
        if (stored.arity != expected.arity || stored.sigArgs != expected.sigArgs
            || stored.leafCount != expected.leafCount || stored.leafShapeSum != expected.leafShapeSum
            || stored.leaves.size() != expected.leaves.size()) {
            return false;
        }
        for (std::size_t li = 0; li < stored.leaves.size(); ++li) {
            if (stored.leaves[li].rawText != expected.leaves[li].rawText) return false;
        }
        if (stored.leafCount <= ExecutionParameters::kMaxReducedOrLeaves) ++shapeEligibleCount;
    }
    if (orCount != compiledOrEntries.size() || orCount != compiledOrByName.size()) return false;
    if (compiledOrByShape.size() != shapeEligibleCount) return false;
    std::vector<uint8_t> seen(compiledOrEntries.size(), 0);
    for (std::size_t si = 0; si < compiledOrByShape.size(); ++si) {
        const CompiledOrShapeKey& k = compiledOrByShape[si];
        if (k.entryIdx < 0 || static_cast<std::size_t>(k.entryIdx) >= compiledOrEntries.size()) return false;
        if (seen[static_cast<std::size_t>(k.entryIdx)] != 0) return false;
        seen[static_cast<std::size_t>(k.entryIdx)] = 1;
        const CompiledOrEntry& entry = compiledOrEntries[static_cast<std::size_t>(k.entryIdx)];
        if (entry.leafCount > ExecutionParameters::kMaxReducedOrLeaves) return false;
        if (k.leafCount != entry.leafCount || k.leafShapeSum != entry.leafShapeSum) return false;
        if (si > 0) {
            const CompiledOrShapeKey& prev = compiledOrByShape[si - 1];
            const bool strictlyGreater = (prev.leafCount < k.leafCount)
                || (prev.leafCount == k.leafCount && prev.leafShapeSum < k.leafShapeSum)
                || (prev.leafCount == k.leafCount && prev.leafShapeSum == k.leafShapeSum
                    && prev.entryIdx < k.entryIdx);
            if (!strictlyGreater) return false;
        }
    }
    return true;
}
} // namespace gl
