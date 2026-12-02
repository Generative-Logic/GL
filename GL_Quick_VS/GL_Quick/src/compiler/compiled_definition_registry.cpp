/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "compiled_definition_registry.hpp"

#include <algorithm>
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
    std::lock_guard<std::mutex> lock(tableJoinRequestMutex.mutex);
    for (int32_t i = 0; i < tableJoinRequestCount; ++i) {
        if (tableJoinRequestLens[static_cast<std::size_t>(i)] == key.len
            && std::memcmp(tableJoinRequestBytes[static_cast<std::size_t>(i)].data(), key.ptr,
                           static_cast<std::size_t>(key.len)) == 0) return;
    }
    assert(tableJoinRequestCount < kMaxTableJoinRequests
        && "requestTableJoin: more than kMaxTableJoinRequests table-join keys requested in one burst");
    std::memcpy(tableJoinRequestBytes[static_cast<std::size_t>(tableJoinRequestCount)].data(), key.ptr,
                static_cast<std::size_t>(key.len));
    tableJoinRequestLens[static_cast<std::size_t>(tableJoinRequestCount)] = key.len;
    ++tableJoinRequestCount;
}

/// @brief Take every waiting table-join key and empty the request pool.
///
/// @details Copies the pool's keys out under the request mutex, resets the
/// pool and sorts the keys (D-807).
///
/// @return The waiting keys in ascending text order.
/// @invariant Single-threaded seam only.
/// @see requestTableJoin.
std::vector<std::string> CompiledDefinitionRegistry::takeTableJoinRequests() const {
    std::vector<std::string> keys;
    {
        std::lock_guard<std::mutex> lock(tableJoinRequestMutex.mutex);
        keys.reserve(static_cast<std::size_t>(tableJoinRequestCount));
        for (int32_t i = 0; i < tableJoinRequestCount; ++i) {
            keys.emplace_back(tableJoinRequestBytes[static_cast<std::size_t>(i)].data(),
                              static_cast<std::size_t>(tableJoinRequestLens[static_cast<std::size_t>(i)]));
        }
        tableJoinRequestCount = 0;
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}
} // namespace gl
