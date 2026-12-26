/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../inference/hash_rule_installer.hpp"
#include <cassert>
#include <utility>
namespace gl::tests {
struct HashRuleInstallerFixture {
// Make `(core, polarity)` a premise core of the block that owns `store`:
// append a one-premise join rule record in `pool` of `store` whose
// premise is `core` with that polarity and `arity` distinct variables. The
// record's rule data is a minimal marker value interned in `ruleInterner`
// (no head or level) so `JoinFiring::syncRuleIndexMeta` decodes a valid
// positive `valueId` while giving `forEachPremiseCore` the premise to read.
// The owner packs the core's name id with the main scope, an owner no removal
// names.
static void plantPremiseCore(JoinRuleStore& store, ValueInterner& ruleInterner,
                             int32_t pool, NameId core, int32_t polarity,
                             int32_t arity) {
    assert(pool != 0 && "plantPremiseCore: a record enters a pool");
    assert(core > 0 && (polarity == 0 || polarity == 1)
        && arity >= 0 && arity <= ExecutionParameters::MAX_ARITY);
    JoinAtom premise{};
    premise.nameId = core;
    premise.negation = polarity;
    premise.arity = arity;
    for (int32_t a = 0; a < arity; ++a) premise.variable[a] = a;
    ScratchArena& arena = genScratchArenas().forSlot(genScratchArenas().slotCount() - 1);
    const ArenaOffset mark = arena.cursor();
    const int32_t markerValueId = ruleInterner.encode(StrSpan("(marker)", 8));
    int32_t blobLength = 0;
    const char* blob = serializeLmvIdsBlob(arena, markerValueId, true, nullptr, 0, nullptr, 0, 0,
        NameMap::MAIN_ID, nullptr, 0, RuleJustification::none, false, true, false,
        false, blobLength);
    store.append(&premise, 1, arity, blob, blobLength,
        packRuleOwner(static_cast<int32_t>(core), NameMap::MAIN_ID), NameMap::MAIN_ID,
        pool, packRuleOwner(static_cast<int32_t>(core), NameMap::MAIN_ID));
    arena.popTo(mark);
}
// The same record in the pool of all rules of `memory` (its overall memory).
static void plantPremiseCore(Memory& memory, NameId core, int32_t polarity, int32_t arity) {
    assert(memory.overallHashMemory.joinRules != nullptr && memory.overallHashMemory.joinPool != 0
        && "plantPremiseCore: the hash memory belongs to no block's join rule store");
    plantPremiseCore(*memory.overallHashMemory.joinRules, memory.ruleInterner,
                     memory.overallHashMemory.joinPool, core, polarity, arity);
}
template<class Owner, class... Args> static decltype(auto) extractRemainingArgs(Owner& target, Args&&... args) { return target.extractRemainingArgs(std::forward<Args>(args)...); }
};
}
