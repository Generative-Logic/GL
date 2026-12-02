/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "statement_arrivals.hpp"
#include "demand_built_rules.hpp"

namespace gl {

/// @brief Queue current-state reconciliation for a relevant known-fact key.
/// @details An unbuilt index will read current known state during bootstrap.
/// A built index only watches signed cores that still have active OR sources.
/// @param mb Owning block and its source/index state.
/// @param key Original expression and validity whose known membership changed.
/// @return Void.
void StatementArrivals::stageOrFactChange(Memory& mb, int64_t key) {
    stageDeferredOrEvent(mb, key);
    if (!mb.orImplicationMatches.built) return;
    const NameId original = static_cast<NameId>(uint64_t(key) >> 32);
    const StrSpan text = mb.nameMap.decodeView(original);
    const bool negated = text.len > 0 && text.ptr[0] == '!';
    const NameId core = mb.nameMap.lookup(extractExpressionUniversalSpan(text));
    assert(core != 0);
    const int64_t signedCore = packInt32Pair(core, negated);
    if (!mb.orImplicationMatches.postings().containsKey(
            orPostingKey(OrPostingKind::SourceCore, signedCore))) return;
    mb.orImplications.pendingFacts.push_back(key);
}

/// @brief Stage a known-row change that is an event of a demand-built OR
///        head (D-597) or equality introduction
///        (D-815).
/// @details A row shaped like a registered OR head's refutation template, a
/// negated row shaped like an equality introduction's negation template, or
/// one a waiting event names as its missing premise, is staged; any other
/// row is no event.
/// @param mb Owning block.
/// @param key Packed `(original, scope)` of the changed row.
/// @return Void.
void StatementArrivals::stageDeferredOrEvent(Memory& mb, int64_t key) {
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    const bool orRules = registry.hasOrRules();
    const bool introductions = registry.hasEqualityIntroductions();
    if (!orRules && !introductions) return;
    const NameId original = static_cast<NameId>(uint64_t(key) >> 32);
    const StrSpan text = mb.nameMap.decodeView(original);
    if ((orRules && registry.hasOrTrigger(text, DemandBuiltTrigger::Refutation))
        || (introductions && text.len > 0 && text.ptr[0] == '!'
            && registry.hasOrTrigger(text, DemandBuiltTrigger::Negation))
        || (!mb.deferredOrWaiting.empty() && mb.deferredOrWaiting.lookup(static_cast<int32_t>(original)) != 0)) {
        mb.pendingDeferredOrEvents.push_back(key);
    }
}
}
