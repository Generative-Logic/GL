/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../inference/hash_rule_index.hpp"
#include <cstring>
#include <string>

namespace gl::tests {

// Test scaffolding for the premise-pattern request filter
// (`premisePatternAdmits`): tests that hand-build key maps instead of
// installing rules give their rows matching premise patterns, so the key maps
// alone decide what the filter keeps.

// Encode an expression and place it at a scope.
inline IntEncodedExpr premiseRowAt(NameMap& nm, const char* text, NameId scope) {
    IntEncodedExpr row = encodeExpression(
        StrSpan(text, static_cast<int32_t>(std::strlen(text))), StrSpan("main", 4), nm);
    row.validityId = scope;
    return row;
}

// Register one premise directly into a premise-pattern index (the shape's
// u_ mask and the pattern's scope-major owner) -- the state a staged install
// leaves after its flush.
inline void registerPremisePattern(PremisePatternMap& patterns, const IntEncodedExpr& premise,
                                   NameId scope, int32_t copyId) {
    ScratchArena& g = genScratchArenas().forSlot(genScratchArenas().slotCount() - 1);
    char key[kMaxPremisePatternKeyBytes];
    const int64_t mask = premiseUnchangeableMask(premise);
    int32_t len = premiseShapeKeyInto(premise, key, kMaxPremisePatternKeyBytes);
    HashRuleIndex::addOwnerToRun(patterns, StrSpan(key, len),
        packPremiseMaskRecord(mask, 0), g);
    len = premisePatternKeyInto(premise, mask, 0, nullptr, key, kMaxPremisePatternKeyBytes);
    HashRuleIndex::addOwnerToRun(patterns, StrSpan(key, len),
        packPremisePatternOwner(scope, copyId), g);
}

// The same into a hash memory's premise patterns.
inline void registerPremisePattern(HashMemory& hm, const IntEncodedExpr& premise,
                                   NameId scope, int32_t copyId) {
    registerPremisePattern(hm.premisePatterns, premise, scope, copyId);
}

// Give a registered premise without anchor ties a colour word and a foreign
// pair (premiseColourKeyInto), as the install does for a coloured copy.
inline void registerPremiseColours(PremisePatternMap& patterns, const IntEncodedExpr& premise,
                                   int64_t colours, int64_t foreign = 0) {
    ScratchArena& g = genScratchArenas().forSlot(genScratchArenas().slotCount() - 1);
    char key[kMaxPremisePatternKeyBytes];
    const int64_t mask = premiseUnchangeableMask(premise);
    int32_t len = premiseColourKeyInto(premise, mask, 0, nullptr, key, kMaxPremisePatternKeyBytes);
    HashRuleIndex::addOwnerToRun(patterns, StrSpan(key, len), foreign, g);
    len = premiseColourKeyInto(premise, mask, 0, &foreign, key, kMaxPremisePatternKeyBytes);
    HashRuleIndex::addOwnerToRun(patterns, StrSpan(key, len), colours, g);
}

// The same into a hash memory's premise patterns.
inline void registerPremiseColours(HashMemory& hm, const IntEncodedExpr& premise, int64_t colours,
                                   int64_t foreign = 0) {
    registerPremiseColours(hm.premisePatterns, premise, colours, foreign);
}

// Give every stored row a live premise of its own shape at its own scope in
// the overall hash memory, so the premise-pattern condition admits every row.
// The pattern filter for one row of a block: the block's anchor names are
// collected for the call on the last slot's scratch arena.
inline bool premisePatternAdmitsRow(const Memory& m, const IntEncodedExpr& row) {
    ScratchArena& arena = genScratchArenas().forSlot(genScratchArenas().slotCount() - 1);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<uint32_t> masks(&arena, &dirty);
    fillBlockAnchorSlotMasks(m, masks);
    const bool admitted = premisePatternAdmits(m, row, blockAnchorNamesOf(masks));
    masks.release();
    return admitted;
}

inline void admitEveryStatementShape(Memory& m) {
    for (int32_t i = 0; i < m.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr row = m.intEncodedStatements[i];
        registerPremisePattern(m.overallHashMemory, row, row.validityId, 1);
    }
}

// Give one signed core a live premise at `main` for every repetition shape of
// one to four arguments, so the premise-pattern condition admits every
// spelling of the core's rows at every scope. The class closure registers a
// product only when a premise pattern reads it
// (D-837); a test of the closure's mechanics makes
// every spelling readable this way.
inline void admitEverySpellingOfCore(Memory& m, const char* core, int32_t polarity) {
    for (int32_t arity = 1; arity <= 4; ++arity) {
        // The set partitions of the argument slots as restricted growth
        // strings: block[0] = 0, block[j] <= 1 + max(block[0..j-1]).
        int32_t block[4] = { 0, 0, 0, 0 };
        while (true) {
            std::string text = polarity != 0 ? "!(" : "(";
            text += core;
            text += "[";
            for (int32_t j = 0; j < arity; ++j) {
                if (j > 0) text += ",";
                text += "premise_variable_" + std::to_string(block[j]);
            }
            text += "])";
            const IntEncodedExpr premise = premiseRowAt(m.nameMap, text.c_str(), NameMap::MAIN_ID);
            registerPremisePattern(m.overallHashMemory, premise, NameMap::MAIN_ID, 1);
            int32_t j = arity - 1;
            for (; j > 0; --j) {
                int32_t largest = 0;
                for (int32_t k = 0; k < j; ++k) largest = block[k] > largest ? block[k] : largest;
                if (block[j] <= largest) {
                    ++block[j];
                    for (int32_t k = j + 1; k < arity; ++k) block[k] = 0;
                    break;
                }
            }
            if (j == 0) break;
        }
    }
}

} // namespace gl::tests
