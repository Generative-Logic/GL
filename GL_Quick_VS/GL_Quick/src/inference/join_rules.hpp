/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "join_core.hpp"
#include "../memory_infra/join_rule_store.hpp"

#include <cassert>
#include <cstdint>

namespace gl {

    /// @brief The first sorted ordering of a rule's premises: a stable sort
    ///        of their expression texts.
    ///
    /// @details
    /// The premises sorted by `compareSpans` of their texts; premises with
    /// equal texts keep their given order. The rule's join record and its
    /// head template read the premises in this order (`appendJoinRule`).
    ///
    /// @param names    The premises' expression texts.
    /// @param count    How many premises there are (`0..MAX_ADMISSION_KEY_ELEMENTS`).
    /// @param ordering Receives the premise indexes in sorted order; capacity
    ///                 at least @p count.
    /// @return Nothing.
    inline void sortedPremiseOrdering(const StrSpan* names, int32_t count, int32_t* ordering) {
        assert(count >= 0 && count <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "sortedPremiseOrdering: premise count outside the key bounds");
        for (int32_t i = 0; i < count; ++i) {
            int32_t j = i;
            while (j > 0 && compareSpans(names[ordering[j - 1]], names[i]) > 0) {
                ordering[j] = ordering[j - 1];
                --j;
            }
            ordering[j] = i;
        }
    }

    /// @brief Read encoded premises as join atoms in the numbering of the
    ///        rule's head template.
    ///
    /// @details
    /// An argument the premise marks unchangeable (a `u_` name of the rule)
    /// is a fixed name, its `u_`-free id. Every other argument is a variable,
    /// numbered from 0 by the first appearance of its token across the
    /// premises in the given order. The head template the install writes
    /// (decimals from 1) names the same variables, one higher.
    ///
    /// @param premises      The encoded premises in their first sorted ordering.
    /// @param count         How many premises there are.
    /// @param out           Receives one atom per premise; capacity at least
    ///                      @p count.
    /// @param variableNames Receives, per variable number, the NameMap id of
    ///                      the variable's name (its first appearance);
    ///                      capacity `ExecutionParameters::MAX_KEY_SLOTS`.
    /// @return How many variables the premises number.
    inline int32_t joinAtomsFromEncoded(const IntEncodedExpr* premises, int32_t count, JoinAtom* out,
                                        NameId* variableNames) {
        NameId tokens[ExecutionParameters::MAX_KEY_SLOTS];
        int32_t variableCount = 0;
        for (int32_t p = 0; p < count; ++p) {
            const IntEncodedExpr& premise = premises[p];
            JoinAtom& atom = out[p];
            atom = JoinAtom{};
            atom.nameId = premise.nameId;
            atom.negation = premise.negation;
            atom.arity = premise.arity;
            for (int32_t a = 0; a < premise.arity; ++a) {
                if (premise.argUnchangeable[a] != 0) {
                    atom.variable[a] = -1;
                    atom.fixedId[a] = premise.argFullId[a];
                    continue;
                }
                int32_t number = 0;
                while (number < variableCount && tokens[number] != premise.argId[a]) ++number;
                if (number == variableCount) {
                    assert(variableCount < ExecutionParameters::MAX_KEY_SLOTS
                        && "joinAtomsFromEncoded: more variables than a key holds");
                    variableNames[variableCount] = premise.argFullId[a];
                    tokens[variableCount++] = premise.argId[a];
                }
                atom.variable[a] = number;
            }
        }
        return variableCount;
    }

    /// @brief Append one installed rule copy to a block's join rule store.
    ///
    /// @details
    /// Called by the install doors at the first premise ordering of a copy
    /// (head records in `HashRuleInstaller::addToHashMemory`, one per install
    /// with the bits of every memory it writes; marker and demand records in
    /// `AdmissionMarkerBuilder::installAdmissionMarkerVariants`, one per
    /// memory),
    /// with the encoded premises of that ordering and the rule data. The rule
    /// data is serialized (`serializeLmvIdsBlob`) on the gen-scratch
    /// arena and copied into the store; the scratch is reclaimed before the
    /// call returns.
    ///
    /// @param store          The block's join rule store.
    /// @param premises       The encoded premises of the first ordering.
    /// @param count          How many premises there are.
    /// @param valueId        The head template's rule-interner id.
    /// @param isMarker       The head carries the `marker` token.
    /// @param keyIds         The marker key chain ids (marker and demand
    ///                       records; nullptr otherwise).
    /// @param keyN           How many key ids there are.
    /// @param remIds         The rule's fixed names as rule-interner ids.
    /// @param remN           How many fixed names there are.
    /// @param originalImplId The installed copy's rule-interner id.
    /// @param validityId     The rule's scope.
    /// @param levels         The rule's level run (ascending, may be empty).
    /// @param levelN         How many levels there are.
    /// @param justification  The rule's justification.
    /// @param productOf      The rule is a product of disintegration.
    /// @param disintegrationAllowed Heads fired by the rule may disintegrate.
    /// @param ordisOnly      The marker is an OR-demand-only marker.
    /// @param subsetExclusion The rule is a subset-exclusion rule.
    /// @param ordis2Demand   The record is an OR demand record.
    /// @param owner          The packed install owner a removal names.
    /// @param gArena         The caller's gen-scratch arena.
    /// @param pools          The pool bits of the memories the install
    ///                       writes (`HashMemory::joinPool`).
    /// @param ruleOwner      The packed owner of the rule whose install
    ///                       produced the copy (`JoinRuleStore::append`); 0
    ///                       when the install lists no rule on the copy.
    /// @return The new record's index.
    inline int32_t appendJoinRule(JoinRuleStore& store,
                                  const IntEncodedExpr* premises, int32_t count,
                                  int32_t valueId, bool isMarker,
                                  const int32_t* keyIds, int32_t keyN,
                                  const int32_t* remIds, int32_t remN,
                                  int32_t originalImplId, NameId validityId,
                                  const int* levels, int32_t levelN,
                                  RuleJustification justification,
                                  bool productOf, bool disintegrationAllowed,
                                  bool ordisOnly, bool subsetExclusion, bool ordis2Demand,
                                  int64_t owner, ScratchArena& gArena, int32_t pools,
                                  int64_t ruleOwner) {
        assert(count >= 1 && count <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
            && "appendJoinRule: premise count outside the key bounds");
        JoinAtom atoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        NameId variableNames[ExecutionParameters::MAX_KEY_SLOTS];
        const int32_t variableCount = joinAtomsFromEncoded(premises, count, atoms, variableNames);
        const ArenaOffset mark = gArena.cursor();
        int32_t blobLength = 0;
        const char* blob = serializeLmvIdsBlob(gArena, valueId, isMarker, keyIds, keyN,
            remIds, remN, originalImplId, validityId, levels, levelN, justification,
            productOf, disintegrationAllowed, ordisOnly, subsetExclusion, ordis2Demand,
            blobLength);
        const int32_t index = store.append(atoms, count, variableCount, blob, blobLength,
                                           owner, validityId, pools, ruleOwner);
        gArena.popTo(mark);
        return index;
    }

} // namespace gl
