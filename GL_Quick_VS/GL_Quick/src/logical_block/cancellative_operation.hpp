/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include "../compiler/static_definition_image.hpp"
#include "../parameters.hpp"
#include "../memory_infra/str_ops.hpp"

namespace gl {

/// @brief The input and output slots of an atom over an operation at one of
///        the listed anchor positions.
///
/// @details
/// An operator atom such as `(in3[a,b,c,op])` states `a op b = c`. The atom
/// qualifies when its configuration has the two-input operation shape
/// (`ce::twoInputOperationSlot`) and the argument in its operation slot is
/// the block's anchor argument at a position in @p positions. The caller
/// chooses the list: the operators the batch declares cancellative
/// (`ProverParameters::cancellativeAnchorPositions`, through
/// `cancellativeOperationSlots`) or the declared commutative operators whose
/// law is in force (`ProverParameters::commutativeLawPositions`). Any other
/// atom, and every atom when the list is empty, does not qualify; that is a
/// defined answer, not a failure.
///
/// The slots come from the configuration, so the caller reads the atom's two
/// inputs and its output at the same indices in every atom of that operator.
///
/// @param cfg          The atom's operator configuration.
/// @param args         The atom's argument spans.
/// @param argN         Their count; equals the configured arity (asserted).
/// @param anchorArgs   The block's anchor argument spans
///                     (`ScopeSyntax::anchorArgumentSpans`).
/// @param anchorN      Their count.
/// @param positions    The listed anchor positions, 1-based, ascending.
/// @param positionN    Their count; 0 when nothing is listed.
/// @param firstInput   Receives the first input slot when the atom qualifies.
/// @param secondInput  Receives the second input slot when the atom qualifies.
/// @param output       Receives the output slot when the atom qualifies.
/// @return `true` iff the atom is over an operation at a listed anchor
///         position; the three slots are untouched otherwise.
/// @invariant Pure; allocates and mints nothing.
/// @see cancellativeOperationSlots, ce::twoInputOperationSlot,
///      AdmissionMemory::witnessValueKnownAtScope.
inline bool declaredOperationSlots(const StaticCoreConfig& cfg,
        const StrSpan* args, int32_t argN, const StrSpan* anchorArgs, int32_t anchorN,
        const int16_t* positions, int32_t positionN, int32_t& firstInput, int32_t& secondInput,
        int32_t& output) {
    assert(argN == cfg.arity && "declaredOperationSlots: arguments disagree with the configuration");
    if (positionN == 0) return false;
    int operation = -1;
    if (!ce::twoInputOperationSlot(cfg.arity, cfg.inputIndices.ptr,
            cfg.inputIndices.size(), cfg.outputIndices.ptr,
            cfg.outputIndices.size(), operation))
        return false;
    for (int32_t p = 0; p < anchorN; ++p) {
        if (!equalSpans(anchorArgs[p], args[operation])) continue;
        if (!std::binary_search(positions, positions + positionN, static_cast<int16_t>(p + 1)))
            continue;
        firstInput = cfg.inputIndices[0];
        secondInput = cfg.inputIndices[1];
        output = cfg.outputIndices[0];
        return true;
    }
    return false;
}

/// @brief The input and output slots of an atom over an operation the batch
///        declares cancellative.
///
/// @details
/// An operator atom such as `(in3[a,b,c,op])` states `a op b = c`. When the
/// operation is declared cancellative (`parameters.cancellative_operators`,
/// resolved to anchor positions in `ProverParameters::cancellativeAnchorPositions`),
/// the output and either input determine the other input. The atom
/// qualifies when its configuration has the two-input operation shape
/// (`ce::twoInputOperationSlot`) and the argument in its operation slot is
/// the block's anchor argument at a declared cancellative position
/// (`declaredOperationSlots` over that list). Any other atom, and every atom
/// of a batch that declares no cancellative operation, does not qualify;
/// that is a defined answer, not a failure.
///
/// Shared by the known witness value check
/// (`AdmissionMemory::witnessValueKnownAtScope`, D-680) and the identity of
/// `_if_` scopes (`IfScopeIdentity::sameInstance`, D-724).
///
/// @param cfg          The atom's operator configuration.
/// @param args         The atom's argument spans.
/// @param argN         Their count; equals the configured arity (asserted).
/// @param anchorArgs   The block's anchor argument spans
///                     (`ScopeSyntax::anchorArgumentSpans`).
/// @param anchorN      Their count.
/// @param parameters   The batch's prover parameters.
/// @param firstInput   Receives the first input slot when the atom qualifies.
/// @param secondInput  Receives the second input slot when the atom qualifies.
/// @param output       Receives the output slot when the atom qualifies.
/// @return `true` iff the atom is over a declared cancellative operation;
///         the three slots are untouched otherwise.
/// @invariant Pure; allocates and mints nothing.
/// @see declaredOperationSlots, ce::twoInputOperationSlot,
///      AdmissionMemory::witnessValueKnownAtScope.
inline bool cancellativeOperationSlots(const StaticCoreConfig& cfg,
        const StrSpan* args, int32_t argN, const StrSpan* anchorArgs, int32_t anchorN,
        const ProverParameters& parameters, int32_t& firstInput, int32_t& secondInput,
        int32_t& output) {
    return declaredOperationSlots(cfg, args, argN, anchorArgs, anchorN,
        parameters.cancellativeAnchorPositions, parameters.cancellativeAnchorPositionCount,
        firstInput, secondInput, output);
}

/// @brief Whether a position of an atom is an input or an output of an
///        operator.
///
/// @details
/// An operator is a configured core with at least one result position
/// (`CoreExpressionConfig::outputIndices`), such as `in3[a,b,c,op]`
/// (a op b = c) or `in2[x,y,f]` (f(x) = y); a relation such as `in` or `=`
/// has none. The position qualifies when the configuration lists it among
/// the operator's inputs or outputs; the operation slot of `in3` and every
/// position of a relation do not. No declaration has to determine the
/// position: the one-name-per-value reading of the known witness value
/// check looks a witness held there up among the known statements, which the
/// elements then confirm, so the answer chooses where a value is looked up
/// and nothing else.
///
/// @param cfg      The atom's core configuration.
/// @param position The position (0-based), within the configured arity
///                 (asserted).
/// @return `true` iff the core has a result position and @p position is one
///         of its inputs or outputs.
/// @invariant Pure; allocates and mints nothing.
/// @see AdmissionMemory::witnessValueKnownAtScope, cancellativeOperationSlots.
inline bool witnessAtOperatorPosition(const StaticCoreConfig& cfg, int32_t position) {
    assert(position >= 0 && position < cfg.arity
        && "witnessAtOperatorPosition: a position within the configured arity");
    if (cfg.outputIndices.empty()) return false;
    for (const int32_t idx : cfg.inputIndices)
        if (idx == position) return true;
    for (const int32_t idx : cfg.outputIndices)
        if (idx == position) return true;
    return false;
}

}
