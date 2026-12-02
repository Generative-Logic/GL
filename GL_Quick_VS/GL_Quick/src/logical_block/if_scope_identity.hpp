/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cstdint>
#include "../parameters.hpp"
#include "../memory_infra/str_ops.hpp"
#include "../memory_infra/paged_vector.hpp"

namespace ce { struct AnchorInfo; }

namespace gl {

struct Memory;
class Canonicalizer;
class CompiledDefinitionRegistry;

/// @brief One `_if_` scope per induction hypothesis instance: the identity of
///        two `_if_` scopes, the refusal of a new identical one and the wipe
///        of the smaller of two identical ones (D-724).
///
/// @details
/// A firing of an induction hypothesis publishes its head in a child scope
/// `<firing scope>_boundary_if_<matched premises>_shot_<head>` of its firing
/// scope (D-723). One instance of the hypothesis fires once per
/// spelling of its values (one written 6 or `it_0_lev_0_0`, a value and its
/// copy), and each spelling opened a scope of its own that took the head
/// apart again. This component recognises such repeats from the scope names
/// alone: two `_if_` scopes under one firing scope are identical when their
/// premise sets and heads agree up to the equality classes of the firing
/// scope, where an atom over an operation the batch declares cancellative
/// lets a difference in one input count as no difference when the output and
/// the other input agree.
///
/// The firing drain (`HashRuleEvaluator::applyFiringRecords`) refuses a
/// firing identical to an open `_if_` scope of its firing scope; the end of
/// `LogicBlockOperations::standardProcessing` queues, of two open identical
/// scopes that became identical later, every one but the one with the most
/// statements on `pendingWipeScopes`. Refusing or wiping a scope removes
/// search only: no fact is deposited and the proof history stays (I-44).
class IfScopeIdentity {
public:
    /// @brief Bind the inputs of the `_if_` scope identity.
    ///
    /// @details
    /// Construction stores references only; no proof work is done.
    ///
    /// @param canonicalizer The prover's canonical-form engine
    ///        (`Canonicalizer::canonicalFormAtScope`).
    /// @param definitions   The compiled definitions (operator configurations).
    /// @param parameters    The batch's prover parameters (the declared
    ///        cancellative operations).
    /// @param anchorInfo    The batch's anchor (its name locates the anchor
    ///        arguments of a block).
    /// @return None; construction binds the supplied references.
    IfScopeIdentity(Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions,
                    const ProverParameters& parameters, const ce::AnchorInfo& anchorInfo);

    /// @brief Whether two `_if_` payloads under one firing scope name the same
    ///        hypothesis instance.
    ///
    /// @details
    /// Both payloads are split into their premises and shot head
    /// (`ScopeSyntax::ifScopePayloadParts`); each element is brought to its
    /// text canonical form at the firing scope
    /// (`Canonicalizer::canonicalFormAtScope`, equalities included). The
    /// premises of both payloads are facts at the firing scope, so two atoms
    /// among them over an operation the batch declares cancellative
    /// (`cancellativeOperationSlots`) with equal outputs and one pair of equal
    /// inputs make the other inputs equal; these equalities are closed to a
    /// fixpoint and apply to every comparison below. The heads are compared
    /// and never feed the closure. The payloads name the same instance when
    /// every premise of each has an equal premise in the other and the heads
    /// are equal: same polarity, same core, equal arguments position by
    /// position, an equality read in either order.
    ///
    /// @param mb          The block owning the firing scope (resident).
    /// @param firingScope The minted firing scope both payloads hang under.
    /// @param payloadA    An `_if_` payload (`if_<premises>_shot_<head>`).
    /// @param payloadB    Another `_if_` payload.
    /// @return `true` iff both payloads name the same instance.
    /// @invariant Mints nothing into any interner; heap-free (string-tier
    ///            scratch, reclaimed at return); a malformed payload or an
    ///            element that is no flat atom asserts.
    /// @see ScopeSyntax::ifScopePayloadParts, cancellativeOperationSlots.
    bool sameInstance(Memory& mb, NameId firingScope, StrSpan payloadA, StrSpan payloadB) const;

    /// @brief List the open `_if_` scopes of a block.
    ///
    /// @details
    /// Scans the block's name map (as `ImplicationSubproofs::retireAliasInductionScopes`
    /// does for induction scopes) for scopes that are `_if_` scopes and that
    /// neither themselves nor through an ancestor lie in
    /// `intValidityNamesToFilter` or on `pendingWipeScopes`, and appends them in
    /// ascending id order.
    ///
    /// @param mb  The block whose scopes are listed.
    /// @param out Receives the open `_if_` scope ids.
    /// @return Nothing.
    /// @invariant Mints nothing.
    static void collectOpenIfScopes(const Memory& mb, PagedVector<NameId>& out);

    /// @brief Whether an open `_if_` scope of a firing scope names the same
    ///        instance as a new payload.
    ///
    /// @details
    /// Compares @p payload with the payload of every scope of @p open whose
    /// parent is @p firingScope (@ref sameInstance). The firing drain refuses
    /// a firing for which this holds.
    ///
    /// @param mb          The block owning the scopes (resident).
    /// @param firingScope The firing scope of the new payload.
    /// @param payload     The new `_if_` payload.
    /// @param open        The block's open `_if_` scopes (@ref collectOpenIfScopes).
    /// @return `true` iff one of them names the same instance.
    /// @invariant Mints nothing; heap-free.
    bool hasIdenticalOpenIfScope(Memory& mb, NameId firingScope, StrSpan payload,
                                 const PagedVector<NameId>& open) const;

    /// @brief End-of-burst wipe of the smaller of two identical `_if_` scopes.
    ///
    /// @details
    /// Groups the open `_if_` scopes of each firing scope by
    /// @ref sameInstance under the current classes. Of a group with two or
    /// more scopes the one with the most statements in its subtree stays,
    /// ties going to the byte-lex smaller scope name; every other scope of the
    /// group is queued on `pendingWipeScopes`, so this burst's wipe drain
    /// removes it with its nested scopes and the filter keeps it closed. A
    /// block without an installed induction hypothesis returns at once.
    /// Runs in `standardProcessing` after
    /// `CaseProcessor::retireDuplicateOrIntegrationFamilies`, before the wipe
    /// drain.
    ///
    /// @param body The block whose `_if_` scopes are swept (resident).
    /// @return Nothing.
    /// @invariant The retired set is a pure function of container content:
    ///            groups and keepers follow scope ids, statement counts and
    ///            name bytes. Never retires the only scope of a group. Heap-free.
    void retireDuplicateIfScopes(Memory& body) const;

private:
    Canonicalizer& canonicalizer;
    const CompiledDefinitionRegistry& definitions;
    const ProverParameters& parameters;
    const ce::AnchorInfo& anchorInfo;
};

}
