/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "compiled_definition_registry.hpp"
#include <set>
#include <string>

namespace gl {
class CompiledDefinitionRegistry;
class StructuralCompiler;

/// @brief Compile the implication family of named existence definitions.
/// @details Composes through definition interfaces without retaining a prover.
class ExistenceRuleCompiler {
public:
/// @brief Bind the cooperating compilation components.
/// @details Construction stores references only; all bound objects outlive this component.
/// @param definitions Borrowed definitions component.
/// @param structuralCompiler Borrowed structuralCompiler component.
/// @return Constructed compilation component.
ExistenceRuleCompiler(CompiledDefinitionRegistry& definitions, StructuralCompiler& structuralCompiler);
/// @brief Compile an existence's "existence implications" — the two
        /// rules a negated existence `!(existence<N>[args])` disintegrates
        /// into, `left → !right` and `right → !left` — into
        /// `LogicalEntity::implications` as `(implication<N>[u_…])` compacts
        /// over the existence's own `u_` tokens
        /// (D-310).
        ///
        /// @details
        /// An existence entity encodes `!(>[b](left)!(right))`; its negation
        /// is the universal `(>[b](left)!(right))`, i.e. the rule
        /// `left → !right` and, contrapositively, `right → !left`. For each
        /// of the two the chain is `reconstructImplicationFullBind` over the
        /// registry elements (the head negated with double-negation
        /// cancellation, I-175); the bound variable is renamed through
        /// `renameLastRemoved` to the compiler's placeholder (the registry
        /// stores it as `1`, the very token `compileImplicationToCompact`'s
        /// `u_` strip produces from `u_1`); the rule is compiled through the
        /// mail-broadcast compaction door `compileImplicationToCompact`
        /// (dedup-or-mint) and restored to the existence's token names with
        /// `prefixArgumentsWithU`. List order: `[0]` = `left → !right`,
        /// `[1]` = `right → !left`.
        ///
        /// Idempotent: an existence that already carries a list returns
        /// unchanged (a registry reuse or a reload re-registering the same
        /// existence). An existence for which `existenceImplicationCount`
        /// is 0 carries none: one with other than two elements, one with
        /// a numbered element (the named-only rule, I-209), and one whose
        /// witness does not occur in both elements
        /// (D-1035),
        /// for which the rule with the element that lacks the witness as
        /// premise would bind nothing and `renameLastRemoved` would assert.
        /// Its negation is then a stored statement only. Barrier seam only —
        /// heap use is sanctioned here, never on the burst path.
        ///
        /// @param exName Registry name of an existence-category entity
        ///        (asserted).
        /// @return (void)
        /// @invariant Single-threaded seam only (I-137). Afterwards the list
        ///            holds `existenceImplicationCount(entity)`
        ///            compacts, each with the existence's full arity
        ///            (premise and head together carry every token,
        ///            asserted).
        /// @see `compileExpression` — the `!(>` mint-site caller;
        ///      `compileRenamedExistenceImplications` — the caller after a
        ///      replacement named an element;
        ///      `disintegrateExprCore2` — the consumer (negated-existence
        ///      block).
void compileExistenceImplications(const std::string& exName);
/// @brief Compile the existence-implication lists of the existences the
///        replacement renamed, then assert that every existence of the
///        registry carries the list its elements give.
///
/// @details
/// An existence minted over a numbered definition (a generated
/// `existence<N>`, `and<N>`, …) has the count 0 at its mint, so the mint
/// hook compiles no list for it (the named-only rule, I-209). When a public
/// definition with the same body is registered later, the replacement
/// (`CompilationReuse::finalizeCompilationReplacements`) retires the number
/// and rewrites the element to the public name, so the count of the
/// existence can become 2 while its list is empty. The replacement records
/// every existence whose elements it renamed, over its call after a GL
/// binary is loaded and its call after the definitions are compiled; the
/// compile hands that record over here right after its replacement
/// (`CompilationReuse::takeRenamedExistences`).
///
/// Each recorded existence, in name order, goes through
/// `compileExistenceImplications`, the function its mint calls: it gets the
/// two compacts a mint over its named elements gives when its count is now
/// 2 and its list is empty, and stays as it is when its count is still 0
/// (another element still numbered, or the witness missing from an
/// element) or when it already carries its list (a mint hook of the same
/// compile compiled it after the load's rename). No other existence is
/// compiled.
///
/// Then every existence entity of the registry must carry exactly
/// `existenceImplicationCount` compacts (asserted). An existence with the
/// count 2 and an empty list that this process did not rename comes from a
/// GL binary written without its list: the binary is stale and is written
/// again by a full run. A shared registry carries the list a batch completed
/// (`run_modes._merge_into_shared`), so a later batch reads it verbatim.
/// Compile seam only — heap use is sanctioned here, never on the burst path.
///
/// @param renamed Names of existence entities whose elements the replacement
///        renamed (each a registered existence entity, asserted by
///        `compileExistenceImplications`).
/// @return (void)
/// @invariant Single-threaded seam only (I-137). Afterwards every existence
///            entity of the registry holds `existenceImplicationCount`
///            compacts (asserted).
/// @see `compileExistenceImplications` — the compile per entity;
///      `CompilationReuse::takeRenamedExistences` — the record;
///      `StructuralCompiler::compileCoreExpressionMap` — the caller, right
///      after `CompilationReuse::finalizeCompilationReplacements`;
///      D-1207.
void compileRenamedExistenceImplications(const std::set<std::string>& renamed);
/// @brief Whether an existence-implication compact is the TYPING
        /// direction of its existence — the rule `in[k,S] → !body(k)` whose
        /// premise is the bound variable's bare typing predicate.
        ///
        /// @details
        /// The negated-existence door of `disintegrateExprCore2` instantiates
        /// every compact of the existence's `implications` list except this
        /// one (D-382): the typing direction is a
        /// blind universal instantiation of the negated body over every typed
        /// term (one negated row per term, consumed by no rule); the body
        /// direction `body(k) → !in[k,S]` is demand-shaped and is the rule
        /// every proof on record uses. The compiled list, the binaries and
        /// `existenceImplicationCount` are untouched — only the instantiation
        /// is gated. The premise element is `elements[0]` of the compact's
        /// implication entity; the bound variable is its one argument without
        /// the `u_` prefix (`1` in the registry), so `in[1,u_1]` is the typing
        /// predicate and `in[u_1,1]` is not. Registry read only, no
        /// allocation (burst path, I-138).
        ///
        /// @param compact The compact instance or template
        ///        `(implication<N>[…])`; must resolve to a two-element
        ///        implication entity (asserted).
        /// @return True iff the premise is the bound variable's typing
        ///         predicate.
        /// @see `compileExistenceImplications` — the list's producer;
        ///      `disintegrateExprCore2` — the door.
bool isTypingDirectionCompact(StrSpan compact) const;
/// @brief The length of a COMPLETE existence-implication list for an
        /// existence entity: 2 for the compiler's `[left, right]` shape when
        /// BOTH elements are named operators and BOTH hold the existence's
        /// witness, 0 otherwise.
        ///
        /// @details
        /// The named-only rule (I-209): an existence whose element core is a
        /// numbered compilation name — a generated `and<N>`, a nested
        /// `existence<N>`, an `implication<N>`, an `or<N>`
        /// (`isNumberedCompilationName`) — gets no existence implications, so
        /// its negation is a stored statement only. With the compacts, a
        /// negated nested existence instantiated its body over every typed
        /// term at every quantifier level (the D1 cube). The Peano
        /// predecessor existence (`in`, `in2`), `preorder` (`in`, `in3`) and
        /// every other existence over named predicates that both hold the
        /// witness keep their two rules.
        ///
        /// The witness clause
        /// (D-1035):
        /// an existence whose witness does not occur in both elements gets
        /// no existence implications either. In a registry element the
        /// witness is the one argument without the `u_` prefix: the compile
        /// writes the free arguments as `u_<k>` and the one bound variable
        /// as a number (`1`), as `isTypingDirectionCompact` and
        /// `IntegrationRuleCompiler::compileIntegrationFamily` also read it.
        /// The rule whose premise is an element without the witness would
        /// bind nothing (`ImplicationBuilder::reconstructImplicationFullBind`
        /// gives an empty outer binder), and `renameLastRemoved` asserts one
        /// bound witness. So `!(>[j](in2[j,k,s])!(shifter[…]))` compiles
        /// like its spelling with a conjunction as second part, whose
        /// numbered `and<N>` element already gives 0.
        ///
        /// The disintegrator's completeness tripwire and the compile gate
        /// share this one formula. An element core
        /// without a registry entry is a named atom (config predicate).
        /// Registry reads and a stack array only, no allocation (the
        /// negated-existence door calls it on the burst path).
        ///
/// @param le The existence entity.
/// @return 2 or 0.
/// @see `compileExistenceImplications`; `isNumberedCompilationName`.
int32_t existenceImplicationCount(const LogicalEntity& le) const;

/// @brief Compute the complete existence-implication list length for a frozen
///        `StaticLogicalEntity`.
/// @details Zero-heap Phase-3 twin of `existenceImplicationCount(const LogicalEntity&)`.
///          Checks that @p le has exactly two elements, neither element's core
///          resolves inside `definitions.staticImage()` to a numbered compilation
///          name (`isNumberedCompilationName` against `categoryText`), and both
///          elements contain a non-`u_` witness argument.
/// @param le Frozen existence entity inside `StaticDefinitionImage`.
/// @return 2 when both elements are named operators holding the witness, 0 otherwise.
/// @invariant Zero heap allocation; reads only `definitions.staticImage()`.
/// @see `existenceImplicationCount(const LogicalEntity&)`, `isNumberedCompilationName`.
int32_t existenceImplicationCount(const StaticLogicalEntity& le) const;

/// @brief Whether a compiled existence entity's negated body decomposes into
///        a named-conjunction exclusion family (D-383).
/// @details True iff @p le has category `"existence"`, two elements, a
///          non-empty compiled `implications` list, and its second element's
///          core resolves in @p definitions to a non-numbered `"and"` entity.
///          Read-only, zero heap, mints nothing.
/// @param le          Compiled logical entity to inspect.
/// @param definitions Compiled definition registry for body resolution.
/// @return True iff negating the existence yields a decomposable named
///         conjunction body; false otherwise.
/// @invariant Pure read; allocates and mints nothing.
/// @see `isTypingDirectionCompact`, `DisintegrationProcessor::disintegrateExprCoreView`.
static bool existenceBodyExpandsWhenNegated(const LogicalEntity& le,
    const CompiledDefinitionRegistry& definitions);

/// @brief Test whether a frozen existence entity's negated body decomposes into
///        a named-conjunction exclusion family (D-383).
/// @details Zero-heap Phase-3 twin of `existenceBodyExpandsWhenNegated(const LogicalEntity&, const CompiledDefinitionRegistry&)`.
///          Checks `le.category == EntityCategory::Existence`, two elements, a
///          non-empty `implications` slice, and that the second element's core
///          resolves in `definitions.staticImage()` to a non-numbered
///          `EntityCategory::And` entity (using `categoryText` with
///          `isNumberedCompilationName`).
/// @param le          Frozen logical entity inside `StaticDefinitionImage`.
/// @param definitions Compiled definition registry owning the synced static image.
/// @return True iff negating @p le exposes a named-conjunction body; false otherwise.
/// @invariant Zero heap allocation; reads only `definitions.staticImage()`.
/// @see `existenceBodyExpandsWhenNegated(const LogicalEntity&, const CompiledDefinitionRegistry&)`, `isTypingDirectionCompact`.
static bool existenceBodyExpandsWhenNegated(const StaticLogicalEntity& le,
    const CompiledDefinitionRegistry& definitions);

private:
CompiledDefinitionRegistry& definitions;
StructuralCompiler& structuralCompiler;
};
} // namespace gl
