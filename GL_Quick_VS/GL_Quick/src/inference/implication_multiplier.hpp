/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "copy_ref.hpp"
#include "../parameters.hpp"
#include "../logical_block/var_type_table.hpp"
namespace gl {
/// @brief Expand an implication into its permitted variable-binding copies.
/// @details Preserves the caller-owned scratch storage and ordered output contract.
class ImplicationMultiplier {
public:
/// @brief Bind definition readers and the existing multiplication settings.
/// @details References outlive the algorithm; construction performs no expansion.
/// @param definitions Configuration and compiled-definition readers.
/// @param parameters Existing multiplication flags and partition limit.
/// @return Constructed implication multiplier.
ImplicationMultiplier(const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters);

/// @brief Expand an implication into all variable-renamed copies needed
/// to cover every meaningful binding partition.
///
/// @details
/// Used by `addToHashMemory` (Path 1) to produce the per-copy
/// `(key, value)` pairs that get installed in the hash engine. For an
/// implication `(>[v0,v1](p[v0])(q[v0,v1]))`, multiplyImplication
/// generates the family of permutations / partition variants whose
/// renormalized keys differ. The first copy is the input as-is; later
/// copies carry origin records under the `"multiplied from"` tag so the
/// verifier can chain the multiplications back to the original.
///
/// **Per [I-24](../../docs/agentic_swdd/30_invariants.md#i-24)**, multiplyImplication
/// must NOT equate two distinct free `u_*` anchor parameters — they are
/// the pinned anchor slots and cannot be unified by partition renaming.
/// The function asserts on attempts to do so; a firing assert here means
/// the input implication had a malformed anchor binding.
///
/// @param implication Source implication text.
/// @return Vector of all multiplied copies. Always non-empty (at least
///         the input itself). Order is deterministic.
/// @invariant [I-24](../../docs/agentic_swdd/30_invariants.md#i-24) — no
///            free-anchor-param equation.
/// @see `addToHashMemory` — primary consumer (Path 1 head LMV inserts).
std::vector<std::string> multiplyImplication(const std::string& implication);

/// @brief Span form of @ref multiplyImplication — emit each surviving
        ///        multiplied copy as a `CopyRef` into a caller-owned index, 0%
        ///        heap.
        ///
        /// @details
        /// The production path (the `std::vector<std::string>` overload is the
        /// retained heap oracle). Byte-for-byte identical emitted copy SEQUENCE
        /// (bytes + order) to the oracle: same `disintegrateImplicationSpans`
        /// var/expr collection, the `numericLessSpan` sort (the `numericLess`
        /// twin), the `generateSetPartitions` StrSpan-run overload, the iterated
        /// `replaceArgSpanScratch` word-boundary substitution (the
        /// `replaceArgInString` twin), `deduplicateBoundVarsScratch`, the
        /// trivial-equality-head skip, and the content-dedup. Vars/exprs are
        /// span/offset references into the caller-stable @p implication; the
        /// dedup rides a gen-scratch `ColdHashSet`; each surviving copy is built
        /// on @p outStrArena's string tier and emitted as a `CopyRef` (the
        /// dropped partitions' scratch is reclaimed per partition). The two
        /// early-outs (`!allow_multiplication` / `<= 1` one-typed var) emit a
        /// single copy of @p implication.
        ///
        /// @param implication Source implication text (caller-stable for the call).
        /// @param outStrArena Caller string-tier arena receiving the surviving
        ///                    copies' bytes; the caller keeps it live (a
        ///                    `ScratchScope`) across its read of @p out.
        /// @param out         Caller-owned page-tier index; receives one `CopyRef`
        ///                    per emitted copy in emission order.
        /// @invariant [I-24](../../docs/agentic_swdd/30_invariants.md#i-24) — no
        ///            free-anchor-param equation (the `hasDoubleU` guard).
        /// @invariant Emitted copy sequence byte-identical to the heap oracle
        ///            (twin test `multiply_implication_span_matches_heap`).
        /// @see multiplyImplication(const std::string&) — the retained heap oracle;
        ///      replaceArgSpanScratch, numericLessSpan, generateSetPartitions.
/// @return Nothing.
void multiplyImplication(StrSpan implication, ScratchArena& outStrArena,
            PagedVector<CopyRef>& out);

/// @brief Type one expression of an implication into multiplication's I-267
///        table.
///
/// @details
/// A flat operator application, optionally negated, is typed by the typing
/// rule of `=` (I-267, `ScopeTypeResolver::typeLeafInto`): a configured name
/// fixes its arguments by its slots, `=` only joins its two arguments, and a
/// compact typed through its elements (`typesThroughElements`: no
/// configuration, no definition set, or a generic compact) gives its
/// arguments the types its parts give them. A raw form, an inline existence
/// or implication, a conjunction or a disjunction, is no flat operator
/// application and types nothing, just as it puts no variable at a
/// configured slot of the one-typed scan; any other non-flat expression
/// asserts.
///
/// @param definitions The configured and compiled definitions.
/// @param expression  One premise, an anchor premise or the head of the
///                    implication (a span into caller-stable text).
/// @param types       The table receiving the expression's constraints.
/// @return Nothing.
/// @invariant I-267; allocates nothing (stack table, spans).
/// @see typedAsSetOrRelation, ScopeTypeResolver::typeLeafInto,
///      ScopeTypeResolver::isFlatOperatorLeaf.
static void typeExpression(const CompiledDefinitionRegistry& definitions, StrSpan expression,
            VarTypeTable& types);

/// @brief Whether multiplication's I-267 table types a variable as a set or a
///        relation.
///
/// @details
/// True when the variable's group carries a fixed label other than `(1)`:
/// the implication's expressions make it a set or a relation, so no
/// partition may identify it with a number, even when it also sits at a
/// `(1)` slot of `=` or of a generic compact (whose `(1)` is only the typing
/// of the compact alone). False for a group fixed to `(1)` and for an
/// unfixed group (it resolves to `=`'s starting label `(1)`).
///
/// @param types    The table built by `typeExpression` over the implication,
///                 its anchor premises included.
/// @param variable A variable at a `(1)` slot of a flat expression the table
///                 holds (asserted).
/// @return True when the variable is typed as a set or a relation.
/// @invariant Allocates nothing.
/// @see typeExpression, multiplyImplication.
static bool typedAsSetOrRelation(VarTypeTable& types, StrSpan variable);
private:
/// @brief Compare argument labels in numeric binding order.
/// @details Numeric labels use their values and other labels retain string order.
/// @param a First argument label.
/// @param b Second argument label.
/// @return Whether a precedes b in the binding order.
static bool numericLess(const std::string& a, const std::string& b);
const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
};
}
