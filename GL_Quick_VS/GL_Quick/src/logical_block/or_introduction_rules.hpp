/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../compiler/implication_builder.hpp"

namespace gl {

/// @brief Visit the introduction implications `(>[open](D_k)(OR))` of one
///        positive OR premise, one per introducible flattened disjunct.
///
/// @details
/// "One true disjunct states the disjunction" (D-237). The OR premise
/// resolves through the compiled-definition map; a premise that is negated,
/// atomic or of another category is not an OR premise, and nothing is
/// visited — a defined classification, never a failure. The disjuncts come
/// from the compiled-map twin of `flattenOrLeaves`: each OR level substitutes
/// its signature arguments by the instance arguments and recurses into
/// OR-category elements only, so a nested OR contributes its own leaves. A
/// positive conjunction disjunct unfolds into its ordered conjuncts (I-264);
/// signed leaves stay intact. Every argument keeps its `u_` status: leaf and
/// head are fed to `reconstructImplicationFullBindScratch` in raw element
/// form, so `u_` arguments stay free and only the open arguments bind.
///
/// A disjunct is introducible when its ordered premises contain every open
/// (non-`u_`) argument of @p orPremise. Otherwise "disjunct implies OR"
/// would leave a head argument unbound (I-4) and no closed introduction
/// exists, so the disjunct is not visited — a defined classification, never
/// a failure (D-559). An OR inside a
/// definition carries its other arguments as `u_` parameters, so all its
/// disjuncts are introducible; the OR premise of a closed theorem may have
/// disjuncts that are not (H4a's `or5[k,x,P,n,a]`: `in2[k,x,P]` lacks n and
/// a, the equality conjunction lacks P).
///
/// The sink runs synchronously once per introducible disjunct, in disjunct order, with the
/// disjunct, its ordered premises and the reconstructed rule; every span
/// lives on @p arena (or in @p orPremise) and stays valid until the caller
/// rewinds that arena. Nothing is minted.
///
/// Callers: the implication branch of
/// `DisintegrationProcessor::disintegrateExprCoreView` (the rules of an
/// installed compact implication's OR premise, D-237), the compile-time
/// integration set (`IntegrationRuleCompiler::compileIntegrationImplications`,
/// the rules of a root integration goal's OR premise, D-492) and
/// `IntegrationProcessor::installRootIntegrationFamily` (an installed
/// introduction's disjunct, for its double-marker demand).
///
/// @tparam Sink Callable `void(StrSpan disjunct, const StrSpan* premises,
///              int32_t premiseCount, StrSpan rule)`.
/// @param definitions Compiled-definition registry (read only).
/// @param orPremise   One premise element in raw form, possibly `u_`-prefixed.
/// @param arena       Caller's string-tier arena receiving every built span;
///                    no scope is opened here.
/// @param sink        Receives each introducible disjunct's introduction rule.
/// @return Number of flattened disjuncts, introducible or not; 0 when
///         @p orPremise is not a positive compiled OR.
/// @invariant Every rule reaching the sink binds each open head argument
///            through its premises (I-4); a compiled OR has at least two
///            leaves (asserted); nested OR and conjunction definitions are
///            acyclic (asserted).
/// @see DisintegrationProcessor::flattenOrLeaves,
///      ImplicationBuilder::reconstructImplicationFullBindScratch.
template <class Sink>
inline int32_t forEachOrIntroductionRule(const CompiledDefinitionRegistry& definitions,
    StrSpan orPremise, ScratchArena& arena, Sink&& sink) {
    if (orPremise.len < 1 || orPremise.ptr[0] != '(') return 0;
    const StaticLogicalEntity* orLe = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(orPremise));
    if (orLe == nullptr || orLe->category != EntityCategory::Or) return 0;

    // Flatten the OR premise's contiguous nested-OR leaves with the premise's
    // argument instantiation. Each level substitutes its signature arguments
    // by the instance arguments (fresh bytes on the string tier), iterating
    // OR-category elements with explicit stacks.
    ScratchString leafHold[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    StrSpan leaves[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t leafN = 0;
    {
        struct OrFrame {
            const StaticLogicalEntity* node;
            StrReplacement pairs[ExecutionParameters::MAX_ARITY];
            int32_t sigN;
            int32_t elemIdx;
            int32_t elemN;
        };
        OrFrame orFrames[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t sp = -1;
        auto pushOr = [&](const StaticLogicalEntity& node, StrSpan instance) {
            assert(sp + 1 < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "or-intro: nested OR exceeds cap");
            ++sp;
            OrFrame& f = orFrames[sp];
            f.node = &node;
            StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
            f.sigN = getArgsSpans(node.signature, sigArgs, ExecutionParameters::MAX_ARITY);
            StrSpan instArgs[ExecutionParameters::MAX_ARITY];
            const int32_t instN = getArgsSpans(instance, instArgs, ExecutionParameters::MAX_ARITY);
            assert(f.sigN == instN && "or-intro: instance arity differs from compiled or");
            for (int32_t a = 0; a < f.sigN; ++a) {
                f.pairs[a].key = sigArgs[a];
                f.pairs[a].value = instArgs[a];
            }
            f.elemIdx = 0;
            f.elemN = node.elements.size();
        };
        pushOr(*orLe, orPremise);
        while (sp >= 0) {
            OrFrame& f = orFrames[sp];
            bool descended = false;
            while (f.elemIdx < f.elemN) {
                const ScratchString subst = replaceKeysScratch(
                    arena, f.node->elements[f.elemIdx++], f.pairs, f.sigN);
                const StrSpan substSpan(subst);
                const StaticLogicalEntity* childLe = (substSpan.len >= 1 && substSpan.ptr[0] == '(')
                    ? definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(substSpan))
                    : nullptr;
                if (childLe != nullptr && childLe->category == EntityCategory::Or) {
                    pushOr(*childLe, substSpan);
                    descended = true;
                    break;
                }
                assert(leafN < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "or-intro: leaf count exceeds cap");
                leafHold[leafN] = subst;
                leaves[leafN] = StrSpan(leafHold[leafN]);
                ++leafN;
            }
            if (!descended) --sp;
        }
    }
    assert(leafN >= 2 && "or-intro: compiled or has fewer than two leaves");

    for (int32_t li = 0; li < leafN; ++li) {
        StrSpan premises[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t premiseN = 0;
        StrSpan conjunctionAncestors[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        struct ConjFrame {
            const StaticLogicalEntity* definition;
            StrReplacement substitution[ExecutionParameters::MAX_ARITY];
            int32_t count;
            int32_t elemIdx;
            int32_t elemN;
        };
        ConjFrame conjFrames[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t cSp = -1;
        auto pushOrEmitLeaf = [&](StrSpan expression) -> bool {
            const int32_t depth = cSp + 1;
            assert(depth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
            const StrSpan core = extractExpressionUniversalSpan(expression);
            const StaticLogicalEntity* definition = expression.ptr[0] == '!'
                ? nullptr : definitions.staticImage().compiledEntity(core);
            if (definition != nullptr && definition->category == EntityCategory::And) {
                for (int i = 0; i < depth; ++i)
                    assert(!equalSpans(conjunctionAncestors[i], core)
                        && "or-intro: cyclic conjunction definition");
                conjunctionAncestors[depth] = core;
                ++cSp;
                ConjFrame& cf = conjFrames[cSp];
                cf.definition = definition;
                StrSpan formal[ExecutionParameters::MAX_ARITY], actual[ExecutionParameters::MAX_ARITY];
                cf.count = getArgsSpans(definition->signature, formal,
                    ExecutionParameters::MAX_ARITY);
                assert(cf.count == getArgsSpans(expression, actual, ExecutionParameters::MAX_ARITY));
                for (int i = 0; i < cf.count; ++i) cf.substitution[i] = {formal[i], actual[i]};
                assert(!definition->elements.empty());
                cf.elemIdx = 0;
                cf.elemN = definition->elements.size();
                return true;
            }
            assert(premiseN < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);
            premises[premiseN++] = expression;
            return false;
        };
        if (pushOrEmitLeaf(leaves[li])) {
            while (cSp >= 0) {
                ConjFrame& cf = conjFrames[cSp];
                bool descended = false;
                while (cf.elemIdx < cf.elemN) {
                    const ScratchString child = replaceKeysScratch(arena,
                        cf.definition->elements[cf.elemIdx++], cf.substitution, cf.count);
                    if (pushOrEmitLeaf(StrSpan(child))) {
                        descended = true;
                        break;
                    }
                }
                if (!descended) --cSp;
            }
        }
        // Only a disjunct whose premise chain contains every changeable head
        // argument has a closed introduction (I-4); any other disjunct is not
        // introducible (D-559).
        bool introducible = true;
        {
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArgN = getArgsSpans(orPremise, headArgs, ExecutionParameters::MAX_ARITY);
            for (int32_t ha = 0; ha < headArgN && introducible; ++ha) {
                if (startsWithSpan(headArgs[ha], "u_", 2)) continue;
                bool inLeaf = false;
                for (int32_t pi = 0; pi < premiseN && !inLeaf; ++pi) {
                    StrSpan leafArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t leafArgN = getArgsSpans(premises[pi], leafArgs, ExecutionParameters::MAX_ARITY);
                    for (int32_t la = 0; la < leafArgN && !inLeaf; ++la)
                        inLeaf = equalSpans(leafArgs[la], headArgs[ha]);
                }
                introducible = inLeaf;
            }
        }
        if (!introducible) continue;
        const ScratchString rule =
            ImplicationBuilder::reconstructImplicationFullBindScratch(arena, premises, premiseN, orPremise);
        sink(leaves[li], static_cast<const StrSpan*>(premises), premiseN, StrSpan(rule));
    }
    return leafN;
}

} // namespace gl
