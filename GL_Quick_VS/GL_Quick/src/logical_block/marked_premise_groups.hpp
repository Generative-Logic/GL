/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "demand_built_rules.hpp"
#include "../compiler/definition_expansion.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
namespace gl {

/// Most premises one marked premise group or one variant holds: a rule
/// chain has at most `MAX_ADMISSION_KEY_ELEMENTS` elements.
constexpr int32_t kMarkedGroupAtomCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
/// Most one-level and flat variants one existence offers.
constexpr int32_t kMarkedVariantCap = 32;

/// @brief One variant of an existence instance with its witness written
///        `marker`: the premises of a compiled one-level or flat integration
///        compact.
struct MarkedVariant {
    /// The compact's kind: one-level or flat.
    IntegrationRuleKind kind = IntegrationRuleKind::OneLevel;
    /// Number of premises in `atoms`.
    int32_t atomN = 0;
    /// The premises, bare names, `marker` in the witness's places.
    StrSpan atoms[kMarkedGroupAtomCap];
};

/// @brief A marked premise group read from its text: the trigger key, the
///        premises holding the marker and the premises without it.
struct MarkedGroupView {
    /// The trigger key, bare names, `marker` at its uniquely definable slot.
    StrSpan trigger;
    /// Number of `marked`.
    int32_t markedN = 0;
    /// The premises holding `marker`.
    StrSpan marked[kMarkedGroupAtomCap];
    /// Number of `other`.
    int32_t otherN = 0;
    /// The premises without `marker`.
    StrSpan other[kMarkedGroupAtomCap];
};

/// @brief Pure helpers of the marked premise keys
///        (D-740).
///
/// @details
/// An integration key whose `marker` stands at a position its predicate
/// lists in `uniquely_definable` (gcd(a,b) = marker) asks for the rules that
/// conclude that predicate. Each rule is bound to the key, its value variable
/// written `marker`; its premises split into the marked ones, which name the
/// value, and the other ones. The marked premises of one rule form a group:
/// an existence whose one-level or flat variant holds exactly the group, with
/// its witness in the marker's places, has a unique witness once the other
/// premises are known (the rule then concludes the uniquely definable value),
/// so its witness may be admitted. These helpers read and compare texts only;
/// the block state is read and written by their callers
/// (`IntegrationProcessor::fileMarkedPremiseGroups`,
/// `AdmissionMemory::markedGroupAdmits`,
/// `RejectedSourceReplay::recheckMarkedPremiseGroups`).
struct MarkedPremiseGroups {

/// @brief The position of the one `marker` argument of an expression.
///
/// @details
/// Counts the arguments that are exactly `marker`.
///
/// @param expression An expression `(p[...])` or `!(p[...])`.
/// @return The 0-based position when exactly one argument is `marker`,
///         otherwise -1.
/// @invariant Pure; allocates nothing.
/// @see markerAtUniquelyDefinable.
static int32_t markerPosition(StrSpan expression) {
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(expression, arguments, ExecutionParameters::MAX_ARITY);
    int32_t position = -1;
    for (int32_t i = 0; i < n; ++i) {
        if (!equalSpans(arguments[i], StrSpan("marker", 6))) continue;
        if (position >= 0) return -1;
        position = i;
    }
    return position;
}

/// @brief Whether a key is a trigger: positive, one `marker`, at a position
///        its predicate lists in `uniquely_definable`.
///
/// @details
/// The predicate's configuration decides (`CoreExpressionConfig::
/// uniquelyDefinableIndices`); a predicate without configuration is no
/// trigger.
///
/// @param definitions The compiled definitions of the batch.
/// @param key         An integration key, `u_` names or bare.
/// @return True for a trigger.
/// @invariant Pure; allocates nothing.
/// @see markerPosition.
static bool markerAtUniquelyDefinable(const CompiledDefinitionRegistry& definitions, StrSpan key) {
    assert(key.len >= 3 && "markerAtUniquelyDefinable: a key is an expression");
    if (key.ptr[0] != '(') return false;
    const int32_t position = markerPosition(key);
    if (position < 0) return false;
    const ce::CoreExpressionConfig* config = definitions.coreConfig(extractExpressionSpan(key));
    if (config == nullptr) return false;
    return std::find(config->uniquelyDefinableIndices.begin(), config->uniquelyDefinableIndices.end(), position)
        != config->uniquelyDefinableIndices.end();
}

/// @brief The one-level and flat variants of an existence instance, its
///        witness written `marker`.
///
/// @details
/// Reads the compiled entity of the instance's predicate. For a category
/// `existence` entity, every integration compact of kind one-level or flat
/// is instantiated: the compact's call maps its parameters onto the
/// predicate's parameters, those onto the instance's arguments, and the one
/// bound name of the compact's premises (the witness) becomes `marker`. A
/// compact whose premises bind no name or several is skipped.
///
/// @param definitions The compiled definitions of the batch.
/// @param existence   An expression instance, bare names (a split may take
///                    apart an operator expression or a negated one).
/// @param strings     String-tier scratch arena; the atoms live on it.
/// @param out         Receives the variants.
/// @param cap         Capacity of @p out (asserted large enough).
/// @return The number of variants written; 0 for a negated instance or a
///         predicate that is no compiled existence.
/// @invariant Mints nothing; allocates on @p strings only.
/// @see coversGroup, matchDemandBuiltGroup.
static int32_t markedVariants(const CompiledDefinitionRegistry& definitions, StrSpan existence,
                              ScratchArena& strings, MarkedVariant* out, int32_t cap) {
    assert(existence.len >= 3 && "markedVariants: an expression instance");
    if (existence.ptr[0] != '(') return 0;
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionSpan(existence));
    if (entity == nullptr || entity->category != "existence") return 0;
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    const int32_t parameterN = getArgsSpans(StrSpan(entity->signature), parameters, ExecutionParameters::MAX_ARITY);
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(existence, arguments, ExecutionParameters::MAX_ARITY);
    assert(parameterN == argumentN && "markedVariants: an instance with its predicate's arity");
    const auto argumentOf = [&](StrSpan parameter) -> StrSpan {
        for (int32_t p = 0; p < parameterN; ++p)
            if (equalSpans(parameters[p], parameter)) return arguments[p];
        assert(false && "markedVariants: a compact call names a parameter of its existence");
        return StrSpan();
    };
    int32_t count = 0;
    for (const IntegrationImplication& implication : entity->integrationImplications) {
        if (implication.kind != IntegrationRuleKind::OneLevel && implication.kind != IntegrationRuleKind::Flat)
            continue;
        const StrSpan compact(implication.compact);
        const LogicalEntity* rule = definitions.compiledEntity(extractExpressionSpan(compact));
        assert(rule != nullptr && "markedVariants: an integration compact is compiled");
        const int32_t premiseN = static_cast<int32_t>(rule->elements.size()) - 1;
        assert(premiseN >= 1 && premiseN <= kMarkedGroupAtomCap
            && "markedVariants: a compact with one to kMarkedGroupAtomCap premises");
        StrSpan callArguments[ExecutionParameters::MAX_ARITY];
        const int32_t callN = getArgsSpans(compact, callArguments, ExecutionParameters::MAX_ARITY);
        StrSpan ruleParameters[ExecutionParameters::MAX_ARITY];
        const int32_t ruleParameterN = getArgsSpans(StrSpan(rule->signature), ruleParameters,
            ExecutionParameters::MAX_ARITY);
        assert(callN == ruleParameterN && "markedVariants: a compact call with its compact's arity");
        // The witness: the one name of the premises that is no parameter.
        StrSpan witness;
        bool single = true;
        for (int32_t e = 0; e < premiseN && single; ++e) {
            StrSpan elementArguments[ExecutionParameters::MAX_ARITY];
            const int32_t n = getArgsSpans(StrSpan(rule->elements[e]), elementArguments,
                ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < n && single; ++a) {
                if (startsWithSpan(elementArguments[a], "u_", 2)) continue;
                if (witness.len == 0) witness = elementArguments[a];
                else single = equalSpans(witness, elementArguments[a]);
            }
        }
        if (!single || witness.len == 0) continue;
        assert(count < cap && "markedVariants: more variants than the caller's capacity");
        StrReplacement replacements[ExecutionParameters::MAX_ARITY + 1];
        for (int32_t p = 0; p < ruleParameterN; ++p)
            replacements[p] = StrReplacement{ ruleParameters[p], argumentOf(callArguments[p]) };
        replacements[ruleParameterN] = StrReplacement{ witness, StrSpan("marker", 6) };
        MarkedVariant& variant = out[count++];
        variant.kind = implication.kind;
        variant.atomN = premiseN;
        for (int32_t e = 0; e < premiseN; ++e)
            variant.atoms[e] = StrSpan(replaceKeysScratch(strings, StrSpan(rule->elements[e]), replacements,
                ruleParameterN + 1));
    }
    return count;
}

/// @brief Whether two premise lists hold the same premises, each as often.
///
/// @param a  First list.
/// @param an Length of @p a.
/// @param b  Second list.
/// @param bn Length of @p b.
/// @return True when the lists are equal as multisets.
/// @invariant Pure; allocates nothing (lists of at most
///            `kMarkedGroupAtomCap`, asserted).
static bool sameAtomSet(const StrSpan* a, int32_t an, const StrSpan* b, int32_t bn) {
    if (an != bn) return false;
    assert(an <= kMarkedGroupAtomCap && "sameAtomSet: lists of at most kMarkedGroupAtomCap premises");
    bool used[kMarkedGroupAtomCap] = {};
    for (int32_t i = 0; i < an; ++i) {
        bool matched = false;
        for (int32_t j = 0; j < bn && !matched; ++j) {
            if (used[j] || !equalSpans(a[i], b[j])) continue;
            used[j] = true;
            matched = true;
        }
        if (!matched) return false;
    }
    return true;
}

/// @brief Whether a slot's constituent belongs to an existence's top witness
///        and one of the existence's variants holds exactly a group's marked
///        premises.
///
/// @details
/// The constituent, written with `marker` at the slot, must be a premise of
/// the existence's one-level variant: the slot is then the existence's own
/// witness, not a witness nested below it. Some one-level or flat variant
/// must then equal the group's marked premises as a multiset.
///
/// @param definitions The compiled definitions of the batch.
/// @param existence   The slot's source existence, bare names.
/// @param constituent The slot's constituent with the slot written `marker`.
/// @param group       The group.
/// @param strings     String-tier scratch arena for the variants.
/// @return True when the existence covers the group through that slot.
/// @invariant Mints nothing; allocates on @p strings only.
/// @see markedVariants, sameAtomSet.
static bool coversGroup(const CompiledDefinitionRegistry& definitions, StrSpan existence, StrSpan constituent,
                        const MarkedGroupView& group, ScratchArena& strings) {
    MarkedVariant variants[kMarkedVariantCap];
    const int32_t n = markedVariants(definitions, existence, strings, variants, kMarkedVariantCap);
    bool topWitness = false;
    for (int32_t v = 0; v < n && !topWitness; ++v) {
        if (variants[v].kind != IntegrationRuleKind::OneLevel) continue;
        for (int32_t a = 0; a < variants[v].atomN && !topWitness; ++a)
            topWitness = equalSpans(variants[v].atoms[a], constituent);
    }
    if (!topWitness) return false;
    for (int32_t v = 0; v < n; ++v)
        if (sameAtomSet(variants[v].atoms, variants[v].atomN, group.marked, group.markedN)) return true;
    return false;
}

/// @brief The text of a group: `<trigger>|<marked>|<other>`, premises joined
///        by `;`.
///
/// @param strings  String-tier scratch arena.
/// @param trigger  The trigger key, bare names.
/// @param marked   The marked premises, bare names.
/// @param markedN  Number of @p marked.
/// @param other    The other premises, bare names.
/// @param otherN   Number of @p other.
/// @return The text, on @p strings.
/// @invariant Allocates on @p strings only; MPL texts hold no `|` or `;`.
/// @see parseGroupText.
static ScratchString groupText(ScratchArena& strings, StrSpan trigger, const StrSpan* marked, int32_t markedN,
                               const StrSpan* other, int32_t otherN) {
    int32_t length = trigger.len + 2;
    for (int32_t i = 0; i < markedN; ++i) length += marked[i].len + (i > 0 ? 1 : 0);
    for (int32_t i = 0; i < otherN; ++i) length += other[i].len + (i > 0 ? 1 : 0);
    char* buffer = strings.allocBytes(length);
    int32_t at = 0;
    const auto put = [&](StrSpan s) {
        std::memcpy(buffer + at, s.ptr, static_cast<std::size_t>(s.len));
        at += s.len;
    };
    put(trigger);
    buffer[at++] = '|';
    for (int32_t i = 0; i < markedN; ++i) { if (i > 0) buffer[at++] = ';'; put(marked[i]); }
    buffer[at++] = '|';
    for (int32_t i = 0; i < otherN; ++i) { if (i > 0) buffer[at++] = ';'; put(other[i]); }
    assert(at == length && "groupText: the text has its computed length");
    return ScratchString::copyFrom(strings, buffer, length);
}

/// @brief Read a group's text into its parts.
///
/// @param text A text written by `groupText`.
/// @param out  Receives spans into @p text.
/// @return Nothing.
/// @invariant Pure; the spans alias @p text. A text with fewer than two `|`
///            or no marked premise is no group text (asserted).
/// @see groupText.
static void parseGroupText(StrSpan text, MarkedGroupView& out) {
    int32_t bars[2] = { -1, -1 };
    int32_t barN = 0;
    for (int32_t i = 0; i < text.len; ++i)
        if (text.ptr[i] == '|') {
            assert(barN < 2 && "parseGroupText: a group text has exactly two bars");
            bars[barN++] = i;
        }
    assert(barN == 2 && "parseGroupText: a group text has exactly two bars");
    out.trigger = StrSpan(text.ptr, bars[0]);
    const auto split = [](StrSpan part, StrSpan* atoms, int32_t& atomN) {
        atomN = 0;
        int32_t start = 0;
        for (int32_t i = 0; i <= part.len; ++i) {
            if (i < part.len && part.ptr[i] != ';') continue;
            if (i > start) {
                assert(atomN < kMarkedGroupAtomCap && "parseGroupText: at most kMarkedGroupAtomCap premises");
                atoms[atomN++] = StrSpan(part.ptr + start, i - start);
            }
            start = i + 1;
        }
    };
    split(StrSpan(text.ptr + bars[0] + 1, bars[1] - bars[0] - 1), out.marked, out.markedN);
    split(StrSpan(text.ptr + bars[1] + 1, text.len - bars[1] - 1), out.other, out.otherN);
    assert(out.markedN > 0 && "parseGroupText: a group has a marked premise");
}

/// @brief Bind a rule chain to a trigger key and split its premises.
///
/// @details
/// The chain's head is bound to the key: a `u_` head argument must name the
/// key's argument at its position (never the marker); a rule variable binds
/// to the key's argument, `marker` at the marked position, consistently
/// where it repeats. An anchor premise binds its variables to the block's
/// anchor arguments, `u_` names, consistently with the head. The rule
/// qualifies when every other premise then holds only `u_` names and
/// `marker`, and at least one premise holds `marker`. The marked premises
/// and the other premises (anchor premise excluded) are written with bare
/// names into @p out, the trigger bare as well.
///
/// @param elements   The chain: premises in order, the head last.
/// @param count      Number of @p elements (at least 2, at most 64).
/// @param key        The trigger key, `u_` names and one `marker`.
/// @param anchors    The block's anchor arguments, bare.
/// @param anchorN    Number of @p anchors.
/// @param strings    String-tier scratch arena; @p out's spans live on it.
/// @param out        Receives the group.
/// @return True when the rule qualifies.
/// @invariant Mints nothing; allocates on @p strings only.
/// @see IntegrationProcessor::fileMarkedPremiseGroups.
static bool bindRule(const StrSpan* elements, int32_t count, StrSpan key, const StrSpan* anchors, int32_t anchorN,
                     ScratchArena& strings, MarkedGroupView& out) {
    assert(count >= 2 && count <= 64 && "bindRule: a chain with a premise and a head");
    const StrSpan marker("marker", 6);
    const StrSpan head = elements[count - 1];
    assert(head.len >= 3 && "bindRule: a chain head is an expression");
    if (head.ptr[0] != '(') return false;
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    const int32_t headN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
    StrSpan keyArguments[ExecutionParameters::MAX_ARITY];
    const int32_t keyN = getArgsSpans(key, keyArguments, ExecutionParameters::MAX_ARITY);
    if (headN != keyN) return false;
    const auto bare = [](StrSpan s) {
        return startsWithSpan(s, "u_", 2) ? StrSpan(s.ptr + 2, s.len - 2) : s;
    };
    StrReplacement bind[2 * ExecutionParameters::MAX_ARITY];
    int32_t bindN = 0;
    const auto bindVariable = [&](StrSpan variable, StrSpan value) {
        for (int32_t b = 0; b < bindN; ++b)
            if (equalSpans(bind[b].key, variable)) return equalSpans(bind[b].value, value);
        assert(bindN < 2 * ExecutionParameters::MAX_ARITY && "bindRule: binding capacity");
        bind[bindN++] = StrReplacement{ variable, value };
        return true;
    };
    for (int32_t i = 0; i < headN; ++i) {
        const bool keyMarker = equalSpans(keyArguments[i], marker);
        if (startsWithSpan(headArguments[i], "u_", 2)) {
            if (keyMarker || !equalSpans(bare(headArguments[i]), bare(keyArguments[i]))) return false;
            continue;
        }
        if (!bindVariable(headArguments[i], keyArguments[i])) return false;
    }
    int32_t anchorPremise = -1;
    for (int32_t k = 0; k + 1 < count; ++k) {
        if (!startsWithSpan(elements[k], "(Anchor", 7)) continue;
        assert(anchorPremise < 0 && "bindRule: one anchor premise");
        anchorPremise = k;
        StrSpan anchorArguments[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(elements[k], anchorArguments, ExecutionParameters::MAX_ARITY);
        if (n != anchorN) return false;
        for (int32_t j = 0; j < n; ++j) {
            if (startsWithSpan(anchorArguments[j], "u_", 2)) {
                if (!equalSpans(bare(anchorArguments[j]), anchors[j])) return false;
                continue;
            }
            char* value = strings.allocBytes(anchors[j].len + 2);
            value[0] = 'u';
            value[1] = '_';
            std::memcpy(value + 2, anchors[j].ptr, static_cast<std::size_t>(anchors[j].len));
            if (!bindVariable(anchorArguments[j], StrSpan(value, anchors[j].len + 2))) return false;
        }
    }
    out.markedN = 0;
    out.otherN = 0;
    for (int32_t k = 0; k + 1 < count; ++k) {
        if (k == anchorPremise) continue;
        const ScratchString bound = replaceKeysScratch(strings, elements[k], bind, bindN);
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(StrSpan(bound), arguments, ExecutionParameters::MAX_ARITY);
        bool marked = false;
        for (int32_t a = 0; a < n; ++a) {
            if (equalSpans(arguments[a], marker)) { marked = true; continue; }
            if (!startsWithSpan(arguments[a], "u_", 2)) return false;
        }
        const StrSpan premise(gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(bound)));
        if (marked) {
            assert(out.markedN < kMarkedGroupAtomCap && "bindRule: a chain's premises fit a group");
            out.marked[out.markedN++] = premise;
        } else {
            assert(out.otherN < kMarkedGroupAtomCap && "bindRule: a chain's premises fit a group");
            out.other[out.otherN++] = premise;
        }
    }
    if (out.markedN == 0) return false;
    out.trigger = StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(strings, key));
    return true;
}

/// @brief Match a group's marked premises against a defined-witness
///        demand-built rule's head, giving the rule's bound variables.
///
/// @details
/// The rule's head, written with the rule's own names, is unfolded into its
/// one-level and flat variants (`markedVariants`, witness as `marker`). A
/// variant matches when its premises can be paired one to one with the
/// group's marked premises, each pair the same application with `marker` in
/// the same places, the rule's anchor slots holding their anchor values,
/// other fixed names equal and each constrained variable taking one value
/// everywhere (never a `u_` name). @p values then holds every bound
/// variable's value, as `matchDemandBuiltWitness` gives them.
///
/// @param rule        A registered demand-built rule.
/// @param definitions The compiled definitions of the batch.
/// @param group       The group.
/// @param strings     String-tier scratch arena for the variants.
/// @param values      Receives `rule.boundCount` spans on a match.
/// @return True on a match; only a defined-witness rule can match.
/// @invariant Mints nothing; allocates on @p strings only.
/// @see matchDemandBuiltWitness, RejectedSourceReplay::recheckMarkedPremiseGroups.
static bool matchDemandBuiltGroup(const DemandBuiltRule& rule, const CompiledDefinitionRegistry& definitions,
                                  const MarkedGroupView& group, ScratchArena& strings, StrSpan* values) {
    if (rule.kind != DemandBuiltKind::DefinedWitness) return false;
    MarkedVariant variants[kMarkedVariantCap];
    const int32_t n = markedVariants(definitions, rule.sliceSpan(rule.head), strings, variants, kMarkedVariantCap);
    for (int32_t v = 0; v < n; ++v) {
        if (variants[v].atomN != group.markedN) continue;
        StrSpan bound[kDemandBuiltBoundCap];
        bool found[kDemandBuiltBoundCap] = {};
        for (int32_t b = 0; b < rule.boundCount; ++b)
            if (rule.fixedValue[b].length > 0) {
                bound[b] = rule.fixedSpan(b);
                found[b] = true;
            }
        bool used[kMarkedGroupAtomCap] = {};
        if (!assignAtoms(rule, variants[v], group, 0, used, bound, found)) continue;
        bool complete = true;
        for (int32_t b = 0; b < rule.boundCount && complete; ++b) complete = found[b];
        if (!complete) continue;
        for (int32_t b = 0; b < rule.boundCount; ++b) values[b] = bound[b];
        return true;
    }
    return false;
}

private:

/// @brief Pair the group's marked premises from position @p at on with the
///        variant's unused premises, extending the bindings.
///
/// @param rule    The demand-built rule.
/// @param variant The variant, in the rule's names.
/// @param group   The group.
/// @param at      The next group premise to pair.
/// @param used    The variant premises already paired (copied per level).
/// @param bound   The bindings so far (copied per level, written on success).
/// @param found   Which bindings are set (copied per level, written on success).
/// @return True when every remaining group premise pairs.
/// @invariant Pure; recursion depth at most `kMarkedGroupAtomCap`.
/// @see matchAtom.
static bool assignAtoms(const DemandBuiltRule& rule, const MarkedVariant& variant, const MarkedGroupView& group,
                        int32_t at, const bool* used, StrSpan* bound, bool* found) {
    if (at == group.markedN) return true;
    for (int32_t j = 0; j < variant.atomN; ++j) {
        if (used[j]) continue;
        StrSpan nextBound[kDemandBuiltBoundCap];
        bool nextFound[kDemandBuiltBoundCap];
        for (int32_t b = 0; b < rule.boundCount; ++b) { nextBound[b] = bound[b]; nextFound[b] = found[b]; }
        if (!matchAtom(rule, variant.atoms[j], group.marked[at], nextBound, nextFound)) continue;
        bool nextUsed[kMarkedGroupAtomCap];
        for (int32_t u = 0; u < variant.atomN; ++u) nextUsed[u] = used[u];
        nextUsed[j] = true;
        if (!assignAtoms(rule, variant, group, at + 1, nextUsed, nextBound, nextFound)) continue;
        for (int32_t b = 0; b < rule.boundCount; ++b) { bound[b] = nextBound[b]; found[b] = nextFound[b]; }
        return true;
    }
    return false;
}

/// @brief Match one group premise against one variant premise, extending
///        the bindings as `matchDemandBuiltWitness` matches a key.
///
/// @param rule      The demand-built rule.
/// @param pattern   The variant premise, in the rule's names.
/// @param premise   The group premise, bare names.
/// @param bound     The bindings, extended on a match.
/// @param found     Which bindings are set.
/// @return True on a match.
/// @invariant Pure.
static bool matchAtom(const DemandBuiltRule& rule, StrSpan pattern, StrSpan premise, StrSpan* bound, bool* found) {
    if ((pattern.ptr[0] == '!') != (premise.ptr[0] == '!')) return false;
    if (!equalSpans(extractExpressionSpan(pattern), extractExpressionSpan(premise))) return false;
    StrSpan patternArguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(pattern, patternArguments, ExecutionParameters::MAX_ARITY);
    StrSpan premiseArguments[ExecutionParameters::MAX_ARITY];
    if (getArgsSpans(premise, premiseArguments, ExecutionParameters::MAX_ARITY) != n) return false;
    const StrSpan marker("marker", 6);
    for (int32_t j = 0; j < n; ++j) {
        const bool patternMarker = equalSpans(patternArguments[j], marker);
        if (patternMarker != equalSpans(premiseArguments[j], marker)) return false;
        if (patternMarker) continue;
        int32_t b = -1;
        for (int32_t q = 0; q < rule.boundCount; ++q)
            if (equalSpans(rule.sliceSpan(rule.bound[q]), patternArguments[j])) b = q;
        if (b < 0) {
            if (!equalSpans(demandBuiltArgumentCore(patternArguments[j]),
                            demandBuiltArgumentCore(premiseArguments[j]))) return false;
            continue;
        }
        if (rule.fixedValue[b].length > 0) {
            if (!equalSpans(rule.fixedSpan(b), demandBuiltArgumentCore(premiseArguments[j]))) return false;
            continue;
        }
        if (startsWithSpan(premiseArguments[j], "u_", 2)) return false;
        if (found[b] && !equalSpans(bound[b], premiseArguments[j])) return false;
        bound[b] = premiseArguments[j];
        found[b] = true;
    }
    return true;
}

};

} // namespace gl
