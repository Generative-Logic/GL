/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cassert>
#include <cstdint>
#include "../parameters.hpp"
#include "../memory_infra/str_ops.hpp"

namespace gl {

/// @brief The instances at which a strong induction hypothesis may stand
///        (D-742).
///
/// @details
/// A strong step block on n installs the hypothesis
/// `m + x = n, m != n, P(m) => Q(m)` and its multiplication catcher
/// `x * m = n, m != n, P(m) => Q(m)`, with m, x and every lemma variable other
/// than n open (D-500, D-566). A firing of either rule stands only when
/// - its bound value m is `rec` (the seed `rec + 1 = n`), or the two values at
///   the bound's first two slots are the names a catch of the rule's own chain
///   admitted at `marker1` and `marker2` on the firing scope's path; and
/// - every open variable whose only premises are typings in fixed sets
///   (`(in[v,u_S])`) keeps its own value (its name in the rule, the lemma's
///   value in the step block) when m is `rec`, and is a second name of n
///   (`<n>_copy`, a variable copy another rule deposits, D-599) when m was
///   caught.
/// Every other open variable binds freely. The partner at n itself fires
/// through the partner-merged hypothesis, the strong hypothesis with that
/// partner written as n, which stands only at a caught m
/// (D-737).
/// `HashRuleEvaluator::applyFiringRecords` drops a refused firing before any
/// scope, statement, history line or signal.
namespace HypothesisFiringGate {

/// @brief One flat atom `!?(pred[args])`, as spans into its text.
struct Atom {
    bool negated = false;
    StrSpan predicate;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    int32_t argCount = 0;
};

/// @brief Read one flat atom.
///
/// @details
/// The text is `(pred[a,b,...])` or `!(pred[a,b,...])` with flat arguments.
///
/// @param text The atom text.
/// @param out  Receives sign, predicate and argument spans (into @p text).
/// @return Nothing; a text that is not a flat atom asserts.
inline void parseAtom(StrSpan text, Atom& out) {
    int32_t pos = 0;
    out.negated = text.len > 0 && text.ptr[0] == '!';
    if (out.negated) ++pos;
    assert(pos < text.len && text.ptr[pos] == '(' && "parseAtom: an atom opens with '('");
    int32_t bracket = pos + 1;
    while (bracket < text.len && text.ptr[bracket] != '[') ++bracket;
    assert(bracket < text.len && "parseAtom: an atom has an argument list");
    out.predicate = StrSpan(text.ptr + pos + 1, bracket - pos - 1);
    out.argCount = getArgsSpans(text, out.args, ExecutionParameters::MAX_ARITY);
}

/// @brief The flat atoms of an implication chain, in text order.
///
/// @details
/// The twin of `ProofGridBuilder::extractSubstringsForAuxy`: at each `(`, the
/// run up to the first `>`, `(` or `[` must be nonempty and end at `[`, the
/// argument list must close with `])`; a `!` right before the `(` belongs to
/// the atom. For a hypothesis rule the last atom is the head.
///
/// @param text The implication text.
/// @param out  Receives the atom spans (into @p text).
/// @param cap  Capacity of @p out (asserted).
/// @return Number of atoms written.
inline int32_t atomSpans(StrSpan text, StrSpan* out, int32_t cap) {
    int32_t count = 0;
    int32_t pos = 0;
    while (pos < text.len) {
        if (text.ptr[pos] != '(') { ++pos; continue; }
        int32_t i = pos + 1;
        while (i < text.len && text.ptr[i] != '>' && text.ptr[i] != '(' && text.ptr[i] != '[') ++i;
        if (i - (pos + 1) < 1 || i >= text.len || text.ptr[i] != '[') { ++pos; continue; }
        int32_t j = i + 1;
        while (j < text.len && text.ptr[j] != ']') ++j;
        if (j + 1 >= text.len || text.ptr[j + 1] != ')') { ++pos; continue; }
        const int32_t start = (pos > 0 && text.ptr[pos - 1] == '!') ? pos - 1 : pos;
        assert(count < cap && "atomSpans: more atoms than the caller holds");
        out[count++] = StrSpan(text.ptr + start, j + 2 - start);
        pos = j + 2;
    }
    return count;
}

/// @brief Whether a token is a decimal number.
///
/// @param token The token.
/// @return Whether @p token is nonempty and all decimal digits.
inline bool isDecimal(StrSpan token) {
    if (token.len == 0) return false;
    for (int32_t i = 0; i < token.len; ++i)
        if (token.ptr[i] < '0' || token.ptr[i] > '9') return false;
    return true;
}

/// @brief The values a firing gave the open variables of its rule.
struct Binding {
    static constexpr int32_t kCap = 4 * ExecutionParameters::MAX_ARITY;
    StrSpan variable[kCap];
    StrSpan value[kCap];
    int32_t count = 0;

    /// @brief The value of an open variable.
    ///
    /// @param name The variable's name in the rule.
    /// @return Its value, or an empty span when unbound.
    StrSpan valueOf(StrSpan name) const {
        for (int32_t i = 0; i < count; ++i)
            if (equalSpans(variable[i], name)) return value[i];
        return StrSpan();
    }
};

/// @brief Unify a rule atom with an instance atom, extending a binding.
///
/// @details
/// Sign, predicate and arity must agree. A rule argument `u_X` must be `X`;
/// a decimal rule argument is an open variable, bound on first sight and
/// compared after; every other rule argument must be equal.
///
/// @param pattern  The rule's atom.
/// @param instance The firing's atom.
/// @param binding  Extended in place; the caller restores its count on failure.
/// @return Whether the atoms unify.
inline bool unify(const Atom& pattern, const Atom& instance, Binding& binding) {
    if (pattern.negated != instance.negated || !equalSpans(pattern.predicate, instance.predicate)
        || pattern.argCount != instance.argCount) return false;
    for (int32_t a = 0; a < pattern.argCount; ++a) {
        const StrSpan p = pattern.args[a];
        const StrSpan v = instance.args[a];
        if (startsWithSpan(p, "u_", 2)) {
            if (!equalSpans(StrSpan(p.ptr + 2, p.len - 2), v)) return false;
        } else if (isDecimal(p)) {
            const StrSpan bound = binding.valueOf(p);
            if (bound.ptr != nullptr) {
                if (!equalSpans(bound, v)) return false;
            } else {
                assert(binding.count < Binding::kCap && "unify: more open variables than a binding holds");
                binding.variable[binding.count] = p;
                binding.value[binding.count] = v;
                ++binding.count;
            }
        } else if (!equalSpans(p, v)) {
            return false;
        }
    }
    return true;
}

/// @brief Match rule premises onto firing premises in any order, depth first.
///
/// @param rule         The rule's premise atoms.
/// @param ruleCount    Their number.
/// @param firing       The firing's premise atoms.
/// @param firingCount  Their number.
/// @param used         One flag per firing atom, false on entry.
/// @param at           The rule atom to match next.
/// @param binding      Extended in place.
/// @return Whether every rule atom from @p at on matches a distinct firing atom.
inline bool matchPremises(const Atom* rule, int32_t ruleCount, const Atom* firing, int32_t firingCount,
                          bool* used, int32_t at, Binding& binding) {
    if (at == ruleCount) return true;
    for (int32_t k = 0; k < firingCount; ++k) {
        if (used[k]) continue;
        const int32_t mark = binding.count;
        if (unify(rule[at], firing[k], binding)) {
            used[k] = true;
            if (matchPremises(rule, ruleCount, firing, firingCount, used, at + 1, binding)) return true;
            used[k] = false;
        }
        binding.count = mark;
    }
    return false;
}

/// @brief The binding of a hypothesis firing: the rule's open variables to
///        the values its premises and head carry.
///
/// @param rule         The fired hypothesis rule (an implication chain whose
///                     last atom is the head).
/// @param premises     The firing's matched premises, in any order.
/// @param premiseCount Their number; equals the rule's premise count (asserted).
/// @param head         The fired head.
/// @param out          Receives the binding.
/// @return Whether the premises and the head match the rule.
inline bool bindFiring(StrSpan rule, const StrSpan* premises, int32_t premiseCount, StrSpan head,
                       Binding& out) {
    constexpr int32_t kCap = ExecutionParameters::MAX_EXPRESSIONS + 2;
    StrSpan ruleTexts[kCap + 1];
    const int32_t atoms = atomSpans(rule, ruleTexts, kCap + 1);
    assert(atoms >= 2 && atoms - 1 == premiseCount && "bindFiring: the firing cites every premise of its rule");
    Atom ruleAtoms[kCap + 1];
    for (int32_t i = 0; i < atoms; ++i) parseAtom(ruleTexts[i], ruleAtoms[i]);
    Atom firing[kCap];
    for (int32_t i = 0; i < premiseCount; ++i) parseAtom(premises[i], firing[i]);
    bool used[kCap] = {};
    out.count = 0;
    if (!matchPremises(ruleAtoms, atoms - 1, firing, premiseCount, used, 0, out)) return false;
    Atom fired;
    parseAtom(head, fired);
    return unify(ruleAtoms[atoms - 1], fired, out);
}

/// @brief Whether every premise of a rule that names a variable types it in a
///        fixed set (`(in[v,u_S])`), and at least one does.
///
/// @param rule     The hypothesis rule.
/// @param variable An open variable of the rule.
/// @return Whether @p variable is constrained by typings in fixed sets alone.
inline bool typedOnly(StrSpan rule, StrSpan variable) {
    constexpr int32_t kCap = ExecutionParameters::MAX_EXPRESSIONS + 3;
    StrSpan texts[kCap];
    const int32_t atoms = atomSpans(rule, texts, kCap);
    bool named = false;
    for (int32_t i = 0; i + 1 < atoms; ++i) {
        Atom atom;
        parseAtom(texts[i], atom);
        bool names = false;
        for (int32_t a = 0; a < atom.argCount; ++a)
            if (equalSpans(atom.args[a], variable)) names = true;
        if (!names) continue;
        named = true;
        const bool typing = !atom.negated && equalSpans(atom.predicate, StrSpan("in", 2)) && atom.argCount == 2
            && equalSpans(atom.args[0], variable) && startsWithSpan(atom.args[1], "u_", 2);
        if (!typing) return false;
    }
    return named;
}

/// @brief Whether a firing scope lies at or below an induction scope that a
///        strong catch opened for the names @p first and @p second.
///
/// @details
/// Such a scope has the segment `_boundary_is_<chain>_<first>_<second>`
/// followed by the end of the name or another `_boundary_`, where `<chain>`
/// is the block's marked catch chain (`Memory::inductionDoubleChainId` or
/// `Memory::inductionProductChainId`).
///
/// @param scope  The firing scope's name.
/// @param chain  The marked chain of the catch.
/// @param first  The name the catch admitted at `marker1`.
/// @param second The name the catch admitted at `marker2`.
/// @return Whether such a segment is on the path.
inline bool caughtOnPath(StrSpan scope, StrSpan chain, StrSpan first, StrSpan second) {
    static const StrSpan open("_boundary_is_", 13);
    static const StrSpan boundary("_boundary_", 10);
    for (int32_t at = 0; at + open.len <= scope.len; ++at) {
        if (!equalSpans(StrSpan(scope.ptr + at, open.len), open)) continue;
        int32_t p = at + open.len;
        const auto take = [&](StrSpan part) {
            if (p + part.len > scope.len || !equalSpans(StrSpan(scope.ptr + p, part.len), part)) return false;
            p += part.len;
            return true;
        };
        if (!take(chain) || !take(StrSpan("_", 1)) || !take(first) || !take(StrSpan("_", 1)) || !take(second))
            continue;
        if (p == scope.len) return true;
        if (p + boundary.len <= scope.len && equalSpans(StrSpan(scope.ptr + p, boundary.len), boundary))
            return true;
    }
    return false;
}

/// @brief Whether a strong hypothesis firing stands
///        (D-742).
///
/// @details
/// Binds the rule's open variables (`bindFiring`, asserted to match). The
/// rule's first premise is its bound, `in3[m,x,n,+]` or, for the
/// multiplication catcher, `in3[x,m,n,*]`. The bound value m must be `rec`, or
/// the two values at the bound's first two slots must be the names a catch of
/// the rule's own chain admitted on the firing scope's path (`caughtOnPath`).
/// A variable other than m and x whose only premises are typings in fixed sets
/// (`typedOnly`) must keep its own value (equal to its name in the rule) when m
/// is `rec`, and must be `<n>_copy` when m was caught. Every other variable is
/// free.
///
/// @param rule          The fired hypothesis rule.
/// @param product       Whether @p rule is the multiplication catcher.
/// @param premises      The firing's matched premises.
/// @param premiseCount  Their number.
/// @param head          The fired head.
/// @param firingScope   The firing scope's name.
/// @param catchChain    The marked chain of the rule's catch; empty when the
///                      block files none.
/// @param partnerMerged Whether @p rule is a partner-merged hypothesis (a
///                      partner written as n); it stands only at a caught m
///                      (D-737).
/// @return Whether the firing stands.
inline bool allowed(StrSpan rule, bool product, const StrSpan* premises, int32_t premiseCount,
                    StrSpan head, StrSpan firingScope, StrSpan catchChain, bool partnerMerged) {
    Binding binding;
    const bool matched = bindFiring(rule, premises, premiseCount, head, binding);
    assert(matched && "allowed: a hypothesis firing matches its rule");
    (void)matched;
    constexpr int32_t kCap = ExecutionParameters::MAX_EXPRESSIONS + 3;
    StrSpan texts[kCap];
    const int32_t atoms = atomSpans(rule, texts, kCap);
    assert(atoms >= 2);
    (void)atoms;
    Atom bound;
    parseAtom(texts[0], bound);
    assert(!bound.negated && equalSpans(bound.predicate, StrSpan("in3", 3)) && bound.argCount == 4
        && startsWithSpan(bound.args[2], "u_", 2) && "allowed: a strong hypothesis opens with its bound");
    const StrSpan mVariable = product ? bound.args[1] : bound.args[0];
    const StrSpan xVariable = product ? bound.args[0] : bound.args[1];
    const StrSpan m = binding.valueOf(mVariable);
    const bool mIsRec = equalSpans(m, StrSpan("rec", 3));
    if (partnerMerged && mIsRec) return false;
    if (!mIsRec && !(catchChain.len > 0 && caughtOnPath(firingScope, catchChain,
            binding.valueOf(bound.args[0]), binding.valueOf(bound.args[1]))))
        return false;
    const StrSpan n(bound.args[2].ptr + 2, bound.args[2].len - 2);
    for (int32_t i = 0; i < binding.count; ++i) {
        const StrSpan variable = binding.variable[i];
        const StrSpan value = binding.value[i];
        if (equalSpans(variable, mVariable) || equalSpans(variable, xVariable)) continue;
        if (!typedOnly(rule, variable)) continue;
        const bool copyOfN = value.len == n.len + 5 && equalSpans(StrSpan(value.ptr, n.len), n)
            && equalSpans(StrSpan(value.ptr + n.len, 5), StrSpan("_copy", 5));
        if (mIsRec ? !equalSpans(value, variable) : !copyOfN) return false;
    }
    return true;
}

} // namespace HypothesisFiringGate
} // namespace gl
