/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cassert>
#include <cstdint>
#include "../parameters.hpp"
#include "../memory_infra/witness_names.hpp"

namespace gl {

/// @brief The instances at which a strong induction hypothesis may stand
///        (D-742, D-1024).
///
/// @details
/// A strong step block on n installs the hypothesis
/// `m + x = n, m != n, P(m) => Q(m)` and its multiplication catcher
/// `x * m = n, m != n, P(m) => Q(m)`, with m, x and every lemma variable other
/// than n open (D-500, D-566). A firing of either rule stands only when
/// - its bound value m is `rec` (the seed `rec + 1 = n`), or a witness forced
///   in a block above the step block (`force_lev_<L>_<n>` with L below the
///   step block's level: a premise of the lemma named it), or the two values
///   at the bound's first two slots are the names a catch of the rule's own
///   chain admitted at `marker1` and `marker2` on the firing scope's path; and
/// - every open variable whose only premises are typings in fixed sets
///   (`(in[v,u_S])`) keeps its own value (its name in the rule, the lemma's
///   value in the step block) when m is `rec` or a premise's witness, and is a
///   second name of n (`<n>_copy`, a variable copy another rule deposits,
///   D-599) when m was caught.
/// Every other open variable binds freely. The partner at n itself fires
/// through the partner-merged hypothesis, the strong hypothesis with that
/// partner written as n, which stands only at a caught m
/// (D-737).
/// `HashRuleEvaluator::applyFiringRecords` drops a refused firing before any
/// scope, statement, history line or signal.
/// A statement of the step block that is an instance of either rule's head at
/// a bound value where the rule may stand (`headInstanceStands`) is split by
/// force at the statement door like a fired head
/// (D-1025).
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
            if (!equalSpans(stripUPrefixSpan(p), v)) return false;
        } else if (isDecimalSpan(p)) {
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
    assert(at >= 0 && at <= ruleCount && "matchPremises: premise index out of bounds");
    if (at == ruleCount) return true;
    assert(ruleCount - at <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
        && "matchPremises: premise depth exceeds MAX_ADMISSION_KEY_ELEMENTS");
    struct Frame {
        int32_t k = 0;
        int32_t mark = 0;
    };
    Frame frames[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
    int32_t sp = 0;
    frames[0] = { 0, binding.count };
    while (sp >= 0) {
        Frame& f = frames[sp];
        const int32_t curAt = at + sp;
        bool descended = false;
        for (; f.k < firingCount; ++f.k) {
            if (used[f.k]) continue;
            f.mark = binding.count;
            if (unify(rule[curAt], firing[f.k], binding)) {
                used[f.k] = true;
                if (curAt + 1 == ruleCount) return true;
                ++sp;
                frames[sp] = { 0, binding.count };
                descended = true;
                break;
            }
            binding.count = f.mark;
        }
        if (!descended) {
            --sp;
            if (sp >= 0) {
                used[frames[sp].k] = false;
                binding.count = frames[sp].mark;
                ++frames[sp].k;
            }
        }
    }
    return false;
}

/// @brief The binding of a hypothesis firing: the rule's open variables to
///        the values its premises and head carry.
///
/// @details
/// Splits @p rule into its premise and head atoms via `atomSpans` and `parseAtom`
/// (asserting at least two atoms matching @p premiseCount premises), copies
/// `ruleAtoms[0]` into @p firstRuleAtomOut when non-null before unification (so
/// callers still receive the parsed first premise even on a `false` return),
/// parses @p premises, and backtracks with `matchPremises` before unifying
/// the head atom into @p out.
///
/// @param rule             The fired hypothesis rule (an implication chain whose
///                         last atom is the head).
/// @param premises         The firing's matched premises, in any order.
/// @param premiseCount     Their number; equals the rule's premise count (asserted).
/// @param head             The fired head.
/// @param out              Receives the binding.
/// @param firstRuleAtomOut Optional output receiving the parsed first premise atom of @p rule.
/// @return True when the premises and the head match the rule, false otherwise.
/// @invariant Pure read into caller structs; allocates and mints nothing; asserts
///            that @p rule has exactly @p premiseCount premises.
/// @see allowed, matchPremises, unify.
inline bool bindFiring(StrSpan rule, const StrSpan* premises, int32_t premiseCount, StrSpan head,
                       Binding& out, Atom* firstRuleAtomOut = nullptr) {
    // The premises of a fired rule, at most the storage cap of a rule.
    constexpr int32_t kCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 2;
    StrSpan ruleTexts[kCap + 1];
    const int32_t atoms = atomSpans(rule, ruleTexts, kCap + 1);
    assert(atoms >= 2 && atoms - 1 == premiseCount && "bindFiring: the firing cites every premise of its rule");
    Atom ruleAtoms[kCap + 1];
    for (int32_t i = 0; i < atoms; ++i) parseAtom(ruleTexts[i], ruleAtoms[i]);
    if (firstRuleAtomOut != nullptr) *firstRuleAtomOut = ruleAtoms[0];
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
    // The premises and the head of a rule, at most the storage cap of a rule.
    constexpr int32_t kCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 3;
    StrSpan texts[kCap];
    const int32_t atoms = atomSpans(rule, texts, kCap);
    bool named = false;
    for (int32_t i = 0; i + 1 < atoms; ++i) {
        Atom atom;
        parseAtom(texts[i], atom);
        if (!spanListContains(atom.args, atom.argCount, variable)) continue;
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
    for (int32_t at = 0; at + 13 <= scope.len; ++at) {
        if (!startsWithSpan(StrSpan(scope.ptr + at, scope.len - at), "_boundary_is_", 13)) continue;
        int32_t p = at + 13;
        const auto take = [&](StrSpan part) {
            if (!startsWithSpan(StrSpan(scope.ptr + p, scope.len - p), part.ptr,
                    static_cast<std::size_t>(part.len))) return false;
            p += part.len;
            return true;
        };
        if (!take(chain) || !take(StrSpan("_", 1)) || !take(first) || !take(StrSpan("_", 1)) || !take(second))
            continue;
        if (p == scope.len || startsWithSpan(StrSpan(scope.ptr + p, scope.len - p), "_boundary_", 10))
            return true;
    }
    return false;
}

/// @brief Whether a value is a witness forced in a block above a strong step
///        block (D-1024).
///
/// @details
/// A forced witness is named `force_lev_<L>_<n>`, where L is the level
/// (`Memory::level`) of the block whose split forced it
/// (`TemporaryWitnessStore::materialize`, called by
/// `DisintegrationProcessor::disintegrateExpr2` with the block's level).
/// `ProofGridBuilder::addTheoremToMemory` gives a lemma's premise blocks the
/// levels of their chain positions and its step block one level more than the
/// last premise's block, so a forced witness of a lower level was forced in a
/// block above the step block, from the lemma's premises, and one of the step
/// block's own level was forced in the step block. Every other name (`rec`, a lemma variable, an `it_`, `int_`
/// or test witness) is no premise's witness.
///
/// @param value     The bound value of a hypothesis firing.
/// @param stepLevel The step block's `Memory::level` (positive, asserted).
/// @return Whether @p value is `force_lev_<L>_<n>` with L below @p stepLevel.
inline bool namedByPremise(StrSpan value, int stepLevel) {
    assert(stepLevel > 0 && "namedByPremise: a step block lies below its lemma's premise blocks");
    const WitnessName name = classifyWitnessName(value);
    return name.kind == WitnessNameKind::Forced && name.level < stepLevel;
}

/// @brief Whether a strong hypothesis firing stands
///        (D-742, D-1024).
///
/// @details
/// Binds the rule's open variables (`bindFiring`, asserted to match). The
/// rule's first premise is its bound, `in3[m,x,n,+]` or, for the
/// multiplication catcher, `in3[x,m,n,*]`. The firing stands in two cases:
/// - m is `rec`, or a witness a premise of the lemma named (`namedByPremise`),
///   the rule is not partner-merged, and every variable other than m and x
///   whose only premises are typings in fixed sets (`typedOnly`) keeps its own
///   value (equal to its name in the rule);
/// - m is not `rec`, the two values at the bound's first two slots are the
///   names a catch of the rule's own chain admitted on the firing scope's path
///   (`caughtOnPath`), and every such typed-alone variable is `<n>_copy`.
/// Every other variable is free.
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
/// @param stepLevel     The step block's `Memory::level` (positive, asserted).
/// @return Whether the firing stands.
inline bool allowed(StrSpan rule, bool product, const StrSpan* premises, int32_t premiseCount,
                    StrSpan head, StrSpan firingScope, StrSpan catchChain, bool partnerMerged,
                    int stepLevel) {
    assert(stepLevel > 0 && "allowed: a step block lies below its lemma's premise blocks");
    Binding binding;
    Atom bound;
    const bool matched = bindFiring(rule, premises, premiseCount, head, binding, &bound);
    assert(matched && "allowed: a hypothesis firing matches its rule");
    (void)matched;
    assert(!bound.negated && equalSpans(bound.predicate, StrSpan("in3", 3)) && bound.argCount == 4
        && startsWithSpan(bound.args[2], "u_", 2) && "allowed: a strong hypothesis opens with its bound");
    const StrSpan mVariable = product ? bound.args[1] : bound.args[0];
    const StrSpan xVariable = product ? bound.args[0] : bound.args[1];
    const StrSpan m = binding.valueOf(mVariable);
    const bool mIsRec = equalSpans(m, StrSpan("rec", 3));
    const bool ownValues = !partnerMerged && (mIsRec || namedByPremise(m, stepLevel));
    const bool caught = !mIsRec && catchChain.len > 0 && caughtOnPath(firingScope, catchChain,
        binding.valueOf(bound.args[0]), binding.valueOf(bound.args[1]));
    const StrSpan n = stripUPrefixSpan(bound.args[2]);
    // Whether every typed-alone variable holds its own value, or `<n>_copy`.
    const auto typedAloneAt = [&](bool copy) {
        for (int32_t i = 0; i < binding.count; ++i) {
            const StrSpan variable = binding.variable[i];
            const StrSpan value = binding.value[i];
            if (equalSpans(variable, mVariable) || equalSpans(variable, xVariable)) continue;
            if (!typedOnly(rule, variable)) continue;
            const bool copyOfN = value.len == n.len + 5 && equalSpans(StrSpan(value.ptr, n.len), n)
                && equalSpans(StrSpan(value.ptr + n.len, 5), StrSpan("_copy", 5));
            if (copy ? !copyOfN : !equalSpans(value, variable)) return false;
        }
        return true;
    };
    return (ownValues && typedAloneAt(false)) || (caught && typedAloneAt(true));
}

/// @brief Whether a statement is an instance of a strong hypothesis's head at
///        a bound value where the hypothesis itself may stand
///        (D-1025).
///
/// @details
/// The rule's head is its last atom, its bound its first (`in3[m,x,n,+]`, or
/// `in3[x,m,n,*]` for the multiplication catcher, as in `allowed`). The
/// statement is such an instance when
/// - it is a positive atom that unifies with the head (`unify`): the same
///   predicate and argument count, a head argument `u_X` is `X` in the
///   statement, a rule variable takes the statement's value at its place and
///   the same value at every place of the same variable;
/// - the bound's variable m occurs in the head, and its value is `rec` or a
///   witness a premise of the lemma forced in a block above the step block
///   (`namedByPremise`);
/// - every other head variable whose only premises are typings in fixed sets
///   (`typedOnly`) keeps its own value (equal to its name in the rule), as
///   point 2 of D-742 demands under `rec`; any other head variable binds
///   freely.
/// A caught value is not covered: a catch is read from the firing scope's
/// path (`caughtOnPath`), which a statement deposited at another scope does
/// not carry. The head's predicate is compared before the rule is parsed, so a
/// statement of another predicate costs one backward scan of the rule.
///
/// @param rule      The strong hypothesis or its multiplication catcher (an
///                  implication chain opening with its bound and ending with
///                  its head; asserted).
/// @param product   Whether @p rule is the multiplication catcher.
/// @param statement The deposited statement, one flat atom.
/// @param stepLevel The step block's `Memory::level` (positive, asserted).
/// @return Whether @p statement is an instance of the head of @p rule at a
///         value where @p rule may stand.
/// @invariant Pure; allocates nothing.
/// @see allowed, unify, typedOnly, namedByPremise.
inline bool headInstanceStands(StrSpan rule, bool product, StrSpan statement, int stepLevel) {
    assert(stepLevel > 0 && "headInstanceStands: a step block lies below its lemma's premise blocks");
    if (statement.len < 3 || statement.ptr[0] != '(') return false;
    // The head's argument list closes right before the closing parentheses of
    // the head and of every implication around it.
    int32_t close = rule.len;
    while (close > 0 && rule.ptr[close - 1] == ')') --close;
    assert(close > 1 && rule.ptr[close - 1] == ']' && "headInstanceStands: a hypothesis rule ends with its head");
    int32_t open = close - 1;
    while (open > 0 && rule.ptr[open] != '[') --open;
    int32_t start = open;
    while (start > 0 && rule.ptr[start] != '(') --start;
    assert(rule.ptr[open] == '[' && rule.ptr[start] == '(' && open > start + 1
        && "headInstanceStands: a hypothesis head is a flat atom");
    int32_t bracket = 1;
    while (bracket < statement.len && statement.ptr[bracket] != '[') ++bracket;
    if (!equalSpans(StrSpan(rule.ptr + start + 1, open - start - 1), StrSpan(statement.ptr + 1, bracket - 1)))
        return false;
    constexpr int32_t kCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 3;
    StrSpan texts[kCap];
    const int32_t atoms = atomSpans(rule, texts, kCap);
    assert(atoms >= 2 && texts[atoms - 1].ptr + texts[atoms - 1].len == rule.ptr + close + 1
        && "headInstanceStands: a hypothesis rule has a bound and ends with its head");
    Atom bound;
    parseAtom(texts[0], bound);
    assert(!bound.negated && equalSpans(bound.predicate, StrSpan("in3", 3)) && bound.argCount == 4
        && startsWithSpan(bound.args[2], "u_", 2) && "headInstanceStands: a strong hypothesis opens with its bound");
    Atom head;
    parseAtom(texts[atoms - 1], head);
    Atom instance;
    parseAtom(statement, instance);
    Binding binding;
    if (!unify(head, instance, binding)) return false;
    const StrSpan mVariable = product ? bound.args[1] : bound.args[0];
    const StrSpan m = binding.valueOf(mVariable);
    if (m.ptr == nullptr) return false;
    if (!equalSpans(m, StrSpan("rec", 3)) && !namedByPremise(m, stepLevel)) return false;
    for (int32_t i = 0; i < binding.count; ++i) {
        if (equalSpans(binding.variable[i], mVariable)) continue;
        if (typedOnly(rule, binding.variable[i]) && !equalSpans(binding.value[i], binding.variable[i]))
            return false;
    }
    return true;
}

} // namespace HypothesisFiringGate
} // namespace gl
