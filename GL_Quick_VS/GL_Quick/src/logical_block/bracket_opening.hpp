/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "demand_built_rules.hpp"
#include "../memory_infra/witness_names.hpp"
#include <cassert>
#include <cstring>
#include <mutex>
#include <utility>

namespace gl {

/// @brief Capacity of a bracket lemma's text.
inline constexpr int32_t kBracketTextCap = 1024;
/// @brief Premises of a bracket lemma: the anchor premise and the three
///        premises of its two-brackets catcher.
inline constexpr int32_t kBracketPremiseCount = 4;
/// @brief Capacity of a bracket lemma's bound variables (anchor slots
///        included). ENT2's lemma X* binds fifteen.
inline constexpr int32_t kBracketBoundCap = 32;
/// @brief Bracket lemmas the process-wide registry holds inline; later
///        lemmas spread over run-pool chunks (`StableRecordArray`).
inline constexpr int32_t kBracketInlineLemmas = 4;
/// @brief Capacity of a bracket text: the lemma, `|` and the values of its
///        bound variables.
inline constexpr int32_t kBracketRecordCap = 4096;

/// @brief One premise of a bracket lemma's catcher: a configured operator
///        with two inputs and one output.
///
/// @details Indices only: the premise's position in the lemma's chain and the
/// bound-variable positions of its two inputs (in argument order) and its
/// output. Every other argument of the premise is an anchor slot.
struct BracketOperatorPremise {
    /// @brief Position of the premise in `BracketLemma::premises`.
    int32_t premise = -1;
    /// @brief Bound-variable position of each input argument.
    int32_t input[2] = { -1, -1 };
    /// @brief Bound-variable position of the output argument.
    int32_t output = -1;
};

/// @brief A bracket lemma, parsed once when a block installs it
///        (D-881).
///
/// @details
/// A bracket lemma states how a product of two brackets opens. Its premises
/// are the anchor premise and the two-brackets catcher: two operator atoms
/// over four distinct inputs (the brackets, e.g. a − b = u and c + d = v) and
/// a third operator atom over their two outputs (u·v = w). Its head is a
/// numbered existence, the opened form (ENT2's X*: products a·c, a·d, b·c,
/// b·d and the sums x = a·c + a·d, y = b·c + b·d with w + y = x). The record
/// holds the lemma as installed, its premise and head slices, every bound
/// variable with the anchor slots marked and the catcher. Fixed-size,
/// heap-free; slices are offsets into `text`.
struct BracketLemma {
    /// @brief The lemma as installed (full-bind implication).
    char text[kBracketTextCap];
    /// @brief Length of `text`.
    int32_t textLength = 0;
    /// @brief Each premise in chain order.
    DemandBuiltSlice premises[kBracketPremiseCount];
    /// @brief Position of the anchor premise.
    int32_t anchorPremise = -1;
    /// @brief Number of bound variables.
    int32_t boundCount = 0;
    /// @brief Every bound variable in binder order.
    DemandBuiltSlice bound[kBracketBoundCap];
    /// @brief Whether a bound variable is an argument of the anchor premise.
    bool slot[kBracketBoundCap] = {};
    /// @brief The catcher: the two brackets over the four inputs, then the
    ///        premise over their two outputs.
    BracketOperatorPremise fragment[3];
    /// @brief Whether each bracket applies the anchor's addition: its two
    ///        inputs commute, so a bracket and its commuted twin are one
    ///        opening (`bracketText`).
    bool fragmentSum[2] = {};
    /// @brief The head, a numbered existence.
    DemandBuiltSlice head;

    /// @brief The lemma text.
    /// @return A span over `text`.
    StrSpan textSpan() const { return StrSpan(text, textLength); }
    /// @brief One slice of the lemma text.
    /// @param slice The slice.
    /// @return A span over `text`.
    StrSpan sliceSpan(DemandBuiltSlice slice) const { return StrSpan(text + slice.offset, slice.length); }
    /// @brief Position of a bound variable token, or -1 if @p token is unbound.
    /// @details Linearly scans `bound[0 .. boundCount - 1]` comparing slices in lemma spelling.
    /// @param token Token text in the lemma's spelling.
    /// @return Index below `boundCount`, or -1.
    /// @invariant Pure; allocates nothing.
    int32_t boundIndex(StrSpan token) const {
        for (int32_t q = 0; q < boundCount; ++q)
            if (equalSpans(sliceSpan(bound[q]), token)) return q;
        return -1;
    }
};

/// @brief Whether a predicate name is a numbered existence, `existence<N>`
///        (D-881).
///
/// @details
/// The compiler mints a numbered `existence<N>` for every existence it
/// compiles without a public name (a supplied conjecture's existence head
/// among them); a public predicate whose body is an existence keeps its own
/// name. The name is `existence` followed by one or more decimal digits and
/// nothing else.
///
/// @param name A predicate name (the core of an atom).
/// @return True when @p name is `existence` followed by at least one digit
///         and nothing else (both answers are results).
/// @invariant Pure; allocates nothing.
/// @see analyzeBracketLemma.
inline bool isNumberedExistenceName(StrSpan name) {
    return startsWithSpan(name, "existence", 9) && isDecimalSpan(StrSpan(name.ptr + 9, name.len - 9));
}

/// @brief Decide whether a rule is a bracket lemma and parse it
///        (D-881).
///
/// @details
/// The rule is a full-bind implication chain of exactly four premises with
/// at most `kBracketBoundCap` bound variables and a text shorter than
/// `kBracketTextCap`. It qualifies when:
/// - one premise is the anchor premise, the anchor predicate over distinct
///   bound variables (the slots), and the anchor carries a `NaturalNumbers`
///   element (its addition and multiplication are `demandBuiltAnchorRoles`);
/// - the three other premises are positive applications of configured
///   operators with two inputs and one output, their inputs and outputs bound
///   variables that are no slots, every other argument a slot, no two sharing
///   an output;
/// - they form the two-brackets catcher: the lemma inputs (the bound
///   variables that are neither slots nor outputs) are four, two premises
///   (the brackets) take them, two each, and the third takes the brackets'
///   two outputs;
/// - the head is a positive numbered existence (`isNumberedExistenceName`),
///   compiled as an existence.
/// A bracket of the catcher that is an `in3` of the anchor's addition is
/// marked (`BracketLemma::fragmentSum`). Any other rule is not a bracket
/// lemma: the answer false is the predicate's, not a failure.
///
/// @param rule        The installed rule's text.
/// @param definitions The compiled definitions (operator configs, the anchor,
///                    the head's entity).
/// @param anchorName  The anchor predicate's name.
/// @param out         Receives the parsed lemma on true.
/// @return True when the rule is a bracket lemma.
/// @invariant Pure; mints and allocates nothing; a numbered existence head
///            has a compiled existence entity (asserted).
/// @see BracketLemmaRegistry, BracketOpeningProcessor::recordBracketLemma.
inline bool analyzeBracketLemma(StrSpan rule, const CompiledDefinitionRegistry& definitions, StrSpan anchorName,
    BracketLemma& out) {
    if (!startsWithSpan(rule, "(>[", 3) || rule.len >= kBracketTextCap) return false;
    StrSpan tailHead;
    if (extractImplicationTailHeadSpan(rule, tailHead)) {
        if (tailHead.len < 3 || tailHead.ptr[0] != '(') return false;
        if (!isNumberedExistenceName(extractExpressionSpan(tailHead))) return false;
    }
    ParsedImplicationChain<kBracketPremiseCount, kBracketBoundCap> chain;
    if (!chain.parse(rule) || chain.premiseCount != kBracketPremiseCount) return false;

    // The head: a positive numbered existence.
    if (chain.head.len < 3 || chain.head.ptr[0] != '(') return false;
    const StrSpan headCore = extractExpressionSpan(chain.head);
    if (!isNumberedExistenceName(headCore)) return false;
    const StaticLogicalEntity* headEntity = definitions.staticImage().compiledEntity(headCore);
    assert(headEntity != nullptr && headEntity->category == EntityCategory::Existence
        && "analyzeBracketLemma: a numbered existence head is compiled as an existence");
    (void)headEntity;

    // The anchor premise: exactly one, over distinct bound variables.
    int32_t anchorPremise = -1;
    bool slot[kBracketBoundCap] = {};
    StrSpan anchorArguments[ExecutionParameters::MAX_ARITY];
    int32_t anchorArgumentN = 0;
    if (!chain.bindAnchorPremise(anchorName, true, nullptr, 0, slot, nullptr, anchorPremise,
            anchorArguments, &anchorArgumentN)
        || anchorPremise < 0)
        return false;
    const StaticLogicalEntity* anchorEntity = definitions.staticImage().compiledEntity(anchorName);
    assert(anchorEntity != nullptr && "analyzeBracketLemma: the anchor has a compiled definition");
    bool naturalNumbers = false;
    for (const StrSpan element : anchorEntity->elements)
        naturalNumbers = naturalNumbers
            || equalSpans(extractExpressionSpan(element), StrSpan("NaturalNumbers", 14));
    if (!naturalNumbers) return false;
    const DemandBuiltAnchorRoles roles = demandBuiltAnchorRoles(definitions, anchorName);
    assert(roles.plus < anchorArgumentN
        && "analyzeBracketLemma: the anchor premise holds the anchor's addition");
    const int32_t plus = chain.boundIndex(anchorArguments[roles.plus]);

    // The three other premises apply configured two-input, one-output
    // operators.
    BracketOperatorPremise operators[3];
    bool sum[3] = {};
    bool isOutput[kBracketBoundCap] = {};
    int32_t operatorN = 0;
    for (int32_t p = 0; p < chain.premiseCount; ++p) {
        if (p == anchorPremise) continue;
        const StrSpan application = chain.premises[p];
        if (application.len < 3 || application.ptr[0] != '(') return false;
        const StrSpan core = extractExpressionSpan(application);
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(core);
        if (config == nullptr || config->inputIndices.size() != 2 || config->outputIndices.size() != 1)
            return false;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(application, arguments, ExecutionParameters::MAX_ARITY);
        const int32_t input0 = config->inputIndices[0];
        const int32_t input1 = config->inputIndices[1];
        const int32_t output = config->outputIndices[0];
        assert(input0 >= 0 && input0 < argumentN && input1 >= 0 && input1 < argumentN
            && output >= 0 && output < argumentN
            && "analyzeBracketLemma: an operator's configured indices lie inside its arity");
        bool isSum = equalSpans(core, StrSpan("in3", 3));
        for (int32_t j = 0; j < argumentN; ++j) {
            const int32_t b = chain.boundIndex(arguments[j]);
            if (b < 0) return false;
            const bool inputOrOutput = j == input0 || j == input1 || j == output;
            if (inputOrOutput == slot[b]) return false;
            if (!inputOrOutput) isSum = isSum && b == plus;
        }
        BracketOperatorPremise op;
        op.premise = p;
        op.input[0] = chain.boundIndex(arguments[input0]);
        op.input[1] = chain.boundIndex(arguments[input1]);
        op.output = chain.boundIndex(arguments[output]);
        if (isOutput[op.output]) return false;
        isOutput[op.output] = true;
        sum[operatorN] = isSum;
        operators[operatorN++] = op;
    }

    // The catcher: four lemma inputs, two brackets over them, the third
    // premise over the brackets' outputs.
    int32_t inputN = 0;
    for (int32_t b = 0; b < chain.boundCount; ++b)
        if (!slot[b] && !isOutput[b]) ++inputN;
    if (inputN != 4) return false;
    const auto lemmaInput = [&](int32_t b) { return !slot[b] && !isOutput[b]; };
    int32_t first = -1;
    int32_t second = -1;
    int32_t third = -1;
    for (int32_t i = 0; i < operatorN && first < 0; ++i) {
        for (int32_t j = i + 1; j < operatorN && first < 0; ++j) {
            const int32_t four[4] = { operators[i].input[0], operators[i].input[1],
                                      operators[j].input[0], operators[j].input[1] };
            bool distinctInputs = true;
            for (int32_t x = 0; x < 4; ++x) {
                distinctInputs = distinctInputs && lemmaInput(four[x]);
                for (int32_t y = x + 1; y < 4; ++y) distinctInputs = distinctInputs && four[x] != four[y];
            }
            if (!distinctInputs) continue;
            const int32_t k = 3 - i - j;
            const int32_t* in = operators[k].input;
            const int32_t outputs[2] = { operators[i].output, operators[j].output };
            if ((in[0] == outputs[0] && in[1] == outputs[1]) || (in[0] == outputs[1] && in[1] == outputs[0])) {
                first = i;
                second = j;
                third = k;
            }
        }
    }
    if (first < 0) return false;

    std::memcpy(out.text, rule.ptr, static_cast<std::size_t>(rule.len));
    out.textLength = rule.len;
    for (int32_t p = 0; p < chain.premiseCount; ++p) out.premises[p] = chain.sliceOf(chain.premises[p]);
    out.anchorPremise = anchorPremise;
    out.boundCount = chain.boundCount;
    for (int32_t b = 0; b < chain.boundCount; ++b) {
        out.bound[b] = chain.sliceOf(chain.bound[b]);
        out.slot[b] = slot[b];
    }
    out.fragment[0] = operators[first];
    out.fragment[1] = operators[second];
    out.fragment[2] = operators[third];
    out.fragmentSum[0] = sum[first];
    out.fragmentSum[1] = sum[second];
    out.head = chain.sliceOf(chain.head);
    return true;
}

namespace detail {

/// @brief Bind one premise of a bracket lemma to a fact, extending the bound
///        values.
///
/// @details The core names and arities must agree; every argument of the
/// premise is a bound variable of the lemma, bound to the fact's argument at
/// its position, consistently with the values bound so far. Every value newly
/// set is pushed onto @p trail, so the caller can take a failed attempt back.
///
/// @param lemma   The parsed lemma.
/// @param premise The premise's position in the lemma.
/// @param fact    The fact, positive and bare.
/// @param values  The bound values (empty spans are unbound); extended.
/// @param trail   Receives the positions this call set.
/// @param trailN  The trail's length; extended.
/// @return True when the fact instantiates the premise.
/// @invariant Pure apart from @p values and @p trail; allocates nothing.
/// @see bindBracketFacts.
inline bool bindBracketPremise(const BracketLemma& lemma, int32_t premise, StrSpan fact,
    StrSpan* values, int32_t* trail, int32_t& trailN) {
    const StrSpan text = lemma.sliceSpan(lemma.premises[premise]);
    if (fact.len < 3 || fact.ptr[0] != '(') return false;
    if (!equalSpans(extractExpressionSpan(text), extractExpressionSpan(fact))) return false;
    StrSpan premiseArguments[ExecutionParameters::MAX_ARITY];
    StrSpan factArguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(text, premiseArguments, ExecutionParameters::MAX_ARITY);
    if (getArgsSpans(fact, factArguments, ExecutionParameters::MAX_ARITY) != n) return false;
    for (int32_t j = 0; j < n; ++j) {
        const int32_t b = lemma.boundIndex(premiseArguments[j]);
        assert(b >= 0 && "bindBracketPremise: every argument of a bracket lemma's premise is bound");
        if (values[b].len == 0) {
            values[b] = factArguments[j];
            trail[trailN++] = b;
        } else if (!equalSpans(values[b], factArguments[j])) {
            return false;
        }
    }
    return true;
}

/// @brief Bind the lemma's premises from position @p at on to distinct
///        unused facts, backtracking.
///
/// @param lemma  The parsed lemma.
/// @param at     The first premise still to bind.
/// @param facts  The facts.
/// @param factN  Their number.
/// @param used   Which facts are bound already; restored on failure.
/// @param values The bound values; restored on failure.
/// @return True when every remaining premise is bound.
/// @invariant Allocates nothing; frame stack depth at most four.
/// @see bindBracketFacts.
inline bool bindBracketFactsFrom(const BracketLemma& lemma, int32_t at, const StrSpan* facts, int32_t factN,
    bool* used, StrSpan* values) {
    assert(at >= 0 && at <= kBracketPremiseCount && "bindBracketFactsFrom: premise index out of bounds");
    if (at == kBracketPremiseCount) return true;
    struct Frame {
        int32_t f = 0;
        int32_t trail[kBracketBoundCap] = {};
        int32_t trailN = 0;
    };
    Frame frames[kBracketPremiseCount];
    int32_t sp = 0;
    frames[0].f = 0;
    frames[0].trailN = 0;
    while (sp >= 0) {
        Frame& fr = frames[sp];
        const int32_t curAt = at + sp;
        bool descended = false;
        for (; fr.f < factN; ++fr.f) {
            if (used[fr.f]) continue;
            fr.trailN = 0;
            if (bindBracketPremise(lemma, curAt, facts[fr.f], values, fr.trail, fr.trailN)) {
                used[fr.f] = true;
                if (curAt + 1 == kBracketPremiseCount) return true;
                ++sp;
                frames[sp].f = 0;
                frames[sp].trailN = 0;
                descended = true;
                break;
            }
            for (int32_t t = 0; t < fr.trailN; ++t) values[fr.trail[t]] = StrSpan();
        }
        if (!descended) {
            --sp;
            if (sp >= 0) {
                used[frames[sp].f] = false;
                for (int32_t t = 0; t < frames[sp].trailN; ++t) values[frames[sp].trail[t]] = StrSpan();
                ++frames[sp].f;
            }
        }
    }
    return false;
}

}

/// @brief Bind a bracket lemma firing's facts to the lemma's premises
///        (D-881).
///
/// @details
/// The lemma's four premises (the anchor premise and the catcher) are bound
/// to distinct facts, each premise's arguments to the fact's arguments at
/// their positions. Two variables may take one value: the hash engine matched
/// the facts with distinct values, but the facts are given here in their
/// canonical forms, where a copy and its original are one.
///
/// @param lemma  The parsed lemma.
/// @param facts  The firing's facts, canonical, bare.
/// @param factN  Their number (four; asserted).
/// @param values Receives the value of every bound variable; every entry
///               past the lemma's bound variables is empty.
/// @return True when the facts instantiate the four premises.
/// @invariant Pure apart from @p values; allocates nothing.
/// @see BracketOpeningProcessor::forceBracketHead.
inline bool bindBracketFacts(const BracketLemma& lemma, const StrSpan* facts, int32_t factN, StrSpan* values) {
    assert(factN == kBracketPremiseCount && "bindBracketFacts: a bracket lemma firing holds four facts");
    for (int32_t b = 0; b < kBracketBoundCap; ++b) values[b] = StrSpan();
    bool used[kBracketPremiseCount] = {};
    return detail::bindBracketFactsFrom(lemma, 0, facts, factN, used, values);
}

/// @brief The text of a bracket: the lemma, `|`, then the value of every
///        bound variable in binder order joined by `,`, with the two inputs
///        of each addition bracket in byte order (D-881).
///
/// @details
/// A bracket and its commuted twin, (a − b)(c + d) and (a − b)(d + c), are
/// one opening: the sum c + d is the sum d + c, so the twin's products are the
/// same four and its sums and its last relation are the first opening's up to
/// commutativity. The text names the bracket completely; values contain no
/// `,` and no `|` (variable names).
///
/// @param lemma  The parsed lemma.
/// @param values The bound values; the inputs of every addition bracket are
///               bound (asserted).
/// @param out    Receives the text.
/// @param cap    Capacity of @p out (asserted against the text).
/// @return The text's length.
/// @invariant Pure; allocates nothing.
/// @see BracketOpeningProcessor::forceBracketHead.
inline int32_t bracketText(const BracketLemma& lemma, const StrSpan* values, char* out, int32_t cap) {
    StrSpan ordered[kBracketBoundCap];
    for (int32_t b = 0; b < lemma.boundCount; ++b) ordered[b] = values[b];
    for (int32_t i = 0; i < 2; ++i) {
        if (!lemma.fragmentSum[i]) continue;
        const int32_t x = lemma.fragment[i].input[0];
        const int32_t y = lemma.fragment[i].input[1];
        assert(ordered[x].len > 0 && ordered[y].len > 0 && "bracketText: an addition bracket's inputs are bound");
        if (compareSpans(ordered[y], ordered[x]) < 0) std::swap(ordered[x], ordered[y]);
    }
    FixedTextWriter writer{ out, cap };
    writer.append(lemma.textSpan());
    writer.appendChar('|');
    for (int32_t b = 0; b < lemma.boundCount; ++b) {
        if (b > 0) writer.appendChar(',');
        writer.append(ordered[b]);
    }
    return writer.length;
}

namespace tests { struct BracketLemmaRegistryFixture; }

/// @brief The process-wide registry of bracket lemmas
///        (D-881).
///
/// @details
/// Bracket lemmas are anchor-level theorems: every block that installs one
/// installs the same text, and one batch runs per process. The registry holds
/// each lemma text once; which block holds a lemma stays in the block's
/// installed-rule index. It answers whether a rule is a bracket lemma
/// (`find`): the install door asks for every installed rule, the firing drain
/// for every fired rule. Append-only: a record is complete before the count
/// publishes it, so readers on other worker threads read without a lock.
/// Records never move: past the inline ones they spread over run-pool chunks
/// (`StableRecordArray`, D-702).
class BracketLemmaRegistry {
friend struct tests::BracketLemmaRegistryFixture;
public:
    /// @brief The registry of this process.
    /// @return The singleton.
    static BracketLemmaRegistry& instance() {
        static BracketLemmaRegistry registry;
        return registry;
    }

    /// @brief Register a parsed lemma, once per lemma text.
    /// @param lemma The parsed lemma (`analyzeBracketLemma`).
    /// @return True when this call registered the text; false when it was
    ///         registered already.
    /// @invariant Any number of lemmas: past the inline records they spread
    ///            over run-pool chunks; never called from the phase-2
    ///            finalization (asserted).
    bool add(const BracketLemma& lemma) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (lemmas_.findIndex(lemma.textSpan(),
                [](const BracketLemma& r) { return r.textSpan(); }, lemmas_.countRelaxed()) >= 0)
            return false;
        lemmas_.append(lemma);
        return true;
    }

    /// @brief Number of registered lemmas.
    /// @return The published count.
    int32_t count() const { return lemmas_.count(); }

    /// @brief The position of a lemma text.
    /// @param text An installed or fired rule's text.
    /// @return The position, or -1 when the text is no registered lemma.
    /// @invariant Pure; reads the published records only; allocates nothing.
    int32_t find(StrSpan text) const {
        return lemmas_.findIndex(text, [](const BracketLemma& r) { return r.textSpan(); }, count());
    }

    /// @brief One registered lemma.
    /// @param index A position below `count()` (asserted).
    /// @return The record.
    const BracketLemma& at(int32_t index) const { return lemmas_.at(index); }

private:
    std::mutex mutex_;
    AppendOnlyRecordStore<BracketLemma, kBracketInlineLemmas> lemmas_;
};

}
