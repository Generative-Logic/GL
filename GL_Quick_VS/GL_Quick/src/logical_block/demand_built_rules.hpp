/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../proof/worker_context.hpp"
#include "../memory.hpp"
#include "../compiler.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../memory_infra/stable_record_array.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <mutex>

namespace gl {

/// @brief Capacity of a demand-built rule's text, witness template and carrier.
inline constexpr int32_t kDemandBuiltTextCap = 512;
/// @brief Rules the process-wide demand-built rule registry holds inline;
///        later rules spread over run-pool chunks (`StableRecordArray`).
inline constexpr int32_t kDemandBuiltInlineRules = 16;
/// @brief Capacity of a demand-built rule's premises (the anchor premise
///        included).
inline constexpr int32_t kDemandBuiltPremiseCap = 8;
/// @brief Capacity of a demand-built rule's bound variables (anchor slots
///        and typed variables).
inline constexpr int32_t kDemandBuiltBoundCap = 16;
/// @brief Capacity of an OR-headed demand-built rule's trigger templates.
inline constexpr int32_t kDemandBuiltTriggerCap = 32;
/// @brief Capacity of the text of all trigger templates of one rule.
inline constexpr int32_t kDemandBuiltTriggerTextCap = 2048;
/// @brief Strong-step copies the process-wide registry holds inline; later
///        copies spread over run-pool chunks (`StableRecordArray`).
inline constexpr int32_t kDemandBuiltInlineCopies = 32;
/// @brief Capacity of a demand-built rule's witness templates.
inline constexpr int32_t kDemandBuiltWitnessCap = 8;

/// @brief The head shape of a demand-built rule.
enum class DemandBuiltKind : uint8_t {
    /// The totality of an anchor operator: an existence whose witness is
    /// the operator's output on the typed variables.
    OperatorWitness,
    /// A positive OR over the typed variables and anchor arguments.
    OrHead,
    /// An existence over typed variables whose witness no operator outputs:
    /// every element that holds the witness names every typed variable, so
    /// a demand on any of them names the instance.
    DefinedWitness,
    /// An OR introduction whose premises are all positive equalities: the
    /// ordered conjuncts of one disjunct of its positive OR head. A rule of
    /// the block's own definitions, not of the anchor; its consumers stay
    /// installed.
    EqualityIntroduction,
};

/// @brief The outcome of one demand-side build.
enum class DemandBuildResult : uint8_t {
    /// The instance entered the internal mail.
    Built,
    /// The block holds the rule nowhere on the demand scope's chain.
    NoRule,
    /// Two premises instantiate to the same statement.
    Diagonal,
    /// A premise is not known on the demand scope's chain.
    Untyped,
    /// A premise is beyond the generation cap.
    BeyondGeneration,
    /// The instance is already known on the firing scope's chain.
    Known,
};

/// @brief The event a trigger template of an OR-headed rule stands for.
enum class DemandBuiltTrigger : uint8_t {
    /// A known fact that refutes a disjunct: its complement, or the premise
    /// of a refutation compact the OR's registration publishes for an `and`
    /// disjunct.
    Refutation,
    /// A case-split demand for a disjunct (ground disjunct text).
    CaseDemand,
    /// A goal equal to the OR instance; for an equality introduction also
    /// the instance a variable-copy check requests.
    Goal,
    /// A known negation of the OR instance (equality introductions).
    Negation,
};

/// @brief A slice of a `DemandBuiltRule`'s own text buffer.
///
/// @details
/// Offsets, not pointers: a record is copied into the registry, and a slice
/// stays valid against whichever copy reads it.
struct DemandBuiltSlice {
    /// @brief Byte offset of the slice in `DemandBuiltRule::text`.
    int32_t offset = 0;
    /// @brief Byte length of the slice.
    int32_t length = 0;
};

/// @brief One demand-built rule, parsed once when a block installs it.
///
/// @details
/// Four rule shapes qualify (`DemandBuiltKind`). The totality rule of an
/// anchor operator: an optional anchor premise binding the anchor slots, and
/// one premise per other bound variable that types it in an anchor set or
/// bounds it by a non-symmetric configured relation whose other arguments
/// are anchor arguments; the head is an existence whose witness is the
/// operator's output on exactly those variables
/// (`(>[1](in[1,u_1])(>[2](in[2,u_1])(existence1[u_1,1,2,u_4])))`, or the
/// theorem form `(>[1,..,8](AnchorFTA[1,..,8])(>[9](in[9,1])(>[10](preorder[1,4,6,10])(existence20[1,4,5,9,10]))))`);
/// its witness template is the operator application with the witness slot
/// spelled `marker` (`(in3[1,2,marker,u_4])`). A typed rule with an OR head:
/// an optional anchor premise binding the anchor slots, typing premises of at
/// least two variables in anchor sets, and a positive OR over those variables
/// and anchor arguments
/// (`(>[1,..,8](AnchorFTA[1,..,8])(>[9](in[9,1])(>[10](in[10,1])(or11[1,4,9,10]))))`);
/// its trigger templates spell the events that let the OR derive something
/// (`DemandBuiltTrigger`). A typed rule with a defined-witness existence
/// head: an optional anchor premise binding the anchor slots, typing premises
/// of one or more variables in anchor sets, and an existence whose witness
/// no operator outputs and whose every element that holds the witness names
/// every typed variable
/// (`(>[1,..,8](AnchorFTA[1,..,8])(>[9](in[9,1])(existence32[2,9,1,3,4,5])))`);
/// its witness templates are those elements with the witness spelled
/// `marker` (`(EnumerationRelationSet1[2,9,marker])`,
/// `(fold[1,3,4,5,marker,2,2,9])`). An equality introduction: positive
/// equality premises that are the ordered conjuncts of one disjunct of a
/// positive OR head
/// (`(>[1](=[1,u_9])(>[2](=[2,u_10])(or1[1,2,u_11,u_9,u_10])))`); its
/// trigger templates are the head and its negation, and its text is the
/// block's own, not the anchor's. The record holds the rule as installed,
/// its carrier, the premise and head slices, every bound variable (an anchor
/// slot carries its fixed anchor value), and the templates, each in the
/// rule's own spelling. Fixed-size, heap-free.
struct DemandBuiltRule {
    /// @brief The head shape.
    DemandBuiltKind kind = DemandBuiltKind::OperatorWitness;
    /// @brief The rule text as installed (full-bind implication).
    char text[kDemandBuiltTextCap];
    /// @brief Length of `text`.
    int32_t textLength = 0;
    /// @brief The witness templates, back to back (an operator totality has
    ///        one, a defined-witness existence one per element that holds
    ///        the witness, an OR head none).
    char witness[kDemandBuiltTextCap];
    /// @brief Length of `witness`.
    int32_t witnessLength = 0;
    /// @brief Number of witness templates.
    int32_t witnessCount = 0;
    /// @brief Each witness template, a slice of `witness`.
    DemandBuiltSlice witnessSlices[kDemandBuiltWitnessCap];
    /// @brief The carrier statement whose expansion produced the rule.
    char carrier[kDemandBuiltTextCap];
    /// @brief Length of `carrier`.
    int32_t carrierLength = 0;
    /// @brief Number of premises, the anchor premise included.
    int32_t premiseCount = 0;
    /// @brief Each premise in chain order: the anchor premise, if any, the
    ///        typing premises `(in[v,S])` and, for the operator totality, the
    ///        relation bounds.
    DemandBuiltSlice premises[kDemandBuiltPremiseCap];
    /// @brief Number of bound variables (anchor slots and the typed or
    ///        bounded variables).
    int32_t boundCount = 0;
    /// @brief Every bound variable, in binder order. An operator totality
    ///        without anchor slots lists the variable each premise
    ///        constrains, in premise order.
    DemandBuiltSlice bound[kDemandBuiltBoundCap];
    /// @brief The anchor value of each bound variable that is an anchor
    ///        slot, a slice of `anchorValues`; empty for a typed variable.
    DemandBuiltSlice fixedValue[kDemandBuiltBoundCap];
    /// @brief The anchor values the slots are bound to.
    char anchorValues[kDemandBuiltTextCap];
    /// @brief Length of `anchorValues`.
    int32_t anchorValuesLength = 0;
    /// @brief The head `(E[...])` or `(or<N>[...])`.
    DemandBuiltSlice head;
    /// @brief The trigger templates (OR heads only), back to back.
    char triggers[kDemandBuiltTriggerTextCap];
    /// @brief Length of `triggers`.
    int32_t triggersLength = 0;
    /// @brief Number of trigger templates.
    int32_t triggerCount = 0;
    /// @brief Each trigger template, a slice of `triggers`.
    DemandBuiltSlice triggerSlices[kDemandBuiltTriggerCap];
    /// @brief The event each trigger template stands for.
    DemandBuiltTrigger triggerKinds[kDemandBuiltTriggerCap];
    /// @brief Whether the eager firing of an equality introduction lets its
    ///        head be disintegrated: false for a one-premise introduction,
    ///        the D-241 shape (`HashRuleClassifier::isOrIntroInstall`). Set
    ///        by `RejectedSourceReplay::deferDemandBuiltRule`; read for an
    ///        equality introduction only.
    bool firingDisintegrates = false;
    /// @brief Whether the eager firing of an equality introduction lets its
    ///        OR head open a case split (D-32: a premise holds a fixed `u_`
    ///        argument; I-184: not a subset exclusion). Set and read like
    ///        `firingDisintegrates`.
    bool firingAllowsOrDisintegration = false;

    /// @brief The rule text.
    /// @return A span over `text`.
    StrSpan textSpan() const { return StrSpan(text, textLength); }
    /// @brief The first witness template (an operator totality's only one).
    /// @return A span over `witness`.
    /// @invariant The rule has a witness template (asserted).
    StrSpan witnessSpan() const { return witnessSpan(0); }
    /// @brief One witness template.
    /// @param index Position below `witnessCount` (asserted).
    /// @return A span over `witness`.
    StrSpan witnessSpan(int32_t index) const {
        assert(index >= 0 && index < witnessCount && "DemandBuiltRule: witness template out of range");
        return StrSpan(witness + witnessSlices[index].offset, witnessSlices[index].length);
    }
    /// @brief The carrier statement.
    /// @return A span over `carrier`.
    StrSpan carrierSpan() const { return StrSpan(carrier, carrierLength); }
    /// @brief One slice of the rule text.
    /// @param slice The slice.
    /// @return A span over `text`.
    StrSpan sliceSpan(DemandBuiltSlice slice) const { return StrSpan(text + slice.offset, slice.length); }
    /// @brief The anchor value a bound variable is fixed to.
    /// @param index Position below `boundCount`.
    /// @return The value; empty for a typed variable.
    StrSpan fixedSpan(int32_t index) const {
        return StrSpan(anchorValues + fixedValue[index].offset, fixedValue[index].length);
    }
    /// @brief One trigger template.
    /// @param index Position below `triggerCount`.
    /// @return A span over `triggers`.
    StrSpan triggerSpan(int32_t index) const {
        return StrSpan(triggers + triggerSlices[index].offset, triggerSlices[index].length);
    }
};

/// @brief An argument without one leading `u_`.
///
/// @details
/// Rule texts spell fixed (anchor) arguments `u_<name>`; demand keys and
/// facts spell them bare. Comparisons and instantiations read the bare name.
///
/// @param argument One argument token.
/// @return The token without its `u_` prefix, or the token itself.
inline StrSpan demandBuiltArgumentCore(StrSpan argument) {
    if (argument.len >= 2 && argument.ptr[0] == 'u' && argument.ptr[1] == '_')
        return StrSpan(argument.ptr + 2, argument.len - 2);
    return argument;
}

/// @brief Write a flat statement with its arguments renamed.
///
/// @details
/// @p text is a flat `(core[args])`, optionally negated. Every argument is
/// replaced by the target of the equal source token; @p toggleNegation
/// writes the complement instead (a leading `!` dropped or added). An
/// argument with no source token, or one that is itself an expression, is a
/// token the renaming does not cover: the answer false is the predicate's,
/// and the caller's criterion does not hold.
///
/// @param text           The flat statement.
/// @param from           The source tokens.
/// @param to             Their targets, position for position.
/// @param n              Number of source tokens.
/// @param toggleNegation Write the complement.
/// @param out            Receives the text.
/// @param cap            Capacity of @p out (asserted).
/// @param length         Receives the text's length on true.
/// @return True when every argument has a source token.
/// @invariant Pure; mints and allocates nothing.
/// @see analyzeDemandBuiltRule.
inline bool demandBuiltRename(StrSpan text, const StrSpan* from, const StrSpan* to, int32_t n,
    bool toggleNegation, char* out, int32_t cap, int32_t& length) {
    const bool negated = text.len > 0 && text.ptr[0] == '!';
    const StrSpan body = negated ? StrSpan(text.ptr + 1, text.len - 1) : text;
    if (body.len < 3 || body.ptr[0] != '(') return false;
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(body, arguments, ExecutionParameters::MAX_ARITY);
    length = 0;
    const auto append = [&](StrSpan piece) {
        assert(length + piece.len < cap && "demandBuiltRename: text exceeds its capacity");
        std::memcpy(out + length, piece.ptr, static_cast<std::size_t>(piece.len));
        length += piece.len;
    };
    if (negated != toggleNegation) append(StrSpan("!", 1));
    append(StrSpan("(", 1));
    append(extractExpressionSpan(body));
    append(StrSpan("[", 1));
    for (int32_t j = 0; j < argumentN; ++j) {
        for (int32_t c = 0; c < arguments[j].len; ++c)
            if (arguments[j].ptr[c] == '(' || arguments[j].ptr[c] == '[') return false;
        int32_t i = 0;
        while (i < n && !equalSpans(from[i], arguments[j])) ++i;
        if (i == n) return false;
        if (j > 0) append(StrSpan(",", 1));
        append(to[i]);
    }
    append(StrSpan("])", 2));
    return true;
}

/// @brief Decide whether an installed rule is demand-built and parse it.
///
/// @details
/// The formal criterion (D-596,
/// D-597, D-632, D-660). The rule is a full-bind
/// implication chain. Its premises are at most one anchor premise, the
/// block's anchor predicate over distinct bound variables (the anchor slots,
/// each fixed to the anchor argument at its position), and one premise per
/// distinct bound variable that is no slot, at least one of them: a typing
/// `(in[v,S])`, every set `S` an anchor argument (spelled `u_<name>`, or a
/// slot), or, for the operator totality only, a relation bound: a positive
/// premise of a configured relation (two input indices, no output index, not
/// `symmetric`) holding `v` once, at an input index, and an anchor argument
/// or a slot at every other index. Every bound variable is a slot or
/// constrained once. The head is one of three shapes:
/// - **Operator totality**, two or more constrained variables: a positive
///   existence `E` whose compiled definition has exactly one local
///   placeholder, the witness `w`, and consists of one application of a
///   configured operator (core with input and output indices) plus at most
///   one typing `(in[w,Z])` of the witness with `Z` an anchor argument or a
///   slot. In the operator application, an output index holds `w`, the input
///   indices hold the constrained variables (each exactly once, all of
///   them), and every other index holds an anchor argument or a slot. A
///   unary operator's totality (one constrained variable) stays eager.
/// - **OR head**, two or more typed variables: a positive compiled OR whose
///   arguments are typed variables, slots and anchor arguments, every typed
///   variable among them. Each disjunct is a flat statement (no nested OR)
///   over the OR's parameters that names every typed variable; for an `and`
///   disjunct, so does the complement of each conjunct its prepared
///   refutation compacts cite. The trigger templates are: per disjunct its
///   complement and the complements of its `and` conjuncts (`Refutation`)
///   and the disjunct itself (`CaseDemand`); the head (`Goal`).
/// - **Defined-witness existence**, typed variables only, one or more: a
///   positive existence whose compiled definition has exactly one local
///   placeholder, the witness `w`, and whose head arguments are typed
///   variables, slots and anchor arguments. Every element is a positive flat
///   statement over the definition's parameters and `w`; no element holds
///   `w` at an output index of its configured core (the operator totalities
///   stay as above), and every element that holds `w` names every typed
///   variable once the parameters are renamed to the head's arguments. Each
///   such element, with `w` spelled `marker`, is a witness template: a
///   demand key on any element of the witness names the instance.
/// - **Equality introduction** (`analyzeEqualityIntroductionRule`, decided
///   first and without the anchor): an OR introduction whose premises are
///   all positive equalities, the ordered conjuncts of one disjunct of its
///   positive OR head. Its trigger templates are the head (`Goal`) and the
///   head's negation (`Negation`).
/// Anchor arguments are compared by name without the `u_` the rule spells
/// them with. Any other rule is not demand-built, and in a block without
/// anchor arguments only an equality introduction is: the answer false is
/// the predicate's, not a failure.
///
/// On true, @p out holds a copy of the rule and its carrier, the premise,
/// bound-variable and head slices, the slots' anchor values, and the witness
/// or trigger templates.
///
/// @param rule        The installed rule's text.
/// @param carrier     The statement whose expansion produced it.
/// @param definitions The compiled definitions (existences, ORs, operator
///                    configs).
/// @param anchorName  The anchor predicate's name.
/// @param anchorArgs  The block's anchor arguments (bare names).
/// @param anchorN     Their number.
/// @param out         Receives the parsed rule on true.
/// @return True when the rule is demand-built.
/// @invariant Pure; mints and allocates nothing.
/// @see matchDemandBuiltWitness, matchDemandBuiltTemplate, DemandBuiltRuleRegistry.
inline bool analyzeDemandBuiltRule(StrSpan rule, StrSpan carrier,
    const CompiledDefinitionRegistry& definitions, StrSpan anchorName, const StrSpan* anchorArgs,
    int32_t anchorN, DemandBuiltRule& out);

/// @brief Whether a rule's head is a positive compiled OR.
///
/// @details
/// The rule is an implication `(>[..](premise)..(head))`; its head is read
/// with `ce::disintegrateImplicationSpans` and looked up in the compiled
/// definitions. The head qualifies when it is positive (starts with `(`) and
/// its core's compiled entity has the category `or`. With the anchor
/// premise and a fact premise it selects the theorem rules installed as
/// gated copies (D-728).
///
/// @param rule        The rule's text.
/// @param definitions The compiled definitions.
/// @return True when the head is a positive compiled OR.
/// @invariant Pure; mints and allocates nothing.
/// @see analyzeDemandBuiltRule.
inline bool hasPositiveOrHead(StrSpan rule, const CompiledDefinitionRegistry& definitions) {
    if (rule.len < 4 || std::memcmp(rule.ptr, "(>[", 3) != 0) return false;
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [](StrSpan, const StrSpan*, int32_t) {});
    if (head.len < 3 || head.ptr[0] != '(') return false;
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionSpan(head));
    return entity != nullptr && entity->category == "or";
}

/// @brief Whether a rule holds a premise other than its anchor premise and
///        the typings `(in[v,S])`.
///
/// @details
/// D-728: an OR-headed
/// theorem rule with such a fact premise is installed as gated copies
/// (`buildGatedOrCopies`); a rule over typings alone stays eager, as D-597
/// keeps its single-variable typed OR rules.
///
/// @param rule       The rule's text.
/// @param anchorName The block's anchor predicate.
/// @return True when some premise is neither the anchor premise nor a typing.
/// @invariant Pure; mints and allocates nothing.
/// @see buildGatedOrCopies.
inline bool hasFactPremise(StrSpan rule, StrSpan anchorName) {
    if (rule.len < 4 || std::memcmp(rule.ptr, "(>[", 3) != 0) return false;
    bool fact = false;
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [&](StrSpan key, const StrSpan*, int32_t) {
        if (key.len < 3) return;
        if (key.ptr[0] == '(' && equalSpans(extractExpressionSpan(key), anchorName)) return;
        if (key.len >= 4 && std::memcmp(key.ptr, "(in[", 4) == 0) return;
        fact = true;
    });
    return fact;
}

/// @brief Write a flat expression with its `u_<k>` argument tokens replaced
///        by the k-th argument of a ground head.
///
/// @details
/// An argument token is a maximal text between `[` or `,` and `,` or `]`.
/// A token `u_<k>` (k a positive decimal) becomes the head's k-th argument;
/// every other text is copied unchanged. Used for an OR's disjunct written
/// over its signature `(orN[u_1,..,u_n])`, whose parameters are the head's
/// arguments by position.
///
/// @param text The expression over `u_1..u_n` (an OR element or its
///             complement).
/// @param head The ground OR head `(orN[a_1,..,a_n])`.
/// @param out  Receives the ground text.
/// @param cap  Capacity of @p out (asserted).
/// @return The length written to @p out.
/// @invariant Pure; allocates nothing.
/// @see buildGatedOrCopies (D-797).
inline int32_t groundOrParameters(StrSpan text, StrSpan head, char* out, int32_t cap) {
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(head, args, ExecutionParameters::MAX_ARITY);
    int32_t w = 0;
    const auto put = [&](const char* p, int32_t len) {
        assert(w + len < cap && "groundOrParameters: output exceeds its capacity");
        std::memcpy(out + w, p, static_cast<std::size_t>(len));
        w += len;
    };
    int32_t i = 0;
    while (i < text.len) {
        const char c = text.ptr[i];
        put(&c, 1);
        ++i;
        if (c != '[' && c != ',') continue;
        int32_t j = i;
        while (j < text.len && text.ptr[j] != ',' && text.ptr[j] != ']') ++j;
        const StrSpan token(text.ptr + i, j - i);
        int32_t k = 0;
        bool parameter = token.len > 2 && token.ptr[0] == 'u' && token.ptr[1] == '_';
        for (int32_t q = 2; parameter && q < token.len; ++q) {
            parameter = token.ptr[q] >= '0' && token.ptr[q] <= '9';
            k = k * 10 + (token.ptr[q] - '0');
        }
        if (parameter) {
            assert(k >= 1 && k <= argN && "groundOrParameters: a parameter beyond the head's arity");
            put(args[k - 1].ptr, args[k - 1].len);
        } else {
            put(token.ptr, token.len);
        }
        i = j;
    }
    return w;
}

/// @brief Build one gated copy per disjunct of an OR-headed rule.
///
/// @details
/// D-728. For the rule
/// `P1..Pn ⇒ (orN[..])` with disjuncts D1..Dk (the compiled OR's elements),
/// copy i is the rule with its head replaced by `(>[]G_i(orN[..]))`, where
/// G_i is the complement of D_i grounded over the head's arguments (`!` added
/// to a positive disjunct, removed from a negated one). The copy fires only
/// when a fact refutes D_i, and its head is the eager rule's instance. The
/// gate's template over the OR's signature `u_1..u_k` is returned beside it,
/// so that a firing can ground the gate and drop it from the history
/// (`HashRuleEvaluator::applyFiringRecords`).
///
/// @param rule        An installed rule whose head is a positive compiled OR
///                    with parameters `u_1..u_n` in order (asserted).
/// @param definitions The compiled definitions.
/// @param copies      Receives the copies' texts.
/// @param copyLengths Receives their lengths.
/// @param gates       Receives the gate templates over `u_1..u_n`.
/// @param gateLengths Receives their lengths.
/// @param cap         Capacity of the four outputs (asserted against the
///                    disjunct count).
/// @return The number of copies, one per disjunct.
/// @invariant Pure; allocates nothing; copies and gates fit
///            `kDemandBuiltTextCap` (asserted).
/// @see hasPositiveOrHead, groundOrParameters, GatedOrCopyRegistry.
inline int32_t buildGatedOrCopies(StrSpan rule, const CompiledDefinitionRegistry& definitions,
    char (*copies)[kDemandBuiltTextCap], int32_t* copyLengths,
    char (*gates)[kDemandBuiltTextCap], int32_t* gateLengths, int32_t cap) {
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [](StrSpan, const StrSpan*, int32_t) {});
    assert(head.len > 2 && head.ptr[0] == '(' && "buildGatedOrCopies: the head is a positive expression");
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionSpan(head));
    assert(entity != nullptr && entity->category == "or" && "buildGatedOrCopies: the head is a compiled OR");
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    const int32_t parameterN = getArgsSpans(StrSpan(entity->signature.data(),
        static_cast<int32_t>(entity->signature.size())), parameters, ExecutionParameters::MAX_ARITY);
    for (int32_t k = 0; k < parameterN; ++k) {
        char expected[16];
        const int length = std::snprintf(expected, sizeof expected, "u_%d", k + 1);
        assert(equalSpans(parameters[k], StrSpan(expected, length))
            && "buildGatedOrCopies: the OR's parameters are u_1..u_n in order");
        (void)length;
    }
    const int32_t elementN = static_cast<int32_t>(entity->elements.size());
    assert(elementN >= 2 && elementN <= cap && "buildGatedOrCopies: disjunct count beyond the capacity");
    const int32_t prefixLength = static_cast<int32_t>(head.ptr - rule.ptr);
    const int32_t suffixLength = rule.len - prefixLength - head.len;
    for (int32_t e = 0; e < elementN; ++e) {
        const std::string& element = entity->elements[static_cast<std::size_t>(e)];
        const bool negated = !element.empty() && element[0] == '!';
        int32_t g = 0;
        if (!negated) gates[e][g++] = '!';
        const int32_t bodyLength = static_cast<int32_t>(element.size()) - (negated ? 1 : 0);
        assert(g + bodyLength < kDemandBuiltTextCap && "buildGatedOrCopies: gate exceeds its capacity");
        std::memcpy(gates[e] + g, element.data() + (negated ? 1 : 0), static_cast<std::size_t>(bodyLength));
        g += bodyLength;
        gateLengths[e] = g;
        char ground[kDemandBuiltTextCap];
        const int32_t groundLength = groundOrParameters(StrSpan(gates[e], g), head, ground, kDemandBuiltTextCap);
        int32_t w = 0;
        const auto put = [&](const char* p, int32_t len) {
            assert(w + len < kDemandBuiltTextCap && "buildGatedOrCopies: copy exceeds its capacity");
            std::memcpy(copies[e] + w, p, static_cast<std::size_t>(len));
            w += len;
        };
        put(rule.ptr, prefixLength);
        put("(>[]", 4);
        put(ground, groundLength);
        put(head.ptr, head.len);
        put(")", 1);
        put(head.ptr + head.len, suffixLength);
        copyLengths[e] = w;
    }
    return elementN;
}

/// @brief Parse a gated OR rule for its case builds.
///
/// @details
/// D-729. A gated
/// rule (`RejectedSourceReplay::gatesOrHeadedRule`) fires only through its
/// gated copies, on a refuting fact; a case split on its instance needs the
/// instance where a disjunct is demanded. The record is an `OrHead`
/// `DemandBuiltRule` without the typing criterion: every premise in chain
/// order (the anchor premise first), every bound variable with the slots'
/// anchor values, the head, and one case-demand template per disjunct, the
/// disjunct written over the head's arguments. Variables that no disjunct
/// names are found among the known statements by the case build
/// (`RejectedSourceReplay::buildGatedOrCaseInstances`).
///
/// @param rule        A gated rule: anchored, with a positive compiled OR
///                    head (asserted).
/// @param carrier     The statement whose expansion produced the rule.
/// @param definitions The compiled definitions.
/// @param anchorName  The block's anchor predicate.
/// @param anchorArgs  The anchor arguments, bare.
/// @param anchorN     Their number.
/// @param out         Receives the record on true.
/// @return True when the rule fits the record's capacities, its anchor
///         premise has the anchor's arity and every disjunct renames onto
///         the head's arguments; false leaves the rule without case builds.
/// @invariant Pure; allocates nothing.
/// @see analyzeDemandBuiltRule, matchDemandBuiltTemplatePartial.
inline bool analyzeGatedOrRule(StrSpan rule, StrSpan carrier, const CompiledDefinitionRegistry& definitions,
    StrSpan anchorName, const StrSpan* anchorArgs, int32_t anchorN, DemandBuiltRule& out) {
    StrSpan premises[kDemandBuiltPremiseCap];
    StrSpan bound[kDemandBuiltBoundCap];
    int32_t premiseN = 0;
    int32_t boundN = 0;
    bool fits = true;
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [&](StrSpan key, const StrSpan* variables, int32_t variableN) {
        if (!fits || premiseN == kDemandBuiltPremiseCap || boundN + variableN > kDemandBuiltBoundCap) {
            fits = false;
            return;
        }
        premises[premiseN++] = key;
        for (int32_t v = 0; v < variableN; ++v) bound[boundN++] = variables[v];
    });
    if (!fits || rule.len >= kDemandBuiltTextCap || carrier.len >= kDemandBuiltTextCap) return false;
    assert(head.len > 2 && head.ptr[0] == '(' && "analyzeGatedOrRule: the head is a positive expression");
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionSpan(head));
    assert(entity != nullptr && entity->category == "or" && "analyzeGatedOrRule: the head is a compiled OR");
    const auto boundIndex = [&](StrSpan token) -> int32_t {
        for (int32_t b = 0; b < boundN; ++b)
            if (equalSpans(bound[b], token)) return b;
        return -1;
    };
    // The anchor premise fixes its bound variables to the anchor arguments.
    bool isSlot[kDemandBuiltBoundCap] = {};
    StrSpan slotValue[kDemandBuiltBoundCap];
    bool anchored = false;
    for (int32_t p = 0; p < premiseN; ++p) {
        if (premises[p].len < 3 || premises[p].ptr[0] != '('
            || !equalSpans(extractExpressionSpan(premises[p]), anchorName)) continue;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        if (getArgsSpans(premises[p], arguments, ExecutionParameters::MAX_ARITY) != anchorN) return false;
        for (int32_t i = 0; i < anchorN; ++i) {
            const int32_t b = boundIndex(arguments[i]);
            if (b < 0) continue;
            isSlot[b] = true;
            slotValue[b] = anchorArgs[i];
        }
        anchored = true;
    }
    assert(anchored && "analyzeGatedOrRule: a gated rule holds the anchor premise");
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    const StrSpan signature(entity->signature.data(), static_cast<int32_t>(entity->signature.size()));
    const int32_t parameterN = getArgsSpans(signature, parameters, ExecutionParameters::MAX_ARITY);
    if (getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY) != parameterN) return false;
    int32_t triggerLength = 0;
    int32_t triggerN = 0;
    for (const std::string& elementText : entity->elements) {
        char leaf[kDemandBuiltTextCap];
        int32_t leafLength = 0;
        if (!demandBuiltRename(StrSpan(elementText.data(), static_cast<int32_t>(elementText.size())),
                parameters, headArguments, parameterN, false, leaf, kDemandBuiltTextCap, leafLength))
            return false;
        if (triggerN == kDemandBuiltTriggerCap || triggerLength + leafLength >= kDemandBuiltTriggerTextCap)
            return false;
        std::memcpy(out.triggers + triggerLength, leaf, static_cast<std::size_t>(leafLength));
        out.triggerSlices[triggerN] = DemandBuiltSlice{ triggerLength, leafLength };
        out.triggerKinds[triggerN++] = DemandBuiltTrigger::CaseDemand;
        triggerLength += leafLength;
    }
    const auto sliceOf = [&](StrSpan part) {
        return DemandBuiltSlice{ static_cast<int32_t>(part.ptr - rule.ptr), part.len };
    };
    out.kind = DemandBuiltKind::OrHead;
    std::memcpy(out.text, rule.ptr, static_cast<std::size_t>(rule.len));
    out.textLength = rule.len;
    std::memcpy(out.carrier, carrier.ptr, static_cast<std::size_t>(carrier.len));
    out.carrierLength = carrier.len;
    out.premiseCount = premiseN;
    for (int32_t p = 0; p < premiseN; ++p) out.premises[p] = sliceOf(premises[p]);
    out.boundCount = boundN;
    out.anchorValuesLength = 0;
    for (int32_t b = 0; b < boundN; ++b) {
        out.bound[b] = sliceOf(bound[b]);
        out.fixedValue[b] = DemandBuiltSlice{ out.anchorValuesLength, 0 };
        if (!isSlot[b]) continue;
        if (out.anchorValuesLength + slotValue[b].len >= kDemandBuiltTextCap) return false;
        std::memcpy(out.anchorValues + out.anchorValuesLength, slotValue[b].ptr,
            static_cast<std::size_t>(slotValue[b].len));
        out.fixedValue[b].length = slotValue[b].len;
        out.anchorValuesLength += slotValue[b].len;
    }
    out.head = sliceOf(head);
    out.witnessLength = 0;
    out.witnessCount = 0;
    out.triggersLength = triggerLength;
    out.triggerCount = triggerN;
    return true;
}

/// @brief Decide whether an installed rule is an equality introduction and
///        parse it.
///
/// @details
/// D-815. The rule is a full-bind
/// implication chain whose premises, one or more, are all positive
/// equalities `(=[x,y])` and whose head is a positive compiled OR. It
/// introduces that OR: its premises, in chain order, are the conjuncts of one
/// flattened disjunct of the head, the shape `forEachOrIntroductionRule`
/// writes (I-264). Each OR level of the head is renamed onto its instance's
/// arguments, an element that is itself an OR contributing its own disjuncts
/// (I-166); a positive `and` disjunct unfolds into its ordered conjuncts,
/// recursively, and a single equality disjunct is the one premise. Every
/// bound variable occurs among the head's arguments. The decision reads the
/// rule's structure only, never a carrier text or an anchor: an equality
/// introduction is a rule of the block's own definitions, spelled with the
/// block's fixed names.
///
/// On true, @p out holds a copy of the rule and its carrier, the premise,
/// bound-variable and head slices (no anchor slot) and two trigger
/// templates, the head (`Goal`) and its negation (`Negation`). The eager
/// firing's disintegration flags stay false here;
/// `RejectedSourceReplay::deferDemandBuiltRule` sets them.
///
/// @param rule        The installed rule's text.
/// @param carrier     The statement whose expansion produced it.
/// @param definitions The compiled definitions.
/// @param out         Receives the parsed rule on true.
/// @return True when the rule is an equality introduction.
/// @invariant Pure; mints and allocates nothing. The rule and its carrier fit
///            the record (asserted); nested OR and conjunction definitions
///            are acyclic (asserted).
/// @see analyzeDemandBuiltRule, forEachOrIntroductionRule,
///      HashRuleClassifier::isOrIntroInstall.
inline bool analyzeEqualityIntroductionRule(StrSpan rule, StrSpan carrier,
    const CompiledDefinitionRegistry& definitions, DemandBuiltRule& out) {
    if (rule.len < 4 || std::memcmp(rule.ptr, "(>[", 3) != 0) return false;
    StrSpan premises[kDemandBuiltPremiseCap];
    StrSpan bound[kDemandBuiltBoundCap];
    int32_t premiseN = 0;
    int32_t boundN = 0;
    bool fits = true;
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [&](StrSpan key, const StrSpan* variables, int32_t variableN) {
        if (!fits || premiseN == kDemandBuiltPremiseCap || boundN + variableN > kDemandBuiltBoundCap) {
            fits = false;
            return;
        }
        premises[premiseN++] = key;
        for (int32_t v = 0; v < variableN; ++v) bound[boundN++] = variables[v];
    });
    if (!fits || premiseN == 0) return false;
    for (int32_t p = 0; p < premiseN; ++p)
        if (premises[p].len < 5 || std::memcmp(premises[p].ptr, "(=[", 3) != 0) return false;
    if (head.len < 3 || head.ptr[0] != '(') return false;
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionSpan(head));
    if (entity == nullptr || entity->category != "or") return false;
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    const int32_t headArgumentN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
    for (int32_t b = 0; b < boundN; ++b) {
        bool named = false;
        for (int32_t j = 0; j < headArgumentN && !named; ++j) named = equalSpans(headArguments[j], bound[b]);
        if (!named) return false;
    }

    // Whether the premises are the ordered conjuncts of one disjunct.
    const auto matchesDisjunct = [&](StrSpan disjunct) {
        int32_t next = 0;
        bool equal = true;
        const auto unfold = [&](StrSpan text, int32_t depth, const auto& self) -> void {
            assert(depth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "analyzeEqualityIntroductionRule: conjunction definitions are acyclic");
            const LogicalEntity* conjunction = text.ptr[0] == '('
                ? definitions.compiledEntity(extractExpressionSpan(text)) : nullptr;
            if (conjunction == nullptr || conjunction->category != "and") {
                equal = next < premiseN && equalSpans(premises[next], text);
                ++next;
                return;
            }
            StrSpan parameters[ExecutionParameters::MAX_ARITY];
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const StrSpan signature(conjunction->signature.data(),
                static_cast<int32_t>(conjunction->signature.size()));
            const int32_t parameterN = getArgsSpans(signature, parameters, ExecutionParameters::MAX_ARITY);
            const int32_t argumentN = getArgsSpans(text, arguments, ExecutionParameters::MAX_ARITY);
            assert(argumentN == parameterN
                && "analyzeEqualityIntroductionRule: a conjunction instance differs from its definition's arity");
            (void)argumentN;
            for (const std::string& elementText : conjunction->elements) {
                char conjunct[kDemandBuiltTextCap];
                int32_t conjunctLength = 0;
                equal = demandBuiltRename(StrSpan(elementText.data(), static_cast<int32_t>(elementText.size())),
                    parameters, arguments, parameterN, false, conjunct, kDemandBuiltTextCap, conjunctLength);
                if (equal) self(StrSpan(conjunct, conjunctLength), depth + 1, self);
                if (!equal) return;
            }
        };
        unfold(disjunct, 0, unfold);
        return equal && next == premiseN;
    };
    // The head's OR levels, renamed onto their instances' arguments.
    bool introduces = false;
    const auto walk = [&](const LogicalEntity& node, StrSpan instance, int32_t depth, const auto& self) -> void {
        assert(depth < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "analyzeEqualityIntroductionRule: OR definitions are acyclic");
        StrSpan parameters[ExecutionParameters::MAX_ARITY];
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const StrSpan signature(node.signature.data(), static_cast<int32_t>(node.signature.size()));
        const int32_t parameterN = getArgsSpans(signature, parameters, ExecutionParameters::MAX_ARITY);
        const int32_t argumentN = getArgsSpans(instance, arguments, ExecutionParameters::MAX_ARITY);
        assert(argumentN == parameterN
            && "analyzeEqualityIntroductionRule: an OR instance differs from its definition's arity");
        (void)argumentN;
        for (const std::string& elementText : node.elements) {
            if (introduces) return;
            char leaf[kDemandBuiltTextCap];
            int32_t leafLength = 0;
            if (!demandBuiltRename(StrSpan(elementText.data(), static_cast<int32_t>(elementText.size())),
                    parameters, arguments, parameterN, false, leaf, kDemandBuiltTextCap, leafLength)) continue;
            const StrSpan leafSpan(leaf, leafLength);
            const LogicalEntity* child = leafSpan.ptr[0] == '('
                ? definitions.compiledEntity(extractExpressionSpan(leafSpan)) : nullptr;
            if (child != nullptr && child->category == "or") self(*child, leafSpan, depth + 1, self);
            else introduces = matchesDisjunct(leafSpan);
        }
    };
    walk(*entity, head, 0, walk);
    if (!introduces) return false;

    assert(rule.len < kDemandBuiltTextCap && carrier.len < kDemandBuiltTextCap
        && 2 * head.len + 1 < kDemandBuiltTriggerTextCap
        && "analyzeEqualityIntroductionRule: rule, carrier or templates exceed their capacity");
    const auto sliceOf = [&](StrSpan part) {
        return DemandBuiltSlice{ static_cast<int32_t>(part.ptr - rule.ptr), part.len };
    };
    out.kind = DemandBuiltKind::EqualityIntroduction;
    std::memcpy(out.text, rule.ptr, static_cast<std::size_t>(rule.len));
    out.textLength = rule.len;
    std::memcpy(out.carrier, carrier.ptr, static_cast<std::size_t>(carrier.len));
    out.carrierLength = carrier.len;
    out.premiseCount = premiseN;
    for (int32_t p = 0; p < premiseN; ++p) out.premises[p] = sliceOf(premises[p]);
    out.boundCount = boundN;
    for (int32_t b = 0; b < boundN; ++b) {
        out.bound[b] = sliceOf(bound[b]);
        out.fixedValue[b] = DemandBuiltSlice{ 0, 0 };
    }
    out.anchorValuesLength = 0;
    out.head = sliceOf(head);
    out.witnessLength = 0;
    out.witnessCount = 0;
    std::memcpy(out.triggers, head.ptr, static_cast<std::size_t>(head.len));
    out.triggers[head.len] = '!';
    std::memcpy(out.triggers + head.len + 1, head.ptr, static_cast<std::size_t>(head.len));
    out.triggerSlices[0] = DemandBuiltSlice{ 0, head.len };
    out.triggerKinds[0] = DemandBuiltTrigger::Goal;
    out.triggerSlices[1] = DemandBuiltSlice{ head.len, head.len + 1 };
    out.triggerKinds[1] = DemandBuiltTrigger::Negation;
    out.triggersLength = 2 * head.len + 1;
    out.triggerCount = 2;
    out.firingDisintegrates = false;
    out.firingAllowsOrDisintegration = false;
    return true;
}

inline bool analyzeDemandBuiltRule(StrSpan rule, StrSpan carrier,
    const CompiledDefinitionRegistry& definitions, StrSpan anchorName, const StrSpan* anchorArgs,
    int32_t anchorN, DemandBuiltRule& out) {
    // An equality introduction is decided without the anchor.
    if (analyzeEqualityIntroductionRule(rule, carrier, definitions, out)) return true;
    if (anchorN == 0 || rule.len < 4 || std::memcmp(rule.ptr, "(>[", 3) != 0) return false;
    const auto isAnchor = [&](StrSpan argument) {
        if (argument.len < 3 || argument.ptr[0] != 'u' || argument.ptr[1] != '_') return false;
        const StrSpan bare = demandBuiltArgumentCore(argument);
        for (int32_t i = 0; i < anchorN; ++i)
            if (equalSpans(anchorArgs[i], bare)) return true;
        return false;
    };
    StrSpan premises[kDemandBuiltPremiseCap];
    StrSpan bound[kDemandBuiltBoundCap];
    int32_t premiseN = 0;
    int32_t boundN = 0;
    bool fits = true;
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [&](StrSpan key, const StrSpan* variables, int32_t variableN) {
        if (!fits || premiseN == kDemandBuiltPremiseCap || boundN + variableN > kDemandBuiltBoundCap) {
            fits = false;
            return;
        }
        premises[premiseN++] = key;
        for (int32_t v = 0; v < variableN; ++v) bound[boundN++] = variables[v];
    });
    if (!fits) return false;
    const auto boundIndex = [&](StrSpan token) -> int32_t {
        for (int32_t b = 0; b < boundN; ++b)
            if (equalSpans(bound[b], token)) return b;
        return -1;
    };

    // The anchor premise: at most one, the anchor predicate over distinct
    // bound variables, each fixed to the anchor argument at its position.
    int32_t anchorPremise = -1;
    bool isSlot[kDemandBuiltBoundCap] = {};
    StrSpan slotValue[kDemandBuiltBoundCap];
    for (int32_t p = 0; p < premiseN; ++p) {
        if (premises[p].len < 3 || premises[p].ptr[0] != '('
            || !equalSpans(extractExpressionSpan(premises[p]), anchorName)) continue;
        if (anchorPremise >= 0) return false;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        if (getArgsSpans(premises[p], arguments, ExecutionParameters::MAX_ARITY) != anchorN) return false;
        for (int32_t i = 0; i < anchorN; ++i) {
            const int32_t b = boundIndex(arguments[i]);
            if (b < 0 || isSlot[b]) return false;
            isSlot[b] = true;
            slotValue[b] = anchorArgs[i];
        }
        anchorPremise = p;
    }

    // An anchor argument or an anchor slot.
    const auto anchorOrSlot = [&](StrSpan argument) {
        const int32_t b = boundIndex(argument);
        return b >= 0 ? isSlot[b] : isAnchor(argument);
    };
    // The constrained variables, in premise order: each bound variable that
    // is no slot is typed, (in[v,S]) with S an anchor argument or a slot, or
    // bounded by one relation premise; never both, never twice.
    StrSpan typed[kDemandBuiltPremiseCap];
    int32_t typedN = 0;
    StrSpan constrained[kDemandBuiltPremiseCap];
    int32_t constrainedN = 0;
    int32_t boundedN = 0;
    const auto alreadyConstrained = [&](StrSpan variable) {
        for (int32_t q = 0; q < constrainedN; ++q)
            if (equalSpans(constrained[q], variable)) return true;
        return false;
    };
    for (int32_t p = 0; p < premiseN; ++p) {
        if (p == anchorPremise) continue;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        if (premises[p].len >= 5 && std::memcmp(premises[p].ptr, "(in[", 4) == 0) {
            if (getArgsSpans(premises[p], arguments, ExecutionParameters::MAX_ARITY) != 2) return false;
            const int32_t b = boundIndex(arguments[0]);
            if (b < 0 || isSlot[b] || alreadyConstrained(arguments[0]) || !anchorOrSlot(arguments[1]))
                return false;
            typed[typedN++] = arguments[0];
            constrained[constrainedN++] = arguments[0];
            continue;
        }
        // A relation bound: a positive premise of a configured relation (two
        // inputs, no output, not symmetric) holding one bound variable, at an
        // input index, and an anchor argument or a slot everywhere else.
        if (premises[p].len < 3 || premises[p].ptr[0] != '(') return false;
        const ce::CoreExpressionConfig* relation = definitions.coreConfig(extractExpressionSpan(premises[p]));
        if (relation == nullptr || relation->inputIndices.size() != 2 || !relation->outputIndices.empty()
            || relation->symmetric) return false;
        const int32_t argumentN = getArgsSpans(premises[p], arguments, ExecutionParameters::MAX_ARITY);
        int32_t free = -1;
        for (int32_t j = 0; j < argumentN; ++j) {
            if (anchorOrSlot(arguments[j])) continue;
            if (boundIndex(arguments[j]) < 0 || free >= 0) return false;
            free = j;
        }
        if (free < 0 || alreadyConstrained(arguments[free])) return false;
        bool atInput = false;
        for (const int index : relation->inputIndices) atInput = atInput || index == free;
        if (!atInput) return false;
        constrained[constrainedN++] = arguments[free];
        ++boundedN;
    }
    int32_t slotN = 0;
    for (int32_t b = 0; b < boundN; ++b) slotN += isSlot[b] ? 1 : 0;
    if (constrainedN < 1 || slotN + constrainedN != boundN) return false;

    // Head: a positive existence or OR of the definitions.
    if (head.len < 3 || head.ptr[0] != '(') return false;
    const LogicalEntity* entity = definitions.compiledEntity(extractExpressionSpan(head));
    if (entity == nullptr) return false;
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    const StrSpan signature(entity->signature.data(), static_cast<int32_t>(entity->signature.size()));
    const int32_t parameterN = getArgsSpans(signature, parameters, ExecutionParameters::MAX_ARITY);
    if (getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY) != parameterN) return false;
    const auto sliceOf = [&](StrSpan part) {
        return DemandBuiltSlice{ static_cast<int32_t>(part.ptr - rule.ptr), part.len };
    };
    // The parts every head shape copies: rule, carrier, premises, bound
    // variables with the slots' anchor values, head.
    const auto copyCommon = [&](DemandBuiltKind kind) {
        assert(rule.len < kDemandBuiltTextCap && carrier.len < kDemandBuiltTextCap
            && "analyzeDemandBuiltRule: rule or carrier exceeds its capacity");
        out.kind = kind;
        std::memcpy(out.text, rule.ptr, static_cast<std::size_t>(rule.len));
        out.textLength = rule.len;
        std::memcpy(out.carrier, carrier.ptr, static_cast<std::size_t>(carrier.len));
        out.carrierLength = carrier.len;
        out.premiseCount = premiseN;
        for (int32_t p = 0; p < premiseN; ++p) out.premises[p] = sliceOf(premises[p]);
        out.boundCount = boundN;
        out.anchorValuesLength = 0;
        for (int32_t b = 0; b < boundN; ++b) {
            out.bound[b] = sliceOf(bound[b]);
            out.fixedValue[b] = DemandBuiltSlice{ out.anchorValuesLength, 0 };
            if (!isSlot[b]) continue;
            assert(out.anchorValuesLength + slotValue[b].len < kDemandBuiltTextCap
                && "analyzeDemandBuiltRule: anchor values exceed their capacity");
            std::memcpy(out.anchorValues + out.anchorValuesLength, slotValue[b].ptr,
                static_cast<std::size_t>(slotValue[b].len));
            out.fixedValue[b].length = slotValue[b].len;
            out.anchorValuesLength += slotValue[b].len;
        }
        out.head = sliceOf(head);
        out.witnessLength = 0;
        out.witnessCount = 0;
        out.triggersLength = 0;
        out.triggerCount = 0;
    };

    if (entity->category == "or") {
        // Relation bounds serve the operator totality only; an OR head needs
        // two typed variables (D-597).
        if (boundedN > 0 || constrainedN < 2) return false;
        // Every head argument is a typed variable, a slot or an anchor
        // argument, and every typed variable occurs.
        for (int32_t j = 0; j < parameterN; ++j)
            if (boundIndex(headArguments[j]) < 0 && !isAnchor(headArguments[j])) return false;
        for (int32_t q = 0; q < typedN; ++q) {
            bool occurs = false;
            for (int32_t j = 0; j < parameterN; ++j) occurs = occurs || equalSpans(headArguments[j], typed[q]);
            if (!occurs) return false;
        }
        const auto namesEveryTyped = [&](StrSpan text) {
            const StrSpan body = text.len > 0 && text.ptr[0] == '!' ? StrSpan(text.ptr + 1, text.len - 1) : text;
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(body, arguments, ExecutionParameters::MAX_ARITY);
            for (int32_t q = 0; q < typedN; ++q) {
                bool named = false;
                for (int32_t j = 0; j < argumentN; ++j) named = named || equalSpans(arguments[j], typed[q]);
                if (!named) return false;
            }
            return true;
        };
        char templates[kDemandBuiltTriggerTextCap];
        int32_t templatesLength = 0;
        DemandBuiltSlice slices[kDemandBuiltTriggerCap];
        DemandBuiltTrigger kinds[kDemandBuiltTriggerCap];
        int32_t templateN = 0;
        const auto addTemplate = [&](StrSpan text, DemandBuiltTrigger kind) {
            for (int32_t t = 0; t < templateN; ++t)
                if (kinds[t] == kind
                    && equalSpans(StrSpan(templates + slices[t].offset, slices[t].length), text)) return;
            assert(templateN < kDemandBuiltTriggerCap && templatesLength + text.len < kDemandBuiltTriggerTextCap
                && "analyzeDemandBuiltRule: trigger templates exceed their capacity");
            std::memcpy(templates + templatesLength, text.ptr, static_cast<std::size_t>(text.len));
            slices[templateN] = DemandBuiltSlice{ templatesLength, text.len };
            kinds[templateN++] = kind;
            templatesLength += text.len;
        };
        for (const std::string& elementText : entity->elements) {
            const StrSpan element(elementText.data(), static_cast<int32_t>(elementText.size()));
            const bool negatedLeaf = element.len > 0 && element.ptr[0] == '!';
            const StrSpan leafBody = negatedLeaf ? StrSpan(element.ptr + 1, element.len - 1) : element;
            if (leafBody.len < 3 || leafBody.ptr[0] != '(') return false;
            const LogicalEntity* leafEntity = definitions.compiledEntity(extractExpressionSpan(leafBody));
            if (leafEntity != nullptr && leafEntity->category == "or") return false;
            char leaf[kDemandBuiltTextCap];
            int32_t leafLength = 0;
            if (!demandBuiltRename(element, parameters, headArguments, parameterN, false,
                                   leaf, kDemandBuiltTextCap, leafLength)
                || !namesEveryTyped(StrSpan(leaf, leafLength))) return false;
            char complement[kDemandBuiltTextCap];
            int32_t complementLength = 0;
            const bool renamed = demandBuiltRename(StrSpan(leaf, leafLength), headArguments, headArguments,
                parameterN, true, complement, kDemandBuiltTextCap, complementLength);
            assert(renamed && "analyzeDemandBuiltRule: a disjunct renames onto its own arguments");
            addTemplate(StrSpan(complement, complementLength), DemandBuiltTrigger::Refutation);
            addTemplate(StrSpan(leaf, leafLength), DemandBuiltTrigger::CaseDemand);
            if (negatedLeaf || leafEntity == nullptr || leafEntity->category != "and") continue;
            // The refutation compacts of an and disjunct refute it through
            // each conjunct's complement.
            if (!leafEntity->conjunctionRefutationsPrepared) return false;
            StrSpan andParameters[ExecutionParameters::MAX_ARITY];
            StrSpan leafArguments[ExecutionParameters::MAX_ARITY];
            const StrSpan andSignature(leafEntity->signature.data(),
                static_cast<int32_t>(leafEntity->signature.size()));
            const int32_t andN = getArgsSpans(andSignature, andParameters, ExecutionParameters::MAX_ARITY);
            if (getArgsSpans(StrSpan(leaf, leafLength), leafArguments, ExecutionParameters::MAX_ARITY) != andN)
                return false;
            for (const auto& row : leafEntity->conjunctionRefutations) {
                const StrSpan conjunct(row.first.data(), static_cast<int32_t>(row.first.size()));
                char refuter[kDemandBuiltTextCap];
                int32_t refuterLength = 0;
                if (!demandBuiltRename(conjunct, andParameters, leafArguments, andN, true,
                                       refuter, kDemandBuiltTextCap, refuterLength)
                    || !namesEveryTyped(StrSpan(refuter, refuterLength))) return false;
                addTemplate(StrSpan(refuter, refuterLength), DemandBuiltTrigger::Refutation);
            }
        }
        addTemplate(head, DemandBuiltTrigger::Goal);
        copyCommon(DemandBuiltKind::OrHead);
        std::memcpy(out.triggers, templates, static_cast<std::size_t>(templatesLength));
        out.triggersLength = templatesLength;
        out.triggerCount = templateN;
        for (int32_t t = 0; t < templateN; ++t) {
            out.triggerSlices[t] = slices[t];
            out.triggerKinds[t] = kinds[t];
        }
        return true;
    }

    // An existence head: the operator totality or the defined-witness
    // existence; the anchor slots of an anchor premise stand for their
    // anchor arguments.
    if (entity->category != "existence") return false;
    // A definition token: a parameter maps to the head's argument at its
    // position; any other token is the definition's local witness.
    const auto mapped = [&](StrSpan token, bool& local) -> StrSpan {
        for (int32_t i = 0; i < parameterN; ++i)
            if (equalSpans(parameters[i], token)) {
                local = false;
                return headArguments[i];
            }
        local = true;
        return token;
    };

    const int32_t elementN = static_cast<int32_t>(entity->elements.size());

    // Operator totality, two or more constrained variables: one operator
    // application holding the witness at an output and the constrained
    // variables at its inputs, plus at most one typing of the witness.
    const auto operatorTotality = [&]() -> bool {
        StrSpan witnessName;
        int32_t operatorElement = -1;
        int32_t typingElements = 0;
        for (int32_t e = 0; e < elementN; ++e) {
            const std::string& elementText = entity->elements[static_cast<std::size_t>(e)];
            const StrSpan element(elementText.data(), static_cast<int32_t>(elementText.size()));
            if (element.len < 3 || element.ptr[0] != '(') return false;
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(element, arguments, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argumentN; ++a) {
                bool local = false;
                mapped(arguments[a], local);
                if (!local) continue;
                if (witnessName.len == 0) witnessName = arguments[a];
                else if (!equalSpans(witnessName, arguments[a])) return false;
            }
            const StrSpan core = extractExpressionSpan(element);
            bool local = false;
            if (equalSpans(core, StrSpan("in", 2)) && argumentN == 2
                && witnessName.len > 0 && equalSpans(arguments[0], witnessName)) {
                const StrSpan set = mapped(arguments[1], local);
                if (local || !anchorOrSlot(set) || ++typingElements > 1) return false;
                continue;
            }
            if (definitions.operatorNames().find(std::string_view(core.ptr, static_cast<std::size_t>(core.len)))
                    == definitions.operatorNames().end()
                || definitions.coreConfig(core) == nullptr || operatorElement >= 0)
                return false;
            operatorElement = e;
        }
        if (operatorElement < 0 || witnessName.len == 0) return false;

        // The operator application: witness at an output, the constrained
        // variables at the inputs, anchor arguments or slots everywhere else.
        const std::string& operatorText = entity->elements[static_cast<std::size_t>(operatorElement)];
        const StrSpan operation(operatorText.data(), static_cast<int32_t>(operatorText.size()));
        const StrSpan operatorCore = extractExpressionSpan(operation);
        const ce::CoreExpressionConfig* config = definitions.coreConfig(operatorCore);
        StrSpan operands[ExecutionParameters::MAX_ARITY];
        const int32_t operandN = getArgsSpans(operation, operands, ExecutionParameters::MAX_ARITY);
        if (static_cast<int32_t>(config->inputIndices.size()) != constrainedN) return false;
        bool used[kDemandBuiltPremiseCap] = {};
        bool witnessAtOutput = false;
        char witness[kDemandBuiltTextCap];
        int32_t witnessLength = 0;
        const auto append = [&](StrSpan piece) {
            assert(witnessLength + piece.len < kDemandBuiltTextCap
                && "analyzeDemandBuiltRule: witness template exceeds its capacity");
            std::memcpy(witness + witnessLength, piece.ptr, static_cast<std::size_t>(piece.len));
            witnessLength += piece.len;
        };
        append(StrSpan("(", 1));
        append(operatorCore);
        append(StrSpan("[", 1));
        for (int32_t j = 0; j < operandN; ++j) {
            bool local = false;
            const StrSpan value = mapped(operands[j], local);
            const auto inList = [&](const std::vector<int>& indices) {
                for (const int index : indices) if (index == j) return true;
                return false;
            };
            if (j > 0) append(StrSpan(",", 1));
            if (inList(config->outputIndices)) {
                if (!local) return false;
                witnessAtOutput = true;
                append(StrSpan("marker", 6));
            } else if (inList(config->inputIndices)) {
                if (local) return false;
                int32_t b = -1;
                for (int32_t q = 0; q < constrainedN; ++q) if (equalSpans(constrained[q], value)) b = q;
                if (b < 0 || used[b]) return false;
                used[b] = true;
                append(value);
            } else {
                if (local || !anchorOrSlot(value)) return false;
                append(value);
            }
        }
        append(StrSpan("])", 2));
        if (!witnessAtOutput) return false;

        copyCommon(DemandBuiltKind::OperatorWitness);
        std::memcpy(out.witness, witness, static_cast<std::size_t>(witnessLength));
        out.witnessLength = witnessLength;
        out.witnessCount = 1;
        out.witnessSlices[0] = DemandBuiltSlice{ 0, witnessLength };
        // Without anchor slots the operator totality lists its bound variables
        // in premise order; with them, the binder order keeps each slot's value.
        if (slotN == 0)
            for (int32_t q = 0; q < constrainedN; ++q) out.bound[q] = sliceOf(constrained[q]);
        return true;
    };
    if (constrainedN >= 2 && operatorTotality()) return true;

    // Defined-witness existence (D-660): typed
    // variables only; head arguments are typed variables, slots and anchor
    // arguments; one local witness; every element a positive flat statement;
    // no element holds the witness at an output index of its configured core;
    // every element holding the witness names every typed variable and is a
    // witness template.
    if (boundedN > 0) return false;
    for (int32_t j = 0; j < parameterN; ++j)
        if (boundIndex(headArguments[j]) < 0 && !isAnchor(headArguments[j])) return false;
    StrSpan witnessName;
    for (int32_t e = 0; e < elementN; ++e) {
        const std::string& elementText = entity->elements[static_cast<std::size_t>(e)];
        const StrSpan element(elementText.data(), static_cast<int32_t>(elementText.size()));
        if (element.len < 3 || element.ptr[0] != '(') return false;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(element, arguments, ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < argumentN; ++a) {
            bool local = false;
            mapped(arguments[a], local);
            if (!local) continue;
            if (witnessName.len == 0) witnessName = arguments[a];
            else if (!equalSpans(witnessName, arguments[a])) return false;
        }
    }
    if (witnessName.len == 0) return false;
    // Renaming: the definition's parameters to the head's arguments, the
    // witness to `marker`.
    StrSpan from[ExecutionParameters::MAX_ARITY + 1];
    StrSpan to[ExecutionParameters::MAX_ARITY + 1];
    for (int32_t i = 0; i < parameterN; ++i) {
        from[i] = parameters[i];
        to[i] = headArguments[i];
    }
    from[parameterN] = witnessName;
    to[parameterN] = StrSpan("marker", 6);
    const auto namesEveryTyped = [&](StrSpan text) {
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(text, arguments, ExecutionParameters::MAX_ARITY);
        for (int32_t q = 0; q < typedN; ++q) {
            bool named = false;
            for (int32_t j = 0; j < argumentN; ++j) named = named || equalSpans(arguments[j], typed[q]);
            if (!named) return false;
        }
        return true;
    };
    char templates[kDemandBuiltTextCap];
    int32_t templatesLength = 0;
    DemandBuiltSlice slices[kDemandBuiltWitnessCap];
    int32_t templateN = 0;
    for (int32_t e = 0; e < elementN; ++e) {
        const std::string& elementText = entity->elements[static_cast<std::size_t>(e)];
        const StrSpan element(elementText.data(), static_cast<int32_t>(elementText.size()));
        char rendered[kDemandBuiltTextCap];
        int32_t renderedLength = 0;
        if (!demandBuiltRename(element, from, to, parameterN + 1, false, rendered, kDemandBuiltTextCap,
                               renderedLength)) return false;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(element, arguments, ExecutionParameters::MAX_ARITY);
        const ce::CoreExpressionConfig* config = definitions.coreConfig(extractExpressionSpan(element));
        bool holdsWitness = false;
        for (int32_t a = 0; a < argumentN; ++a) {
            if (!equalSpans(arguments[a], witnessName)) continue;
            holdsWitness = true;
            if (config != nullptr)
                for (const int index : config->outputIndices)
                    if (index == a) return false;
        }
        if (!holdsWitness) continue;
        if (!namesEveryTyped(StrSpan(rendered, renderedLength))) return false;
        assert(templateN < kDemandBuiltWitnessCap && templatesLength + renderedLength < kDemandBuiltTextCap
            && "analyzeDemandBuiltRule: witness templates exceed their capacity");
        std::memcpy(templates + templatesLength, rendered, static_cast<std::size_t>(renderedLength));
        slices[templateN++] = DemandBuiltSlice{ templatesLength, renderedLength };
        templatesLength += renderedLength;
    }
    assert(templateN > 0 && "analyzeDemandBuiltRule: an element holds the witness");
    copyCommon(DemandBuiltKind::DefinedWitness);
    std::memcpy(out.witness, templates, static_cast<std::size_t>(templatesLength));
    out.witnessLength = templatesLength;
    out.witnessCount = templateN;
    for (int32_t t = 0; t < templateN; ++t) out.witnessSlices[t] = slices[t];
    return true;
}

/// @brief Match a demand key against a demand-built rule's witness templates.
///
/// @details
/// The key `(op[...])` matches a template when it is the same positive
/// application with the same arity, carries `marker` exactly where the
/// template does, holds each anchor slot's anchor value and each anchor
/// argument (by bare name) where the template has them, and gives every
/// constrained variable one concrete value (the same at every occurrence, not
/// a `u_` template argument). The templates are tried in order and the first
/// match answers. @p values receives the value of every bound variable: the
/// slots their anchor values, the constrained variables the matched
/// arguments. An operator totality has one witness template, a
/// defined-witness existence one per element that holds the witness, an OR
/// head and an equality introduction none.
///
/// @param rule   The demand-built rule.
/// @param key    The demand key in bare marker form.
/// @param values Receives `rule.boundCount` spans aliasing @p key or the
///               rule.
/// @return True on a match.
/// @invariant Pure; mints and allocates nothing.
/// @see analyzeDemandBuiltRule, instantiateDemandBuiltPart.
inline bool matchDemandBuiltWitness(const DemandBuiltRule& rule, StrSpan key, StrSpan* values) {
    if (rule.kind == DemandBuiltKind::OrHead || rule.kind == DemandBuiltKind::EqualityIntroduction) return false;
    if (key.len < 3 || key.ptr[0] != '(') return false;
    StrSpan keyArguments[ExecutionParameters::MAX_ARITY];
    const int32_t keyN = getArgsSpans(key, keyArguments, ExecutionParameters::MAX_ARITY);
    const StrSpan marker("marker", 6);
    const auto matchTemplate = [&](StrSpan witness) {
        if (!equalSpans(extractExpressionSpan(key), extractExpressionSpan(witness))) return false;
        StrSpan templateArguments[ExecutionParameters::MAX_ARITY];
        const int32_t n = getArgsSpans(witness, templateArguments, ExecutionParameters::MAX_ARITY);
        if (keyN != n) return false;
        bool found[kDemandBuiltBoundCap] = {};
        for (int32_t b = 0; b < rule.boundCount; ++b)
            if (rule.fixedValue[b].length > 0) {
                values[b] = rule.fixedSpan(b);
                found[b] = true;
            }
        for (int32_t j = 0; j < n; ++j) {
            const bool templateMarker = equalSpans(templateArguments[j], marker);
            if (templateMarker != equalSpans(keyArguments[j], marker)) return false;
            if (templateMarker) continue;
            int32_t b = -1;
            for (int32_t q = 0; q < rule.boundCount; ++q)
                if (equalSpans(rule.sliceSpan(rule.bound[q]), templateArguments[j])) b = q;
            if (b < 0) {
                if (!equalSpans(demandBuiltArgumentCore(templateArguments[j]),
                                demandBuiltArgumentCore(keyArguments[j]))) return false;
                continue;
            }
            if (rule.fixedValue[b].length > 0) {
                if (!equalSpans(rule.fixedSpan(b), demandBuiltArgumentCore(keyArguments[j]))) return false;
                continue;
            }
            if (keyArguments[j].len >= 2 && keyArguments[j].ptr[0] == 'u' && keyArguments[j].ptr[1] == '_')
                return false;
            if (found[b] && !equalSpans(values[b], keyArguments[j])) return false;
            values[b] = keyArguments[j];
            found[b] = true;
        }
        for (int32_t q = 0; q < rule.boundCount; ++q)
            assert(found[q] && "matchDemandBuiltWitness: the template binds every constrained variable");
        return true;
    };
    for (int32_t t = 0; t < rule.witnessCount; ++t)
        if (matchTemplate(rule.witnessSpan(t))) return true;
    return false;
}

inline bool matchDemandBuiltTemplatePartial(const DemandBuiltRule& rule, int32_t trigger, StrSpan statement,
    StrSpan* values, bool* found);

/// @brief Match a statement against one trigger template of an OR-headed
///        demand-built rule.
///
/// @details
/// The statement matches when it has the template's polarity, core and
/// arity, holds each slot's anchor value and each anchor argument (by bare
/// name) where the template has them, and gives every typed variable one
/// concrete value (the same at every occurrence, not a `u_` template
/// argument). @p values receives the value of every bound variable: the
/// slots their anchor values, the typed variables the matched arguments.
///
/// @param rule      The OR-headed demand-built rule.
/// @param trigger   Position of the template below `rule.triggerCount`.
/// @param statement The statement text (a fact, a demand key or a goal).
/// @param values    Receives `rule.boundCount` spans aliasing @p statement
///                  or the rule.
/// @return True on a match.
/// @invariant Pure; mints and allocates nothing.
/// @see analyzeDemandBuiltRule, instantiateDemandBuiltPart.
inline bool matchDemandBuiltTemplate(const DemandBuiltRule& rule, int32_t trigger, StrSpan statement,
    StrSpan* values) {
    bool found[kDemandBuiltBoundCap] = {};
    if (!matchDemandBuiltTemplatePartial(rule, trigger, statement, values, found)) return false;
    for (int32_t q = 0; q < rule.boundCount; ++q)
        assert(found[q] && "matchDemandBuiltTemplate: the template names every typed variable");
    return true;
}

/// @brief Match a statement against one trigger template of an OR-headed
///        rule, binding the variables the template names.
///
/// @details
/// The match of `matchDemandBuiltTemplate` without its demand that every
/// variable be named: @p found marks the bound variables that received a
/// value (the slots and the variables the template holds). A gated OR rule
/// (D-729) has
/// variables only its premises hold; its case builds find their values
/// among the known statements.
///
/// @param rule      The OR-headed rule.
/// @param trigger   Position of the template below `rule.triggerCount`.
/// @param statement The statement text.
/// @param values    Receives the values of the found variables, spans
///                  aliasing @p statement or the rule.
/// @param found     Receives, per bound variable, whether it has a value.
/// @return True on a match.
/// @invariant Pure; mints and allocates nothing.
/// @see matchDemandBuiltTemplate, analyzeGatedOrRule.
inline bool matchDemandBuiltTemplatePartial(const DemandBuiltRule& rule, int32_t trigger, StrSpan statement,
    StrSpan* values, bool* found) {
    assert((rule.kind == DemandBuiltKind::OrHead || rule.kind == DemandBuiltKind::EqualityIntroduction)
        && trigger >= 0 && trigger < rule.triggerCount
        && "matchDemandBuiltTemplate: a trigger of an OR-headed rule");
    StrSpan templateText = rule.triggerSpan(trigger);
    const bool templateNegated = templateText.ptr[0] == '!';
    const bool statementNegated = statement.len > 0 && statement.ptr[0] == '!';
    if (templateNegated != statementNegated) return false;
    if (templateNegated) templateText = StrSpan(templateText.ptr + 1, templateText.len - 1);
    if (statementNegated) statement = StrSpan(statement.ptr + 1, statement.len - 1);
    if (statement.len < 3 || statement.ptr[0] != '(') return false;
    if (!equalSpans(extractExpressionSpan(statement), extractExpressionSpan(templateText))) return false;
    StrSpan statementArguments[ExecutionParameters::MAX_ARITY];
    StrSpan templateArguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(templateText, templateArguments, ExecutionParameters::MAX_ARITY);
    if (getArgsSpans(statement, statementArguments, ExecutionParameters::MAX_ARITY) != n) return false;
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        found[b] = rule.fixedValue[b].length > 0;
        if (found[b]) values[b] = rule.fixedSpan(b);
    }
    for (int32_t j = 0; j < n; ++j) {
        int32_t b = -1;
        for (int32_t q = 0; q < rule.boundCount; ++q)
            if (equalSpans(rule.sliceSpan(rule.bound[q]), templateArguments[j])) b = q;
        if (b < 0) {
            if (!equalSpans(demandBuiltArgumentCore(templateArguments[j]),
                            demandBuiltArgumentCore(statementArguments[j]))) return false;
            continue;
        }
        if (rule.fixedValue[b].length > 0) {
            if (!equalSpans(rule.fixedSpan(b), demandBuiltArgumentCore(statementArguments[j]))) return false;
            continue;
        }
        if (statementArguments[j].len >= 2 && statementArguments[j].ptr[0] == 'u'
            && statementArguments[j].ptr[1] == '_') return false;
        if (found[b] && !equalSpans(values[b], statementArguments[j])) return false;
        values[b] = statementArguments[j];
        found[b] = true;
    }
    return true;
}

/// @brief Instantiate one flat part of a demand-built rule.
///
/// @details
/// Writes @p part (a premise or the head) with every bound variable replaced
/// by its value and every other argument without its `u_`: the statement
/// text the rule's firing on those values would produce.
///
/// @param rule   The demand-built rule.
/// @param part   A slice of the rule (a premise or the head).
/// @param values Each bound variable's value, in bound-variable order.
/// @param out    Receives the text.
/// @param cap    Capacity of @p out (asserted).
/// @return The text's length.
/// @invariant Pure; mints and allocates nothing.
/// @see matchDemandBuiltWitness, matchDemandBuiltTemplate.
inline int32_t instantiateDemandBuiltPart(const DemandBuiltRule& rule, DemandBuiltSlice part,
    const StrSpan* values, char* out, int32_t cap) {
    const StrSpan text = rule.sliceSpan(part);
    const StrSpan core = extractExpressionSpan(text);
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(text, arguments, ExecutionParameters::MAX_ARITY);
    int32_t length = 0;
    const auto append = [&](StrSpan piece) {
        assert(length + piece.len < cap && "instantiateDemandBuiltPart: text exceeds its capacity");
        std::memcpy(out + length, piece.ptr, static_cast<std::size_t>(piece.len));
        length += piece.len;
    };
    append(StrSpan("(", 1));
    append(core);
    append(StrSpan("[", 1));
    for (int32_t j = 0; j < n; ++j) {
        if (j > 0) append(StrSpan(",", 1));
        int32_t b = -1;
        for (int32_t q = 0; q < rule.boundCount; ++q)
            if (equalSpans(rule.sliceSpan(rule.bound[q]), arguments[j])) b = q;
        append(b >= 0 ? values[b] : demandBuiltArgumentCore(arguments[j]));
    }
    append(StrSpan("])", 2));
    return length;
}

/// @brief Whether two flat statements share polarity, core and arity.
///
/// @details
/// The cheap shape test a statement passes before a template match binds
/// its arguments.
///
/// @param left  One flat statement, optionally negated.
/// @param right The other.
/// @return True when polarity, core and argument count are equal.
/// @invariant Pure; mints and allocates nothing.
/// @see demandBuiltHasTrigger.
inline bool demandBuiltSameShape(StrSpan left, StrSpan right) {
    const bool leftNegated = left.len > 0 && left.ptr[0] == '!';
    const bool rightNegated = right.len > 0 && right.ptr[0] == '!';
    if (leftNegated != rightNegated) return false;
    if (leftNegated) {
        left = StrSpan(left.ptr + 1, left.len - 1);
        right = StrSpan(right.ptr + 1, right.len - 1);
    }
    if (left.len < 3 || right.len < 3 || left.ptr[0] != '(' || right.ptr[0] != '(') return false;
    if (!equalSpans(extractExpressionSpan(left), extractExpressionSpan(right))) return false;
    StrSpan leftArguments[ExecutionParameters::MAX_ARITY];
    StrSpan rightArguments[ExecutionParameters::MAX_ARITY];
    return getArgsSpans(left, leftArguments, ExecutionParameters::MAX_ARITY)
        == getArgsSpans(right, rightArguments, ExecutionParameters::MAX_ARITY);
}

/// @brief Whether a statement has the shape of one of an OR-headed rule's
///        trigger templates of one kind.
///
/// @details
/// A shape test only (`demandBuiltSameShape`): the statement may still fail
/// the template match on its anchor or fixed arguments. An operator totality
/// and a defined-witness existence have no trigger templates.
///
/// @param rule      The demand-built rule.
/// @param statement The statement text.
/// @param kind      The trigger kind.
/// @return True when some template of @p kind has the statement's shape.
/// @invariant Pure; mints and allocates nothing.
/// @see matchDemandBuiltTemplate, DemandBuiltRuleRegistry::hasOrTrigger.
inline bool demandBuiltHasTrigger(const DemandBuiltRule& rule, StrSpan statement, DemandBuiltTrigger kind) {
    if (rule.kind != DemandBuiltKind::OrHead && rule.kind != DemandBuiltKind::EqualityIntroduction) return false;
    for (int32_t t = 0; t < rule.triggerCount; ++t)
        if (rule.triggerKinds[t] == kind && demandBuiltSameShape(rule.triggerSpan(t), statement)) return true;
    return false;
}


/// @brief The anchor arguments that name the natural numbers, their
///        addition and their multiplication.
///
/// @details
/// Positions among the block's anchor arguments, read from the anchor's
/// compiled `NaturalNumbers[N,i0,s,+,*]` element: each of its parameters
/// stands at one position of the anchor's signature. The strong-step copy
/// test compares rule arguments with these positions
/// (D-628).
struct DemandBuiltAnchorRoles {
    /// @brief Position of the natural numbers `N`.
    int32_t numbers = -1;
    /// @brief Position of the addition `+`.
    int32_t plus = -1;
    /// @brief Position of the multiplication `*`.
    int32_t times = -1;
};

/// @brief Read the positions of `N`, `+` and `*` among the anchor's
///        arguments.
///
/// @details
/// Every anchor's compiled definition holds one element
/// `(NaturalNumbers[u_a,u_b,u_c,u_d,u_e])` over its own parameters; its
/// first, fourth and fifth arguments are the natural numbers, the addition
/// and the multiplication. Their positions in the anchor's signature are the
/// positions of the block's anchor arguments that carry those roles. The
/// same roles `AnchorScopeQueries::findNArgNameFromAnchor` and its siblings
/// read from the expanded anchor text, without the heap.
///
/// @param definitions The compiled definitions.
/// @param anchorName  The anchor predicate's name.
/// @return The three positions.
/// @invariant Allocates nothing. The anchor has a compiled definition with
///            one NaturalNumbers element over its parameters (asserted).
/// @see demandBuiltCopyVariables.
inline DemandBuiltAnchorRoles demandBuiltAnchorRoles(const CompiledDefinitionRegistry& definitions,
    StrSpan anchorName) {
    const LogicalEntity* anchor = definitions.compiledEntity(anchorName);
    assert(anchor != nullptr && "demandBuiltAnchorRoles: the anchor has no compiled definition");
    StrSpan formals[ExecutionParameters::MAX_ARITY];
    const int32_t formalN = getArgsSpans(StrSpan(anchor->signature), formals, ExecutionParameters::MAX_ARITY);
    int32_t at = -1;
    for (int32_t e = 0; e < static_cast<int32_t>(anchor->elements.size()) && at < 0; ++e)
        if (equalSpans(extractExpressionSpan(StrSpan(anchor->elements[static_cast<std::size_t>(e)])),
                       StrSpan("NaturalNumbers", 14)))
            at = e;
    assert(at >= 0 && "demandBuiltAnchorRoles: the anchor names no NaturalNumbers element");
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(StrSpan(anchor->elements[static_cast<std::size_t>(at)]),
        arguments, ExecutionParameters::MAX_ARITY);
    assert(argumentN == 5 && "demandBuiltAnchorRoles: NaturalNumbers takes N, zero, successor, + and *");
    (void)argumentN;
    const auto position = [&](StrSpan formal) {
        int32_t p = 0;
        while (p < formalN && !equalSpans(formals[p], formal)) ++p;
        assert(p < formalN && "demandBuiltAnchorRoles: a NaturalNumbers argument is no anchor parameter");
        return p;
    };
    DemandBuiltAnchorRoles roles;
    roles.numbers = position(arguments[0]);
    roles.plus = position(arguments[3]);
    roles.times = position(arguments[4]);
    return roles;
}

/// @brief Whether a statement, unfolded through its definitions, makes one
///        value the result of the anchor's addition or multiplication.
///
/// @details
/// Values are codes: a code `b >= 0` is the rule's bound variable at
/// position `b`, `-1` a local witness of some definition, a code `<= -2` the
/// anchor argument at position `-2 - code`. An `(in3[x,y,z,op])` answers
/// whether `z` is @p target and `op` the anchor's addition or
/// multiplication. Any other statement with a compiled definition that is
/// no OR is unfolded: each positive element gets the codes of the
/// statement's arguments at its definition parameters, and a local witness
/// of the definition the code `-1`; negated elements and ORs promise no
/// product and are skipped. A statement without a compiled definition is a
/// leaf that makes no result.
///
/// @param definitions The compiled definitions.
/// @param statement   A flat statement in definition spelling.
/// @param codes       The code of each of its arguments.
/// @param codeN       The number of arguments.
/// @param target      The bound variable asked about (a code `>= 0`).
/// @param roles       The anchor's number roles.
/// @param depth       Nesting depth (0 at the caller; asserted below 16).
/// @return True when some unfolded `in3` makes @p target its result under
///         the anchor's `+` or `*`.
/// @invariant Pure; allocates nothing.
/// @see demandBuiltCopyVariables.
inline bool demandBuiltYieldsResult(const CompiledDefinitionRegistry& definitions, StrSpan statement,
    const int32_t* codes, int32_t codeN, int32_t target, DemandBuiltAnchorRoles roles, int32_t depth) {
    assert(depth < 16 && "demandBuiltYieldsResult: definitions nest deeper than 16");
    const StrSpan core = extractExpressionSpan(statement);
    if (equalSpans(core, StrSpan("in3", 3))) {
        assert(codeN == 4 && "demandBuiltYieldsResult: in3 takes four arguments");
        return codes[2] == target && (codes[3] == -2 - roles.plus || codes[3] == -2 - roles.times);
    }
    const LogicalEntity* entity = definitions.compiledEntity(core);
    if (entity == nullptr || entity->category == "or") return false;
    StrSpan formals[ExecutionParameters::MAX_ARITY];
    const int32_t formalN = getArgsSpans(StrSpan(entity->signature), formals, ExecutionParameters::MAX_ARITY);
    assert(formalN == codeN && "demandBuiltYieldsResult: a statement's arity differs from its definition");
    for (const std::string& element : entity->elements) {
        if (element.empty() || element[0] == '!') continue;
        const StrSpan part(element);
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(part, arguments, ExecutionParameters::MAX_ARITY);
        int32_t inner[ExecutionParameters::MAX_ARITY];
        for (int32_t j = 0; j < argumentN; ++j) {
            int32_t p = 0;
            while (p < formalN && !equalSpans(formals[p], arguments[j])) ++p;
            inner[j] = p < formalN ? codes[p] : -1;
        }
        if (demandBuiltYieldsResult(definitions, part, inner, argumentN, target, roles, depth + 1)) return true;
    }
    return false;
}

/// @brief The variables of a demand-built existence rule that a strong step
///        block fixes to its induction variable.
///
/// @details
/// A constrained variable (a bound variable that is no anchor slot)
/// qualifies when it is a number and the head, unfolded through its
/// definitions (`demandBuiltYieldsResult`), makes it the result of the
/// anchor's addition or multiplication: a value below it or a factor of it
/// is then part of every instance, which a strong induction hypothesis on
/// that variable consumes. A number is typed `(in[x,N])` or bounded by a
/// relation whose definition set at the variable's position is `(k)` with
/// `N` at position `k`. Division qualifies on both variables
/// (`a = t + r`, and `d = r + p` from `r < d`); the sum and product
/// totality rules on none, since their result is the witness
/// (D-628).
///
/// @param rule        A parsed operator-totality rule (asserted).
/// @param definitions The compiled definitions.
/// @param anchorArgs  The block's anchor arguments (bare names).
/// @param anchorN     Their number.
/// @param roles       The anchor's number roles (`demandBuiltAnchorRoles`).
/// @param out         Receives the qualifying variables' bound positions, in
///                    binder order; capacity `kDemandBuiltBoundCap`.
/// @return The number of qualifying variables.
/// @invariant Pure; allocates nothing. Every argument of the rule is a bound
///            variable or an anchor argument (asserted).
/// @see demandBuiltStrongCopy, RejectedSourceReplay::strongStepCopies.
inline int32_t demandBuiltCopyVariables(const DemandBuiltRule& rule,
    const CompiledDefinitionRegistry& definitions, const StrSpan* anchorArgs, int32_t anchorN,
    DemandBuiltAnchorRoles roles, int32_t* out) {
    assert(rule.kind == DemandBuiltKind::OperatorWitness
        && "demandBuiltCopyVariables: only an existence head has strong-step copies");
    // The code of one rule argument: a bound variable's position, or the
    // anchor argument's position (a slot's fixed value, or a u_ name).
    const auto codeOf = [&](StrSpan token) -> int32_t {
        StrSpan value = demandBuiltArgumentCore(token);
        for (int32_t b = 0; b < rule.boundCount; ++b) {
            if (!equalSpans(rule.sliceSpan(rule.bound[b]), token)) continue;
            if (rule.fixedValue[b].length == 0) return b;
            value = rule.fixedSpan(b);
            break;
        }
        for (int32_t a = 0; a < anchorN; ++a)
            if (equalSpans(anchorArgs[a], value)) return -2 - a;
        assert(false && "demandBuiltCopyVariables: an argument is neither bound nor an anchor argument");
        return -1;
    };
    // Whether the premise constraining a variable places it in N.
    const auto isNumber = [&](StrSpan variable) {
        for (int32_t p = 0; p < rule.premiseCount; ++p) {
            const StrSpan premise = rule.sliceSpan(rule.premises[p]);
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(premise, arguments, ExecutionParameters::MAX_ARITY);
            int32_t at = -1;
            for (int32_t j = 0; j < argumentN && at < 0; ++j)
                if (equalSpans(arguments[j], variable)) at = j;
            if (at < 0) continue;
            const StrSpan core = extractExpressionSpan(premise);
            if (equalSpans(core, StrSpan("in", 2)))
                return at == 0 && codeOf(arguments[1]) == -2 - roles.numbers;
            const ce::CoreExpressionConfig* config = definitions.coreConfig(core);
            if (config == nullptr) continue;
            const std::pair<std::string, bool>* set = CompiledDefinitionRegistry::findDefinitionSet(config, at + 1);
            if (set == nullptr) return false;
            const std::string& pattern = set->first;
            if (pattern.size() < 3 || pattern.front() != '(' || pattern.back() != ')') return false;
            int32_t k = 0;
            for (std::size_t c = 1; c + 1 < pattern.size(); ++c) {
                if (pattern[c] < '0' || pattern[c] > '9') return false;
                k = k * 10 + (pattern[c] - '0');
            }
            return k >= 1 && k <= argumentN && codeOf(arguments[k - 1]) == -2 - roles.numbers;
        }
        return false;
    };
    const StrSpan head = rule.sliceSpan(rule.head);
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    const int32_t headN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
    int32_t codes[ExecutionParameters::MAX_ARITY];
    for (int32_t j = 0; j < headN; ++j) codes[j] = codeOf(headArguments[j]);
    int32_t count = 0;
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        if (rule.fixedValue[b].length != 0) continue;
        if (!isNumber(rule.sliceSpan(rule.bound[b]))) continue;
        if (demandBuiltYieldsResult(definitions, head, codes, headN, b, roles, 0)) out[count++] = b;
    }
    return count;
}

/// @brief Write a demand-built rule's strong-step copy: one variable fixed
///        to the induction variable.
///
/// @details
/// Every argument occurrence of the variable becomes `u_<n>`, a fixed value
/// in hash memory, and the variable leaves its binder list (which may become
/// `>[]`). Another bound variable spelled like @p inductionVariable is
/// renamed to a fresh number first (one above every numeric bound name and
/// @p inductionVariable), so the fixed value and the bound names never
/// share a spelling. Expression names and anchor `u_` names are copied as
/// they are (D-628).
///
/// @param rule              The parsed rule.
/// @param variable          The bound position of the variable to fix (no
///                          anchor slot; asserted).
/// @param inductionVariable The strong step block's induction variable.
/// @param out               Receives the copy's text.
/// @param cap               Capacity of @p out (asserted).
/// @return The copy's length.
/// @invariant Pure; allocates nothing.
/// @see demandBuiltCopyVariables, CompactRuleProcessor::installExpandedImplication.
inline int32_t demandBuiltStrongCopy(const DemandBuiltRule& rule, int32_t variable, StrSpan inductionVariable,
    char* out, int32_t cap) {
    assert(variable >= 0 && variable < rule.boundCount && rule.fixedValue[variable].length == 0
        && "demandBuiltStrongCopy: the fixed variable is a constrained bound variable");
    const StrSpan fixed = rule.sliceSpan(rule.bound[variable]);
    const auto isDigits = [](StrSpan token) {
        if (token.len == 0) return false;
        for (int32_t c = 0; c < token.len; ++c)
            if (token.ptr[c] < '0' || token.ptr[c] > '9') return false;
        return true;
    };
    const auto numberOf = [](StrSpan token) {
        int64_t value = 0;
        for (int32_t c = 0; c < token.len; ++c) value = value * 10 + (token.ptr[c] - '0');
        return value;
    };
    // A bound variable spelled like the induction variable is renamed apart.
    bool clash = false;
    int64_t highest = isDigits(inductionVariable) ? numberOf(inductionVariable) : 0;
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        const StrSpan name = rule.sliceSpan(rule.bound[b]);
        if (b != variable && equalSpans(name, inductionVariable)) clash = true;
        if (isDigits(name) && numberOf(name) > highest) highest = numberOf(name);
    }
    char freshBuf[24];
    const StrSpan fresh(freshBuf, writeDecimalDigits(freshBuf, static_cast<int32_t>(highest + 1)));
    const auto renamed = [&](StrSpan token) {
        return clash && equalSpans(token, inductionVariable) ? fresh : token;
    };
    int32_t length = 0;
    const auto append = [&](StrSpan piece) {
        assert(length + piece.len < cap && "demandBuiltStrongCopy: copy exceeds its capacity");
        std::memcpy(out + length, piece.ptr, static_cast<std::size_t>(piece.len));
        length += piece.len;
    };
    const auto isTokenChar = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    const StrSpan text = rule.textSpan();
    bool inBinder = false;
    bool binderEmpty = true;
    int32_t i = 0;
    while (i < text.len) {
        const char c = text.ptr[i];
        if (isTokenChar(c)) {
            int32_t j = i;
            while (j < text.len && isTokenChar(text.ptr[j])) ++j;
            const StrSpan token(text.ptr + i, j - i);
            const bool argument = i > 0 && (text.ptr[i - 1] == '[' || text.ptr[i - 1] == ',')
                && j < text.len && (text.ptr[j] == ',' || text.ptr[j] == ']');
            if (inBinder) {
                if (!equalSpans(token, fixed)) {
                    if (!binderEmpty) append(StrSpan(",", 1));
                    append(renamed(token));
                    binderEmpty = false;
                }
            } else if (argument && equalSpans(token, fixed)) {
                append(StrSpan("u_", 2));
                append(inductionVariable);
            } else {
                append(argument ? renamed(token) : token);
            }
            i = j;
            continue;
        }
        if (inBinder) {
            // The binder list's commas are written with its names.
            if (c == ']') {
                inBinder = false;
                append(StrSpan("]", 1));
            }
            ++i;
            continue;
        }
        if (c == '[' && i > 0 && text.ptr[i - 1] == '>') {
            inBinder = true;
            binderEmpty = true;
        }
        append(StrSpan(text.ptr + i, 1));
        ++i;
    }
    return length;
}

namespace tests { struct DemandBuiltRuleRegistryFixture; }

/// @brief The process-wide registry of demand-built rules.
///
/// @details
/// Demand-built rules are anchor-level: every block of a batch installs the
/// same texts, and one batch runs per process. Equality introductions are
/// the exception: they come from the blocks' own definitions, so one text
/// may reach several blocks from different carriers; their builds take the
/// installing block's own levels (`Memory::equalityIntroductionLevels`),
/// never the record's carrier. The registry holds each text
/// once (the first install's record, its carrier included); which block
/// holds a rule, and at which scope, stays in the block's installed-rule
/// index. Append-only: a record is complete before the count publishes it,
/// so readers on other worker threads read without a lock. Records never
/// move: past the inline ones they spread over run-pool chunks
/// (`StableRecordArray`), so the registry has no capacity of its own.
/// Callers that match several records order them by rule text themselves.
class DemandBuiltRuleRegistry {
friend struct tests::DemandBuiltRuleRegistryFixture;
public:
    /// @brief The registry of this process.
    /// @return The singleton.
    static DemandBuiltRuleRegistry& instance() {
        static DemandBuiltRuleRegistry registry;
        return registry;
    }

    /// @brief Register a parsed rule, once per rule text.
    /// @param rule The parsed rule (`analyzeDemandBuiltRule`).
    /// @return True when this call registered the text; false when it was
    ///         registered already.
    /// @invariant Any number of rules: past the inline records they spread
    ///            over run-pool chunks.
    bool add(const DemandBuiltRule& rule) {
        std::lock_guard<std::mutex> lock(mutex_);
        const int32_t n = count_.load(std::memory_order_relaxed);
        for (int32_t i = 0; i < n; ++i)
            if (equalSpans(rules_.at(i).textSpan(), rule.textSpan())) return false;
        assert(!WorkerContext::inPhase2Finalize()
            && "finalization cannot publish a rule beyond its registry boundary");
        rules_.slot(n) = rule;
        count_.store(n + 1, std::memory_order_release);
        if (rule.kind == DemandBuiltKind::OrHead) anyOr_.store(true, std::memory_order_release);
        if (rule.kind == DemandBuiltKind::EqualityIntroduction)
            anyIntroduction_.store(true, std::memory_order_release);
        if (rule.kind == DemandBuiltKind::OperatorWitness || rule.kind == DemandBuiltKind::DefinedWitness)
            anyWitness_.store(true, std::memory_order_release);
        return true;
    }

    /// @brief Number of registered rules.
    /// @return The published count.
    int32_t count() const {
        const int32_t published = count_.load(std::memory_order_acquire);
        const int32_t limit = WorkerContext::demandBuiltReadLimit();
        assert(limit < 0 || limit <= published);
        return limit < 0 ? published : limit;
    }

    /// @brief Whether an OR-headed rule is registered.
    /// @return True once the first OR-headed rule is published.
    bool hasOrRules() const {
        if (WorkerContext::demandBuiltReadLimit() < 0)
            return anyOr_.load(std::memory_order_acquire);
        const int32_t visible = count();
        for (int32_t i = 0; i < visible; ++i)
            if (rules_.at(i).kind == DemandBuiltKind::OrHead) return true;
        return false;
    }

    /// @brief Whether an equality introduction is registered.
    ///
    /// @details
    /// D-815. The fast exit of the
    /// staging and build paths of the equality introductions' events, read
    /// like `hasOrRules`: under a read limit, the visible records answer.
    ///
    /// @return True once the first equality introduction is published.
    /// @invariant Pure; reads the published rules only.
    /// @see hasOrRules, hasWitnessRules.
    bool hasEqualityIntroductions() const {
        if (WorkerContext::demandBuiltReadLimit() < 0)
            return anyIntroduction_.load(std::memory_order_acquire);
        const int32_t visible = count();
        for (int32_t i = 0; i < visible; ++i)
            if (rules_.at(i).kind == DemandBuiltKind::EqualityIntroduction) return true;
        return false;
    }

    /// @brief Whether a rule with witness templates (an operator totality or
    ///        a defined-witness existence) is registered.
    ///
    /// @details
    /// Only those records match a demand key (`matchDemandBuiltWitness`), so
    /// the demand paths skip their scans while none is registered, whatever
    /// OR-headed rules or equality introductions are. Read like `hasOrRules`.
    ///
    /// @return True once the first witness rule is published.
    /// @invariant Pure; reads the published rules only.
    /// @see hasOrRules, hasEqualityIntroductions.
    bool hasWitnessRules() const {
        if (WorkerContext::demandBuiltReadLimit() < 0)
            return anyWitness_.load(std::memory_order_acquire);
        const int32_t visible = count();
        for (int32_t i = 0; i < visible; ++i)
            if (rules_.at(i).kind == DemandBuiltKind::OperatorWitness
                || rules_.at(i).kind == DemandBuiltKind::DefinedWitness) return true;
        return false;
    }

    /// @brief Whether a statement has the shape of a registered OR-headed
    ///        rule's or equality introduction's trigger template of one kind
    ///        (`demandBuiltHasTrigger`).
    /// @param statement The statement text.
    /// @param kind      The trigger kind.
    /// @return True when some registered OR head has such a template.
    /// @invariant Pure; reads the published rules only.
    bool hasOrTrigger(StrSpan statement, DemandBuiltTrigger kind) const {
        if (!hasOrRules() && !hasEqualityIntroductions()) return false;
        const int32_t n = count();
        for (int32_t i = 0; i < n; ++i)
            if (demandBuiltHasTrigger(rules_.at(i), statement, kind)) return true;
        return false;
    }

    /// @brief The OR-headed rules and equality introductions among the first
    ///        `ruleN` registered ones, in rule-text order.
    /// @details The deterministic order every OR build visits them in. The
    ///          caller sizes `order` from one `count()` read and passes that
    ///          count, since other workers may register rules meanwhile.
    /// @param order Receives the rules' registry positions; capacity `ruleN`.
    /// @param ruleN The registry count `order` was sized from; at most
    ///              `count()`.
    /// @return The number of rules written.
    /// @invariant Pure; reads the published rules only.
    int32_t orderedOrRules(int32_t* order, int32_t ruleN) const {
        assert(ruleN >= 0 && ruleN <= count());
        const int32_t n = ruleN;
        int32_t orN = 0;
        for (int32_t i = 0; i < n; ++i)
            if (rules_.at(i).kind == DemandBuiltKind::OrHead
                || rules_.at(i).kind == DemandBuiltKind::EqualityIntroduction) order[orN++] = i;
        std::sort(order, order + orN, [&](int32_t left, int32_t right) {
            return compareSpans(rules_.at(left).textSpan(), rules_.at(right).textSpan()) < 0;
        });
        return orN;
    }

    /// @brief The registered rule with a rule text.
    /// @param text The rule text as installed.
    /// @return The record, or nullptr when no registered rule has the text —
    ///         a defined lookup miss.
    /// @invariant Pure; reads the published rules only.
    const DemandBuiltRule* find(StrSpan text) const {
        const int32_t n = count();
        for (int32_t i = 0; i < n; ++i)
            if (equalSpans(rules_.at(i).textSpan(), text)) return &rules_.at(i);
        return nullptr;
    }

    /// @brief One registered rule.
    /// @param index Position below `count()` (asserted).
    /// @return The record.
    const DemandBuiltRule& at(int32_t index) const {
        assert(index >= 0 && index < count() && "DemandBuiltRuleRegistry: index out of range");
        return rules_.at(index);
    }

    /// @brief Whether a premise can match an instance of a registered rule's
    ///        head.
    ///
    /// @details
    /// A positive premise with a registered head's core and arity matches the
    /// head's instances when, at every anchor position of the head (an
    /// anchor argument or an anchor slot), it holds the same anchor argument
    /// by bare name or a variable of its own rule (an argument without `u_`:
    /// a rule text spells its fixed names `u_`). A typed position of the head
    /// takes any value. An equality introduction's head is exempt: its
    /// consumers stay installed, and its instances are built where a goal,
    /// a known negation or a variable-copy check asks for them
    /// (D-815).
    ///
    /// @param premise One premise of a rule being installed, in rule spelling.
    /// @return True when the premise could be served by a demand-built head
    ///         other than an equality introduction's.
    /// @invariant Pure; reads the published rules only.
    bool citesHead(StrSpan premise) const {
        if (premise.len < 3 || premise.ptr[0] != '(') return false;
        const int32_t n = count();
        for (int32_t i = 0; i < n; ++i) {
            const DemandBuiltRule& rule = rules_.at(i);
            if (rule.kind == DemandBuiltKind::EqualityIntroduction) continue;
            const StrSpan head = rule.sliceSpan(rule.head);
            if (!equalSpans(extractExpressionSpan(head), extractExpressionSpan(premise))) continue;
            StrSpan headArguments[ExecutionParameters::MAX_ARITY];
            StrSpan premiseArguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
            if (getArgsSpans(premise, premiseArguments, ExecutionParameters::MAX_ARITY) != argumentN) continue;
            bool cites = true;
            for (int32_t j = 0; j < argumentN && cites; ++j) {
                int32_t b = -1;
                for (int32_t q = 0; q < rule.boundCount; ++q)
                    if (equalSpans(rule.sliceSpan(rule.bound[q]), headArguments[j])) b = q;
                const StrSpan argument = premiseArguments[j];
                const bool variable = argument.len < 2 || argument.ptr[0] != 'u' || argument.ptr[1] != '_';
                const StrSpan anchor = b >= 0 ? rule.fixedSpan(b) : demandBuiltArgumentCore(headArguments[j]);
                cites = (b >= 0 && rule.fixedValue[b].length == 0) || variable
                    || equalSpans(anchor, demandBuiltArgumentCore(argument));
            }
            if (cites) return true;
        }
        return false;
    }

    /// @brief Whether a statement is a free disjunction: an instance of a
    ///        registered OR-headed rule's head.
    ///
    /// @details
    /// An OR-headed demand-built rule is a typed OR theorem: its premises
    /// are an optional anchor premise and the typings of its variables in
    /// anchor sets (`analyzeDemandBuiltRule`). An instance of its head holds
    /// for every choice of the typed variables, so it says nothing about a
    /// block's values. The statement is such an instance when it is
    /// positive, has a registered OR head's core and arity, holds at every
    /// anchor position of the head (an anchor slot or an anchor argument)
    /// that anchor value, and gives each typed variable one value at all of
    /// its occurrences. Arguments are compared without one leading `u_`, so
    /// the clean form and the `u_` form of an instance answer alike. Such an
    /// OR opens a case split through a case demand only when the block's
    /// induction hypothesis demands the disjunct
    /// (D-727).
    ///
    /// @param statement A flat statement, clean or in `u_` form.
    /// @return True when some registered OR head has the statement as an
    ///         instance.
    /// @invariant Pure; reads the published rules only; allocates nothing.
    /// @see citesHead, matchDemandBuiltTemplate,
    ///      CaseProcessor::consumeOrLeavesCohort.
    bool isFreeDisjunction(StrSpan statement) const {
        if (!hasOrRules()) return false;
        if (statement.len < 3 || statement.ptr[0] != '(') return false;
        const int32_t n = count();
        for (int32_t i = 0; i < n; ++i) {
            const DemandBuiltRule& rule = rules_.at(i);
            if (rule.kind != DemandBuiltKind::OrHead) continue;
            const StrSpan head = rule.sliceSpan(rule.head);
            if (!equalSpans(extractExpressionSpan(head), extractExpressionSpan(statement))) continue;
            StrSpan headArguments[ExecutionParameters::MAX_ARITY];
            StrSpan statementArguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
            if (getArgsSpans(statement, statementArguments, ExecutionParameters::MAX_ARITY) != argumentN) continue;
            StrSpan values[kDemandBuiltBoundCap];
            bool found[kDemandBuiltBoundCap] = {};
            bool instance = true;
            for (int32_t j = 0; j < argumentN && instance; ++j) {
                int32_t b = -1;
                for (int32_t q = 0; q < rule.boundCount; ++q)
                    if (equalSpans(rule.sliceSpan(rule.bound[q]), headArguments[j])) b = q;
                const StrSpan value = demandBuiltArgumentCore(statementArguments[j]);
                if (b < 0) {
                    instance = equalSpans(demandBuiltArgumentCore(headArguments[j]), value);
                } else if (rule.fixedValue[b].length > 0) {
                    instance = equalSpans(rule.fixedSpan(b), value);
                } else if (found[b]) {
                    instance = equalSpans(values[b], value);
                } else {
                    values[b] = value;
                    found[b] = true;
                }
            }
            if (instance) return true;
        }
        return false;
    }

    /// @brief Register a strong-step copy of a registered rule, once per
    ///        copy text.
    ///
    /// @details
    /// A strong step block installs the copy in hash memory under its own
    /// text; its firings cite the original (`citedRule`), so the proof
    /// history shows an ordinary firing of the theorem
    /// (D-628).
    ///
    /// @param copy     The copy's text as installed.
    /// @param original The registered rule's text (asserted registered).
    /// @return True when this call registered the copy; false when it was
    ///         registered already (with the same original; asserted).
    /// @invariant Any number of copies: past the inline records they spread
    ///            over run-pool chunks.
    bool addCopy(StrSpan copy, StrSpan original) {
        std::lock_guard<std::mutex> lock(mutex_);
        int32_t index = -1;
        const int32_t ruleN = count_.load(std::memory_order_relaxed);
        for (int32_t i = 0; i < ruleN; ++i)
            if (equalSpans(rules_.at(i).textSpan(), original)) index = i;
        assert(index >= 0 && "DemandBuiltRuleRegistry: a copy of an unregistered rule");
        const int32_t n = copyCount_.load(std::memory_order_relaxed);
        for (int32_t i = 0; i < n; ++i) {
            const DemandBuiltCopy& known = copies_.at(i);
            if (!equalSpans(StrSpan(known.text, known.textLength), copy)) continue;
            assert(known.original == index && "DemandBuiltRuleRegistry: one copy text of two originals");
            return false;
        }
        assert(!WorkerContext::inPhase2Finalize()
            && "finalization cannot publish a copy beyond its registry boundary");
        assert(copy.len < kDemandBuiltTextCap && "DemandBuiltRuleRegistry: copy exceeds its capacity");
        DemandBuiltCopy& record = copies_.slot(n);
        std::memcpy(record.text, copy.ptr, static_cast<std::size_t>(copy.len));
        record.textLength = copy.len;
        record.original = index;
        copyCount_.store(n + 1, std::memory_order_release);
        return true;
    }

    /// @brief Whether any strong-step copy is registered.
    /// @return True once the first copy is published.
    bool hasCopies() const { return copyCount_.load(std::memory_order_acquire) > 0; }

    /// @brief The rule a firing cites: the original for a registered
    ///        strong-step copy, the fired rule itself otherwise.
    /// @param text The fired rule's text as installed.
    /// @return The cited rule's text.
    /// @invariant Pure; reads the published copies only; allocates nothing.
    StrSpan citedRule(StrSpan text) const {
        const int32_t n = copyCount_.load(std::memory_order_acquire);
        for (int32_t i = 0; i < n; ++i) {
            const DemandBuiltCopy& known = copies_.at(i);
            if (known.textLength == text.len
                && std::memcmp(known.text, text.ptr, static_cast<std::size_t>(text.len)) == 0)
                return rules_.at(known.original).textSpan();
        }
        return text;
    }

private:
    /// @brief One strong-step copy: its text and its original's registry
    ///        position.
    struct DemandBuiltCopy {
        char text[kDemandBuiltTextCap];
        int32_t textLength = 0;
        int32_t original = -1;
    };

    std::mutex mutex_;
    std::atomic<int32_t> count_{0};
    std::atomic<bool> anyOr_{false};
    std::atomic<bool> anyIntroduction_{false};
    std::atomic<bool> anyWitness_{false};
    StableRecordArray<DemandBuiltRule, kDemandBuiltInlineRules> rules_;
    std::atomic<int32_t> copyCount_{0};
    StableRecordArray<DemandBuiltCopy, kDemandBuiltInlineCopies> copies_;
};

/// @brief Gated OR copies the process-wide registry holds inline; later
///        copies spread over run-pool chunks (`StableRecordArray`).
inline constexpr int32_t kGatedOrInlineCopies = 32;
/// @brief Capacity of one rule's gated copies (its OR's disjuncts).
inline constexpr int32_t kGatedOrDisjunctCap = 8;
/// @brief Parsed gated rules the process-wide registry holds inline; later
///        rules spread over run-pool chunks (`StableRecordArray`).
inline constexpr int32_t kGatedOrInlineRules = 16;

namespace tests { struct GatedOrCopyRegistryFixture; }

/// @brief The process-wide registry of gated OR copies.
///
/// @details
/// D-728. An anchored
/// OR-headed theorem rule with a fact premise is installed as one copy per
/// disjunct, each with the disjunct's complement as an extra premise
/// (`buildGatedOrCopies`); a copy fires only where a fact refutes its
/// disjunct. Its firing is recorded as the original rule's firing on the
/// other premises: the consumer (`HashRuleEvaluator::applyFiringRecords`)
/// finds the copy here, grounds its gate template over the fired head,
/// drops that premise from the history and the levels, and cites the
/// original. Each entry keeps the copy text, the original text, the gate
/// template over the OR's signature and the original's carrier, whose
/// levels are the rule's own. Anchor-level like the demand-built rules:
/// every block installs the same texts, one batch runs per process.
/// Append-only; an entry is complete before the count publishes it. Both
/// record lists are `StableRecordArray`s (D-702): any number of copies and
/// rules, records that never move, readers below an acquired count.
class GatedOrCopyRegistry {
friend struct tests::GatedOrCopyRegistryFixture;
public:
    /// @brief The registry of this process.
    /// @return The singleton.
    static GatedOrCopyRegistry& instance() {
        static GatedOrCopyRegistry registry;
        return registry;
    }

    /// @brief Register a gated copy, once per copy text.
    /// @param copy     The copy's text as installed.
    /// @param original The original rule's text.
    /// @param gate     The gate template over the OR's signature.
    /// @param carrier  The original's carrier statement.
    /// @return True when this call registered the copy; false when it was
    ///         registered already (with the same original and gate;
    ///         asserted).
    /// @invariant Every text fits `kDemandBuiltTextCap` (asserted); past
    ///            `kGatedOrInlineCopies` entries the record is drawn from a
    ///            run-pool chunk.
    bool add(StrSpan copy, StrSpan original, StrSpan gate, StrSpan carrier) {
        std::lock_guard<std::mutex> lock(mutex_);
        const int32_t n = count_.load(std::memory_order_relaxed);
        for (int32_t i = 0; i < n; ++i) {
            const Entry& known = entries_.at(i);
            if (!equalSpans(known.copySpan(), copy)) continue;
            assert(equalSpans(known.originalSpan(), original) && equalSpans(known.gateSpan(), gate)
                && "GatedOrCopyRegistry: one copy text of two originals or gates");
            return false;
        }
        assert(!WorkerContext::inPhase2Finalize()
            && "finalization cannot publish a gated copy beyond its registry boundary");
        assert(copy.len < kDemandBuiltTextCap && original.len < kDemandBuiltTextCap
            && gate.len < kDemandBuiltTextCap && carrier.len < kDemandBuiltTextCap
            && "GatedOrCopyRegistry: a text exceeds its capacity");
        Entry& entry = entries_.slot(n);
        const auto put = [](char* target, int32_t& length, StrSpan text) {
            std::memcpy(target, text.ptr, static_cast<std::size_t>(text.len));
            length = text.len;
        };
        put(entry.copy, entry.copyLength, copy);
        put(entry.original, entry.originalLength, original);
        put(entry.gate, entry.gateLength, gate);
        put(entry.carrier, entry.carrierLength, carrier);
        count_.store(n + 1, std::memory_order_release);
        return true;
    }

    /// @brief Whether any gated copy is registered.
    /// @return True once the first copy is published.
    bool hasCopies() const { return count_.load(std::memory_order_acquire) > 0; }

    /// @brief The entry of a fired rule's text.
    /// @param text The fired rule's text as installed.
    /// @return The entry's position, or -1 when the rule is no gated copy
    ///         (both answers are results: most firings are of other rules).
    /// @invariant Pure; reads the published entries only; allocates nothing.
    int32_t find(StrSpan text) const {
        const int32_t n = count_.load(std::memory_order_acquire);
        for (int32_t i = 0; i < n; ++i) {
            const Entry& entry = entries_.at(i);
            if (entry.copyLength == text.len
                && std::memcmp(entry.copy, text.ptr, static_cast<std::size_t>(text.len)) == 0)
                return i;
        }
        return -1;
    }

    /// @brief The original rule of an entry.
    /// @param index A position `find` returned (asserted published).
    /// @return A span over the entry.
    StrSpan originalSpan(int32_t index) const { return at(index).originalSpan(); }
    /// @brief The gate template of an entry, over the OR's signature.
    ///
    /// @details
    /// Read by the consumer for a fired copy's entry (`find`, D-797).
    ///
    /// @param index A position `find` returned (asserted published).
    /// @return A span over the entry.
    /// @see find.
    StrSpan gateSpan(int32_t index) const { return at(index).gateSpan(); }
    /// @brief The original's carrier statement of an entry.
    /// @param index A position `find` returned (asserted published).
    /// @return A span over the entry.
    StrSpan carrierSpan(int32_t index) const { return at(index).carrierSpan(); }

    /// @brief Register a parsed gated rule for its case builds, once per
    ///        rule text.
    /// @param rule The parsed rule (`analyzeGatedOrRule`).
    /// @return True when this call registered the text.
    /// @invariant Past `kGatedOrInlineRules` rules the record is drawn from
    ///            a run-pool chunk.
    bool addRule(const DemandBuiltRule& rule) {
        std::lock_guard<std::mutex> lock(mutex_);
        const int32_t n = ruleCount_.load(std::memory_order_relaxed);
        for (int32_t i = 0; i < n; ++i)
            if (equalSpans(rules_.at(i).textSpan(), rule.textSpan())) return false;
        assert(!WorkerContext::inPhase2Finalize()
            && "finalization cannot publish a gated rule beyond its registry boundary");
        rules_.slot(n) = rule;
        ruleCount_.store(n + 1, std::memory_order_release);
        return true;
    }

    /// @brief The number of parsed gated rules.
    /// @return The published count.
    int32_t ruleCount() const { return ruleCount_.load(std::memory_order_acquire); }

    /// @brief The first parsed gated rules in rule-text order.
    ///
    /// @details The deterministic order every case build visits them in. The
    ///          caller sizes `order` from one `ruleCount()` read and passes
    ///          that count, since other workers may register rules meanwhile.
    /// @param order Receives @p ruleN positions; capacity @p ruleN.
    /// @param ruleN The registry count `order` was sized from; at most
    ///              `ruleCount()` (asserted).
    /// @return The number of positions written, @p ruleN.
    /// @invariant Deterministic whatever order the blocks registered in; pure,
    ///            reads the published rules only.
    int32_t orderedRules(int32_t* order, int32_t ruleN) const {
        assert(ruleN >= 0 && ruleN <= ruleCount() && "GatedOrCopyRegistry: order past the published rules");
        for (int32_t i = 0; i < ruleN; ++i) order[i] = i;
        std::sort(order, order + ruleN, [&](int32_t left, int32_t right) {
            return compareSpans(rules_.at(left).textSpan(), rules_.at(right).textSpan()) < 0;
        });
        return ruleN;
    }

    /// @brief One parsed gated rule.
    /// @param index A position below `ruleCount()` (asserted).
    /// @return The record.
    const DemandBuiltRule& ruleAt(int32_t index) const {
        assert(index >= 0 && index < ruleCount_.load(std::memory_order_acquire)
            && "GatedOrCopyRegistry: rule out of range");
        return rules_.at(index);
    }

private:
    /// @brief One gated copy.
    struct Entry {
        char copy[kDemandBuiltTextCap];
        int32_t copyLength = 0;
        char original[kDemandBuiltTextCap];
        int32_t originalLength = 0;
        char gate[kDemandBuiltTextCap];
        int32_t gateLength = 0;
        char carrier[kDemandBuiltTextCap];
        int32_t carrierLength = 0;
        StrSpan copySpan() const { return StrSpan(copy, copyLength); }
        StrSpan originalSpan() const { return StrSpan(original, originalLength); }
        StrSpan gateSpan() const { return StrSpan(gate, gateLength); }
        StrSpan carrierSpan() const { return StrSpan(carrier, carrierLength); }
    };

    const Entry& at(int32_t index) const {
        assert(index >= 0 && index < count_.load(std::memory_order_acquire)
            && "GatedOrCopyRegistry: entry out of range");
        return entries_.at(index);
    }

    std::mutex mutex_;
    std::atomic<int32_t> count_{0};
    StableRecordArray<Entry, kGatedOrInlineCopies> entries_;
    std::atomic<int32_t> ruleCount_{0};
    StableRecordArray<DemandBuiltRule, kGatedOrInlineRules> rules_;
};

}
