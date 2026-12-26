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
#include "canonical_template_matcher.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <mutex>

namespace gl {

/// @brief Capacity of one statement-length text of a demand-built rule: a
///        witness or trigger template, a carrier, the anchor values, an
///        instance of a premise or of the head.
inline constexpr int32_t kDemandBuiltTextCap = 512;
/// @brief Capacity of a rule-length text: a demand-built or gated rule as
///        installed and every copy of it (strong-step and gated copies).
///
/// @details A rule holds at most `MAX_ADMISSION_KEY_ELEMENTS` premises; at
///          64 bytes per premise, binder list included, this is 4,096 bytes
///          (the longest proved rule of the run tree in December 2026 holds
///          eight premises in 301 bytes). Every copy into a buffer of this
///          size asserts its length: a longer rule is a capacity to raise,
///          never one to skip.
inline constexpr int32_t kDemandBuiltRuleTextCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS * 64;
/// @brief Rules the process-wide demand-built rule registry holds inline;
///        later rules spread over run-pool chunks (`StableRecordArray`).
inline constexpr int32_t kDemandBuiltInlineRules = 16;
/// @brief Capacity of a demand-built rule's premises (the anchor premise
///        included): the storage cap of a rule.
inline constexpr int32_t kDemandBuiltPremiseCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
/// @brief Capacity of a demand-built rule's bound variables (anchor slots
///        and typed variables). A rule with more bound variables is not
///        analysed as a demand-built rule (`ParsedImplicationChain::parse`
///        returns false); this is a limit on bound variables, not on premises.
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
    /// A local purely-negative contrapositive over two or more bound
    /// variables whose head is a negated non-equality atomic predicate over
    /// all bound variables and at least one fixed block constant `u_`, and
    /// whose premises are negative flat atoms and typings `(in[v,u_S])` with
    /// at least one negative premise (`D-1164`).
    /// Its consumers stay installed; an instance is built only when demanded
    /// by an active goal, a known positive complement (contradiction), a
    /// positive OR leaf, or a chained deferred contrapositive.
    NegatedContrapositive,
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
    /// The instance is an OR or ground implication already implied by a known
    /// disjunct at the firing scope or above (`CaseProcessor::compactStatementImplied`, D-771).
    Implied,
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
    char text[kDemandBuiltRuleTextCap];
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
    /// @brief Position of a bound variable token, or -1 if @p token is unbound.
    /// @details Linearly scans `bound[0 .. boundCount - 1]` comparing rule-spelling slices.
    /// @param token Token text in the rule's spelling.
    /// @return Index below `boundCount`, or -1.
    /// @invariant Pure; allocates nothing.
    int32_t boundIndex(StrSpan token) const {
        for (int32_t q = 0; q < boundCount; ++q)
            if (equalSpans(sliceSpan(bound[q]), token)) return q;
        return -1;
    }

    /// @brief Reset witness and trigger template counters and lengths to zero.
    /// @details Leaves rule, carrier, premise, and bound-variable metadata untouched.
    /// @return Nothing.
    /// @invariant Pure apart from resetting template slices; allocates nothing.
    void clearTemplates() noexcept {
        witnessLength = 0;
        witnessCount = 0;
        triggersLength = 0;
        triggerCount = 0;
    }

    /// @brief Append one trigger template, optionally deduplicating against existing `(triggerKind, text)` rows.
    /// @details Enforces strict `<` limits against `kDemandBuiltTriggerCap` and `kDemandBuiltTriggerTextCap`.
    /// @param text           Trigger template text.
    /// @param triggerKind    Trigger event kind.
    /// @param dedup          True to skip exact existing `(triggerKind, text)` pairs.
    /// @param assertCapacity True to assert on overflow; false returns `false` on overflow.
    /// @return True on insertion or deduplication; false only when overflowing with @p assertCapacity false.
    /// @invariant Allocates nothing; enforces strict `<` capacity bounds.
    bool appendTrigger(StrSpan text, DemandBuiltTrigger triggerKind, bool dedup, bool assertCapacity) {
        (void)assertCapacity;
        if (dedup) {
            for (int32_t t = 0; t < triggerCount; ++t)
                if (triggerKinds[t] == triggerKind && equalSpans(triggerSpan(t), text)) return true;
        }
        if (triggerCount >= kDemandBuiltTriggerCap || triggersLength + text.len >= kDemandBuiltTriggerTextCap) {
            assert(!assertCapacity && "analyzeDemandBuiltRule: trigger templates exceed their capacity");
            return false;
        }
        if (text.len > 0) std::memcpy(triggers + triggersLength, text.ptr, static_cast<std::size_t>(text.len));
        triggerSlices[triggerCount] = DemandBuiltSlice{ triggersLength, text.len };
        triggerKinds[triggerCount++] = triggerKind;
        triggersLength += text.len;
        return true;
    }

    /// @brief Append one witness template, asserting strict `<` capacity bounds.
    /// @details Copies @p text bytes into `witness` and appends a slice into `witnessSlices`.
    /// @param text Witness template text.
    /// @return Nothing.
    /// @invariant Allocates nothing; asserts witness count and text capacities.
    void appendWitness(StrSpan text) {
        assert(witnessCount < kDemandBuiltWitnessCap && witnessLength + text.len < kDemandBuiltTextCap
            && "analyzeDemandBuiltRule: witness templates exceed their capacity");
        if (text.len > 0) std::memcpy(witness + witnessLength, text.ptr, static_cast<std::size_t>(text.len));
        witnessSlices[witnessCount++] = DemandBuiltSlice{ witnessLength, text.len };
        witnessLength += text.len;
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
    return stripUPrefixSpan(argument);
}

/// @brief Extract definition @p entity parameter names and @p instance arguments, verifying equal arity.
/// @details Reads signature parameters from `entity.signature` and call arguments from @p instance, returning whether both counts match.
/// @param entity     Compiled entity supplying `signature`.
/// @param instance   Instantiated flat expression whose argument count is checked.
/// @param parameters Caller buffer receiving signature parameter spans.
/// @param arguments  Caller buffer receiving instance argument spans.
/// @param parameterN Output count of parameters written to @p parameters.
/// @return True iff parameter and argument counts match.
/// @invariant Pure; allocates nothing.
inline bool bindDemandBuiltEntityArgs(const StaticLogicalEntity& entity, StrSpan instance,
    StrSpan* parameters, StrSpan* arguments, int32_t& parameterN) {
    parameterN = getArgsSpans(entity.signature, parameters, ExecutionParameters::MAX_ARITY);
    return getArgsSpans(instance, arguments, ExecutionParameters::MAX_ARITY) == parameterN;
}

/// @brief Fixed-buffer writer that appends slices into caller storage and checks
///        strict `< cap` capacity before every copy.
/// @details Centralizes capacity-checked byte copying across rule renaming, grounding,
///          witness instantiating, and strong-copy emission without allocating.
/// @invariant Pure apart from writing into `out`; zero heap allocations.
struct FixedTextWriter {
    /// @brief Destination buffer owned by the caller.
    char* out = nullptr;
    /// @brief Buffer capacity; `length` stays strictly below `cap` (asserted).
    int32_t cap = 0;
    /// @brief Bytes written so far.
    int32_t length = 0;

    /// @brief Append a span of bytes.
    /// @details Asserts strict remaining capacity (`length + piece.len < cap`) and skips
    ///          `std::memcpy` when `piece.len == 0` so empty spans never trigger undefined behavior.
    /// @param piece Source bytes to append.
    /// @return Nothing.
    /// @invariant Zero heap allocations; preserves null-free bounds in `out`.
    void append(StrSpan piece) {
        assert(piece.len >= 0 && (piece.len == 0 || piece.ptr != nullptr)
            && "FixedTextWriter: non-empty slice requires valid source pointer");
        assert(length + piece.len < cap && "FixedTextWriter: text exceeds its capacity");
        if (piece.len > 0) std::memcpy(out + length, piece.ptr, static_cast<std::size_t>(piece.len));
        length += piece.len;
    }

    /// @brief Append a raw byte range.
    /// @details Wraps `(ptr, len)` in a `StrSpan` and delegates to `append(StrSpan)`.
    /// @param ptr Start of bytes.
    /// @param len Byte length.
    /// @return Nothing.
    /// @invariant Zero heap allocations.
    void append(const char* ptr, int32_t len) { append(StrSpan(ptr, len)); }

    /// @brief Append a single character.
    /// @details Delegates a one-byte span around @p ch to `append(StrSpan)`.
    /// @param ch Character to append.
    /// @return Nothing.
    /// @invariant Zero heap allocations.
    void appendChar(char ch) { append(StrSpan(&ch, 1)); }
};

/// @brief Split an optionally negated flat atom into polarity, unnegated body,
///        and expression core.
/// @details Checks for a leading `!`, verifies the remaining body begins with `(` and has
///          length at least three, and extracts its outer core expression name.
/// @param text Input statement or template span.
/// @param negated Set to true iff @p text starts with `!`.
/// @param body Receives @p text without its leading `!`.
/// @param core Receives `extractExpressionSpan(body)` when valid.
/// @return True iff @p body begins with `(` and has length at least three.
/// @invariant Pure; zero allocations.
inline bool parseFlatAtomHeader(StrSpan text, bool& negated, StrSpan& body, StrSpan& core) noexcept {
    negated = text.len > 0 && text.ptr[0] == '!';
    body = negated ? StrSpan(text.ptr + 1, text.len - 1) : text;
    if (body.len < 3 || body.ptr[0] != '(') return false;
    core = extractExpressionSpan(body);
    return true;
}

/// @brief Report whether @p kind carries trigger templates.
/// @details Trigger templates are stored on `OrHead`, `EqualityIntroduction`, and
///          `NegatedContrapositive` rules; witness rules store witness templates instead.
/// @param kind Demand-built rule kind to classify.
/// @return True iff @p kind uses `DemandBuiltRule::triggers`.
/// @invariant Pure; zero allocations.
GL_FORCEINLINE bool hasDemandBuiltTriggers(DemandBuiltKind kind) noexcept {
    return kind == DemandBuiltKind::OrHead
        || kind == DemandBuiltKind::EqualityIntroduction
        || kind == DemandBuiltKind::NegatedContrapositive;
}

/// @brief Check whether @p text begins with a positive parenthesized atom header.
/// @details Tests `text.len >= 3 && text.ptr[0] == '('` before extracting expression cores.
/// @param text Statement or head span to inspect.
/// @return True iff @p text can represent a positive atom.
/// @invariant Pure; zero allocations.
GL_FORCEINLINE bool isPositiveFlatAtom(StrSpan text) noexcept {
    return text.len >= 3 && text.ptr[0] == '(';
}

/// @brief Look up the compiled definition entity for a positive flat atom @p text.
/// @details Returns `nullptr` immediately when @p text is not a positive parenthesized atom;
///          otherwise extracts its core expression span and queries `definitions.staticImage()`.
/// @param definitions Compiled definition registry to query.
/// @param text Candidate flat atom text.
/// @return Compiled entity pointer, or `nullptr` on miss or non-positive input.
/// @invariant Read-only; zero allocations.
GL_FORCEINLINE const StaticLogicalEntity* lookupCompiledEntity(
    const CompiledDefinitionRegistry& definitions, StrSpan text) {
    if (!isPositiveFlatAtom(text)) return nullptr;
    return definitions.staticImage().compiledEntity(extractExpressionSpan(text));
}

/// @brief Look up the compiled definition entity for @p text when its category matches @p category.
/// @details Delegates to `lookupCompiledEntity` and returns `nullptr` when absent or of any
///          other `EntityCategory`.
/// @param definitions Compiled definition registry to query.
/// @param text Candidate flat atom text.
/// @param category Required compiled entity category.
/// @return Matching compiled entity pointer, or `nullptr`.
/// @invariant Read-only; zero allocations.
GL_FORCEINLINE const StaticLogicalEntity* lookupCompiledEntityOfCategory(
    const CompiledDefinitionRegistry& definitions, StrSpan text, EntityCategory category) {
    const StaticLogicalEntity* entity = lookupCompiledEntity(definitions, text);
    return (entity != nullptr && entity->category == category) ? entity : nullptr;
}

/// @brief Validate that @p text is a single flat bracket atom `(core[...])` (optionally negated).
/// @details Parameterizes leading `!` allowance, leading `>` rejection, and interior `!`
///          rejection so implication-tail extraction and negated-contrapositive leaf staging
///          share one validator with exact existing acceptance sets.
/// @param text Candidate atom span.
/// @param allowNegation True to permit one leading `!`.
/// @param forbidLeadingGreater True to reject `>` immediately after the opening `(`.
/// @param forbidBangInside True to reject `!` anywhere inside the core or argument section.
/// @return True iff @p text satisfies the requested flat bracket-atom syntax.
/// @invariant Pure; zero allocations.
inline bool validateFlatBracketAtom(
    StrSpan text, bool allowNegation, bool forbidLeadingGreater, bool forbidBangInside) noexcept {
    int32_t start = 0;
    if (allowNegation && text.len > 0 && text.ptr[0] == '!') start = 1;
    if (text.len - start < 5 || text.ptr[start] != '('
        || text.ptr[text.len - 1] != ')' || text.ptr[text.len - 2] != ']') {
        return false;
    }
    if (forbidLeadingGreater && text.ptr[start + 1] == '>') return false;
    bool sawOpenBracket = false;
    for (int32_t index = start + 1; index < text.len - 2; ++index) {
        const char character = text.ptr[index];
        if (character == '(' || character == ')' || (forbidBangInside && character == '!'))
            return false;
        if (character == '[') {
            if (sawOpenBracket || index == start + 1) return false;
            sawOpenBracket = true;
        } else if (character == ']') {
            return false;
        }
    }
    return sawOpenBracket;
}

/// @brief Copy @p text into a fixed-capacity buffer while asserting strict `< capacity`.
/// @details Skips `std::memcpy` on empty spans so zero-length slices remain safe under all
///          pointer states.
/// @param target Destination character buffer.
/// @param length Output byte length set to `text.len`.
/// @param text Source byte span to copy.
/// @param capacity Destination buffer capacity (asserted strictly greater than `text.len`).
/// @return Nothing.
/// @invariant Zero heap allocations; asserts non-negative length and strict capacity bound.
GL_FORCEINLINE void copyFixedText(char* target, int32_t& length, StrSpan text, int32_t capacity) {
    assert(text.len >= 0 && text.len < capacity && "copyFixedText: text exceeds destination capacity");
    if (text.len > 0) std::memcpy(target, text.ptr, static_cast<std::size_t>(text.len));
    length = text.len;
}

/// @brief Stack frame shared by iterative compiled-entity unfolding walks in `demand_built_rules.hpp`.
/// @details Holds a copied instance buffer so parameter and argument slices remain valid
///          across stack pushes without heap allocation or recursion.
/// @invariant Pure value struct; zero heap allocations.
struct DemandBuiltEntityFrame {
    /// @brief Compiled `And` or `Or` entity being unfolded.
    const StaticLogicalEntity* entity;
    /// @brief Formal parameter spans from `entity->signature`.
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    /// @brief Concrete argument spans extracted from `text`.
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    /// @brief Number of valid entries in `parameters` and `arguments`.
    int32_t parameterCount;
    /// @brief Index of the next child element to inspect.
    int32_t elementIndex;
    /// @brief Total number of child elements on `entity`.
    int32_t elementCount;
    /// @brief Owned copy of the instance text backing `arguments`.
    char text[kDemandBuiltTextCap];
};

/// @brief Push one compiled entity instance onto a `DemandBuiltEntityFrame` stack.
/// @details Asserts acyclic depth and instance length bounds, copies @p instance into the
///          frame's buffer, binds formal parameters to instance arguments (asserting matching
///          arity), and initializes element iteration cursors.
/// @param frames Caller-owned frame array of length `ExecutionParameters::MAX_INSTRUCTION_ELEMENTS`.
/// @param stackTop Active top index incremented in place before filling the frame.
/// @param entity Compiled `And` or `Or` definition to unfold.
/// @param instance Instance text copied into the frame buffer.
/// @return Nothing.
/// @invariant Zero heap allocations; asserts stack capacity, buffer bounds, and arity equality.
GL_FORCEINLINE void pushDemandBuiltEntityFrame(
    DemandBuiltEntityFrame* frames, int32_t& stackTop,
    const StaticLogicalEntity& entity, StrSpan instance) {
    assert(stackTop + 1 < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
        && "pushDemandBuiltEntityFrame: entity definitions are acyclic");
    assert(instance.len > 0 && instance.len <= kDemandBuiltTextCap
        && "pushDemandBuiltEntityFrame: entity instance text exceeds buffer");
    ++stackTop;
    DemandBuiltEntityFrame& frame = frames[stackTop];
    std::memcpy(frame.text, instance.ptr, static_cast<std::size_t>(instance.len));
    frame.entity = &entity;
    frame.parameterCount = 0;
    const bool arityMatch = bindDemandBuiltEntityArgs(
        entity, StrSpan(frame.text, instance.len), frame.parameters, frame.arguments, frame.parameterCount);
    assert(arityMatch && "pushDemandBuiltEntityFrame: instance differs from definition arity");
    (void)arityMatch;
    frame.elementIndex = 0;
    frame.elementCount = entity.elements.size();
}

/// @brief Check whether a flat atom's argument list contains every required token.
/// @details Strips one optional leading `!`, extracts the atom's flat argument spans, and
///          verifies each token in `required[0 .. requiredN - 1]` appears verbatim.
/// @param text Flat statement text, optionally negated.
/// @param required Required argument tokens.
/// @param requiredN Number of required tokens.
/// @return True iff every required token equals at least one argument of @p text.
/// @invariant Pure; zero allocations.
inline bool demandBuiltNamesEvery(StrSpan text, const StrSpan* required, int32_t requiredN) {
    const StrSpan body = text.len > 0 && text.ptr[0] == '!' ? StrSpan(text.ptr + 1, text.len - 1) : text;
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(body, arguments, ExecutionParameters::MAX_ARITY);
    for (int32_t q = 0; q < requiredN; ++q)
        if (!spanListContains(arguments, argumentN, required[q])) return false;
    return true;
}

/// @brief Stack-allocated implication chain view parsed via `ce::disintegrateImplicationSpans`.
/// @details Collects up to `PremiseCap` premises, `BoundCap` bound variables, and the innermost
///          head span from a full-bind implication chain, plus helpers to bind anchor slots
///          and form relative `DemandBuiltSlice` offsets.
/// @tparam PremiseCap Maximum number of premises accepted.
/// @tparam BoundCap Maximum number of bound variables accepted.
/// @invariant Spans alias the parsed `rule` text; zero heap allocations.
template <int32_t PremiseCap, int32_t BoundCap>
struct ParsedImplicationChain {
    /// @brief Original rule span.
    StrSpan rule;
    /// @brief Extracted premise spans in chain order.
    StrSpan premises[PremiseCap];
    /// @brief Bound variable tokens in binder order.
    StrSpan bound[BoundCap];
    /// @brief Innermost head span.
    StrSpan head;
    /// @brief Number of parsed premises.
    int32_t premiseCount = 0;
    /// @brief Number of bound variables.
    int32_t boundCount = 0;
    /// @brief Whether the last `parse` met more premises than `PremiseCap`.
    bool premisesOverflow = false;

    /// @brief Parse a full-bind implication chain within template capacities.
    /// @details Resets counts and walks `ce::disintegrateImplicationSpans`, rejecting any chain
    ///          that overflows `PremiseCap` premises or `BoundCap` bound variables, and records
    ///          in `premisesOverflow` whether the premises overflowed. A caller whose
    ///          `PremiseCap` is the storage cap of a rule asserts that they never do.
    /// @param ruleText Rule text to decompose.
    /// @return True when every premise and bound variable fits capacity.
    /// @invariant Pure apart from populating this struct's slices; zero allocations.
    bool parse(StrSpan ruleText) {
        rule = ruleText;
        premiseCount = 0;
        boundCount = 0;
        bool fits = true;
        int32_t premisesSeen = 0;
        ce::disintegrateImplicationSpans(ruleText, head, [&](StrSpan key, const StrSpan* variables, int32_t variableN) {
            ++premisesSeen;
            if (!fits || premiseCount == PremiseCap || boundCount + variableN > BoundCap) {
                fits = false;
                return;
            }
            premises[premiseCount++] = key;
            for (int32_t v = 0; v < variableN; ++v) bound[boundCount++] = variables[v];
        });
        premisesOverflow = premisesSeen > PremiseCap;
        return fits;
    }

    /// @brief Parse a rule implication chain and assert that premise storage never overflowed.
    /// @details Delegates to `parse` and asserts `!premisesOverflow` on failure; bound-variable
    ///          overflow still returns `false`.
    /// @param ruleText Rule text to decompose.
    /// @return True when every premise and bound variable fits capacity.
    /// @invariant Zero allocations; asserts rule premise count stays within `PremiseCap`.
    bool parseChecked(StrSpan ruleText) {
        if (parse(ruleText)) return true;
        assert(!premisesOverflow
            && "ParsedImplicationChain::parseChecked: a rule holds at most the storage cap of premises");
        return false;
    }

    /// @brief Find the binder position of @p token, or -1 if unbound.
    /// @details Linear scan across `bound[0 .. boundCount - 1]`.
    /// @param token Token to locate.
    /// @return Index below `boundCount`, or -1.
    /// @invariant Pure; zero allocations.
    int32_t boundIndex(StrSpan token) const {
        for (int32_t b = 0; b < boundCount; ++b)
            if (equalSpans(bound[b], token)) return b;
        return -1;
    }

    /// @brief Offset slice of @p part relative to `rule`.
    /// @details Computes byte offset `part.ptr - rule.ptr` and preserves `part.len`.
    /// @param part Sub-span within `rule`.
    /// @return Offset and byte length inside `rule`.
    /// @invariant Pure; `@p part` aliases `rule`.
    DemandBuiltSlice sliceOf(StrSpan part) const {
        return DemandBuiltSlice{ static_cast<int32_t>(part.ptr - rule.ptr), part.len };
    }

    /// @brief Locate the anchor premise and mark bound anchor-slot variables.
    /// @details Scans parsed premises for positive atoms with core @p anchorName. When
    ///          @p strictDistinctBound is true (`analyzeDemandBuiltRule`, `analyzeBracketLemma`),
    ///          at most one anchor premise is permitted and all of its arguments must be distinct
    ///          bound variables; when false (`analyzeGatedOrRule`), unbound or repeated anchor
    ///          positions are skipped. When @p anchorArgs is non-null, arity must equal @p anchorN.
    /// @param anchorName Anchor predicate core name.
    /// @param strictDistinctBound Require at most one anchor premise and distinct bound slot tokens.
    /// @param anchorArgs Optional bare anchor arguments (verified against premise arity when non-null).
    /// @param anchorN Number of @p anchorArgs.
    /// @param isSlot Output flags per bound variable marking anchor slots.
    /// @param slotValues Optional output anchor values per bound slot.
    /// @param outAnchorPremise Receives anchor premise index, or -1 if absent.
    /// @param outAnchorArgs Optional array receiving extracted anchor premise arguments.
    /// @param outAnchorArgN Optional count of arguments written to @p outAnchorArgs.
    /// @return False on malformed or conflicting anchor premise; true otherwise (including absent anchor).
    /// @invariant Pure apart from output buffers; zero heap allocations.
    bool bindAnchorPremise(StrSpan anchorName, bool strictDistinctBound, const StrSpan* anchorArgs,
        int32_t anchorN, bool* isSlot, StrSpan* slotValues, int32_t& outAnchorPremise,
        StrSpan* outAnchorArgs = nullptr, int32_t* outAnchorArgN = nullptr) const {
        outAnchorPremise = -1;
        for (int32_t p = 0; p < premiseCount; ++p) {
            if (!isPositiveFlatAtom(premises[p])
                || !equalSpans(extractExpressionSpan(premises[p]), anchorName)) continue;
            if (strictDistinctBound && outAnchorPremise >= 0) return false;
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(premises[p], arguments, ExecutionParameters::MAX_ARITY);
            if (anchorArgs != nullptr && argN != anchorN) return false;
            for (int32_t i = 0; i < argN; ++i) {
                const int32_t b = boundIndex(arguments[i]);
                if (strictDistinctBound) {
                    if (b < 0 || isSlot[b]) return false;
                } else if (b < 0) {
                    continue;
                }
                isSlot[b] = true;
                if (slotValues != nullptr && anchorArgs != nullptr) slotValues[b] = anchorArgs[i];
            }
            if (outAnchorArgs != nullptr) {
                for (int32_t i = 0; i < argN; ++i) outAnchorArgs[i] = arguments[i];
                if (outAnchorArgN != nullptr) *outAnchorArgN = argN;
            }
            outAnchorPremise = p;
        }
        return true;
    }
};

/// @brief Populate the shared rule, carrier, premise, bound-slot, and head fields
///        of a `DemandBuiltRule`.
/// @details Copies `chain.rule`, `carrier`, premise slices, bound-variable slices, anchor-slot
///          values, and `head` slice into @p out while zeroing witness, trigger, and equality
///          introduction signal fields. Shared across `analyzeGatedOrRule`,
///          `analyzeEqualityIntroductionRule` and `analyzeDemandBuiltRule`. Every text must fit
///          its buffer (asserted): the rule `kDemandBuiltRuleTextCap`, the carrier and the
///          anchor values `kDemandBuiltTextCap`.
/// @param chain Parsed implication chain whose spans belong to `chain.rule`.
/// @param carrier Carrier statement text.
/// @param kind Parsed rule kind.
/// @param isSlot Optional per-bound-variable anchor-slot flags (null when none).
/// @param slotValues Optional anchor values for flagged slots.
/// @param out Destination `DemandBuiltRule` record.
/// @param resetTemplates Reset witness and trigger template counts to zero.
/// @return Nothing.
/// @invariant Pure apart from filling @p out; zero heap allocations.
inline void populateDemandBuiltRuleCommon(
    const ParsedImplicationChain<kDemandBuiltPremiseCap, kDemandBuiltBoundCap>& chain,
    StrSpan carrier, DemandBuiltKind kind, const bool* isSlot, const StrSpan* slotValues,
    DemandBuiltRule& out, bool resetTemplates = true) {
    out.kind = kind;
    copyFixedText(out.text, out.textLength, chain.rule, kDemandBuiltRuleTextCap);
    copyFixedText(out.carrier, out.carrierLength, carrier, kDemandBuiltTextCap);
    out.premiseCount = chain.premiseCount;
    for (int32_t p = 0; p < chain.premiseCount; ++p) out.premises[p] = chain.sliceOf(chain.premises[p]);
    out.boundCount = chain.boundCount;
    out.anchorValuesLength = 0;
    for (int32_t b = 0; b < chain.boundCount; ++b) {
        out.bound[b] = chain.sliceOf(chain.bound[b]);
        out.fixedValue[b] = DemandBuiltSlice{ out.anchorValuesLength, 0 };
        if (isSlot == nullptr || !isSlot[b]) continue;
        assert(out.anchorValuesLength + slotValues[b].len < kDemandBuiltTextCap
            && "populateDemandBuiltRuleCommon: anchor values exceed their capacity");
        std::memcpy(out.anchorValues + out.anchorValuesLength, slotValues[b].ptr,
            static_cast<std::size_t>(slotValues[b].len));
        out.fixedValue[b].length = slotValues[b].len;
        out.anchorValuesLength += slotValues[b].len;
    }
    out.head = chain.sliceOf(chain.head);
    if (resetTemplates) out.clearTemplates();
    out.firingDisintegrates = false;
    out.firingAllowsOrDisintegration = false;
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
    bool negated = false;
    StrSpan body;
    StrSpan core;
    if (!parseFlatAtomHeader(text, negated, body, core)) return false;
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(body, arguments, ExecutionParameters::MAX_ARITY);
    FixedTextWriter writer{ out, cap };
    if (negated != toggleNegation) writer.appendChar('!');
    writer.appendChar('(');
    writer.append(core);
    writer.appendChar('[');
    for (int32_t j = 0; j < argumentN; ++j) {
        for (int32_t c = 0; c < arguments[j].len; ++c)
            if (arguments[j].ptr[c] == '(' || arguments[j].ptr[c] == '[') return false;
        int32_t i = 0;
        while (i < n && !equalSpans(from[i], arguments[j])) ++i;
        if (i == n) return false;
        if (j > 0) writer.appendChar(',');
        writer.append(to[i]);
    }
    writer.append(StrSpan("])", 2));
    length = writer.length;
    return true;
}

/// @brief 2-bit Bloom mask for an expression core name inside `DemandBuiltRuleRegistry`.
/// @details Two bits of the core name's FNV-1a hash, so a registry scan can skip a rule
///          whose premise cores cannot match.
/// @param core Extracted core name of a positive atom.
/// @return 64-bit mask with two bits set.
/// @invariant Pure; mints and allocates nothing.
inline uint64_t demandBuiltCoreBloomMask(StrSpan core) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (int32_t i = 0; i < core.len; ++i) {
        h ^= static_cast<unsigned char>(core.ptr[i]);
        h *= 1099511628211ull;
    }
    const uint32_t b1 = static_cast<uint32_t>(h & 63u);
    const uint32_t b2 = static_cast<uint32_t>((h >> 6) & 63u);
    return (uint64_t{1} << b1) | (uint64_t{1} << b2);
}

/// @brief O(headLen) tail extractor for flat-head implication rules.
///
/// @details
/// For an implication `(>[...](prem)...(head))` whose innermost `head` is a
/// flat atom `(core[args])` or `!(core[args])` containing no nested parens,
/// returns `true` and sets `headOut` to `head` without scanning leading
/// premises. Returns `false` for non-flat heads or uncertain syntax so callers
/// fall back to `ce::disintegrateImplicationSpans`.
///
/// @param rule    The implication rule text.
/// @param headOut Receives the innermost head span when `true` is returned.
/// @return True iff `headOut` is guaranteed to equal `disintegrateImplicationSpans`'s head.
/// @invariant Pure; zero allocations.
inline bool extractImplicationTailHeadSpan(StrSpan rule, StrSpan& headOut) noexcept {
    StrSpan cur = rule;
    int32_t peeled = 0;
    while (cur.len >= 6 && cur.ptr[0] == '(' && cur.ptr[1] == '>' && cur.ptr[2] == '[') {
        if (cur.ptr[cur.len - 1] != ')') return false;
        int32_t pos = 3;
        while (pos < cur.len && cur.ptr[pos] != ']') {
            if (cur.ptr[pos] == '[' || cur.ptr[pos] == '(' || cur.ptr[pos] == ')') return false;
            ++pos;
        }
        if (pos >= cur.len || cur.ptr[pos] != ']') return false;
        ++pos; // Skip past ']' of binder list.

        const int32_t childrenEnd = cur.len - 1;
        int32_t childCount = 0;
        int32_t lastChildStart = -1;
        int32_t lastChildEnd = -1;
        while (pos < childrenEnd) {
            const int32_t childStart = pos;
            if (cur.ptr[pos] == '!') ++pos;
            if (pos >= childrenEnd || cur.ptr[pos] != '(') return false;
            int32_t depth = 1;
            ++pos;
            while (pos < childrenEnd && depth > 0) {
                const char ch = cur.ptr[pos++];
                if (ch == '(') ++depth;
                else if (ch == ')') --depth;
            }
            if (depth != 0) return false;
            ++childCount;
            lastChildStart = childStart;
            lastChildEnd = pos;
        }
        if (pos != childrenEnd || childCount < 2) return false;
        ++peeled;
        cur = StrSpan(cur.ptr + lastChildStart, lastChildEnd - lastChildStart);
    }
    if (peeled == 0) return false;

    // Validate that the innermost tail is a single flat atom `(core[...])` or `!(core[...])`.
    if (!validateFlatBracketAtom(cur, true, false, true)) return false;
    headOut = cur;
    return true;
}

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
    if (rule.len < 4 || !startsWithSpan(rule, "(>[", 3)) return false;
    StrSpan head;
    if (!extractImplicationTailHeadSpan(rule, head))
        ce::disintegrateImplicationSpans(rule, head, [](StrSpan, const StrSpan*, int32_t) {});
    return lookupCompiledEntityOfCategory(definitions, head, EntityCategory::Or) != nullptr;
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
    if (rule.len < 4 || !startsWithSpan(rule, "(>[", 3)) return false;
    bool fact = false;
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [&](StrSpan key, const StrSpan*, int32_t) {
        if (key.len < 3) return;
        if (isPositiveFlatAtom(key) && equalSpans(extractExpressionSpan(key), anchorName)) return;
        if (startsWithSpan(key, "(in[", 4)) return;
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
    FixedTextWriter writer{ out, cap };
    int32_t i = 0;
    while (i < text.len) {
        const char c = text.ptr[i];
        writer.appendChar(c);
        ++i;
        if (c != '[' && c != ',') continue;
        int32_t j = i;
        while (j < text.len && text.ptr[j] != ',' && text.ptr[j] != ']') ++j;
        const StrSpan token(text.ptr + i, j - i);
        int k = 0;
        if (startsWithSpan(token, "u_", 2) && parseDigitRunToInt(token.ptr + 2, token.len - 2, k)) {
            assert(k >= 1 && k <= argN && "groundOrParameters: a parameter beyond the head's arity");
            writer.append(args[k - 1]);
        } else {
            writer.append(token);
        }
        i = j;
    }
    return writer.length;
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
/// @invariant Pure; allocates nothing; copies fit `kDemandBuiltRuleTextCap`
///            and gates `kDemandBuiltTextCap` (asserted).
/// @see hasPositiveOrHead, groundOrParameters, GatedOrCopyRegistry.
inline int32_t buildGatedOrCopies(StrSpan rule, const CompiledDefinitionRegistry& definitions,
    char (*copies)[kDemandBuiltRuleTextCap], int32_t* copyLengths,
    char (*gates)[kDemandBuiltTextCap], int32_t* gateLengths, int32_t cap) {
    StrSpan head;
    ce::disintegrateImplicationSpans(rule, head, [](StrSpan, const StrSpan*, int32_t) {});
    assert(isPositiveFlatAtom(head) && "buildGatedOrCopies: the head is a positive expression");
    const StaticLogicalEntity* entity = lookupCompiledEntityOfCategory(definitions, head, EntityCategory::Or);
    assert(entity != nullptr && "buildGatedOrCopies: the head is a compiled OR");
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    const int32_t parameterN = getArgsSpans(entity->signature, parameters, ExecutionParameters::MAX_ARITY);
    for (int32_t k = 0; k < parameterN; ++k) {
        char expected[16];
        const int length = std::snprintf(expected, sizeof expected, "u_%d", k + 1);
        assert(equalSpans(parameters[k], StrSpan(expected, length))
            && "buildGatedOrCopies: the OR's parameters are u_1..u_n in order");
        (void)length;
    }
    const int32_t elementN = entity->elements.size();
    assert(elementN >= 2 && elementN <= cap && "buildGatedOrCopies: disjunct count beyond the capacity");
    const int32_t prefixLength = static_cast<int32_t>(head.ptr - rule.ptr);
    const int32_t suffixLength = rule.len - prefixLength - head.len;
    for (int32_t e = 0; e < elementN; ++e) {
        const StrSpan element = entity->elements[e];
        const bool negated = !element.empty() && element.ptr[0] == '!';
        int32_t g = 0;
        if (!negated) gates[e][g++] = '!';
        const int32_t bodyLength = element.len - (negated ? 1 : 0);
        assert(g + bodyLength < kDemandBuiltTextCap && "buildGatedOrCopies: gate exceeds its capacity");
        std::memcpy(gates[e] + g, element.ptr + (negated ? 1 : 0), static_cast<std::size_t>(bodyLength));
        g += bodyLength;
        gateLengths[e] = g;
        char ground[kDemandBuiltTextCap];
        const int32_t groundLength = groundOrParameters(StrSpan(gates[e], g), head, ground, kDemandBuiltTextCap);
        FixedTextWriter writer{ copies[e], kDemandBuiltRuleTextCap };
        writer.append(rule.ptr, prefixLength);
        writer.append(StrSpan("(>[]", 4));
        writer.append(ground, groundLength);
        writer.append(head);
        writer.appendChar(')');
        writer.append(head.ptr + head.len, suffixLength);
        copyLengths[e] = writer.length;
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
/// @return True when the rule's bound variables fit `kDemandBuiltBoundCap`,
///         its anchor premise has the anchor's arity and every disjunct
///         renames onto the head's arguments; false leaves the rule without
///         case builds. The premises (up to the storage cap of a rule) and
///         the rule's text (`kDemandBuiltRuleTextCap`) always fit (asserted).
/// @note On @c false return, @p out is unspecified.
/// @invariant Pure; allocates nothing.
/// @see analyzeDemandBuiltRule, matchDemandBuiltTemplatePartial.
inline bool analyzeGatedOrRule(StrSpan rule, StrSpan carrier, const CompiledDefinitionRegistry& definitions,
    StrSpan anchorName, const StrSpan* anchorArgs, int32_t anchorN, DemandBuiltRule& out) {
    ParsedImplicationChain<kDemandBuiltPremiseCap, kDemandBuiltBoundCap> chain;
    if (!chain.parseChecked(rule)) return false;
    assert(isPositiveFlatAtom(chain.head) && "analyzeGatedOrRule: the head is a positive expression");
    const StaticLogicalEntity* entity = lookupCompiledEntityOfCategory(definitions, chain.head, EntityCategory::Or);
    assert(entity != nullptr && "analyzeGatedOrRule: the head is a compiled OR");
    bool isSlot[kDemandBuiltBoundCap] = {};
    StrSpan slotValue[kDemandBuiltBoundCap];
    int32_t anchorPremise = -1;
    if (!chain.bindAnchorPremise(anchorName, false, anchorArgs, anchorN, isSlot, slotValue, anchorPremise))
        return false;
    assert(anchorPremise >= 0 && "analyzeGatedOrRule: a gated rule holds the anchor premise");
    populateDemandBuiltRuleCommon(chain, carrier, DemandBuiltKind::OrHead, isSlot, slotValue, out);
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    int32_t parameterN = 0;
    if (!bindDemandBuiltEntityArgs(*entity, chain.head, parameters, headArguments, parameterN)) return false;
    for (const StrSpan elementText : entity->elements) {
        char leaf[kDemandBuiltTextCap];
        int32_t leafLength = 0;
        if (!demandBuiltRename(elementText, parameters, headArguments, parameterN, false,
                leaf, kDemandBuiltTextCap, leafLength)
            || !out.appendTrigger(StrSpan(leaf, leafLength), DemandBuiltTrigger::CaseDemand, false, false))
            return false;
    }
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
    if (rule.len < 4 || !startsWithSpan(rule, "(>[", 3)) return false;
    ParsedImplicationChain<kDemandBuiltPremiseCap, kDemandBuiltBoundCap> chain;
    if (!chain.parseChecked(rule)) return false;
    if (chain.premiseCount == 0) return false;
    for (int32_t p = 0; p < chain.premiseCount; ++p)
        if (chain.premises[p].len < 5 || !startsWithSpan(chain.premises[p], "(=[", 3)) return false;
    const StaticLogicalEntity* entity = lookupCompiledEntityOfCategory(definitions, chain.head, EntityCategory::Or);
    if (entity == nullptr) return false;
    if (!demandBuiltNamesEvery(chain.head, chain.bound, chain.boundCount)) return false;

    // Whether the premises are the ordered conjuncts of one disjunct.
    const auto matchesDisjunct = [&](StrSpan disjunct) {
        int32_t next = 0;
        DemandBuiltEntityFrame frames[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
        int32_t sp = -1;

        auto pushOrCheckLeaf = [&](StrSpan text) -> bool {
            const StaticLogicalEntity* conjunction =
                lookupCompiledEntityOfCategory(definitions, text, EntityCategory::And);
            if (conjunction == nullptr) {
                const bool matched = next < chain.premiseCount && equalSpans(chain.premises[next], text);
                ++next;
                return matched;
            }
            pushDemandBuiltEntityFrame(frames, sp, *conjunction, text);
            return true;
        };

        if (!pushOrCheckLeaf(disjunct)) return false;
        while (sp >= 0) {
            DemandBuiltEntityFrame& frame = frames[sp];
            bool descended = false;
            while (frame.elementIndex < frame.elementCount) {
                char conjunct[kDemandBuiltTextCap];
                int32_t conjunctLength = 0;
                if (!demandBuiltRename(frame.entity->elements[frame.elementIndex++],
                        frame.parameters, frame.arguments, frame.parameterCount, false,
                        conjunct, kDemandBuiltTextCap, conjunctLength)) {
                    return false;
                }
                const int32_t prevSp = sp;
                if (!pushOrCheckLeaf(StrSpan(conjunct, conjunctLength))) return false;
                if (sp != prevSp) {
                    descended = true;
                    break;
                }
            }
            if (!descended) --sp;
        }
        return next == chain.premiseCount;
    };
    // The head's OR levels, renamed onto their instances' arguments.
    DemandBuiltEntityFrame orFrames[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t orSp = -1;
    bool introduces = false;
    pushDemandBuiltEntityFrame(orFrames, orSp, *entity, chain.head);
    while (orSp >= 0 && !introduces) {
        DemandBuiltEntityFrame& frame = orFrames[orSp];
        bool descended = false;
        while (frame.elementIndex < frame.elementCount && !introduces) {
            char leaf[kDemandBuiltTextCap];
            int32_t leafLength = 0;
            if (!demandBuiltRename(frame.entity->elements[frame.elementIndex++],
                    frame.parameters, frame.arguments, frame.parameterCount, false,
                    leaf, kDemandBuiltTextCap, leafLength)) {
                continue;
            }
            const StrSpan leafSpan(leaf, leafLength);
            const StaticLogicalEntity* child =
                lookupCompiledEntityOfCategory(definitions, leafSpan, EntityCategory::Or);
            if (child != nullptr) {
                pushDemandBuiltEntityFrame(orFrames, orSp, *child, leafSpan);
                descended = true;
                break;
            }
            introduces = matchesDisjunct(leafSpan);
        }
        if (!descended) --orSp;
    }
    if (!introduces) return false;

    assert(2 * chain.head.len + 1 < kDemandBuiltTriggerTextCap
        && "analyzeEqualityIntroductionRule: trigger templates exceed their capacity");
    populateDemandBuiltRuleCommon(chain, carrier, DemandBuiltKind::EqualityIntroduction, nullptr, nullptr, out);
    out.appendTrigger(chain.head, DemandBuiltTrigger::Goal, false, true);
    char negated[kDemandBuiltTextCap + 1];
    negated[0] = '!';
    std::memcpy(negated + 1, chain.head.ptr, static_cast<std::size_t>(chain.head.len));
    out.appendTrigger(StrSpan(negated, chain.head.len + 1), DemandBuiltTrigger::Negation, false, true);
    return true;
}

/// @brief Decide whether an installed local rule is a demand-built purely-negative
///        contrapositive and parse it.
///
/// @details
/// D-1164. Qualifies a full-bind
/// implication chain of the block's own definitions (no anchor premise, at
/// least one fixed `u_` argument in the head) over two or more distinct bound
/// variables whose head is a negated non-equality flat atomic statement
/// `!(P[...])` naming every bound variable (e.g. `fXY` domain contrapositive
/// `(>[1]!(in[1,u_D])(>[2](in[2,u_1])!(in2[1,2,u_F])))`, `identity`
/// contrapositive `(>[1](in[1,u_1])(>[2]!(=[1,2])!(in2[1,2,u_id])))`,
/// `limitSequence` contrapositive `(>[1,2]!(in2[1,2,u_G])!(in2[1,2,u_F]))`),
/// and whose premises are each either a negative flat atom `!(...)` or a
/// typing `(in[v,u_S])` of a bound variable `v` in a fixed `u_` set, with at
/// least one negative premise. Closed theorem rules (no `u_` head argument or
/// carrying an anchor premise), rules with fewer than two bound variables,
/// negated-equality heads `!(=[...])`, and compound non-atomic heads stay
/// eager.
///
/// On true, @p out holds a copy of the rule and its carrier, the premise,
/// bound-variable and head slices (no anchor slot), and two trigger templates:
/// the negated head (`Goal`) and its positive complement `(P[...])`
/// (`Refutation`, fired by a known positive fact for contradiction or a live
/// OR disjunct for refutation).
///
/// @param rule        The installed rule's text.
/// @param carrier     The statement whose expansion produced it.
/// @param definitions The compiled definitions (to keep non-atomic compound heads eager).
/// @param out         Receives the parsed rule on true.
/// @return True when @p rule is a demand-built negated contrapositive.
/// @invariant Pure; mints and allocates nothing. Fits within fixed text and
///            trigger capacities before writing @p out.
/// @see analyzeDemandBuiltRule, analyzeEqualityIntroductionRule,
///      D-1164.
inline bool analyzeNegatedContrapositiveRule(StrSpan rule, StrSpan carrier,
    const CompiledDefinitionRegistry& definitions, DemandBuiltRule& out) {
    if (rule.len < 4 || !startsWithSpan(rule, "(>[", 3)) return false;
    if (rule.len >= kDemandBuiltTextCap || carrier.len >= kDemandBuiltTextCap) return false;
    ParsedImplicationChain<kDemandBuiltPremiseCap, kDemandBuiltBoundCap> chain;
    if (!chain.parse(rule) || chain.premiseCount < 1 || chain.boundCount < 2) return false;
    for (int32_t b = 0; b < chain.boundCount; ++b) {
        for (int32_t c = 0; c < b; ++c) {
            if (equalSpans(chain.bound[b], chain.bound[c])) return false;
        }
    }

    const auto isFlatAtomArgs = [&](StrSpan body, StrSpan* argsOut, int32_t& argNOut) -> bool {
        if (body.len < 4 || body.ptr[0] != '(' || body.ptr[body.len - 1] != ')') return false;
        if (body.ptr[1] == '&' || body.ptr[1] == '>') return false;
        argNOut = getArgsSpans(body, argsOut, ExecutionParameters::MAX_ARITY);
        if (argNOut <= 0) return false;
        for (int32_t a = 0; a < argNOut; ++a) {
            if (argsOut[a].len == 0) return false;
            for (int32_t c = 0; c < argsOut[a].len; ++c) {
                const char ch = argsOut[a].ptr[c];
                if (ch == '(' || ch == ')' || ch == '[' || ch == ']' || ch == '!') return false;
            }
            if (chain.boundIndex(argsOut[a]) < 0 && !startsWithSpan(argsOut[a], "u_", 2)) return false;
        }
        return true;
    };

    bool headNeg = false;
    StrSpan headBody;
    StrSpan headCore;
    if (!parseFlatAtomHeader(chain.head, headNeg, headBody, headCore) || !headNeg) return false;
    if (equalSpans(headCore, StrSpan("=", 1)) || startsWithSpan(headCore, "Anchor", 6)) return false;
    const StaticLogicalEntity* headEntity = definitions.staticImage().compiledEntity(headCore);
    if (headEntity != nullptr && headEntity->category != EntityCategory::Atomic) return false;
    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
    int32_t headArgN = 0;
    if (!isFlatAtomArgs(headBody, headArgs, headArgN)) return false;
    bool hasFixedU = false;
    for (int32_t a = 0; a < headArgN; ++a) {
        if (startsWithSpan(headArgs[a], "u_", 2)) {
            hasFixedU = true;
            break;
        }
    }
    if (!hasFixedU) return false;
    if (!demandBuiltNamesEvery(chain.head, chain.bound, chain.boundCount)) return false;

    bool hasNegativePremise = false;
    for (int32_t p = 0; p < chain.premiseCount; ++p) {
        bool premNeg = false;
        StrSpan premBody;
        StrSpan premCore;
        if (!parseFlatAtomHeader(chain.premises[p], premNeg, premBody, premCore)) return false;
        if (startsWithSpan(premCore, "Anchor", 6)) return false;
        StrSpan premArgs[ExecutionParameters::MAX_ARITY];
        int32_t premArgN = 0;
        if (!isFlatAtomArgs(premBody, premArgs, premArgN)) return false;
        if (premNeg) {
            hasNegativePremise = true;
            continue;
        }
        if (!equalSpans(premCore, StrSpan("in", 2)) || premArgN != 2
            || chain.boundIndex(premArgs[0]) < 0 || !startsWithSpan(premArgs[1], "u_", 2)) {
            return false;
        }
    }
    if (!hasNegativePremise) return false;
    if (2 * chain.head.len >= kDemandBuiltTriggerTextCap) return false;

    populateDemandBuiltRuleCommon(chain, carrier, DemandBuiltKind::NegatedContrapositive, nullptr, nullptr, out, true);
    out.appendTrigger(chain.head, DemandBuiltTrigger::Goal, false, true);
    out.appendTrigger(headBody, DemandBuiltTrigger::Refutation, false, true);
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
/// @param definitions The compiled definitions (existences, ORs, operator configs).
/// @param anchorName  The anchor predicate's name.
/// @param anchorArgs  The block's anchor arguments (bare names).
/// @param anchorN     Their number.
/// @param out         Receives the parsed rule on true.
/// @return True when the rule is demand-built.
/// @note On @c false return, @p out is unspecified.
/// @invariant Pure; mints and allocates nothing.
/// @see matchDemandBuiltWitness, matchDemandBuiltTemplate, DemandBuiltRuleRegistry.
inline bool analyzeDemandBuiltRule(StrSpan rule, StrSpan carrier,
    const CompiledDefinitionRegistry& definitions, StrSpan anchorName, const StrSpan* anchorArgs,
    int32_t anchorN, DemandBuiltRule& out) {
    // An equality introduction or local negated contrapositive is decided without the anchor.
    if (analyzeEqualityIntroductionRule(rule, carrier, definitions, out)) return true;
    if (analyzeNegatedContrapositiveRule(rule, carrier, definitions, out)) return true;
    if (anchorN == 0 || rule.len < 4 || !startsWithSpan(rule, "(>[", 3)) return false;
    const auto isAnchor = [&](StrSpan argument) {
        return startsWithSpan(argument, "u_", 2)
            && spanListContains(anchorArgs, anchorN, stripUPrefixSpan(argument));
    };
    ParsedImplicationChain<kDemandBuiltPremiseCap, kDemandBuiltBoundCap> chain;
    if (!chain.parseChecked(rule)) return false;

    // The anchor premise: at most one, the anchor predicate over distinct
    // bound variables, each fixed to the anchor argument at its position.
    int32_t anchorPremise = -1;
    bool isSlot[kDemandBuiltBoundCap] = {};
    StrSpan slotValue[kDemandBuiltBoundCap];
    if (!chain.bindAnchorPremise(anchorName, true, anchorArgs, anchorN, isSlot, slotValue, anchorPremise))
        return false;

    // An anchor argument or an anchor slot.
    const auto anchorOrSlot = [&](StrSpan argument) {
        const int32_t b = chain.boundIndex(argument);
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
    for (int32_t p = 0; p < chain.premiseCount; ++p) {
        if (p == anchorPremise) continue;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const StrSpan premise = chain.premises[p];
        if (premise.len >= 5 && startsWithSpan(premise, "(in[", 4)) {
            if (getArgsSpans(premise, arguments, ExecutionParameters::MAX_ARITY) != 2) return false;
            const int32_t b = chain.boundIndex(arguments[0]);
            if (b < 0 || isSlot[b] || spanListContains(constrained, constrainedN, arguments[0])
                || !anchorOrSlot(arguments[1]))
                return false;
            typed[typedN++] = arguments[0];
            constrained[constrainedN++] = arguments[0];
            continue;
        }
        // A relation bound: a positive premise of a configured relation (two
        // inputs, no output, not symmetric) holding one bound variable, at an
        // input index, and an anchor argument or a slot everywhere else.
        if (!isPositiveFlatAtom(premise)) return false;
        const StaticCoreConfig* relation = definitions.staticImage().coreConfig(extractExpressionSpan(premise));
        if (relation == nullptr || relation->inputIndices.size() != 2 || !relation->outputIndices.empty()
            || relation->symmetric) return false;
        const int32_t argumentN = getArgsSpans(premise, arguments, ExecutionParameters::MAX_ARITY);
        int32_t free = -1;
        for (int32_t j = 0; j < argumentN; ++j) {
            if (anchorOrSlot(arguments[j])) continue;
            if (chain.boundIndex(arguments[j]) < 0 || free >= 0) return false;
            free = j;
        }
        if (free < 0 || spanListContains(constrained, constrainedN, arguments[free])) return false;
        bool atInput = false;
        for (const int32_t index : relation->inputIndices) atInput = atInput || index == free;
        if (!atInput) return false;
        constrained[constrainedN++] = arguments[free];
        ++boundedN;
    }
    int32_t slotN = 0;
    for (int32_t b = 0; b < chain.boundCount; ++b) slotN += isSlot[b] ? 1 : 0;
    if (constrainedN < 1 || slotN + constrainedN != chain.boundCount) return false;

    // Head: a positive existence or OR of the definitions.
    const StaticLogicalEntity* entity = lookupCompiledEntity(definitions, chain.head);
    if (entity == nullptr) return false;
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    StrSpan headArguments[ExecutionParameters::MAX_ARITY];
    int32_t parameterN = 0;
    if (!bindDemandBuiltEntityArgs(*entity, chain.head, parameters, headArguments, parameterN)) return false;

    if (entity->category == EntityCategory::Or) {
        // Relation bounds serve the operator totality only; an OR head needs
        // two typed variables (D-597).
        if (boundedN > 0 || constrainedN < 2) return false;
        // Every head argument is a typed variable, a slot or an anchor
        // argument, and every typed variable occurs.
        for (int32_t j = 0; j < parameterN; ++j)
            if (chain.boundIndex(headArguments[j]) < 0 && !isAnchor(headArguments[j])) return false;
        for (int32_t q = 0; q < typedN; ++q)
            if (!spanListContains(headArguments, parameterN, typed[q])) return false;
        out.clearTemplates();
        for (const StrSpan element : entity->elements) {
            bool negatedLeaf = false;
            StrSpan leafBody, leafCore;
            if (!parseFlatAtomHeader(element, negatedLeaf, leafBody, leafCore)) return false;
            const StaticLogicalEntity* leafEntity = definitions.staticImage().compiledEntity(leafCore);
            if (leafEntity != nullptr && leafEntity->category == EntityCategory::Or) return false;
            char leaf[kDemandBuiltTextCap];
            int32_t leafLength = 0;
            if (!demandBuiltRename(element, parameters, headArguments, parameterN, false,
                                   leaf, kDemandBuiltTextCap, leafLength)
                || !demandBuiltNamesEvery(StrSpan(leaf, leafLength), typed, typedN)) return false;
            char complement[kDemandBuiltTextCap];
            int32_t complementLength = 0;
            const bool renamed = demandBuiltRename(StrSpan(leaf, leafLength), headArguments, headArguments,
                parameterN, true, complement, kDemandBuiltTextCap, complementLength);
            assert(renamed && "analyzeDemandBuiltRule: a disjunct renames onto its own arguments");
            out.appendTrigger(StrSpan(complement, complementLength), DemandBuiltTrigger::Refutation, true, true);
            out.appendTrigger(StrSpan(leaf, leafLength), DemandBuiltTrigger::CaseDemand, true, true);
            if (negatedLeaf || leafEntity == nullptr || leafEntity->category != EntityCategory::And) continue;
            // The refutation compacts of an and disjunct refute it through
            // each conjunct's complement.
            if (!leafEntity->conjunctionRefutationsPrepared) return false;
            StrSpan andParameters[ExecutionParameters::MAX_ARITY];
            StrSpan leafArguments[ExecutionParameters::MAX_ARITY];
            int32_t andN = 0;
            if (!bindDemandBuiltEntityArgs(*leafEntity, StrSpan(leaf, leafLength), andParameters, leafArguments, andN))
                return false;
            for (const StaticStrPair& row : leafEntity->conjunctionRefutations) {
                char refuter[kDemandBuiltTextCap];
                int32_t refuterLength = 0;
                if (!demandBuiltRename(row.first, andParameters, leafArguments, andN, true,
                                       refuter, kDemandBuiltTextCap, refuterLength)
                    || !demandBuiltNamesEvery(StrSpan(refuter, refuterLength), typed, typedN)) return false;
                out.appendTrigger(StrSpan(refuter, refuterLength), DemandBuiltTrigger::Refutation, true, true);
            }
        }
        out.appendTrigger(chain.head, DemandBuiltTrigger::Goal, true, true);
        populateDemandBuiltRuleCommon(chain, carrier, DemandBuiltKind::OrHead, isSlot, slotValue, out, false);
        return true;
    }

    // An existence head: the operator totality or the defined-witness
    // existence; the anchor slots of an anchor premise stand for their
    // anchor arguments.
    if (entity->category != EntityCategory::Existence) return false;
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

    const int32_t elementN = entity->elements.size();
    // Every element must be positive and all local placeholders must collapse
    // to a single witness name.
    StrSpan witnessName;
    for (int32_t e = 0; e < elementN; ++e) {
        const StrSpan element = entity->elements[e];
        if (!isPositiveFlatAtom(element)) return false;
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

    // Operator totality, two or more constrained variables: one operator
    // application holding the witness at an output and the constrained
    // variables at its inputs, plus at most one typing of the witness.
    const auto operatorTotality = [&]() -> bool {
        int32_t operatorElement = -1;
        int32_t typingElements = 0;
        for (int32_t e = 0; e < elementN; ++e) {
            const StrSpan element = entity->elements[e];
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(element, arguments, ExecutionParameters::MAX_ARITY);
            const StrSpan core = extractExpressionSpan(element);
            bool local = false;
            if (equalSpans(core, StrSpan("in", 2)) && argumentN == 2 && equalSpans(arguments[0], witnessName)) {
                const StrSpan set = mapped(arguments[1], local);
                if (local || !anchorOrSlot(set) || ++typingElements > 1) return false;
                continue;
            }
            if (!definitions.staticImage().isOperator(core)
                || definitions.staticImage().coreConfig(core) == nullptr || operatorElement >= 0)
                return false;
            operatorElement = e;
        }
        if (operatorElement < 0) return false;

        // The operator application: witness at an output, the constrained
        // variables at the inputs, anchor arguments or slots everywhere else.
        const StrSpan operation = entity->elements[operatorElement];
        const StrSpan operatorCore = extractExpressionSpan(operation);
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(operatorCore);
        StrSpan operands[ExecutionParameters::MAX_ARITY];
        const int32_t operandN = getArgsSpans(operation, operands, ExecutionParameters::MAX_ARITY);
        if (config->inputIndices.size() != constrainedN) return false;
        bool used[kDemandBuiltPremiseCap] = {};
        bool witnessAtOutput = false;
        char witness[kDemandBuiltTextCap];
        FixedTextWriter writer{ witness, kDemandBuiltTextCap };
        writer.appendChar('(');
        writer.append(operatorCore);
        writer.appendChar('[');
        for (int32_t j = 0; j < operandN; ++j) {
            bool local = false;
            const StrSpan value = mapped(operands[j], local);
            const auto inList = [&](StaticSpan<int32_t> indices) {
                for (const int32_t index : indices) if (index == j) return true;
                return false;
            };
            if (j > 0) writer.appendChar(',');
            if (inList(config->outputIndices)) {
                if (!local) return false;
                witnessAtOutput = true;
                writer.append(StrSpan("marker", 6));
            } else if (inList(config->inputIndices)) {
                if (local) return false;
                int32_t b = -1;
                for (int32_t q = 0; q < constrainedN; ++q) if (equalSpans(constrained[q], value)) b = q;
                if (b < 0 || used[b]) return false;
                used[b] = true;
                writer.append(value);
            } else {
                if (local || !anchorOrSlot(value)) return false;
                writer.append(value);
            }
        }
        writer.append(StrSpan("])", 2));
        if (!witnessAtOutput) return false;

        populateDemandBuiltRuleCommon(chain, carrier, DemandBuiltKind::OperatorWitness, isSlot, slotValue, out);
        out.appendWitness(StrSpan(witness, writer.length));
        // Without anchor slots the operator totality lists its bound variables
        // in premise order; with them, the binder order keeps each slot's value.
        if (slotN == 0)
            for (int32_t q = 0; q < constrainedN; ++q) out.bound[q] = chain.sliceOf(constrained[q]);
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
        if (chain.boundIndex(headArguments[j]) < 0 && !isAnchor(headArguments[j])) return false;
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
    out.clearTemplates();
    for (int32_t e = 0; e < elementN; ++e) {
        const StrSpan element = entity->elements[e];
        char rendered[kDemandBuiltTextCap];
        int32_t renderedLength = 0;
        if (!demandBuiltRename(element, from, to, parameterN + 1, false, rendered, kDemandBuiltTextCap,
                               renderedLength)) return false;
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        const int32_t argumentN = getArgsSpans(element, arguments, ExecutionParameters::MAX_ARITY);
        const StaticCoreConfig* config = definitions.staticImage().coreConfig(extractExpressionSpan(element));
        bool holdsWitness = false;
        for (int32_t a = 0; a < argumentN; ++a) {
            if (!equalSpans(arguments[a], witnessName)) continue;
            holdsWitness = true;
            if (config != nullptr)
                for (const int32_t index : config->outputIndices)
                    if (index == a) return false;
        }
        if (!holdsWitness) continue;
        if (!demandBuiltNamesEvery(StrSpan(rendered, renderedLength), typed, typedN)) return false;
        out.appendWitness(StrSpan(rendered, renderedLength));
    }
    assert(out.witnessCount > 0 && "analyzeDemandBuiltRule: an element holds the witness");
    populateDemandBuiltRuleCommon(chain, carrier, DemandBuiltKind::DefinedWitness, isSlot, slotValue, out, false);
    return true;
}

/// @brief Options controlling `matchDemandBuiltAtom`.
/// @details Parameterizes whether `marker` positions are matched verbatim and whether
///          unbound candidate arguments strip a leading `u_` prefix instead of failing.
/// @invariant Aggregate of boolean flags; zero heap state.
struct DemandBuiltMatchOptions {
    /// @brief Require `marker` at identical argument positions in pattern and candidate.
    bool matchMarker = false;
    /// @brief Strip a leading `u_` from unbound candidate arguments rather than rejecting them.
    bool stripCandidateU = false;
};

/// @brief Pre-populate `values` and `found` for every anchor-slot variable fixed by @p rule.
/// @details Initializes `found[b]` and `values[b]` for `0 <= b < rule.boundCount` before calling
///          `matchDemandBuiltAtom`, setting fixed anchor slot bindings from `rule.fixedValue[b]`.
/// @param rule Parsed demand-built rule.
/// @param values Output array of size at least `rule.boundCount`.
/// @param found Output presence flags of size at least `rule.boundCount`.
/// @return Nothing.
/// @invariant Pure; mints and allocates nothing.
inline void initDemandBuiltFixedValues(const DemandBuiltRule& rule, StrSpan* values, bool* found) {
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        found[b] = rule.fixedValue[b].length > 0;
        if (found[b]) values[b] = rule.fixedSpan(b);
    }
}

/// @brief Match a candidate atom against a rule-spelling pattern, extending @p values and @p found.
///
/// @details
/// Compares polarity, core expression, and arity, then matches each argument position:
/// when `options.matchMarker` is true, `marker` positions must correspond and skip
/// variable binding; unbound non-slot arguments compare bare cores; anchor slots match
/// their fixed values by bare core; constrained bound variables bind consistently in
/// @p values/@p found (stripping `u_` only when `options.stripCandidateU` is true, and
/// otherwise rejecting `u_`-prefixed candidate arguments). Does not reset prior entries
/// in @p values/@p found so callers can chain matches across multiple atoms.
///
/// @param rule      Parsed demand-built rule providing bound variables and fixed anchor slots.
/// @param pattern   Template or head atom in @p rule's naming.
/// @param candidate Candidate statement or demand key.
/// @param values    Binding array of size `kDemandBuiltBoundCap` (extended in place).
/// @param found     Presence flags of size `kDemandBuiltBoundCap` (extended in place).
/// @param options   Controls `marker` strictness and `u_` candidate normalization.
/// @return True iff @p candidate matches @p pattern compatibly with prior bindings.
/// @invariant Pure; mints and allocates nothing.
inline bool matchDemandBuiltAtom(const DemandBuiltRule& rule, StrSpan pattern, StrSpan candidate,
    StrSpan* values, bool* found, DemandBuiltMatchOptions options = {}) {
    bool patternNeg = false;
    bool candidateNeg = false;
    StrSpan patternBody;
    StrSpan candidateBody;
    StrSpan patternCore;
    StrSpan candidateCore;
    if (!parseFlatAtomHeader(pattern, patternNeg, patternBody, patternCore)
        || !parseFlatAtomHeader(candidate, candidateNeg, candidateBody, candidateCore))
        return false;
    if (patternNeg != candidateNeg || !equalSpans(patternCore, candidateCore)) return false;
    StrSpan patternArguments[ExecutionParameters::MAX_ARITY];
    StrSpan candidateArguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(patternBody, patternArguments, ExecutionParameters::MAX_ARITY);
    if (getArgsSpans(candidateBody, candidateArguments, ExecutionParameters::MAX_ARITY) != n) return false;
    const StrSpan marker("marker", 6);
    for (int32_t j = 0; j < n; ++j) {
        if (options.matchMarker) {
            const bool patternMarker = equalSpans(patternArguments[j], marker);
            if (patternMarker != equalSpans(candidateArguments[j], marker)) return false;
            if (patternMarker) continue;
        }
        const int32_t b = rule.boundIndex(patternArguments[j]);
        if (b < 0) {
            if (!equalSpans(demandBuiltArgumentCore(patternArguments[j]),
                            demandBuiltArgumentCore(candidateArguments[j]))) return false;
            continue;
        }
        if (rule.fixedValue[b].length > 0) {
            if (!equalSpans(rule.fixedSpan(b), demandBuiltArgumentCore(candidateArguments[j]))) return false;
            continue;
        }
        const StrSpan value = options.stripCandidateU
            ? demandBuiltArgumentCore(candidateArguments[j]) : candidateArguments[j];
        if (!options.stripCandidateU && startsWithSpan(value, "u_", 2)) return false;
        if (found[b] && !equalSpans(values[b], value)) return false;
        values[b] = value;
        found[b] = true;
    }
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
    if (hasDemandBuiltTriggers(rule.kind)) return false;
    for (int32_t t = 0; t < rule.witnessCount; ++t) {
        bool found[kDemandBuiltBoundCap] = {};
        initDemandBuiltFixedValues(rule, values, found);
        if (!matchDemandBuiltAtom(rule, rule.witnessSpan(t), key, values, found,
                DemandBuiltMatchOptions{ true, false })) continue;
        for (int32_t q = 0; q < rule.boundCount; ++q)
            assert(found[q] && "matchDemandBuiltWitness: the template binds every constrained variable");
        return true;
    }
    return false;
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
    assert(hasDemandBuiltTriggers(rule.kind)
        && trigger >= 0 && trigger < rule.triggerCount
        && "matchDemandBuiltTemplate: a trigger of an OR-headed or contrapositive rule");
    initDemandBuiltFixedValues(rule, values, found);
    return matchDemandBuiltAtom(rule, rule.triggerSpan(trigger), statement, values, found);
}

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

/// @brief Match @p statement against any trigger template of @p kind on @p rule.
/// @details Iterates through `rule.triggerCount` calling `matchDemandBuiltTemplate` on
///          every entry whose kind matches @p kind.
/// @param rule Parsed rule owning trigger templates.
/// @param kind Trigger kind to match.
/// @param statement Candidate statement text.
/// @return True iff at least one trigger template of @p kind matches @p statement.
/// @invariant Pure; mints and allocates nothing.
GL_FORCEINLINE bool matchDemandBuiltTrigger(
    const DemandBuiltRule& rule, DemandBuiltTrigger kind, StrSpan statement) {
    for (int32_t triggerIndex = 0; triggerIndex < rule.triggerCount; ++triggerIndex) {
        if (rule.triggerKinds[triggerIndex] != kind) continue;
        StrSpan values[kDemandBuiltBoundCap];
        if (matchDemandBuiltTemplate(rule, triggerIndex, statement, values)) return true;
    }
    return false;
}

/// @brief Instantiate one optionally negated flat atom span in a demand-built
///        rule's naming.
///
/// @details
/// Parses @p text with `parseFlatAtomHeader` (asserted), preserves any leading
/// `!`, and writes `(core[args])` with every bound variable replaced by its
/// value from @p values and every other argument without its `u_` prefix. Used
/// both for `DemandBuiltRule::text` slices (`instantiateDemandBuiltPart`) and
/// for `DemandBuiltRule::triggers` spans (`rule.triggerSpan(t)`), which live
/// in a separate buffer and may be negated.
///
/// @param rule   The demand-built rule providing bound variable names.
/// @param text   A flat atom span (optionally negated) in @p rule's naming.
/// @param values Each bound variable's value, in bound-variable order.
/// @param out    Receives the instantiated text.
/// @param cap    Capacity of @p out (asserted strictly greater than length).
/// @return The written length.
/// @invariant Pure; mints and allocates nothing.
/// @see instantiateDemandBuiltPart, matchDemandBuiltTemplate.
inline int32_t instantiateDemandBuiltAtom(const DemandBuiltRule& rule, StrSpan text,
    const StrSpan* values, char* out, int32_t cap) {
    bool negated = false;
    StrSpan body;
    StrSpan core;
    const bool parsed = parseFlatAtomHeader(text, negated, body, core);
    assert(parsed && "instantiateDemandBuiltAtom: expected a flat atom");
    (void)parsed;
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t n = getArgsSpans(body, arguments, ExecutionParameters::MAX_ARITY);
    FixedTextWriter writer{ out, cap };
    if (negated) writer.appendChar('!');
    writer.appendChar('(');
    writer.append(core);
    writer.appendChar('[');
    for (int32_t j = 0; j < n; ++j) {
        if (j > 0) writer.appendChar(',');
        const int32_t b = rule.boundIndex(arguments[j]);
        writer.append(b >= 0 ? values[b] : demandBuiltArgumentCore(arguments[j]));
    }
    writer.append(StrSpan("])", 2));
    return writer.length;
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
/// @see instantiateDemandBuiltAtom, matchDemandBuiltWitness, matchDemandBuiltTemplate.
inline int32_t instantiateDemandBuiltPart(const DemandBuiltRule& rule, DemandBuiltSlice part,
    const StrSpan* values, char* out, int32_t cap) {
    return instantiateDemandBuiltAtom(rule, rule.sliceSpan(part), values, out, cap);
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
    bool leftNegated = false;
    bool rightNegated = false;
    StrSpan leftBody;
    StrSpan rightBody;
    StrSpan leftCore;
    StrSpan rightCore;
    if (!parseFlatAtomHeader(left, leftNegated, leftBody, leftCore)
        || !parseFlatAtomHeader(right, rightNegated, rightBody, rightCore))
        return false;
    if (leftNegated != rightNegated || !equalSpans(leftCore, rightCore)) return false;
    StrSpan leftArguments[ExecutionParameters::MAX_ARITY];
    StrSpan rightArguments[ExecutionParameters::MAX_ARITY];
    return getArgsSpans(leftBody, leftArguments, ExecutionParameters::MAX_ARITY)
        == getArgsSpans(rightBody, rightArguments, ExecutionParameters::MAX_ARITY);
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
    if (!hasDemandBuiltTriggers(rule.kind)) return false;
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
    const StaticLogicalEntity* anchor = definitions.staticImage().compiledEntity(anchorName);
    assert(anchor != nullptr && "demandBuiltAnchorRoles: the anchor has no compiled definition");
    StrSpan formals[ExecutionParameters::MAX_ARITY];
    const int32_t formalN = getArgsSpans(anchor->signature, formals, ExecutionParameters::MAX_ARITY);
    int32_t at = -1;
    for (int32_t e = 0; e < anchor->elements.size() && at < 0; ++e)
        if (equalSpans(extractExpressionSpan(anchor->elements[e]),
                       StrSpan("NaturalNumbers", 14)))
            at = e;
    assert(at >= 0 && "demandBuiltAnchorRoles: the anchor names no NaturalNumbers element");
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentN = getArgsSpans(anchor->elements[at],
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
    struct Frame {
        const StaticLogicalEntity* entity = nullptr;
        StrSpan formals[ExecutionParameters::MAX_ARITY];
        int32_t formalN = 0;
        int32_t codes[ExecutionParameters::MAX_ARITY] = {};
        int32_t elemIdx = 0;
    };
    Frame frames[16];
    int32_t sp = 0;

    auto initOrLeaf = [&](StrSpan stmt, const int32_t* curCodes, int32_t curCodeN, bool& matched) -> bool {
        assert(depth + sp < 16 && "demandBuiltYieldsResult: definitions nest deeper than 16");
        const StrSpan core = extractExpressionSpan(stmt);
        if (equalSpans(core, StrSpan("in3", 3))) {
            assert(curCodeN == 4 && "demandBuiltYieldsResult: in3 takes four arguments");
            matched = curCodes[2] == target
                && (curCodes[3] == -2 - roles.plus || curCodes[3] == -2 - roles.times);
            return false;
        }
        const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(core);
        if (entity == nullptr || entity->category == EntityCategory::Or) {
            matched = false;
            return false;
        }
        Frame& f = frames[sp];
        f.entity = entity;
        f.formalN = getArgsSpans(entity->signature, f.formals, ExecutionParameters::MAX_ARITY);
        assert(f.formalN == curCodeN && "demandBuiltYieldsResult: a statement's arity differs from its definition");
        for (int32_t i = 0; i < curCodeN; ++i) f.codes[i] = curCodes[i];
        f.elemIdx = 0;
        return true;
    };

    bool leafMatched = false;
    if (!initOrLeaf(statement, codes, codeN, leafMatched)) return leafMatched;

    while (sp >= 0) {
        Frame& f = frames[sp];
        const int32_t elemN = f.entity->elements.size();
        bool descended = false;
        while (f.elemIdx < elemN) {
            const StrSpan part = f.entity->elements[f.elemIdx++];
            if (part.empty() || part.ptr[0] == '!') continue;
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(part, arguments, ExecutionParameters::MAX_ARITY);
            int32_t inner[ExecutionParameters::MAX_ARITY];
            for (int32_t j = 0; j < argumentN; ++j) {
                int32_t p = 0;
                while (p < f.formalN && !equalSpans(f.formals[p], arguments[j])) ++p;
                inner[j] = p < f.formalN ? f.codes[p] : -1;
            }
            ++sp;
            if (!initOrLeaf(part, inner, argumentN, leafMatched)) {
                --sp;
                if (leafMatched) return true;
                continue;
            }
            descended = true;
            break;
        }
        if (!descended) --sp;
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
        const int32_t b = rule.boundIndex(token);
        if (b >= 0) {
            if (rule.fixedValue[b].length == 0) return b;
            value = rule.fixedSpan(b);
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
            const StaticCoreConfig* config = definitions.staticImage().coreConfig(core);
            if (config == nullptr) continue;
            const StaticDefSetEntry* set = StaticDefinitionImage::findDefinitionSet(config, at + 1);
            if (set == nullptr) return false;
            const StrSpan pattern = set->pattern;
            if (pattern.len < 3 || pattern.ptr[0] != '(' || pattern.ptr[pattern.len - 1] != ')') return false;
            int k = 0;
            if (!parseDigitRunToInt(pattern.ptr + 1, pattern.len - 2, k)) return false;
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
    // A bound variable spelled like the induction variable is renamed apart.
    bool clash = false;
    int highest = 0;
    parseDigitRunToInt(inductionVariable.ptr, inductionVariable.len, highest);
    for (int32_t b = 0; b < rule.boundCount; ++b) {
        const StrSpan name = rule.sliceSpan(rule.bound[b]);
        if (b != variable && equalSpans(name, inductionVariable)) clash = true;
        int parsed = 0;
        if (parseDigitRunToInt(name.ptr, name.len, parsed) && parsed > highest) highest = parsed;
    }
    assert(highest < INT_MAX && "demandBuiltStrongCopy: fresh variable index exceeds int range");
    char freshBuf[24];
    const StrSpan fresh(freshBuf, writeDecimalDigits(freshBuf, static_cast<int32_t>(highest + 1)));
    const auto renamed = [&](StrSpan token) {
        return clash && equalSpans(token, inductionVariable) ? fresh : token;
    };
    FixedTextWriter writer{ out, cap };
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
                    if (!binderEmpty) writer.appendChar(',');
                    writer.append(renamed(token));
                    binderEmpty = false;
                }
            } else if (argument && equalSpans(token, fixed)) {
                writer.append(StrSpan("u_", 2));
                writer.append(inductionVariable);
            } else {
                writer.append(argument ? renamed(token) : token);
            }
            i = j;
            continue;
        }
        if (inBinder) {
            // The binder list's commas are written with its names.
            if (c == ']') {
                inBinder = false;
                writer.appendChar(']');
            }
            ++i;
            continue;
        }
        if (c == '[' && i > 0 && text.ptr[i - 1] == '>') {
            inBinder = true;
            binderEmpty = true;
        }
        writer.appendChar(c);
        ++i;
    }
    return writer.length;
}

/// @brief Lock-free-read append-only store of stable fixed-size records.
///
/// @details
/// Backs process-wide registries (`DemandBuiltRuleRegistry`, `GatedOrCopyRegistry`,
/// `BracketLemmaRegistry`) with inline storage plus run-pool chunk extension via
/// `StableRecordArray`. Writers synchronize externally under their owning registry's
/// mutex (`reserveSlot` then `commitSlot`), while readers acquire `count()` before
/// indexing records without locking.
///
/// @tparam Record Fixed-size record type.
/// @tparam InlineCap Number of records stored inline before run-pool chunking.
/// @invariant Records never relocate; published counts advance monotonically under
///            acquire/release ordering; `reserveSlot` is forbidden during phase-2 finalization.
template <typename Record, int32_t InlineCap>
class AppendOnlyRecordStore {
public:
    /// @brief Published record count (acquire load).
    /// @details Synchronizes with `commitSlot` release stores so lock-free readers see fully written slots.
    /// @return Number of records visible to lock-free readers.
    /// @invariant Monotonic except on test-fixture `reset()`.
    int32_t count() const { return count_.load(std::memory_order_acquire); }

    /// @brief Published record count (relaxed load; caller must hold the writer mutex).
    /// @details Avoids redundant acquire fencing when the owning mutex already serializes writes.
    /// @return Current count inside a serialized writer section.
    /// @invariant Caller holds the owning registry mutex.
    int32_t countRelaxed() const { return count_.load(std::memory_order_relaxed); }

    /// @brief Bounds-checked read of a published record.
    /// @details Evaluates `count()` with acquire ordering before asserting bounds so the fence
    ///          holds even when assertions are disabled, then indexes into `records_`.
    /// @param index Record index below `count()` (asserted).
    /// @return Const reference to the stored record.
    /// @invariant Pure lock-free read; allocates nothing.
    const Record& at(int32_t index) const {
        const int32_t published = count();
        assert(index >= 0 && index < published && "AppendOnlyRecordStore: index out of range");
        (void)published;
        return records_.at(index);
    }

    /// @brief Unchecked read of a record already bounded by the caller's published snapshot.
    /// @details Avoids repeating the atomic `count()` load inside loops that already acquired a bound.
    /// @param index Record index already verified against an acquired count.
    /// @return Const reference to the stored record.
    /// @invariant Caller must have acquired `count() > index`.
    const Record& atUnchecked(int32_t index) const { return records_.at(index); }

    /// @brief Linear key search over the first @p limit records.
    /// @details Scans indices `[0, limit)` in insertion order, matching extracted key spans by
    ///          exact byte comparison via `equalSpans`.
    /// @tparam KeyFn Callable `StrSpan(const Record&)`.
    /// @param key Key span to compare by byte equality.
    /// @param keyOf Key extractor applied to each record.
    /// @param limit Exclusive upper bound of the scan.
    /// @return Matching index below @p limit, or -1 if absent.
    /// @invariant Pure; allocates nothing; caller must have acquired at least @p limit records.
    template <class KeyFn>
    int32_t findIndex(StrSpan key, KeyFn&& keyOf, int32_t limit) const {
        for (int32_t i = 0; i < limit; ++i)
            if (equalSpans(keyOf(records_.at(i)), key)) return i;
        return -1;
    }

    /// @brief Reserve the next append slot prior to publishing its count.
    /// @details Reads `countRelaxed()`, asserts we are outside phase-2 finalization, and allocates
    ///          any needed run-pool growth chunk via `StableRecordArray::slot`.
    /// @param outIndex Receives the slot index to pass to `commitSlot`.
    /// @return Mutable reference to the un-published destination slot.
    /// @invariant Caller holds the registry mutex and is outside phase-2 finalization (asserted).
    Record& reserveSlot(int32_t& outIndex) {
        assert(!WorkerContext::inPhase2Finalize()
            && "finalization cannot publish a record beyond its registry boundary");
        outIndex = count_.load(std::memory_order_relaxed);
        return records_.slot(outIndex);
    }

    /// @brief Publish a previously reserved slot at @p index with release ordering.
    /// @details Makes all writes performed to `records_.slot(index)` visible to subsequent acquire loads.
    /// @param index Slot index returned by `reserveSlot`.
    /// @return Nothing.
    /// @invariant Caller holds the owning registry mutex.
    void commitSlot(int32_t index) { count_.store(index + 1, std::memory_order_release); }

    /// @brief Append @p record and publish its slot in one step.
    /// @details Convenience wrapper pairing `reserveSlot`, slot assignment, and `commitSlot`.
    /// @param record Completed record to store.
    /// @return Index assigned to @p record.
    /// @invariant Caller holds the owning registry mutex and is outside phase-2 finalization.
    int32_t append(const Record& record) {
        int32_t index = 0;
        reserveSlot(index) = record;
        commitSlot(index);
        return index;
    }

    /// @brief Collect indices in `[0, limit)` matching @p include, sorted by `keyOf`.
    /// @details Acquires `count()` before asserting `limit <= published`, gathers qualifying record
    ///          positions in `[0, limit)`, and sorts them by `compareSpans` over `keyOf`.
    /// @tparam KeyFn Callable `StrSpan(const Record&)`.
    /// @tparam Pred Callable `bool(const Record&)`.
    /// @param order Output buffer of size at least @p limit.
    /// @param limit Snapshot upper bound (`<= count()`, asserted).
    /// @param keyOf Key extractor defining deterministic byte-lexicographic order.
    /// @param include Predicate selecting included records.
    /// @return Number of indices written to @p order.
    /// @invariant Pure; allocates nothing; deterministic regardless of registration order.
    template <class KeyFn, class Pred>
    int32_t orderedIndices(int32_t* order, int32_t limit, KeyFn&& keyOf, Pred&& include) const {
        const int32_t published = count();
        assert(limit >= 0 && limit <= published && "AppendOnlyRecordStore: order past published records");
        (void)published;
        int32_t n = 0;
        for (int32_t i = 0; i < limit; ++i)
            if (include(records_.at(i))) order[n++] = i;
        if (n > 1) {
            std::sort(order, order + n, [&](int32_t left, int32_t right) {
                return compareSpans(keyOf(records_.at(left)), keyOf(records_.at(right))) < 0;
            });
        }
        return n;
    }

    /// @brief Reset the published count to zero (test fixture cleanup under mutex).
    /// @details Leaves already-allocated `StableRecordArray` chunks in place for reuse unless
    ///          `releaseChunks()` is also invoked.
    /// @return Nothing.
    /// @invariant Caller holds the owning registry mutex.
    void reset() { count_.store(0, std::memory_order_release); }

    /// @brief Return allocated growth chunks back to the run memory pool (test-only teardown).
    /// @details Delegates directly to `StableRecordArray::releaseChunks`.
    /// @return Nothing.
    /// @invariant Only valid when no readers reference spilled chunk records.
    void releaseChunks() { records_.releaseChunks(); }

private:
    std::atomic<int32_t> count_{0};
    StableRecordArray<Record, InlineCap> records_;
};

namespace tests { struct DemandBuiltRuleRegistryFixture; }

/// @brief Check whether a demand-built rule at @p index is visible to @p memoryBlock during a burst.
/// @details Allows all rules when @p burstStart is negative or @p index precedes @p burstStart;
///          mid-burst registrations require the rule text to already appear in
///          `memoryBlock.lbStateInterner` so block visibility stays deterministic across workers.
/// @param index Registry index of @p rule.
/// @param rule Published demand-built rule record.
/// @param burstStart Snapshot count at burst start (`< 0` when unrestricted).
/// @param memoryBlock Logical block whose local state interner gates mid-burst rules.
/// @return True iff @p rule is visible to @p memoryBlock under @p burstStart.
/// @invariant Read-only; allocates and mints nothing.
GL_FORCEINLINE bool isDemandBuiltRuleVisibleInBurst(
    int32_t index, const DemandBuiltRule& rule, int32_t burstStart, const Memory& memoryBlock) {
    return burstStart < 0 || index < burstStart
        || memoryBlock.lbStateInterner.lookup(rule.textSpan()) != 0;
}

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
        const int32_t n = rules_.countRelaxed();
        if (rules_.findIndex(rule.textSpan(), [](const DemandBuiltRule& r) { return r.textSpan(); }, n) >= 0)
            return false;
        int32_t slotIndex = 0;
        rules_.reserveSlot(slotIndex) = rule;
        if (rule.kind == DemandBuiltKind::OperatorWitness || rule.kind == DemandBuiltKind::DefinedWitness) {
            witnessRuleIndices_.append(slotIndex);
            anyWitness_.store(true, std::memory_order_release);
        } else if (rule.kind == DemandBuiltKind::OrHead) {
            orHeadRuleIndices_.append(slotIndex);
            anyOr_.store(true, std::memory_order_release);
        } else if (rule.kind == DemandBuiltKind::EqualityIntroduction) {
            equalityIntroRuleIndices_.append(slotIndex);
            anyIntroduction_.store(true, std::memory_order_release);
        } else if (rule.kind == DemandBuiltKind::NegatedContrapositive) {
            anyNegatedContrapositive_.store(true, std::memory_order_release);
        }
        if (rule.kind != DemandBuiltKind::EqualityIntroduction
            && rule.kind != DemandBuiltKind::NegatedContrapositive) {
            const StrSpan headCore = extractExpressionSpan(rule.sliceSpan(rule.head));
            nonEqualityHeadBloom_.fetch_or(demandBuiltCoreBloomMask(headCore), std::memory_order_acq_rel);
        }
        rules_.commitSlot(slotIndex);
        return true;
    }

    /// @brief Number of registered rules.
    /// @return The published count.
    int32_t count() const {
        const int32_t published = rules_.count();
        const int32_t limit = WorkerContext::demandBuiltReadLimit();
        assert(limit < 0 || limit <= published);
        return limit < 0 ? published : limit;
    }

    /// @brief Whether an OR-headed rule is registered.
    /// @return True once the first OR-headed rule is published.
    bool hasOrRules() const {
        return hasRuleMatching(anyOr_, [](const DemandBuiltRule& r) { return r.kind == DemandBuiltKind::OrHead; });
    }

    /// @brief Whether an equality introduction is registered.
    ///
    /// @details
    /// D-815. The fast exit of the staging and build paths of the equality
    /// introductions' events, read like `hasOrRules`: under a read limit, the
    /// visible records answer.
    ///
    /// @return True once the first equality introduction is published.
    /// @invariant Pure; reads the published rules only.
    /// @see hasOrRules, hasWitnessRules.
    bool hasEqualityIntroductions() const {
        return hasRuleMatching(anyIntroduction_,
            [](const DemandBuiltRule& r) { return r.kind == DemandBuiltKind::EqualityIntroduction; });
    }

    /// @brief Whether a demand-built negated contrapositive rule is registered.
    ///
    /// @details
    /// D-1164. Process-wide presence
    /// flag respecting `WorkerContext::demandBuiltReadLimit()`; per-block
    /// trigger checks read `Memory::heldNegatedContrapositiveRules` directly so
    /// unrelated blocks pay zero scan cost and stay independent across threads.
    ///
    /// @return True once the first negated contrapositive is published.
    /// @invariant Pure; reads published rules only.
    /// @see hasOrRules, hasEqualityIntroductions, hasHeldNegatedContrapositiveTrigger.
    bool hasNegatedContrapositives() const {
        return hasRuleMatching(anyNegatedContrapositive_,
            [](const DemandBuiltRule& r) { return r.kind == DemandBuiltKind::NegatedContrapositive; });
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
        return hasRuleMatching(anyWitness_, [](const DemandBuiltRule& r) {
            return r.kind == DemandBuiltKind::OperatorWitness || r.kind == DemandBuiltKind::DefinedWitness;
        });
    }

    /// @brief Visit every visible witness rule's registry index in registration order.
    ///
    /// @details Respects `WorkerContext::demandBuiltReadLimit()` lock-free using the
    /// acquire/release ordering between `witnessRuleIndices_` and `rules_`. When
    /// @p maxCount >= 0, clamps the scan upper bound to @p maxCount so callers
    /// using stack/arena buffers sized from a prior `count()` snapshot never
    /// observe concurrently registered rules beyond that capacity.
    ///
    /// @tparam Fn Callable accepting `int32_t index`.
    /// @param fn       Visitor invoked for each visible `OperatorWitness` or `DefinedWitness` index.
    /// @param maxCount Optional upper bound on rule indices (from prior `count()` snapshot), or `-1` for unbounded.
    /// @return Nothing.
    /// @invariant Allocates nothing; thread-safe lock-free read.
    template <class Fn>
    void forEachWitnessRuleIndex(Fn&& fn, int32_t maxCount = -1) const {
        forEachIndexedRule(witnessRuleIndices_, hasWitnessRules(), std::forward<Fn>(fn), maxCount);
    }

    /// @brief Visit every visible OR-head rule's registry index in registration order.
    ///
    /// @details Respects `WorkerContext::demandBuiltReadLimit()` lock-free using the
    /// acquire/release ordering between `orHeadRuleIndices_` and `rules_`. When
    /// @p maxCount >= 0, clamps the scan upper bound to @p maxCount.
    ///
    /// @tparam Fn Callable accepting `int32_t index`.
    /// @param fn       Visitor invoked for each visible `OrHead` rule index.
    /// @param maxCount Optional upper bound on rule indices (from prior `count()` snapshot), or `-1` for unbounded.
    /// @return Nothing.
    /// @invariant Allocates nothing; thread-safe lock-free read.
    template <class Fn>
    void forEachOrHeadRuleIndex(Fn&& fn, int32_t maxCount = -1) const {
        forEachIndexedRule(orHeadRuleIndices_, hasOrRules(), std::forward<Fn>(fn), maxCount);
    }

    /// @brief Visit every visible equality introduction rule's registry index in registration order.
    ///
    /// @details Respects `WorkerContext::demandBuiltReadLimit()` lock-free using the
    /// acquire/release ordering between `equalityIntroRuleIndices_` and `rules_`. When
    /// @p maxCount >= 0, clamps the scan upper bound to @p maxCount so callers
    /// using stack/arena buffers sized from a prior `count()` snapshot never
    /// observe concurrently registered rules beyond that capacity.
    ///
    /// @tparam Fn Callable accepting `int32_t index`.
    /// @param fn       Visitor invoked for each visible `EqualityIntroduction` rule index.
    /// @param maxCount Optional upper bound on rule indices (from prior `count()` snapshot), or `-1` for unbounded.
    /// @return Nothing.
    /// @invariant Allocates nothing; thread-safe lock-free read.
    template <class Fn>
    void forEachEqualityIntroductionRuleIndex(Fn&& fn, int32_t maxCount = -1) const {
        forEachIndexedRule(equalityIntroRuleIndices_, hasEqualityIntroductions(), std::forward<Fn>(fn), maxCount);
    }

    /// @brief Whether a statement has the shape of a registered OR-headed
    ///        rule's or equality introduction's trigger template of one kind
    ///        (`demandBuiltHasTrigger`).
    /// @param statement The statement text.
    /// @param kind      The trigger kind.
    /// @return True when some registered OR-headed rule or equality introduction
    ///         has such a template.
    /// @invariant Pure; reads the published rules only.
    bool hasOrTrigger(StrSpan statement, DemandBuiltTrigger kind) const {
        bool found = false;
        const auto checkIndex = [&](int32_t idx) {
            if (!found && demandBuiltHasTrigger(rules_.atUnchecked(idx), statement, kind)) found = true;
        };
        if (kind == DemandBuiltTrigger::Refutation || kind == DemandBuiltTrigger::CaseDemand) {
            forEachOrHeadRuleIndex(checkIndex);
            return found;
        }
        if (kind == DemandBuiltTrigger::Negation) {
            forEachEqualityIntroductionRuleIndex(checkIndex);
            if (!found) forEachOrHeadRuleIndex(checkIndex);
            return found;
        }
        forEachOrHeadRuleIndex(checkIndex);
        if (!found) forEachEqualityIntroductionRuleIndex(checkIndex);
        return found;
    }

    /// @brief The OR-headed rules and equality introductions among the first
    ///        `ruleN` registered ones, in rule-text order.
    ///
    /// @details The deterministic order every deferred-event build visits them
    ///          in. The caller sizes `order` from one `count()` read and passes
    ///          that count, since other workers may register rules meanwhile.
    ///          Negated contrapositives are merged per block from
    ///          `Memory::heldNegatedContrapositiveRules` so blocks never scan
    ///          other blocks' local rules.
    ///
    /// @param order Receives the rules' registry positions; capacity `ruleN`.
    /// @param ruleN The registry count `order` was sized from; at most
    ///              `count()`.
    /// @return The number of rules written.
    /// @invariant Pure; reads the published rules only.
    int32_t orderedOrRules(int32_t* order, int32_t ruleN) const {
        const int32_t visible = count();
        assert(ruleN >= 0 && ruleN <= visible && "DemandBuiltRuleRegistry: ruleN exceeds visible rules");
        (void)visible;
        return rules_.orderedIndices(order, ruleN,
            [](const DemandBuiltRule& r) { return r.textSpan(); },
            [](const DemandBuiltRule& r) {
                return r.kind == DemandBuiltKind::OrHead || r.kind == DemandBuiltKind::EqualityIntroduction;
            });
    }

    /// @brief The registry index of a registered rule text, or `-1` if absent.
    ///
    /// @details Linearly scans the published rules up to `count()`.
    ///
    /// @param text The rule text as installed.
    /// @return Position below `count()`, or `-1` when no registered rule has @p text.
    /// @invariant Pure; reads the published rules only; allocates nothing.
    int32_t findIndex(StrSpan text) const {
        return rules_.findIndex(text, [](const DemandBuiltRule& r) { return r.textSpan(); }, count());
    }

    /// @brief The registered rule with a rule text.
    ///
    /// @details Delegates to `findIndex`.
    ///
    /// @param text The rule text as installed.
    /// @return The record, or nullptr when no registered rule has the text —
    ///         a defined lookup miss.
    /// @invariant Pure; reads the published rules only.
    const DemandBuiltRule* find(StrSpan text) const {
        const int32_t idx = findIndex(text);
        return idx >= 0 ? &rules_.atUnchecked(idx) : nullptr;
    }

    /// @brief One registered rule.
    /// @param index Position below `count()` (asserted).
    /// @return The record.
    const DemandBuiltRule& at(int32_t index) const {
        const int32_t visible = count();
        assert(index >= 0 && index < visible && "DemandBuiltRuleRegistry: index out of range");
        (void)visible;
        return rules_.atUnchecked(index);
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
        if (!isPositiveFlatAtom(premise)) return false;
        const StrSpan premiseCore = extractExpressionSpan(premise);
        const uint64_t mask = demandBuiltCoreBloomMask(premiseCore);
        if ((nonEqualityHeadBloom_.load(std::memory_order_acquire) & mask) != mask) return false;
        const int32_t n = count();
        for (int32_t i = 0; i < n; ++i) {
            const DemandBuiltRule& rule = rules_.atUnchecked(i);
            if (rule.kind == DemandBuiltKind::EqualityIntroduction
                || rule.kind == DemandBuiltKind::NegatedContrapositive) continue;
            const StrSpan head = rule.sliceSpan(rule.head);
            if (!equalSpans(extractExpressionSpan(head), premiseCore)) continue;
            StrSpan headArguments[ExecutionParameters::MAX_ARITY];
            StrSpan premiseArguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = getArgsSpans(head, headArguments, ExecutionParameters::MAX_ARITY);
            if (getArgsSpans(premise, premiseArguments, ExecutionParameters::MAX_ARITY) != argumentN) continue;
            bool cites = true;
            for (int32_t j = 0; j < argumentN && cites; ++j) {
                const int32_t b = rule.boundIndex(headArguments[j]);
                const StrSpan argument = premiseArguments[j];
                const bool variable = !startsWithSpan(argument, "u_", 2);
                const StrSpan anchor = b >= 0 ? rule.fixedSpan(b) : demandBuiltArgumentCore(headArguments[j]);
                cites = (b >= 0 && rule.fixedValue[b].length == 0) || variable
                    || equalSpans(anchor, demandBuiltArgumentCore(argument));
            }
            if (cites) return true;
        }
        return false;
    }

    /// @brief Check whether a flat statement is an instance of a registered
    ///        positive OR demand-built rule head.
    ///
    /// @details
    /// An OR-headed demand-built rule is a typed OR theorem: its premises
    /// are an optional anchor premise and the typings of its variables in
    /// anchor sets (`analyzeDemandBuiltRule`). An instance of its head holds
    /// for every choice of the typed variables, so it says nothing about a
    /// block's values. Matches predicate name, arity, fixed anchor arguments, and
    /// consistent core names (`u_` stripped) for the rule's typed variables.
    /// When `WorkerContext::burstStartDemandBuiltCount()` is active (`>= 0`),
    /// rules appended at index `>= burstStart` are visible only if @p mb
    /// already holds the rule text in `mb.lbStateInterner`, preventing mid-burst
    /// cross-block scheduling nondeterminism (D-925, D-727).
    /// When @p definitions is supplied and the fast wrapper-head check misses,
    /// also expands a positive compiled OR (2 to 4 flat disjuncts) and tests
    /// whether its grounded leaf set matches any visible `OrHead` rule's
    /// `CaseDemand` triggers modulo leaf permutation with consistent variable
    /// bindings covering every bound variable (`D-1191`).
    ///
    /// @param statement   A flat statement, clean or in `u_` form.
    /// @param mb          Logical block whose local rule interner gates
    ///                    mid-burst registrations.
    /// @param definitions Optional compiled definition registry enabling
    ///                    disjunct-leaf equivalence matching for disguised OR wrappers.
    /// @return True when some visible registered OR head has @p statement as an
    ///         instance (directly or by disjunct leaf set).
    /// @invariant Pure; reads the published rules only; allocates nothing.
    /// @see citesHead, matchDemandBuiltTemplate,
    ///      CaseProcessor::consumeOrLeavesCohort.
    bool isFreeDisjunction(StrSpan statement, const Memory& mb,
        const CompiledDefinitionRegistry* definitions = nullptr) const {
        if (!hasOrRules() || !isPositiveFlatAtom(statement)) return false;
        const int32_t burstStart = WorkerContext::burstStartDemandBuiltCount();
        bool matched = false;
        forEachOrHeadRuleIndex([&](int32_t i) {
            if (matched) return;
            const DemandBuiltRule& rule = rules_.atUnchecked(i);
            if (!isDemandBuiltRuleVisibleInBurst(i, rule, burstStart, mb)) return;
            StrSpan values[kDemandBuiltBoundCap];
            bool found[kDemandBuiltBoundCap] = {};
            initDemandBuiltFixedValues(rule, values, found);
            if (matchDemandBuiltAtom(rule, rule.sliceSpan(rule.head), statement, values, found,
                    DemandBuiltMatchOptions{ false, true }))
                matched = true;
        });
        if (matched || definitions == nullptr) return matched;

        const StaticLogicalEntity* entity =
            lookupCompiledEntityOfCategory(*definitions, statement, EntityCategory::Or);
        if (entity == nullptr) return false;
        static constexpr int32_t kMaxLeafPerm = 4;
        const int32_t leafN = entity->elements.size();
        if (leafN < 2 || leafN > kMaxLeafPerm) return false;

        StrSpan params[ExecutionParameters::MAX_ARITY];
        const int32_t paramN = getArgsSpans(entity->signature, params, ExecutionParameters::MAX_ARITY);
        StrSpan stmtArgs[ExecutionParameters::MAX_ARITY];
        const int32_t stmtArgN = getArgsSpans(statement, stmtArgs, ExecutionParameters::MAX_ARITY);
        if (paramN != stmtArgN) return false;

        char leafBuf[kMaxLeafPerm][kDemandBuiltTextCap];
        StrSpan stmtLeaves[kMaxLeafPerm];
        for (int32_t e = 0; e < leafN; ++e) {
            int32_t leafLen = 0;
            if (!demandBuiltRename(entity->elements[e],
                    params, stmtArgs, paramN, false, leafBuf[e], kDemandBuiltTextCap, leafLen)) {
                return false;
            }
            stmtLeaves[e] = StrSpan(leafBuf[e], leafLen);
        }

        forEachOrHeadRuleIndex([&](int32_t i) {
            if (matched) return;
            const DemandBuiltRule& rule = rules_.atUnchecked(i);
            if (!isDemandBuiltRuleVisibleInBurst(i, rule, burstStart, mb)) return;
            assert(rule.kind == DemandBuiltKind::OrHead
                && "isFreeDisjunction: orHeadRuleIndices_ holds OrHead rules only");
            StrSpan trig[kMaxLeafPerm];
            int32_t trigN = 0;
            bool tooMany = false;
            for (int32_t t = 0; t < rule.triggerCount; ++t) {
                if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
                if (trigN == kMaxLeafPerm) {
                    tooMany = true;
                    break;
                }
                trig[trigN++] = rule.triggerSpan(t);
            }
            if (tooMany || trigN != leafN) return;

            int32_t perm[kMaxLeafPerm];
            for (int32_t p = 0; p < leafN; ++p) perm[p] = p;
            do {
                StrSpan values[kDemandBuiltBoundCap];
                bool found[kDemandBuiltBoundCap] = {};
                initDemandBuiltFixedValues(rule, values, found);
                bool allOk = true;
                for (int32_t t = 0; t < leafN; ++t) {
                    if (!matchDemandBuiltAtom(rule, trig[t], stmtLeaves[perm[t]], values, found,
                            DemandBuiltMatchOptions{ false, true })) {
                        allOk = false;
                        break;
                    }
                }
                if (!allOk) continue;
                bool allBound = true;
                for (int32_t b = 0; b < rule.boundCount; ++b) {
                    if (!found[b]) {
                        allBound = false;
                        break;
                    }
                }
                if (allBound) {
                    matched = true;
                    break;
                }
            } while (std::next_permutation(perm, perm + leafN));
        });
        return matched;
    }

    /// @brief Register a strong-step copy of a registered rule, once per
    ///        copy text.
    ///
    /// @details
    /// A strong step block installs the copy in hash memory under its own
    /// text; its firings cite the original (`citedRule`), so the proof
    /// history shows an ordinary firing of the theorem (D-628).
    ///
    /// @param copy     The copy's text as installed.
    /// @param original The registered rule's text (asserted registered).
    /// @return True when this call registered the copy; false when it was
    ///         registered already (with the same original; asserted).
    /// @invariant Any number of copies: past the inline records they spread
    ///            over run-pool chunks.
    bool addCopy(StrSpan copy, StrSpan original) {
        std::lock_guard<std::mutex> lock(mutex_);
        const int32_t index = rules_.findIndex(original,
            [](const DemandBuiltRule& r) { return r.textSpan(); }, rules_.countRelaxed());
        assert(index >= 0 && "DemandBuiltRuleRegistry: a copy of an unregistered rule");
        const int32_t n = copies_.countRelaxed();
        const int32_t existing = copies_.findIndex(copy,
            [](const DemandBuiltCopy& c) { return c.textSpan(); }, n);
        if (existing >= 0) {
            assert(copies_.atUnchecked(existing).original == index
                && "DemandBuiltRuleRegistry: one copy text of two originals");
            return false;
        }
        int32_t slotIndex = 0;
        DemandBuiltCopy& record = copies_.reserveSlot(slotIndex);
        copyFixedText(record.text, record.textLength, copy, kDemandBuiltRuleTextCap);
        record.original = index;
        copies_.commitSlot(slotIndex);
        return true;
    }

    /// @brief Whether any strong-step copy is registered.
    /// @return True once the first copy is published.
    bool hasCopies() const { return copies_.count() > 0; }

    /// @brief The rule a firing cites: the original for a registered
    ///        strong-step copy, the fired rule itself otherwise.
    /// @param text The fired rule's text as installed.
    /// @return The cited rule's text.
    /// @invariant Pure; reads the published copies only; allocates nothing.
    StrSpan citedRule(StrSpan text) const {
        const int32_t idx = copies_.findIndex(text,
            [](const DemandBuiltCopy& c) { return c.textSpan(); }, copies_.count());
        return idx >= 0 ? rules_.atUnchecked(copies_.atUnchecked(idx).original).textSpan() : text;
    }

private:
    /// @brief One strong-step copy: its text and its original's registry
    ///        position.
    struct DemandBuiltCopy {
        char text[kDemandBuiltRuleTextCap];
        int32_t textLength = 0;
        int32_t original = -1;
        /// @brief Span over this strong-step copy's installed rule text.
        /// @details Reads the inline `text[0 .. textLength - 1]` buffer without allocating.
        /// @return View aliasing `text`.
        /// @invariant Pure; zero allocations.
        StrSpan textSpan() const { return StrSpan(text, textLength); }
    };

    /// @brief Check whether any visible rule satisfies @p match, using @p fastFlag when unclamped.
    /// @details Uses an acquire load on @p fastFlag when `WorkerContext::demandBuiltReadLimit() < 0`,
    ///          and falls back to scanning `rules_[0 .. count() - 1]` when a read limit is active.
    /// @tparam Pred Callable `bool(const DemandBuiltRule&)`.
    /// @param fastFlag Process-wide atomic presence flag for the queried rule kind.
    /// @param match    Predicate tested on visible rules when read-limited.
    /// @return True iff at least one visible rule matches.
    /// @invariant Pure lock-free read; allocates nothing.
    template <class Pred>
    bool hasRuleMatching(const std::atomic<bool>& fastFlag, Pred&& match) const {
        if (WorkerContext::demandBuiltReadLimit() < 0)
            return fastFlag.load(std::memory_order_acquire);
        const int32_t visible = count();
        for (int32_t i = 0; i < visible; ++i)
            if (match(rules_.atUnchecked(i))) return true;
        return false;
    }

    /// @brief Visit published indices in @p indexStore whose target lies below the visible cap.
    /// @details Reads `visible = count()` before acquiring `indexStore.count()`, relying on
    ///          `DemandBuiltRuleRegistry::add` committing `rules_` after appending to @p indexStore
    ///          so every visited index points to a completely written record.
    /// @tparam Fn Callable accepting `int32_t index`.
    /// @param indexStore Kind-specific index store (`witnessRuleIndices_`, `orHeadRuleIndices_`, or `equalityIntroRuleIndices_`).
    /// @param hasAny     Presence flag short-circuiting empty registries under active read limits.
    /// @param fn         Visitor invoked in registration order for each visible index.
    /// @param maxCount   Optional snapshot clamp (`<= visible` when non-negative, asserted).
    /// @return Nothing.
    /// @invariant Pure lock-free read; allocates nothing.
    template <class Fn>
    void forEachIndexedRule(const AppendOnlyRecordStore<int32_t, 32>& indexStore, bool hasAny,
        Fn&& fn, int32_t maxCount) const {
        if (!hasAny) return;
        int32_t visible = count();
        if (maxCount >= 0) {
            assert(maxCount <= visible
                && "DemandBuiltRuleRegistry::forEachIndexedRule: maxCount exceeds visible count");
            visible = maxCount;
        }
        const int32_t n = indexStore.count();
        for (int32_t k = 0; k < n; ++k) {
            const int32_t idx = indexStore.atUnchecked(k);
            if (idx >= visible) break;
            fn(idx);
        }
    }

    std::mutex mutex_;
    std::atomic<bool> anyOr_{false};
    std::atomic<bool> anyIntroduction_{false};
    std::atomic<bool> anyNegatedContrapositive_{false};
    std::atomic<bool> anyWitness_{false};
    std::atomic<uint64_t> nonEqualityHeadBloom_{0};
    AppendOnlyRecordStore<DemandBuiltRule, kDemandBuiltInlineRules> rules_;
    AppendOnlyRecordStore<int32_t, 32> witnessRuleIndices_;
    AppendOnlyRecordStore<int32_t, 32> orHeadRuleIndices_;
    AppendOnlyRecordStore<int32_t, 32> equalityIntroRuleIndices_;
    AppendOnlyRecordStore<DemandBuiltCopy, kDemandBuiltInlineCopies> copies_;
};

/// @brief Check whether any negated contrapositive held by @p mb matches
///        @p statement on a trigger template of @p kind.
///
/// @details
/// D-1164. Scans only the indices in
/// `mb.heldNegatedContrapositiveRules` via `matchDemandBuiltTemplate`, testing
/// exact fixed `u_` constants as well as polarity, core, and arity. Blocks that
/// hold no negated contrapositive return `false` in one check, and blocks never
/// observe rules registered concurrently by sibling blocks (`I-84`).
///
/// @param mb        The owning logical block.
/// @param statement Candidate statement text.
/// @param kind      Trigger kind (`Goal` for negated head, `Refutation` for positive complement).
/// @return True iff some negated contrapositive held by @p mb matches @p statement for @p kind.
/// @invariant Pure; reads published rules and block-local held indices only; allocates nothing.
/// @see stageNegatedContrapositiveOrLeaf, DemandBuiltRuleRegistry.
inline bool hasHeldNegatedContrapositiveTrigger(const Memory& mb, StrSpan statement, DemandBuiltTrigger kind) {
    if (mb.heldNegatedContrapositiveRules.empty()) return false;
    if (kind == DemandBuiltTrigger::Goal && (statement.len < 4 || statement.ptr[0] != '!')) return false;
    if (kind == DemandBuiltTrigger::Refutation && !isPositiveFlatAtom(statement)) return false;
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    if (!registry.hasNegatedContrapositives()) return false;
    const int32_t visible = registry.count();
    const int32_t heldN = mb.heldNegatedContrapositiveRules.count();
    for (int32_t i = 1; i <= heldN; ++i) {
        const int32_t idx = mb.heldNegatedContrapositiveRules.decodeKey(i);
        if (idx < 0 || idx >= visible) continue;
        const DemandBuiltRule& rule = registry.at(idx);
        if (rule.kind != DemandBuiltKind::NegatedContrapositive) continue;
        if (matchDemandBuiltTrigger(rule, kind, statement)) return true;
    }
    return false;
}

/// @brief Stage a positive OR leaf (and any positive flat conjuncts inside a
///        compiled `and` leaf) that matches a held negated contrapositive's
///        refutation trigger.
///
/// @details
/// D-1164. Filters out non-flat,
/// non-bracket disjuncts up front before copying, copies @p leafText onto the
/// calling worker's string scratch arena (`I-3`), and iteratively unfolds any
/// positive compiled `and` disjunct into its flat conjuncts using worker
/// scratch arenas (zero heap, minimal stack footprint, zero recursion per
/// `D-1011`). For each positive flat atom matching @p singleRule (when
/// non-null, staging at @p scopeId) or any rule in
/// `mb.negatedContrapositiveLevels` (when null, resolving each live held scope
/// against @p scopeId so ancestor-OR / child-rule pairs stage at the deeper
/// scope and incomparable scopes are skipped), mints `(atom, targetScope)` in
/// `mb.negatedContrapositiveRequests` if absent and appends it to
/// `mb.pendingDeferredOrEvents`.
///
/// @param mb          The owning logical block.
/// @param definitions The compiled definition registry (for unfolding `and` leaves).
/// @param leafText    OR disjunct text (may alias `mb.nameMap`; copied before minting).
/// @param scopeId     Minted scope id of the OR source (or resolved target scope when @p singleRule is non-null).
/// @param singleRule  Optional specific `NegatedContrapositive` rule (used on late rule arrival); null scans all held rules of @p mb.
/// @return Nothing; updates `mb.negatedContrapositiveRequests` and `mb.pendingDeferredOrEvents`.
/// @invariant Heap-free (worker scratch arenas only); acyclic `and` definitions asserted; copies spans before minting (`I-3`).
/// @see hasHeldNegatedContrapositiveTrigger, OrImplicationProcessor::registerOrImplicationSource,
///      RejectedSourceReplay::stageExistingDeferredOrEvents.
inline void stageNegatedContrapositiveOrLeaf(Memory& mb, const CompiledDefinitionRegistry& definitions,
    StrSpan leafText, NameId scopeId, const DemandBuiltRule* singleRule = nullptr) {
    if (!validateFlatBracketAtom(leafText, false, true, false)) return;
    if (singleRule == nullptr && mb.heldNegatedContrapositiveRules.empty()) return;
    assert(scopeId != 0 && "stageNegatedContrapositiveOrLeaf: scopeId must be minted");

    ScratchArena& strArena = workerStringScratch();
    ScratchScope sFrame(strArena);
    const ScratchString ownedLeafStr = ScratchString::copyFrom(strArena, leafText.ptr, leafText.len);
    const StrSpan ownedLeaf(ownedLeafStr);

    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    const auto stageAtom = [&](StrSpan atom) {
        if (!validateFlatBracketAtom(atom, false, true, false)) return;
        const auto mintAndPush = [&](NameId targetScope) {
            const NameId atomId = mb.nameMap.encode(atom);
            const int64_t reqKey = packStatementKey(atomId, targetScope);
            if (mb.negatedContrapositiveRequests.lookup(reqKey) != 0) return;
            mb.negatedContrapositiveRequests.mint(reqKey);
            mb.pendingDeferredOrEvents.push_back(reqKey);
        };
        if (singleRule != nullptr) {
            assert(singleRule->kind == DemandBuiltKind::NegatedContrapositive
                && "stageNegatedContrapositiveOrLeaf: singleRule must be NegatedContrapositive");
            if (matchDemandBuiltTrigger(*singleRule, DemandBuiltTrigger::Refutation, atom))
                mintAndPush(scopeId);
            return;
        }
        if (!hasHeldNegatedContrapositiveTrigger(mb, atom, DemandBuiltTrigger::Refutation)) return;
        const int32_t lvlCount = mb.negatedContrapositiveLevels.count();
        for (int32_t id = 1; id <= lvlCount; ++id) {
            const int64_t key = mb.negatedContrapositiveLevels.keyAt(id);
            const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(key) >> 32);
            const int32_t scopeStateId = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(key)));
            if (mb.expandedImplications.lookup(LbStatePairKey{ textId, scopeStateId }) == 0) continue;
            const DemandBuiltRule* rule = registry.find(mb.lbStateInterner.decodeView(textId));
            assert(rule != nullptr && rule->kind == DemandBuiltKind::NegatedContrapositive
                && "stageNegatedContrapositiveOrLeaf: held level entry must be NegatedContrapositive");
            if (!matchDemandBuiltTrigger(*rule, DemandBuiltTrigger::Refutation, atom)) continue;
            const NameId ruleScopeId = mb.nameMap.lookup(mb.lbStateInterner.decodeView(scopeStateId));
            assert(ruleScopeId != 0
                && "stageNegatedContrapositiveOrLeaf: live expandedImplications scope must be minted");
            if (ruleScopeId == scopeId || mb.nameMap.isStrictAncestor(ruleScopeId, scopeId)) {
                mintAndPush(scopeId);
            } else if (mb.nameMap.isStrictAncestor(scopeId, ruleScopeId)
                && !mb.phase3IgnoresScope(ruleScopeId)) {
                bool closedDesc = false;
                for (NameId s = ruleScopeId; s != 0 && !closedDesc; s = mb.nameMap.parentOf(s)) {
                    if (mb.intValidityNamesToFilter.lookup(s) != 0
                        || mb.pendingWipeScopes.lookup(s) != 0
                        || mb.frozenOrBranches.lookup(s) != 0) {
                        closedDesc = true;
                    }
                }
                if (!closedDesc) mintAndPush(ruleScopeId);
            }
        }
    };

    const StaticLogicalEntity* topConjunction =
        lookupCompiledEntityOfCategory(definitions, ownedLeaf, EntityCategory::And);
    if (topConjunction == nullptr) {
        stageAtom(ownedLeaf);
        return;
    }

    struct UnfoldFrame {
        const StaticLogicalEntity* conjunction;
        StrSpan parameters[ExecutionParameters::MAX_ARITY];
        StrSpan arguments[ExecutionParameters::MAX_ARITY];
        int32_t parameterN;
        int32_t maxArgLen;
        int32_t elemIdx;
        int32_t elemN;
    };
    ScratchArena& gArena = workerGenScratch();
    ScratchScope gFrame(gArena);
    UnfoldFrame* frames = reinterpret_cast<UnfoldFrame*>(gArena.resolve(gArena.alloc(
        static_cast<int32_t>(sizeof(UnfoldFrame)) * ExecutionParameters::MAX_INSTRUCTION_ELEMENTS,
        static_cast<int32_t>(alignof(UnfoldFrame)))));
    int32_t sp = -1;

    const auto pushOrStage = [&](StrSpan text) {
        if (!validateFlatBracketAtom(text, false, true, false)) return;
        const StaticLogicalEntity* conjunction =
            lookupCompiledEntityOfCategory(definitions, text, EntityCategory::And);
        if (conjunction == nullptr) {
            stageAtom(text);
            return;
        }
        assert(sp + 1 < ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
            && "stageNegatedContrapositiveOrLeaf: conjunction definitions are acyclic");
        ++sp;
        UnfoldFrame& f = frames[sp];
        const ScratchString frameText = ScratchString::copyFrom(strArena, text.ptr, text.len);
        const StrSpan ownedText(frameText);
        f.conjunction = conjunction;
        f.parameterN = 0;
        const bool arityMatch = bindDemandBuiltEntityArgs(
            *conjunction, ownedText, f.parameters, f.arguments, f.parameterN);
        assert(arityMatch && "stageNegatedContrapositiveOrLeaf: conjunction arity mismatch");
        (void)arityMatch;
        f.maxArgLen = 0;
        for (int32_t a = 0; a < f.parameterN; ++a) {
            if (f.arguments[a].len > f.maxArgLen) f.maxArgLen = f.arguments[a].len;
        }
        f.elemIdx = 0;
        f.elemN = conjunction->elements.size();
    };

    pushOrStage(ownedLeaf);
    while (sp >= 0) {
        UnfoldFrame& f = frames[sp];
        bool descended = false;
        while (f.elemIdx < f.elemN) {
            const StrSpan elemSpan = f.conjunction->elements[f.elemIdx++];
            const int32_t neededCap = elemSpan.len + f.maxArgLen * ExecutionParameters::MAX_ARITY + 64;
            const int32_t bufCap = neededCap > kDemandBuiltTextCap ? neededCap : kDemandBuiltTextCap;
            char* conjunct = strArena.resolve(strArena.alloc(bufCap, 1));
            int32_t conjunctLength = 0;
            if (!demandBuiltRename(elemSpan, f.parameters, f.arguments, f.parameterN, false,
                    conjunct, bufCap, conjunctLength)) {
                continue;
            }
            const int32_t prevSp = sp;
            pushOrStage(StrSpan(conjunct, conjunctLength));
            if (sp != prevSp) {
                descended = true;
                break;
            }
        }
        if (!descended) --sp;
    }
}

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
/// D-728. An anchored OR-headed theorem rule with a fact premise is installed
/// as one copy per disjunct, each with the disjunct's complement as an extra
/// premise (`buildGatedOrCopies`); a copy fires only where a fact refutes its
/// disjunct. Its firing is recorded as the original rule's firing on the
/// other premises: the consumer (`HashRuleEvaluator::applyFiringRecords`)
/// finds the copy here, grounds its gate template over the fired head, drops
/// that premise from the history and the levels, and cites the original. Each
/// entry keeps the copy text, the original text, the gate template over the
/// OR's signature and the original's carrier, whose levels are the rule's own.
/// Anchor-level like the demand-built rules: every block installs the same
/// texts, one batch runs per process. Append-only via `AppendOnlyRecordStore`
/// (`D-702`): any number of copies and rules, records that never move,
/// readers below an acquired count.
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
    ///         registered already (with the same original and gate; asserted).
    /// @invariant The copy and the original fit `kDemandBuiltRuleTextCap`,
    ///            the gate and the carrier `kDemandBuiltTextCap` (asserted);
    ///            past `kGatedOrInlineCopies` entries the record is drawn from
    ///            a run-pool chunk.
    bool add(StrSpan copy, StrSpan original, StrSpan gate, StrSpan carrier) {
        std::lock_guard<std::mutex> lock(mutex_);
        const int32_t existing = entries_.findIndex(copy,
            [](const Entry& e) { return e.copySpan(); }, entries_.countRelaxed());
        if (existing >= 0) {
            const Entry& known = entries_.atUnchecked(existing);
            assert(equalSpans(known.originalSpan(), original) && equalSpans(known.gateSpan(), gate)
                && "GatedOrCopyRegistry: one copy text of two originals or gates");
            return false;
        }
        int32_t slotIndex = 0;
        Entry& entry = entries_.reserveSlot(slotIndex);
        copyFixedText(entry.copy, entry.copyLength, copy, kDemandBuiltRuleTextCap);
        copyFixedText(entry.original, entry.originalLength, original, kDemandBuiltRuleTextCap);
        copyFixedText(entry.gate, entry.gateLength, gate, kDemandBuiltTextCap);
        copyFixedText(entry.carrier, entry.carrierLength, carrier, kDemandBuiltTextCap);
        entries_.commitSlot(slotIndex);
        return true;
    }

    /// @brief Whether any gated copy is registered.
    /// @return True once the first copy is published.
    bool hasCopies() const { return entries_.count() > 0; }

    /// @brief Number of registered gated copies published so far.
    /// @details Acquires the published entry count via `AppendOnlyRecordStore::count()`
    ///          so callers can detect new registrations since a prior metadata sync.
    /// @return Non-negative published gated-copy entry count.
    int32_t count() const { return entries_.count(); }

    /// @brief The entry of a fired rule's text.
    /// @param text The fired rule's text as installed.
    /// @return The entry's position, or -1 when the rule is no gated copy
    ///         (both answers are results: most firings are of other rules).
    /// @invariant Pure; reads the published entries only; allocates nothing.
    int32_t find(StrSpan text) const {
        return entries_.findIndex(text, [](const Entry& e) { return e.copySpan(); }, entries_.count());
    }

    /// @brief The original rule of an entry.
    /// @param index A position `find` returned (asserted published).
    /// @return A span over the entry.
    StrSpan originalSpan(int32_t index) const { return entries_.at(index).originalSpan(); }
    /// @brief The gate template of an entry, over the OR's signature.
    ///
    /// @details
    /// Read by the consumer for a fired copy's entry (`find`, D-797).
    ///
    /// @param index A position `find` returned (asserted published).
    /// @return A span over the entry.
    /// @see find.
    StrSpan gateSpan(int32_t index) const { return entries_.at(index).gateSpan(); }
    /// @brief The original's carrier statement of an entry.
    /// @param index A position `find` returned (asserted published).
    /// @return A span over the entry.
    StrSpan carrierSpan(int32_t index) const { return entries_.at(index).carrierSpan(); }

    /// @brief Register a parsed gated rule for its case builds, once per rule text.
    /// @param rule The parsed rule (`analyzeGatedOrRule`).
    /// @return True when this call registered the text.
    /// @invariant Past `kGatedOrInlineRules` rules the record is drawn from
    ///            a run-pool chunk.
    bool addRule(const DemandBuiltRule& rule) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (rules_.findIndex(rule.textSpan(),
                [](const DemandBuiltRule& r) { return r.textSpan(); }, rules_.countRelaxed()) >= 0)
            return false;
        rules_.append(rule);
        return true;
    }

    /// @brief The number of parsed gated rules.
    /// @return The published count.
    int32_t ruleCount() const { return rules_.count(); }

    /// @brief The first parsed gated rules in rule-text order.
    ///
    /// @details The deterministic order every case build visits them in. The
    ///          caller sizes `order` from one `ruleCount()` read and passes
    ///          that count, since other workers may register rules meanwhile.
    ///
    /// @param order Receives @p ruleN positions; capacity @p ruleN.
    /// @param ruleN The registry count `order` was sized from; at most `ruleCount()` (asserted).
    /// @return The number of positions written, @p ruleN.
    /// @invariant Deterministic whatever order the blocks registered in; pure,
    ///            reads the published rules only.
    int32_t orderedRules(int32_t* order, int32_t ruleN) const {
        return rules_.orderedIndices(order, ruleN,
            [](const DemandBuiltRule& r) { return r.textSpan(); },
            [](const DemandBuiltRule&) { return true; });
    }

    /// @brief One parsed gated rule.
    /// @param index A position below `ruleCount()` (asserted).
    /// @return The record.
    const DemandBuiltRule& ruleAt(int32_t index) const { return rules_.at(index); }

private:
    /// @brief One gated copy.
    struct Entry {
        char copy[kDemandBuiltRuleTextCap];
        int32_t copyLength = 0;
        char original[kDemandBuiltRuleTextCap];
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

    std::mutex mutex_;
    AppendOnlyRecordStore<Entry, kGatedOrInlineCopies> entries_;
    AppendOnlyRecordStore<DemandBuiltRule, kGatedOrInlineRules> rules_;
};

}
