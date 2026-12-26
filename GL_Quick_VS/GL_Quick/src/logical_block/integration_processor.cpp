/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "theorem_store.hpp"
#include "integration_processor.hpp"
#include "phase3_rule_scan_helpers.hpp"
#include "admission_memory.hpp"
#include "rejected_source_replay.hpp"
#include "demand_built_rules.hpp"
#include "scope_syntax.hpp"
#include "if_scope_identity.hpp"
#include "marked_premise_groups.hpp"
#include "statement_knowledge.hpp"
#include "statement_memory.hpp"
#include "compact_rule_processor.hpp"
#include "unknown_value.hpp"
namespace gl {

/// @brief The canonical argument at a scope, the one definition the phase-3
///        passes of this file compare and spell arguments by.
///
/// @details
/// Initializes @p scope's canonical class view
/// (`Canonicalizer::initializeCanonicalScope`, a lookup when the view exists;
/// an initialized scope always has its bucket in
/// `Memory::canonicalEquivalenceClassesMap`, asserted). When the view holds
/// a class (a non-empty run), the argument's representative in its complete
/// class at the scope (`CanonicalTemplateMatcher::canonicalArgumentAtScope`)
/// is returned; otherwise the argument stands. Two arguments are equal at a
/// scope exactly when their canonical arguments there are equal
/// (`phase3ArgsEquivalent`).
///
/// @param mb Owning block.
/// @param canonicalizer Builds the scope's class view when it is missing.
/// @param canonicalTemplates Reads the representative from the view.
/// @param argument A bare argument.
/// @param scope The scope (nonzero).
/// @return The representative's name (a span of the block's name map) or
///         @p argument itself.
/// @invariant Mints nothing into the name map; zero heap; may write the
///            scope's class view once (`initializeCanonicalScope`).
/// @see phase3ArgsEquivalent, IntegrationProcessor::prepareWitnessedAtomicExistences.
StrSpan phase3CanonicalArgument(Memory& mb, Canonicalizer& canonicalizer,
        CanonicalTemplateMatcher& canonicalTemplates, StrSpan argument, NameId scope) {
    assert(scope != 0 && "phase3CanonicalArgument: a canonical argument needs a scope");
    canonicalizer.initializeCanonicalScope(mb, scope);
    const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(scope);
    assert(bucket != 0 && "phase3CanonicalArgument: an initialized scope has its class view");
    if (mb.canonicalEquivalenceClassesMap.runLen(bucket) == 0) return argument;
    return canonicalTemplates.canonicalArgumentAtScope(mb, argument, scope);
}

namespace {

/// @brief Fixed-capacity parsed flat premise atom for Phase-3 structural checks and matching.
///
/// @details
/// Holds polarity, universal predicate span, and at most `ExecutionParameters::MAX_ARITY`
/// stack-local `StrSpan` argument slices so Stage 1.5 and Stage 3 share one representation
/// without duplicate stack arrays or argument copies.
///
/// @invariant `0 < arity <= ExecutionParameters::MAX_ARITY` for every populated non-anchor slot.
/// @see phase3Depth1SubgoalSlotBridged, IntegrationProcessor::prepareGoalRuleImplicationReductios.
struct Phase3ParsedPremise {
    uint8_t neg;
    StrSpan pred;
    int32_t arity;
    StrSpan args[ExecutionParameters::MAX_ARITY];
};

/// @brief Check whether a Depth-1 intermediate compound subgoal slot is safely bridged to the goal head.
///
/// @details
/// Prevents side-premise-bound Depth-1 intermediate subgoals (for example `bez1` or
/// `strictOrder`) from bypassing `D-1184`'s head-and-anchor binding requirement on Depth-2
/// named implication reductios (`D-1260`). A slot passes if:
/// - Every non-anchor variable in `prems[missSlot]` already appears in `headArgs`
///   (head-and-anchor bound, zero side-premise fan-out); OR
/// - It shares at least one non-anchor variable with `headArgs`, `headArgs` contains at
///   least one non-anchor variable absent from `prems[missSlot]` (`head \ miss` non-empty),
///   and every unbound non-anchor variable `u` in `prems[missSlot]` appears in at least
///   one non-anchor side premise `k != missSlot` that (a) contains a non-anchor variable
///   in `head \ miss` and (b) contains no singleton non-anchor variable across the
///   non-anchor literals `{head, prems[0..premiseN-1]} \ {anchorIdx}` (counting each
///   literal at most once even if a variable repeats inside it).
///
/// @param headArgs  Parsed arguments of the rule's flat head atom.
/// @param headArgN  Number of arguments in @p headArgs (`0 < headArgN <= MAX_ARITY`).
/// @param ancArgs   Parsed arguments of the rule's anchor premise when `anchorIdx >= 0`, else `nullptr`.
/// @param ancArgN   Number of arguments in @p ancArgs (`0 <= ancArgN <= MAX_ARITY` when `anchorIdx >= 0`).
/// @param prems     Parsed premises for all rule premise slots (`0..premiseN-1`).
/// @param premiseN  Total number of premises in @p prems including any anchor (`2 <= premiseN <= MAX_ADMISSION_KEY_ELEMENTS`).
/// @param anchorIdx Index of the single anchor premise, or `-1` when unanchored.
/// @param missSlot  Index of the candidate Depth-1 intermediate subgoal premise.
/// @return `true` if and only if the slot satisfies head-and-anchor binding or bridged side-premise binding.
/// @invariant Pure read; zero heap allocation; zero recursion (`I-432`).
/// @see IntegrationProcessor::prepareGoalRuleImplicationReductios.
bool phase3Depth1SubgoalSlotBridged(
    const StrSpan* headArgs, int32_t headArgN,
    const StrSpan* ancArgs, int32_t ancArgN,
    const Phase3ParsedPremise* prems, int32_t premiseN,
    int32_t anchorIdx, int32_t missSlot) {
    assert(headArgs != nullptr && headArgN > 0 && headArgN <= ExecutionParameters::MAX_ARITY
        && "phase3Depth1SubgoalSlotBridged: head argument count out of bounds");
    assert(prems != nullptr && premiseN >= 2
        && premiseN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
        && "phase3Depth1SubgoalSlotBridged: premise count out of bounds");
    assert(missSlot >= 0 && missSlot < premiseN && missSlot != anchorIdx
        && "phase3Depth1SubgoalSlotBridged: missSlot must index a non-anchor premise");
    assert((anchorIdx == -1
            || (anchorIdx >= 0 && anchorIdx < premiseN && ancArgs != nullptr
                && ancArgN >= 0 && ancArgN <= ExecutionParameters::MAX_ARITY))
        && "phase3Depth1SubgoalSlotBridged: anchor metadata must match anchorIdx");
    for (int32_t k = 0; k < premiseN; ++k) {
        if (k == anchorIdx) continue;
        assert(prems[k].arity > 0 && prems[k].arity <= ExecutionParameters::MAX_ARITY
            && "phase3Depth1SubgoalSlotBridged: non-anchor premise arity out of bounds");
    }

    const auto containsSpanToken = [](const StrSpan* arr, int32_t n, StrSpan tok) -> bool {
        for (int32_t i = 0; i < n; ++i) {
            if (equalSpans(arr[i], tok)) return true;
        }
        return false;
    };
    const auto isNonAnchorVar = [&](StrSpan tok) -> bool {
        if (startsWithSpan(tok, "u_", 2)) return false;
        if (anchorIdx >= 0 && containsSpanToken(ancArgs, ancArgN, tok)) return false;
        return true;
    };

    const Phase3ParsedPremise& miss = prems[missSlot];
    bool hasUnbound = false;
    bool hasSharedHeadVar = false;
    for (int32_t a = 0; a < miss.arity; ++a) {
        const StrSpan tok = miss.args[a];
        if (!isNonAnchorVar(tok)) continue;
        if (containsSpanToken(headArgs, headArgN, tok)) {
            hasSharedHeadVar = true;
        } else {
            hasUnbound = true;
        }
    }
    if (!hasUnbound) return true;
    if (!hasSharedHeadVar) return false;

    bool hasOtherHeadVar = false;
    for (int32_t a = 0; a < headArgN; ++a) {
        const StrSpan tok = headArgs[a];
        if (isNonAnchorVar(tok) && !containsSpanToken(miss.args, miss.arity, tok)) {
            hasOtherHeadVar = true;
            break;
        }
    }
    if (!hasOtherHeadVar) return false;

    const auto literalOccurrenceCount = [&](StrSpan var) -> int32_t {
        int32_t occ = containsSpanToken(headArgs, headArgN, var) ? 1 : 0;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == anchorIdx) continue;
            if (containsSpanToken(prems[k].args, prems[k].arity, var)) ++occ;
        }
        return occ;
    };

    for (int32_t a = 0; a < miss.arity; ++a) {
        const StrSpan u = miss.args[a];
        if (!isNonAnchorVar(u) || containsSpanToken(headArgs, headArgN, u)) continue;
        bool foundBridge = false;
        for (int32_t k = 0; k < premiseN; ++k) {
            if (k == anchorIdx || k == missSlot) continue;
            const Phase3ParsedPremise& side = prems[k];
            if (!containsSpanToken(side.args, side.arity, u)) continue;
            bool bridgesToOtherHead = false;
            bool hasSingleton = false;
            for (int32_t wi = 0; wi < side.arity; ++wi) {
                const StrSpan w = side.args[wi];
                if (!isNonAnchorVar(w)) continue;
                if (containsSpanToken(headArgs, headArgN, w)
                    && !containsSpanToken(miss.args, miss.arity, w)) {
                    bridgesToOtherHead = true;
                }
                if (literalOccurrenceCount(w) < 2) {
                    hasSingleton = true;
                    break;
                }
            }
            if (bridgesToOtherHead && !hasSingleton) {
                foundBridge = true;
                break;
            }
        }
        if (!foundBridge) return false;
    }
    return true;
}

} // namespace

/// @brief Bind inputs for integration processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param scopeTypes Borrowed ScopeTypeResolver interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param disintegrationProcessor Borrowed DisintegrationProcessor interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param implicationSubproofs Borrowed ImplicationSubproofs interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param unaryIntegrationProcessor Borrowed UnaryIntegrationProcessor interface or state; must outlive this component.
/// @param compactRuleProcessor Borrowed CompactRuleProcessor interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface (the class-aware known probe of the known-part checks); must outlive this component.
/// @return None; construction binds the supplied references.
IntegrationProcessor::IntegrationProcessor(AdmissionPolicy& admissionPolicy, CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, IntegrationInstructionBuilder& integrationBuilder, const ProverParameters& parameters, ScopeTypeResolver& scopeTypes, AdmissionMemory& admissionMemory, DisintegrationProcessor& disintegrationProcessor, HashRuleInstaller& hashRuleInstaller, ImplicationSubproofs& implicationSubproofs, RejectedSourceReplay& rejectedSourceReplay, StatementMemory& statementMemory, UnaryIntegrationProcessor& unaryIntegrationProcessor, CompactRuleProcessor& compactRuleProcessor, EquivalenceQueries& equivalenceQueries) : admissionPolicy(admissionPolicy), canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), definitions(definitions), integrationBuilder(integrationBuilder), parameters(parameters), scopeTypes(scopeTypes), admissionMemory(admissionMemory), disintegrationProcessor(disintegrationProcessor), hashRuleInstaller(hashRuleInstaller), implicationSubproofs(implicationSubproofs), rejectedSourceReplay(rejectedSourceReplay), statementMemory(statementMemory), unaryIntegrationProcessor(unaryIntegrationProcessor), compactRuleProcessor(compactRuleProcessor), equivalenceQueries(equivalenceQueries) {}

/// @brief Whether any rule head can match an input under CNFE's head match,
///        judged by the input's operator alone.
///
/// @details
/// CNFE accepts a chain only when its head names the input's operator, that
/// operator has a config, and each of the head's one or two constants sits at
/// a slot whose definition set is `(1)`. Both config facts depend on the
/// operator alone, so an input whose operator has no config or no `(1)` slot
/// cannot match any chain and its probe is skipped before any chain is
/// touched. Shared by CNFE and the contradiction-scope demand.
///
/// @param inputName The input's operator name (`extractExpressionSpan`).
/// @param inputArgN The input's argument count.
/// @return True iff the operator has a config with at least one `(1)` slot
///         among the first @p inputArgN slots.
/// @invariant Pure; allocates nothing.
/// @see checkNecessityForEquality, collectHeadMatchChains.
bool IntegrationProcessor::headMatchPossible(StrSpan inputName, int32_t inputArgN) const {
    const StaticCoreConfig* inputCfg = this->definitions.staticImage().coreConfig(inputName);
    if (inputCfg == nullptr) return false;
    for (int32_t i = 0; i < inputArgN; ++i) {
        const StaticDefSetEntry* ds = gl::StaticDefinitionImage::findDefinitionSet(inputCfg, i + 1);
        if (ds != nullptr && equalSpans(ds->pattern, StrSpan("(1)", 3))) return true;
    }
    return false;
}

/// @brief The masked head key under which CNFE's head match indexes one
///        rule chain, or an empty span when no input can ever match it.
///
/// @details
/// A chain is acceptable when its head has one constant (a non-`u_`
/// argument), or two constants beside at least one other argument, the
/// head's operator has a config, and each constant's slot has the definition
/// set `(1)`. Its key is `maskedHeadKey` of the head with the constant slots
/// masked; the key carries the head's sign. These are the per-chain checks
/// that depend on the chain alone; the input side is probed with the same key
/// shape (`collectHeadMatchChains`). The contradiction-scope demand reads the
/// key of a newly installed chain to find the facts it can match.
///
/// @param mb      The owning LB (its `originals` and `ruleInterner`).
/// @param chainId The chain id in `overallHashMemory.originals`; `>= 1`.
/// @param keyBuf  Caller buffer receiving the key bytes.
/// @param cap     Capacity of @p keyBuf; an overflow asserts.
/// @return The key as a span over @p keyBuf, or an empty span.
/// @invariant Reads only; mints nothing.
/// @see ensureOriginalsHeadIndexBuilt, maskedHeadKey, OriginalsHeadIndex.
StrSpan IntegrationProcessor::maskedKeyOfChain(const Memory& mb, int32_t chainId, char* keyBuf,
                                               int32_t cap) const {
    assert(chainId >= 1 && chainId <= mb.overallHashMemory.originals.count()
        && "maskedKeyOfChain: chain id outside the rule-chain map");
    const StrSpan kb = mb.overallHashMemory.originals.inner().keyAt(chainId);
    const IdVecKeyView kv = viewIdVecKey(kb);
    const int32_t n = kv.count();
    if (n == 0) return StrSpan("", 0);   // an empty chain has no head; never matched
    const StrSpan headView = mb.ruleInterner.decodeView(kv.idAt(n - 1));
    const StrSpan headName = extractExpressionSpan(headView);
    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
    const int32_t headArgN = getArgsSpans(headView, headArgs,
                                          ExecutionParameters::MAX_ARITY);
    int32_t constantSlots[2] = { -1, -1 };
    int32_t constantCount = 0;
    for (int32_t i = 0; i < headArgN; ++i) {
        const bool isVar = (headArgs[i].len >= 2 && headArgs[i].ptr[0] == 'u'
                            && headArgs[i].ptr[1] == '_');
        if (isVar) continue;
        if (constantCount < 2) constantSlots[constantCount] = i;
        ++constantCount;
    }
    if (constantCount != 1 && !(constantCount == 2 && headArgN > 2))
        return StrSpan("", 0);
    const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(headName);
    if (cfg == nullptr) return StrSpan("", 0);
    for (int32_t t = 0; t < constantCount; ++t) {
        const StaticDefSetEntry* ds =
            gl::StaticDefinitionImage::findDefinitionSet(cfg, constantSlots[t] + 1);
        if (ds == nullptr || !equalSpans(ds->pattern, StrSpan("(1)", 3)))
            return StrSpan("", 0);
    }
    // The head's sign is part of the key: a head concluding the negation of
    // a deposit never matches it.
    const bool negatedHead = headView.len > 0 && headView.ptr[0] == '!';
    return maskedHeadKey(headName, negatedHead, headArgs, headArgN,
                         constantSlots[0], keyBuf, cap, constantSlots[1]);
}

/// @brief Bring the block's derived rule-head index up to date with its
///        rule-chain map.
///
/// @details
/// Extends `overallHashMemory.originalsHeadIndex` over the chains installed
/// since its last build: each chain under its head operator and, when
/// `maskedKeyOfChain` accepts it, under its masked head key. Every consumer of
/// the masked family builds it through this one function, so the family holds
/// exactly the keys CNFE's verdict accepts.
///
/// @param mb The owning LB.
/// @return Nothing.
/// @invariant Mints only into the index's own derived interners.
/// @see OriginalsHeadIndex::ensureBuilt, maskedKeyOfChain.
void IntegrationProcessor::ensureOriginalsHeadIndexBuilt(Memory& mb) const {
    OriginalsHeadIndex& headIndex = mb.overallHashMemory.originalsHeadIndex;
    // One key buffer for the builder: the index copies a key before the next
    // callback.
    char keyBuf[kMaxMaskedHeadKeyBytes];
    headIndex.ensureBuilt(mb.overallHashMemory.originals.count(),
        [&](int32_t id) -> StrSpan {
            const StrSpan kb = mb.overallHashMemory.originals.inner().keyAt(id);
            const IdVecKeyView kv = viewIdVecKey(kb);
            const int32_t n = kv.count();
            if (n == 0) return StrSpan("", 0);   // an empty chain has no head; never matched
            return extractExpressionSpan(mb.ruleInterner.decodeView(kv.idAt(n - 1)));
        },
        [&](int32_t id) -> StrSpan {
            return maskedKeyOfChain(mb, id, keyBuf, kMaxMaskedHeadKeyBytes);
        });
}

/// @brief Whether a rule's premises compute one of its variables by
///        function values at determined arguments
///        (D-893, D-1045).
///
/// @details
/// @p premises are a rule's premises after its head was bound: an argument
/// the head fixes is spelled `u_`. Determined are the `u_` names, every
/// argument of an anchor premise, and the outputs the walk adds. A premise
/// evaluates when it is a positive configured expression with one output
/// slot that the configuration lists as uniquely definable, holding a name
/// that is not determined yet, while its other arguments are determined, and
/// when it is an atomic function value (a function application `in2`, an
/// operation `in3`; its compiled entity is atomic or absent) or a compound
/// whose definition is a recipe of such values
/// (`AdmissionPolicy::compoundDefinitionIsRecipe`: `mac`); its output is
/// then determined. The walk repeats until no premise evaluates. The
/// premises compute @p variable when every premise, the anchor aside, was
/// evaluated and @p variable is determined: the rule is a recipe of function
/// values, each at arguments already known, ending in the value. A premise
/// that evaluates nothing (a typing, a relation, a negated premise, an
/// operator whose output is already determined, a compound whose definition
/// constructs an object) makes the answer false: such a compound's value is
/// not read off, it has to be constructed, and a rule over such values
/// cannot stand in for a definition (ENT2's lemma "powSeq, fold give power"
/// is no recipe).
///
/// The walk itself is `AdmissionPolicy::premisesEvaluate`, shared with the
/// goal-shot pass (D-1050); this
/// member asks it with the variable.
///
/// @param premises The bound premises, in rule order (at most 64).
/// @param premiseN Their number.
/// @param variable The rule variable asked for (the head's open output; not
///                 empty).
/// @return True iff the premises compute @p variable.
/// @invariant Pure read of the texts and the configuration; 0% heap.
/// @see AdmissionPolicy::premisesEvaluate — the walk;
///      ruleComputesCompound, forEachGoalDemandVariant.
bool IntegrationProcessor::premisesComputeVariable(const StrSpan* premises, int32_t premiseN,
        StrSpan variable) const {
    assert(variable.len > 0 && "premisesComputeVariable: a variable is asked for");
    return admissionPolicy.premisesEvaluate(premises, premiseN, variable);
}

/// @brief Do the premises of a rule in an induction step block compute a
///        goal shot's open output from the block's predecessor value
///        (D-1162)?
///
/// @details
/// Extracts the step-lemma check shared with @ref ruleComputesCompound
/// (D-1045) so @ref forEachGoalDemandVariant also waives the four-premise
/// floor when a rule below the floor is an inductive step lemma in a step
/// block whose recursion hypothesis is `(in2[rec, K, s])`. Evaluates true when
/// @p mb has such a step hypothesis, @p targetArgs holds canonical K in at
/// least one non-output slot, and @p bound contains:
/// 1. a unique step premise `(in2[r, K', s'])` matching K and s canonically
///    at @p scope (either `u_`-prefixed or via the rule's anchor premise) with
///    a rule-variable predecessor `r`;
/// 2. a unique predecessor-value premise of @p operatorName of arity
///    @p targetArgN with a rule-variable output `p != r`, `r` in every
///    induction slot, and every other fixed slot matching @p targetArgs
///    canonically at @p scope;
/// 3. remaining premises that satisfy @ref premisesComputeVariable for
///    @p openVariable once `r` and `p` are marked `u_`-prefixed.
///
/// @param mb              The owning logical block.
/// @param scope           The registered target validity scope.
/// @param operatorName    The target expression's operator core name.
/// @param outputSlot      Output slot index within @p targetArgs.
/// @param targetArgs      Target expression arguments (bare for a goal shot,
///                        `u_`-prefixed when @p targetUPrefixed is true).
/// @param targetArgN      Number of arguments in @p targetArgs.
/// @param targetUPrefixed True when fixed slots in @p targetArgs carry `u_`.
/// @param bound           Head-bound rule premises (at most 64).
/// @param premiseN        Number of premises in @p bound.
/// @param openVariable    Rule variable asked for at @p outputSlot.
/// @param strArena        Caller's string-tier scratch arena (scoped inside).
/// @return True iff the step-block premises compute @p openVariable.
/// @invariant Pure read of block classes, anchor syntax, and definition config;
///            0% heap (uses bounded @p strArena scratch scope).
/// @see premisesComputeVariable, ruleComputesCompound, forEachGoalDemandVariant.
bool IntegrationProcessor::stepRulePremisesComputeVariable(Memory& mb, NameId scope, StrSpan operatorName,
        int32_t outputSlot, const StrSpan* targetArgs, int32_t targetArgN, bool targetUPrefixed,
        const StrSpan* bound, int32_t premiseN, StrSpan openVariable, ScratchArena& strArena) const {
    assert(scope != 0 && "stepRulePremisesComputeVariable: expected a registered scope");
    assert(operatorName.len > 0 && "stepRulePremisesComputeVariable: expected an operator name");
    assert(targetArgs != nullptr && targetArgN > 0 && targetArgN <= ExecutionParameters::MAX_ARITY
        && "stepRulePremisesComputeVariable: target arguments within MAX_ARITY");
    assert(outputSlot >= 0 && outputSlot < targetArgN
        && "stepRulePremisesComputeVariable: output slot lies within target arguments");
    assert(premiseN >= 0 && premiseN <= 64
        && "stepRulePremisesComputeVariable: a rule of at most 64 premises");
    assert((bound != nullptr || premiseN == 0)
        && "stepRulePremisesComputeVariable: expected bound premises");
    assert(openVariable.len > 0 && "stepRulePremisesComputeVariable: expected an open variable");
    if (mb.recursionHypothesisId == 0
            || !startsWithSpan(mb.nameMap.decodeView(mb.recursionHypothesisId), "(in2[", 5))
        return false;
    ScratchScope frame(strArena);
    const auto atScope = [&](StrSpan name) {
        const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, name, scope);
        return StrSpan(ScratchString::copyFrom(strArena, representative.ptr, representative.len));
    };
    StrSpan variable;
    StrSpan zero;
    StrSpan successorFunction;
    AdmissionMemory::decodeStepHypothesis(mb, /*zeroBlock=*/false, strArena, variable, zero, successorFunction);
    const StrSpan inductionVariable = atScope(variable);
    const StrSpan successor = atScope(successorFunction);
    bool inductionSlot[ExecutionParameters::MAX_ARITY] = {};
    StrSpan canonicalTarget[ExecutionParameters::MAX_ARITY];
    bool holdsInduction = false;
    for (int32_t a = 0; a < targetArgN; ++a) {
        if (a == outputSlot) continue;
        StrSpan bare = targetArgs[a];
        if (targetUPrefixed) {
            assert(startsWithSpan(bare, "u_", 2)
                && "stepRulePremisesComputeVariable: fixed signature argument carries u_ prefix");
            bare = StrSpan(bare.ptr + 2, bare.len - 2);
        }
        const StrSpan canonicalArg = atScope(bare);
        inductionSlot[a] = equalSpans(canonicalArg, inductionVariable);
        holdsInduction = holdsInduction || inductionSlot[a];
        canonicalTarget[a] = StrSpan(concatScratch(strArena, { StrSpan("u_", 2), canonicalArg }));
    }
    if (!holdsInduction) return false;
    const auto isAnchor = [](StrSpan e) {
        return e.len >= 7 && equalSpans(StrSpan(e.ptr, 7), StrSpan("(Anchor", 7));
    };
    int32_t anchorIndex = -1;
    for (int32_t k = 0; k < premiseN && anchorIndex < 0; ++k)
        if (isAnchor(bound[k])) anchorIndex = k;
    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
    const int32_t anchorArgN = anchorIndex < 0 ? 0
        : getArgsSpans(bound[anchorIndex], anchorArgs, ExecutionParameters::MAX_ARITY);
    const auto isAnchorArgument = [&](StrSpan name) {
        for (int32_t a = 0; a < anchorArgN; ++a)
            if (equalSpans(anchorArgs[a], name)) return true;
        return false;
    };
    const auto isRuleVariable = [&](StrSpan name) {
        return !startsWithSpan(name, "u_", 2) && !isAnchorArgument(name);
    };
    const auto namesAtScope = [&](StrSpan name, StrSpan wanted) {
        if (!startsWithSpan(name, "u_", 2)) return false;
        return equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb,
            StrSpan(name.ptr + 2, name.len - 2), scope), wanted);
    };
    const auto namesSuccessor = [&](StrSpan name) {
        if (startsWithSpan(name, "u_", 2)) return namesAtScope(name, successor);
        if (anchorIndex < 0) return false;
        StrSpan blockAnchor[ExecutionParameters::MAX_ARITY];
        const int32_t blockAnchorN = ScopeSyntax::anchorArgumentSpans(mb,
            extractExpressionSpan(bound[anchorIndex]), blockAnchor, ExecutionParameters::MAX_ARITY);
        if (blockAnchorN == 0) return false;
        assert(blockAnchorN == anchorArgN
            && "stepRulePremisesComputeVariable: one anchor name has one arity in the rule and the block");
        for (int32_t a = 0; a < anchorArgN; ++a) {
            if (!equalSpans(anchorArgs[a], name)) continue;
            if (equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, blockAnchor[a], scope), successor))
                return true;
        }
        return false;
    };
    // 1. The step premise `(in2[r,K,s])`.
    int32_t stepIndex = -1;
    int32_t stepN = 0;
    StrSpan predecessor;
    for (int32_t k = 0; k < premiseN; ++k) {
        if (k == anchorIndex || !startsWithSpan(bound[k], "(in2[", 5)) continue;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        if (getArgsSpans(bound[k], args, ExecutionParameters::MAX_ARITY) != 3) continue;
        if (!namesAtScope(args[1], inductionVariable) || !namesSuccessor(args[2])
                || !isRuleVariable(args[0])) continue;
        ++stepN;
        stepIndex = k;
        predecessor = args[0];
    }
    if (stepN != 1) return false;
    // 2. The value at the predecessor: the operator at r.
    int32_t valueIndex = -1;
    int32_t valueN = 0;
    StrSpan value;
    for (int32_t k = 0; k < premiseN; ++k) {
        if (k == anchorIndex || k == stepIndex) continue;
        const StrSpan premise = bound[k];
        if (premise.len == 0 || premise.ptr[0] != '('
                || !equalSpans(extractExpressionSpan(premise), operatorName)) continue;
        StrSpan args[ExecutionParameters::MAX_ARITY];
        if (getArgsSpans(premise, args, ExecutionParameters::MAX_ARITY) != targetArgN) continue;
        bool matches = true;
        for (int32_t a = 0; a < targetArgN && matches; ++a) {
            if (a == outputSlot)
                matches = isRuleVariable(args[a]) && !equalSpans(args[a], predecessor);
            else if (inductionSlot[a])
                matches = equalSpans(args[a], predecessor);
            else
                matches = equalSpans(args[a], canonicalTarget[a])
                    || namesAtScope(args[a], StrSpan(canonicalTarget[a].ptr + 2, canonicalTarget[a].len - 2));
        }
        if (!matches) continue;
        ++valueN;
        valueIndex = k;
        value = args[outputSlot];
    }
    if (valueN != 1) return false;
    // 3. The other premises with r and p determined.
    const StrSpan knownPredecessor(concatScratch(strArena, { StrSpan("u_", 2), predecessor }));
    const StrSpan knownValue(concatScratch(strArena, { StrSpan("u_", 2), value }));
    const StrReplacement known[2] = { { predecessor, knownPredecessor }, { value, knownValue } };
    StrSpan rest[64];
    int32_t restN = 0;
    for (int32_t k = 0; k < premiseN; ++k) {
        if (k == stepIndex || k == valueIndex) continue;
        rest[restN++] = StrSpan(replaceKeysScratch(strArena, bound[k], known, 2));
    }
    const StrSpan asked = equalSpans(openVariable, predecessor) ? knownPredecessor
        : equalSpans(openVariable, value) ? knownValue : openVariable;
    return premisesComputeVariable(rest, restN, asked);
}

/// @brief Whether a visible rule computes a compound operator's value from
///        the operator's fixed arguments alone (D-893), or, in an induction
///        step block, from them and the value a statement names at the
///        predecessor (D-1045).
///
/// @details
/// @p signature must be a compound operator whose only open argument is its
/// uniquely definable output (`AdmissionPolicy::goalShotSlotQualifies`: a
/// positive configured operator with a compiled entity that is not atomic,
/// every other argument `u_`). It is read in its canonical form at @p scope
/// (`CanonicalTemplateMatcher::canonicalAdmissionText`), so an argument the
/// scope's classes equate with a rule's fixed argument binds: a zero block
/// reads the induction variable as the zero. A rule computes it when
/// - its head carries the operator, an owner of it is visible at @p scope
///   (`forEachVisibleHeadChain`: the block's own chains, then the received
///   chains of its theorem store), every fixed `u_` argument of the head
///   equals the signature's argument at its slot, every rule variable of the
///   head binds one argument of the signature consistently, and the head's
///   output slot holds a rule variable that occurs nowhere else in the head;
/// - its premises, bound by the head, compute the head's output variable
///   (`premisesComputeVariable`): the anchor aside, they can be taken in an
///   order in which each is a function value that is read off
///   (`AdmissionPolicy::functionValueIsReadOff`: atomic, or a compound whose
///   definition is a recipe, such as `mac`) at its one uniquely definable
///   output, holding a rule variable that is not yet determined, while every
///   other argument is determined (a `u_` name, an argument of the anchor
///   premise, a variable the head binds, an earlier premise's output); the
///   head's output variable is determined at the end.
/// Such a rule is a recipe: function values at known arguments, one after
/// the other, ending in the operator's value. Rung 1.4a of HWD1 is one
/// (`A(0) = d`, `W(0) = w`, `d * w = t` give `placeVal(0, W, A, t)`).
///
/// For a compound whose own definition is a recipe
/// (`AdmissionPolicy::compoundDefinitionIsRecipe`), the first way also asks
/// that the rule can give the value at @p scope
/// (D-1047). A bound premise that
/// holds a `u_` name that is neither a fixed argument of the signature (also
/// read through the classes of @p scope) nor an argument of the anchor (of
/// the rule's anchor premise or of the block's anchor) reads a function that
/// only the rule fixes, such as the term sequence of a local rule. Such a
/// premise counts only when a statement known at @p scope or at an ancestor
/// names its value at its bound arguments: `knownVersionSettlesMarkedPremise`
/// asked of the premise with `marker` at its output and its `u_` prefixes
/// removed. When one of its other arguments is no `u_` name (an earlier
/// premise's output), no statement can name that value, and it does not
/// count either. A rule with a premise that does not count does not compute
/// the signature, and the next rule is asked. Opening a recipe definition
/// searches no hidden object: its parts are function values, each filled by
/// the one value a statement names, so the definition is prepared where no
/// visible rule can give the value. For a compound whose definition is no
/// recipe the first way is unchanged, and so is the second way.
///
/// The second way, tried when the first fails, holds only in a block whose
/// recursion hypothesis is `(in2[rec,K,s])` (a weak or strong step block; a
/// zero block's hypothesis is `(=[K,zero])`), when the signature holds the
/// induction variable K (read at @p scope) at one of its other slots at least,
/// and when a statement already names the signature's value at the
/// predecessor: the signature's operator with its fixed arguments, `rec`
/// where it holds K, and any name at the output, known at @p scope, at an
/// ancestor of it, or in an `_if_` fence whose fence root is @p scope or an
/// ancestor of it (`valueNamedAtScopeOrFenceBelow`). A fence assumes nothing
/// (I-380), so a statement in it holds at its root. Nothing is assumed about
/// the hypothesis: the value at the predecessor is on the table. The bound
/// premises then compute the head's output when
/// 1. exactly one of them is the step premise `(in2[r,K,s])`: K' names K,
///    s' names s (a `u_` name, or the variable that the rule's anchor
///    premise holds at the slot where the block's anchor statement holds s),
///    and r is a rule variable (no `u_` name, no argument of the anchor
///    premise); it determines r, which stands for the block's `rec`;
/// 2. exactly one of the others is the value at r: the signature's operator
///    with, slot by slot, the signature's arguments, except r where the
///    signature holds K and a rule variable p at the output slot (no `u_`
///    name, not r, no argument of the anchor premise); it determines p;
/// 3. the remaining premises, with r and p spelled as `u_` names, compute the
///    head's output by the walk of the first way.
/// Rung 1.4b of HWD1 is such a rule (`in2[r,k,s]`,
/// `placeVal(r, W, A, p)`, `A(k) = d`, `W(k) = w`, `mac[+,*,p,d,w,e]` give
/// `placeVal(k, W, A, e)`).
///
/// @param mb        The owning block (single-threaded seam).
/// @param signature The instruction part's signature, `u_` form.
/// @param scope     The scope the rule must be visible at (registered).
/// @return True iff @p signature has the shape and such a rule is visible.
/// @invariant Writes no proof container; mints only into the head index's
///            derived interners, synchronizes the derived statement index and
///            builds the canonical view of a scope seen for the first time;
///            0% heap (the slot's scratch arenas).
/// @see holdDefinitionsOfComputedCompounds, forEachVisibleHeadChain,
///      AdmissionPolicy::goalShotSlotQualifies,
///      AdmissionPolicy::functionValueIsReadOff,
///      valueNamedAtScopeOrFenceBelow, AdmissionMemory::decodeStepHypothesis,
///      AdmissionPolicy::compoundDefinitionIsRecipe,
///      knownVersionSettlesMarkedPremise.
bool IntegrationProcessor::ruleComputesCompound(Memory& mb, StrSpan signature, NameId scope) {
    assert(scope != 0 && "ruleComputesCompound: expected a registered scope");
    if (!admissionPolicy.goalShotSlotQualifies(&signature, 1, 0)) return false;
    const StrSpan operatorName = extractExpressionSpan(signature);
    const StaticCoreConfig* config = this->definitions.staticImage().coreConfig(operatorName);
    assert(config != nullptr && config->outputIndices.size() == 1
        && "ruleComputesCompound: a compound operator has one output slot");
    const int32_t outputSlot = config->outputIndices[0];
    ensureOriginalsHeadIndexBuilt(mb);
    ScratchArena& strArena = workerStringScratch();
    ScratchArena& genArena = workerGenScratch();
    ScratchScope strFrame(strArena);
    // The signature as the scope's classes read it.
    const ScratchString canonical = canonicalTemplates.canonicalAdmissionText(mb, signature, scope, strArena, true);
    StrSpan signatureArgs[ExecutionParameters::MAX_ARITY];
    const int32_t signatureArgN = getArgsSpans(StrSpan(canonical), signatureArgs, ExecutionParameters::MAX_ARITY);
    // The second way (D-1045): a step
    // block whose recursion hypothesis is `(in2[rec,K,s])`, the induction
    // variable K in a fixed slot of the signature, and a statement that
    // names the signature's value at `rec`. All names are read at the scope
    // and copied before the rules are read.
    const auto atScope = [&](StrSpan name) {
        const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, name, scope);
        return StrSpan(ScratchString::copyFrom(strArena, representative.ptr, representative.len));
    };
    bool stepWay = false;
    StrSpan inductionVariable;
    bool inductionSlot[ExecutionParameters::MAX_ARITY] = {};
    if (mb.recursionHypothesisId != 0
            && startsWithSpan(mb.nameMap.decodeView(mb.recursionHypothesisId), "(in2[", 5)) {
        StrSpan variable;
        StrSpan zero;
        StrSpan successorFunction;
        AdmissionMemory::decodeStepHypothesis(mb, /*zeroBlock=*/false, strArena, variable, zero, successorFunction);
        inductionVariable = atScope(variable);
        // The signature's value at the predecessor as a marked premise: the
        // fixed arguments bare, `rec` where the signature holds K, `marker`
        // at the output.
        constexpr int32_t kPartCap = 2 * ExecutionParameters::MAX_ARITY + 2;
        StrSpan parts[kPartCap];
        int32_t partN = 0;
        parts[partN++] = StrSpan("(", 1);
        parts[partN++] = operatorName;
        bool holdsInduction = false;
        for (int32_t a = 0; a < signatureArgN; ++a) {
            parts[partN++] = StrSpan(a == 0 ? "[" : ",", 1);
            if (a == outputSlot) {
                parts[partN++] = StrSpan("marker", 6);
                continue;
            }
            assert(startsWithSpan(signatureArgs[a], "u_", 2)
                && "ruleComputesCompound: every argument of the shape but its output is fixed");
            const StrSpan bare(signatureArgs[a].ptr + 2, signatureArgs[a].len - 2);
            inductionSlot[a] = equalSpans(bare, inductionVariable);
            holdsInduction = holdsInduction || inductionSlot[a];
            parts[partN++] = inductionSlot[a] ? StrSpan("rec", 3) : bare;
        }
        parts[partN++] = StrSpan("])", 2);
        assert(partN <= kPartCap && "ruleComputesCompound: the value at the predecessor fits its parts");
        if (holdsInduction) {
            const ScratchString atPredecessor = concatScratch(strArena, parts, partN);
            stepWay = valueNamedAtScopeOrFenceBelow(mb, StrSpan(atPredecessor), scope);
        }
    }
    const auto isAnchor = [](StrSpan e) {
        return e.len >= 7 && equalSpans(StrSpan(e.ptr, 7), StrSpan("(Anchor", 7));
    };
    // The first way over a recipe compound asks that the rule can give the
    // value at the scope (D-1047).
    // The recipe test and the block's anchor are read once, at the first
    // premise that reads a function only the rule fixes.
    int32_t recipeAnswer = -1;
    const auto definitionIsRecipe = [&]() {
        if (recipeAnswer < 0)
            recipeAnswer = admissionPolicy.compoundDefinitionIsRecipe(signature, outputSlot, 0) ? 1 : 0;
        return recipeAnswer == 1;
    };
    StrSpan blockAnchor[ExecutionParameters::MAX_ARITY];
    int32_t blockAnchorN = -1;
    // Whether the `u_` name of a bound premise is fixed by the rule alone:
    // no argument of the rule's anchor premise, no fixed argument of the
    // signature (as written or through the scope's classes), no argument of
    // the block's anchor.
    const auto onlyTheRuleFixes = [&](StrSpan name, const StrSpan* anchorPremiseArgs, int32_t anchorPremiseArgN) {
        for (int32_t a = 0; a < anchorPremiseArgN; ++a)
            if (equalSpans(anchorPremiseArgs[a], name)) return false;
        const StrSpan bare(name.ptr + 2, name.len - 2);
        const StrSpan representative = atScope(bare);
        for (int32_t a = 0; a < signatureArgN; ++a) {
            if (a == outputSlot) continue;
            assert(startsWithSpan(signatureArgs[a], "u_", 2)
                && "ruleComputesCompound: every argument of the shape but its output is fixed");
            const StrSpan fixed(signatureArgs[a].ptr + 2, signatureArgs[a].len - 2);
            if (equalSpans(fixed, bare) || equalSpans(fixed, representative)) return false;
        }
        if (blockAnchorN < 0)
            blockAnchorN = ScopeSyntax::anchorArgumentSpans(mb, rejectedSourceReplay.batchAnchorName(),
                blockAnchor, ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < blockAnchorN; ++a)
            if (equalSpans(blockAnchor[a], bare) || equalSpans(blockAnchor[a], representative)) return false;
        return true;
    };
    // Called for a rule whose bound premises compute the head's output: true
    // unless the compound's definition is a recipe and a premise that reads
    // a function only the rule fixes has no value a statement known at the
    // scope or an ancestor names at its bound arguments.
    const auto functionValuesNamed = [&](const StrSpan* bound, int32_t premiseN) {
        int32_t anchorIndex = -1;
        for (int32_t k = 0; k < premiseN && anchorIndex < 0; ++k)
            if (isAnchor(bound[k])) anchorIndex = k;
        StrSpan anchorPremiseArgs[ExecutionParameters::MAX_ARITY];
        const int32_t anchorPremiseArgN = anchorIndex < 0 ? 0
            : getArgsSpans(bound[anchorIndex], anchorPremiseArgs, ExecutionParameters::MAX_ARITY);
        for (int32_t k = 0; k < premiseN; ++k) {
            if (isAnchor(bound[k])) continue;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(bound[k], args, ExecutionParameters::MAX_ARITY);
            bool readsRuleFunction = false;
            for (int32_t a = 0; a < argN && !readsRuleFunction; ++a)
                readsRuleFunction = startsWithSpan(args[a], "u_", 2)
                    && onlyTheRuleFixes(args[a], anchorPremiseArgs, anchorPremiseArgN);
            if (!readsRuleFunction) continue;
            if (!definitionIsRecipe()) return true;
            int32_t output = -1;
            const bool readOff = admissionPolicy.functionValueIsReadOff(bound[k], 0, output);
            assert(readOff && output >= 0 && output < argN
                && "ruleComputesCompound: every premise of a computing rule is a function value that is read off");
            (void)readOff;
            assert(!startsWithSpan(args[output], "u_", 2)
                && "ruleComputesCompound: a premise of a computing rule determines an open output");
            // An input that is an earlier premise's output has no name a
            // statement can hold.
            for (int32_t a = 0; a < argN; ++a)
                if (a != output && !startsWithSpan(args[a], "u_", 2)) return false;
            // The premise asked as a marked premise: `marker` at its output,
            // its fixed arguments as block names. The output is replaced
            // before the prefixes are removed, so a block name spelled like
            // the output variable stays.
            const StrReplacement toMarker[1] = { { args[output], StrSpan("marker", 6) } };
            const ScratchString markedFixed = replaceKeysScratch(strArena, bound[k], toMarker, 1);
            const ScratchString marked =
                gl::DefinitionExpansion::removeUPrefixScratch(strArena, StrSpan(markedFixed));
            StrSpan markedArgs[ExecutionParameters::MAX_ARITY];
            const int32_t markedArgN = getArgsSpans(StrSpan(marked), markedArgs, ExecutionParameters::MAX_ARITY);
            assert(markedArgN == argN && "ruleComputesCompound: the marked premise keeps its arity");
            StrSpan fixedSorted[ExecutionParameters::MAX_ARITY];
            int32_t fixedN = 0;
            for (int32_t a = 0; a < markedArgN; ++a)
                if (a != output)
                    AdmissionMemory::insertSortedUniqueSpan(fixedSorted, fixedN, ExecutionParameters::MAX_ARITY,
                        markedArgs[a], "ruleComputesCompound: fixed arguments exceed MAX_ARITY");
            // The scope's name is read only for its id, before anything mints.
            if (!knownVersionSettlesMarkedPremise(StrSpan(marked), fixedSorted, fixedN, mb,
                    mb.nameMap.decodeView(scope)))
                return false;
        }
        return true;
    };
    bool computes = false;
    forEachVisibleHeadChain(mb, operatorName, scope, strArena, genArena,
        [&](const StrSpan* elems, int32_t count) {
            if (computes) return;
            const StrSpan head = elems[count - 1];
            if (head.len == 0 || head.ptr[0] != '(') return;
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
            assert(headArgN == signatureArgN
                && "ruleComputesCompound: a head of the operator with another arity");
            // Bind the head to the signature.
            StrReplacement bind[ExecutionParameters::MAX_ARITY];
            int32_t bindN = 0;
            StrSpan openVariable;
            if (!bindRuleHeadToTarget(headArgs, headArgN, signatureArgs, signatureArgN, outputSlot,
                    /*targetUPrefixed=*/true, strArena, bind, bindN, openVariable))
                return;
            assert(openVariable.len > 0 && "ruleComputesCompound: the output slot lies within the head");
            // The premises with the head's bindings: every argument the
            // head fixes is spelled `u_`.
            const int32_t premiseN = count - 1;
            assert(premiseN <= 64 && "ruleComputesCompound: a rule of at most 64 premises");
            StrSpan bound[64];
            for (int32_t k = 0; k < premiseN; ++k)
                bound[k] = StrSpan(replaceKeysScratch(strArena, elems[k], bind, bindN));
            computes = (premisesComputeVariable(bound, premiseN, openVariable)
                           && functionValuesNamed(bound, premiseN))
                || (stepWay && stepRulePremisesComputeVariable(mb, scope, operatorName, outputSlot,
                    signatureArgs, signatureArgN, /*targetUPrefixed=*/true, bound, premiseN, openVariable, strArena));
        });
    return computes;
}

/// @brief Whether a statement names the value of a marked compound premise
///        at a scope, at an ancestor of it, or in an `_if_` fence below it
///        (D-1045).
///
/// @details
/// The statement test of the second way of `ruleComputesCompound`.
/// @p markedExpression has the shape of `markedUniqueCompoundOutput`
/// (asserted): a compound operator with `marker` at its uniquely definable
/// output and block names elsewhere. It is named
/// - at @p scope or an ancestor of it when `markedCompoundPremiseIsSettled`
///   holds there (the shape postings of the statement index, arguments
///   compared through the classes of @p scope);
/// - in a fence below when a statement of the same operator is known at an
///   `_if_` scope (`ScopeSyntax::isIfScope`) whose fence root
///   (`ScopeSyntax::fenceRootOf`, the root the route-3 readers read through
///   `AdmissionMemory::ancestorDemandOwner`) is @p scope or a strict ancestor
///   of it, with every argument but the output equal to the premise's through
///   the classes of that fence. The fences are the owner scopes the statement
///   index lists for the premise's shape (`scopesByShape`); the statements
///   are that index's postings of the shape at the fence (`keysByShape`),
///   each still known (`intKnownStatements`).
/// A fence carries no assumption (I-380), so a statement in it holds at its
/// root. Any name at the output counts.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param scope            The scope asked (registered).
/// @return True iff such a statement is known.
/// @invariant Writes no proof container and mints nothing into the name map;
///            synchronizes only the derived statement index and the canonical
///            view of a scope seen for the first time; 0% heap (the slot's
///            scratch arenas).
/// @see ruleComputesCompound — the caller; markedCompoundPremiseIsSettled.
bool IntegrationProcessor::valueNamedAtScopeOrFenceBelow(Memory& mb, StrSpan markedExpression, NameId scope) {
    assert(scope != 0 && "valueNamedAtScopeOrFenceBelow: expected a registered scope");
    StrSpan fixed[ExecutionParameters::MAX_ARITY];
    int32_t fixedN = 0;
    assert(markedUniqueCompoundOutput(markedExpression, fixed, fixedN)
        && "valueNamedAtScopeOrFenceBelow: a compound premise marked at its unique output");
    (void)fixed;
    (void)fixedN;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    const StrSpan scopeView = mb.nameMap.decodeView(scope);
    const ScratchString scopeName = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
    if (markedCompoundPremiseIsSettled(mb, markedExpression, StrSpan(scopeName))) return true;
    const int32_t label = canonicalTemplates.knownStatementShapeLabel(mb, markedExpression);
    if (label == 0) return false;
    CanonicalTemplateIndex& index = mb.lbMemory.canonicalUses.statementMatches;
    ScratchArena& gen = workerGenScratch();
    ScratchScope genFrame(gen);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<NameId> fences(&gen, &dirty);
    index.scopesByShape.forEach(label, [&](int64_t owner) {
        const NameId fence = static_cast<NameId>(owner);
        if (!ScopeSyntax::isIfScope(mb.nameMap, fence)) return;
        const NameId root = ScopeSyntax::fenceRootOf(mb.nameMap, fence);
        if (root == scope || mb.nameMap.isStrictAncestor(root, scope)) fences.push_back(fence);
    });
    StrSpan markedArgs[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(markedExpression, markedArgs, ExecutionParameters::MAX_ARITY);
    for (int32_t f = 0; f < fences.size(); ++f) {
        const NameId fence = fences[f];
        canonicalizer.initializeCanonicalScope(mb, fence);
        bool named = false;
        index.keysByShape.forEachWhile(packInt32Pair(label, fence), [&](int64_t key) {
            if (mb.intKnownStatements.lookup(key) == 0) return true;
            const StrSpan known = mb.nameMap.decodeView(Codec<StatementKey>::decode(key).orig);
            StrSpan knownArgs[ExecutionParameters::MAX_ARITY];
            const int32_t knownN = getArgsSpans(known, knownArgs, ExecutionParameters::MAX_ARITY);
            assert(knownN == argN && "valueNamedAtScopeOrFenceBelow: a statement of the shape has its arity");
            (void)knownN;
            named = true;
            for (int32_t a = 0; a < argN && named; ++a) {
                if (equalSpans(markedArgs[a], StrSpan("marker", 6))) continue;
                named = equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, markedArgs[a], fence),
                                   canonicalTemplates.canonicalArgumentAtScope(mb, knownArgs[a], fence));
            }
            return !named;
        });
        if (named) return true;
    }
    return false;
}

/// @brief Whether a known statement already names the value of a compound
///        operator part at the operator's fixed arguments
///        (D-1044).
///
/// @details
/// The second case of a computed compound, beside `ruleComputesCompound`:
/// the value is not computed by a visible rule but already named by a
/// statement. @p signature has the shape required there: a compound operator
/// whose only open argument is its uniquely definable output, every other
/// argument a `u_` name (`AdmissionPolicy::goalShotSlotQualifies`). It is
/// asked as the marked premise a demand for that value would prepare: the
/// `u_` prefixes removed (`DefinitionExpansion::removeUPrefixScratch`) and
/// the output spelled `marker`. `markedCompoundPremiseIsSettled` answers with
/// the lookup of the install gate
/// (D-1041): a statement known at
/// @p scope or at an ancestor of it has the same operator and, at every other
/// slot, an argument equal by the classes of @p scope; its output may be any
/// name. A statement known only in a descendant scope (an integration trial,
/// a subproof) or in another branch of the scope tree does not count. A
/// source parked under the compound's key does not count either: a parked
/// law is woken by a demand, and only the install gate sees the demand.
///
/// @param mb        The owning block (single-threaded seam).
/// @param signature The instruction part's signature, `u_` form.
/// @param scope     The scope the statement must be known at (registered).
/// @return True iff @p signature has the shape and a known statement names
///         its value.
/// @invariant Writes no proof container and mints nothing into the name
///            map; synchronizes only the derived statement index and the
///            scope's canonical view; 0% heap (the slot's scratch arenas).
/// @see ruleComputesCompound, holdDefinitionsOfComputedCompounds,
///      markedCompoundPremiseIsSettled, knownVersionSettlesMarkedPremise.
bool IntegrationProcessor::statementNamesCompound(Memory& mb, StrSpan signature, NameId scope) {
    assert(scope != 0 && "statementNamesCompound: expected a registered scope");
    if (!admissionPolicy.goalShotSlotQualifies(&signature, 1, 0)) return false;
    const StaticCoreConfig* config = this->definitions.staticImage().coreConfig(extractExpressionSpan(signature));
    assert(config != nullptr && config->outputIndices.size() == 1
        && "statementNamesCompound: a compound operator has one output slot");
    ScratchArena& strArena = workerStringScratch();
    ScratchScope strFrame(strArena);
    // The marked premise a demand for this value would prepare: the fixed
    // arguments as block names, the output spelled `marker`.
    const ScratchString bare = gl::DefinitionExpansion::removeUPrefixScratch(strArena, signature);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(StrSpan(bare), args, ExecutionParameters::MAX_ARITY);
    assert(config->outputIndices[0] >= 0 && config->outputIndices[0] < argN
        && "statementNamesCompound: the output slot lies within the signature");
    const StrReplacement toMarker[1] = { { args[config->outputIndices[0]], StrSpan("marker", 6) } };
    const ScratchString marked = replaceKeysScratch(strArena, StrSpan(bare), toMarker, 1);
    // The scope's name is read only for its id, before anything mints.
    return markedCompoundPremiseIsSettled(mb, StrSpan(marked), mb.nameMap.decodeView(scope));
}

/// @brief Whether an instruction part has the shape of a fixed-output named
///        compound: a compound operator whose every argument is fixed and
///        whose output is a name the integration minted
///        (D-1112).
///
/// @details
/// The cheap first test of the fixed-output case of the hold, string work
/// only, no statement lookup. True when @p signature is a positive compound
/// operator with a uniquely definable output
/// (`AdmissionPolicy::uniqueOutputCompoundOperator` answers non-null), every
/// argument is a `u_` name, and the output argument without its `u_` prefix
/// is an integration witness name (`classifyWitnessName(name, false).kind`
/// is `WitnessNameKind::Integration`, `int_<depth>_lev_<level>_<serial>`).
/// A block variable, a forced name, an ordinary witness or a replacement
/// name at the output, an open argument, a negated part, an atomic operator,
/// a relation and an operator whose output is not uniquely definable answer
/// false.
///
/// @param signature The instruction part's signature, `u_` form.
/// @param args      Caller buffer of `ExecutionParameters::MAX_ARITY` spans;
///                  receives the arguments when the shape holds.
/// @param argN      Receives the argument count when the shape holds.
/// @param outIdx    Receives the output slot when the shape holds.
/// @return True iff the part has the shape.
/// @invariant Pure read of the compiled definitions; allocates and mints
///            nothing.
/// @see statementNamesFixedOutputCompound — the lookup that follows it;
///      holdDefinitionsOfComputedCompounds — the caller.
bool IntegrationProcessor::fixedIntegrationOutputCompound(StrSpan signature, StrSpan* args, int32_t& argN,
        int& outIdx) const {
    if (admissionPolicy.uniqueOutputCompoundOperator(signature, args, argN, outIdx) == nullptr) return false;
    for (int32_t a = 0; a < argN; ++a)
        if (!startsWithSpan(args[a], "u_", 2)) return false;
    assert(outIdx >= 0 && outIdx < argN
        && "fixedIntegrationOutputCompound: the output slot lies within the signature");
    const StrSpan output(args[outIdx].ptr + 2, args[outIdx].len - 2);
    return classifyWitnessName(output, false).kind == WitnessNameKind::Integration;
}

/// @brief Whether an element of an instruction part is itself a part of the
///        instruction.
///
/// @details
/// A part that lists no part of the instruction has nothing inside it for
/// the hold to hold: whether the hold treats it as computed changes nothing
/// for the walk. The fixed-output case of the hold therefore asks its
/// statement lookup only for a part that lists one
/// (D-1112). An element counts when
/// `findEntityBySignature` finds it at another index than @p part.
///
/// @param wi   The instruction; read only.
/// @param part The part's index (`0 <= part < wi.entityCount()`, asserted).
/// @return True iff some element of @p part is another part of @p wi.
/// @invariant Pure read; allocates nothing.
/// @see holdDefinitionsOfComputedCompounds, findEntityBySignature.
bool IntegrationProcessor::partListsInstructionEntity(const WorkInstruction& wi, int32_t part) {
    assert(part >= 0 && part < wi.entityCount() && "partListsInstructionEntity: a part of the instruction");
    for (int32_t j = 0; j < wi.elemCount(part); ++j) {
        const int32_t c = findEntityBySignature(wi, wi.elemAt(part, j));
        if (c >= 0 && c != part) return true;
    }
    return false;
}

/// @brief Whether a known statement already names the value of a compound
///        operator part whose every argument is fixed and whose output is a
///        name the integration minted
///        (D-1112).
///
/// @details
/// The fixed-output twin of `statementNamesCompound`. @p signature has the
/// shape of `fixedIntegrationOutputCompound` (answered false otherwise): a
/// positive compound operator with a uniquely definable output, every
/// argument a `u_` name, the output an integration witness name. The output
/// of such an operator is determined by its other arguments, so when a
/// statement names the value at those arguments as W, the part holds
/// exactly when its output X equals W. The question is asked as for the
/// open output: the marked premise a demand for the value would prepare,
/// every `u_` prefix removed and the output slot spelled `marker`, handed to
/// `markedCompoundPremiseIsSettled` at @p scope; the known statement's own
/// output may be any name. The marked premise is built by position: the
/// output's name may also stand at an input slot, and only the output slot
/// is replaced. A statement known only in a descendant scope does not count.
/// The hold asks this only for a part that another part lists and that lists
/// a part itself (`holdDefinitionsOfComputedCompounds`).
///
/// @param mb        The owning block (single-threaded seam).
/// @param signature The instruction part's signature, `u_` form.
/// @param scope     The scope the statement must be known at (registered,
///                  asserted).
/// @return True iff @p signature has the shape and a known statement names
///         its value at its other arguments.
/// @invariant Writes no proof container and mints nothing into the name
///            map; synchronizes only the derived statement index and the
///            scope's canonical view; 0% heap (a stack table and the slot's
///            string scratch arena).
/// @see statementNamesCompound — the open-output case;
///      fixedIntegrationOutputCompound — the shape;
///      holdDefinitionsOfComputedCompounds — the caller;
///      markedCompoundPremiseIsSettled.
bool IntegrationProcessor::statementNamesFixedOutputCompound(Memory& mb, StrSpan signature, NameId scope) {
    assert(scope != 0 && "statementNamesFixedOutputCompound: expected a registered scope");
    StrSpan args[ExecutionParameters::MAX_ARITY];
    int32_t argN = 0;
    int outIdx = -1;
    if (!fixedIntegrationOutputCompound(signature, args, argN, outIdx)) return false;
    // The marked premise a demand for this value would prepare, by position:
    // every other argument as a block name, the output slot spelled `marker`.
    StrSpan marked[ExecutionParameters::MAX_ARITY];
    for (int32_t a = 0; a < argN; ++a) {
        assert(args[a].len > 2 && "statementNamesFixedOutputCompound: a u_ argument names a block name");
        marked[a] = a == outIdx ? StrSpan("marker", 6) : StrSpan(args[a].ptr + 2, args[a].len - 2);
    }
    ScratchArena& strArena = workerStringScratch();
    ScratchScope strFrame(strArena);
    const ScratchString premise = phase3BuildFlatAtom(strArena, extractExpressionSpan(signature), marked, argN);
    // The scope's name is read only for its id, before anything mints.
    return markedCompoundPremiseIsSettled(mb, StrSpan(premise), mb.nameMap.decodeView(scope));
}

/// @brief Record the output of a statement known at `main` as a named value
///        when the statement is the value of a compound operator at arguments
///        that are no unknowns, or the value of a given function at a named
///        index
///        (D-1038,
///        D-1039).
///
/// @details
/// The one writer of `LbMemory::namedValueIds`, called where a non-equality
/// statement row becomes known: the fresh-row write of
/// `StatementMemory::addStatement` (local rows and rows mailed from an
/// ancestor) and `WatchProcessor::commitDerivedLocalRow` (the rows of the
/// class rewrite and the watch twins). Both kinds of statement must be
/// positive, no anchor, and known at `main`.
///
/// A statement `(in2[i,x,F])` (an `in2` statement has three arguments in
/// every configuration, asserted) records nothing else; it records the value
/// x when all of this holds, tested in this order, the cheap tests first:
/// 1. x, the argument at the value position, is an ordinary witness (the
///    encoder's argument iteration is > -1);
/// 2. the index i is no unknown at `main` (the shared per-name answer
///    `unknownValueOf` under `NamedValues::NotRead` is 0);
/// 3. F is a function the block was given: its value at `main`, its class
///    representative there (`CanonicalTemplateMatcher::canonicalMemberIdAtScope`;
///    F itself when it is in no class), is a fixed name of the block (no
///    witness spelling) or a forced name (`classifyWitnessName` answers
///    `WitnessNameKind::Ordinary` or `WitnessNameKind::Forced`) and no product
///    of recursion. An integration name, an ordinary witness and a test name
///    are values the search built: the value of a sequence an integration
///    made (a fold's partial sums) stays counted;
/// 4. neither F as written nor its representative at `main` is an argument
///    of the block's anchor (`ScopeSyntax::anchorArgumentSpans` for the batch
///    anchor, names compared as written): the anchor's unary functions (the
///    successor, the identity) are steps of the forward search and stay
///    counted under every name of their class. A block without an anchor on
///    its chain has no anchor arguments and excludes nothing here;
/// 5. F is a function at `main`: a row known there holds F, up to the
///    classes of `main`, at a slot the uniqueness probe marked single-valued
///    (`AdmissionMemory::functionKnownAtOrAbove`, the test route 7 makes).
///    Statement rows at `main` carry no `u_` spelling, which that function
///    asserts.
/// A statement that becomes known before the row that makes F a function
/// records nothing; the gate keeps counting its value.
///
/// Any other statement records its output's name when all of this holds:
/// 1. its predicate is a compound operator whose one output slot is uniquely
///    definable (`AdmissionPolicy::uniqueOutputCompoundOperator`); an atomic
///    operator (`in3`), a relation and `=` never qualify;
/// 2. the argument at the output is an ordinary witness (the encoder's
///    argument iteration is > -1);
/// 3. every other argument is no unknown at `main` (the shared per-name
///    answer `unknownValueOf` under `NamedValues::NotRead` is 0: not an
///    ordinary witness, a product of recursion, or a name whose class
///    representative at `main` is no ordinary witness).
/// The named values themselves are not consulted, so an argument that is a
/// named witness does not qualify a statement: one application, no chains.
/// When a class change rewrites the statement, its canonical form arrives
/// through `commitDerivedLocalRow` and records its own output name, so the
/// value stays named under its new canonical name.
///
/// @param mb        The owning block; its classes and known rows at `main`
///                  are read and `LbMemory::namedValueIds` may gain the
///                  output's id.
/// @param statement The statement row that has just become known, encoded in
///                  @p mb's name map (its text is `statement.originalId`).
/// @return Nothing; not qualifying is a defined result that records nothing.
/// @invariant Runs only where a statement row is written: phases 1 and 3 and
///            the single-threaded seams, never in the parallel phase 2.
///            Mints nothing into the name map and allocates nothing on the
///            heap: the function test of an `in2` statement reads a scratch
///            copy of the function's name from the worker's string scratch
///            (neither the statement's text nor the representative's name
///            is read after it) and may extend derived class-aware
///            comparison indexes and the class view of `main` only. The
///            set's insertion is idempotent.
/// @see HashRequestGenerator::secondaryValueOf,
///      AdmissionPolicy::countPatternOccurrences — the readers, through
///      `unknownValueOf` under `NamedValues::NotCounted`;
///      AdmissionPolicy::uniqueOutputCompoundOperator, unknownValueOf,
///      CanonicalTemplateMatcher::canonicalMemberIdAtScope,
///      classifyWitnessName, ScopeSyntax::anchorArgumentSpans,
///      AdmissionMemory::functionKnownAtOrAbove — the tests it combines.
void IntegrationProcessor::recordNamedValue(Memory& mb, const IntEncodedExpr& statement) const {
    if (statement.validityId != NameMap::MAIN_ID) return;
    if (statement.negation != 0 || statement.isAnchor != 0) return;
    // A zero-copy view of the statement's text: nothing below mints into the
    // name map before the last read of its arguments (I-3).
    const StrSpan text = mb.nameMap.decodeView(statement.originalId);
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (startsWithSpan(text, "(in2[", 5)) {
        // The value x of a given function F at a named index i
        // (D-1039), the cheap tests first.
        const int32_t in2N = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
        assert(in2N == 3 && statement.arity == 3
            && "recordNamedValue: in2 has three arguments, all encoded");
        (void)in2N;
        if (!(statement.argIteration[1] > -1)) return;
        if (unknownValueOf(statement.argFullId[0], statement.argIteration[0],
                NameMap::MAIN_ID, mb, NamedValues::NotRead) != 0) return;
        // F is a function the block was given: its value at main (its class
        // representative there, or F itself without a class) is a fixed name
        // of the block or a forced name. An integration name, any other
        // witness and a product of recursion are values the search built.
        const NameId functionValue = canonicalTemplates.canonicalMemberIdAtScope(mb,
            statement.argFullId[2], NameMap::MAIN_ID);
        const StrSpan functionValueName = mb.nameMap.decodeView(functionValue);
        const WitnessNameKind functionKind = classifyWitnessName(functionValueName, false).kind;
        if (functionKind != WitnessNameKind::Ordinary && functionKind != WitnessNameKind::Forced) return;
        if (mb.overallHashMemory.productsOfRecursionIds.contains(functionValue)) return;
        // The anchor's unary functions (the successor, the identity) are steps
        // of the forward search and stay counted, under every name of their
        // class at main.
        StrSpan anchors[ExecutionParameters::MAX_ARITY];
        const int32_t anchorN = ScopeSyntax::anchorArgumentSpans(mb, rejectedSourceReplay.batchAnchorName(),
            anchors, ExecutionParameters::MAX_ARITY);
        for (int32_t k = 0; k < anchorN; ++k)
            if (equalSpans(anchors[k], args[2]) || equalSpans(anchors[k], functionValueName)) return;
        // The function test asks the statement index: it reads a scratch copy
        // of the function's name, and neither the text nor the representative's
        // name is read after it.
        ScratchArena& strings = workerStringScratch();
        ScratchScope frame(strings);
        const StrSpan function(ScratchString::copyFrom(strings, args[2].ptr, args[2].len));
        if (!admissionMemory.functionKnownAtOrAbove(mb, function, NameMap::MAIN_ID)) return;
        mb.lbMemory.namedValueIds.mint(statement.argFullId[1]);
        return;
    }
    int32_t argN = 0;
    int outIdx = -1;
    if (admissionPolicy.uniqueOutputCompoundOperator(text, args, argN, outIdx) == nullptr) return;
    assert(argN == statement.arity
        && "recordNamedValue: the encoded statement holds every argument of its text");
    if (!(statement.argIteration[outIdx] > -1)) return;
    for (int32_t a = 0; a < argN; ++a) {
        if (a == outIdx) continue;
        if (unknownValueOf(statement.argFullId[a], statement.argIteration[a],
                NameMap::MAIN_ID, mb, NamedValues::NotRead) != 0) return;
    }
    mb.lbMemory.namedValueIds.mint(statement.argFullId[outIdx]);
}

/// @brief Hold every part of an instruction that is reachable only through
///        the definition of a compound operator whose value a visible rule
///        computes (D-893) or a known statement names
///        (D-1044), or of a compound
///        operator below an open-output compound whose definition only
///        describes its own open output
///        (D-1046).
///
/// @details
/// This function is the one place that decides which instruction parts are
/// closed; the retire (`retireInstructionsInsideComputedCompounds`), the
/// demand refusal of a held part (`markedPremiseInsideComputedCompound`) and
/// the wipe of orphan subproofs read the decision through it.
///
/// A part is a computed compound when `ruleComputesCompound` (a visible rule
/// gives its value as a fact), `statementNamesCompound` (a known statement
/// already states its value) or `statementNamesFixedOutputCompound` (every
/// argument fixed, the output an integration witness name, and a known
/// statement states the value at the other arguments,
/// D-1112) accepts it; the walk never
/// descends from it, on any path. The fixed-output case is first only a
/// string test (`fixedIntegrationOutputCompound`); its statement lookup is
/// asked only for a part that another part lists, never the instruction's
/// root, and that lists a part itself (`partListsInstructionEntity`), so an
/// instruction without the shape pays nothing more. A part of the shape of a
/// goal shot
/// (`AdmissionPolicy::goalShotSlotQualifies`: a positive compound operator
/// with only its uniquely definable output open, every other argument a `u_`
/// name) whose definition does not compute that output
/// (`AdmissionPolicy::definitionComputesOutput` is false, as for `termSeq`)
/// is closed only on a path below an open-output compound: opening it there
/// could only test known objects as candidates for an object of a value that
/// is itself still open above it. On a path where no part of goal-shot shape
/// lies above it (the ground goal `placeVal[…,t]`, whose proof must build the
/// term sequence; a compound above with two open arguments or with an output
/// that is not uniquely definable leaves it open too, and a computed or named
/// compound above holds it anyway) or where it is the instruction's root (a
/// marked demand for its own value), it is walked as before. With
/// @p closeDescribedOutputs false no describing part is closed and only
/// computed and named compounds hold parts: the refusal of a held part
/// (`markedPremiseInsideComputedCompound`) reads the hold that way, since
/// nothing states the value of a part that only the closure holds.
///
/// The walk is the reachability of `markReachableInstructionEntities` over
/// two states per part: reached on a path with no part of goal-shot shape
/// above it, or reached below such a part. It starts at the parts no other
/// part lists and that are not held already (`holdConsumersOfUnprovedOutputs`
/// runs first), in the first state. Each state of each part is expanded once
/// into the parts its elements name: not at all for a computed compound, not
/// for a describing part in the second state, and otherwise into the second
/// state when the part is of goal-shot shape or was itself reached in the
/// second state, into the first state else. The instruction's root therefore
/// sets the second state for its parts when it is itself of goal-shot shape,
/// a marked compound premise such as `placeVal[…,marker]`. A part reached in
/// both states is expanded in both, so a describing part that one path closes
/// and another opens stays open, and the parts of its definition are reached.
/// A part the walk never reaches in either state is held: the entity loop of
/// `prepareIntegrationCore2` opens no subproof, installs no compact and files
/// no key for it. A part that a free part also lists stays free, and a closed
/// compound itself stays free (its key is filed, and a fact that names its
/// value fills it). When no part is a computed compound and no describing
/// part is reached in the second state, nothing is held.
///
/// @param wi      The rewritten instruction; read only.
/// @param mb      The owning block.
/// @param scopeId The preparation scope (registered).
/// @param held    In: the parts held already. Out: those and the parts held
///                here (at least `wi.entityCount()` slots).
/// @param closeDescribedOutputs True (the preparation, the retire and the
///                wipe of orphan subproofs) closes a describing part below an
///                open-output compound; false (the refusal of a held part)
///                closes only computed and named compounds.
/// @return True iff a part was newly held.
/// @invariant Reads only; creates no proof row, park or key; 0% heap (stack
///            tables of `MAX_INSTRUCTION_ENTITIES` entries).
/// @see AdmissionPolicy::definitionComputesOutput, ruleComputesCompound,
///      statementNamesCompound, statementNamesFixedOutputCompound,
///      markReachableInstructionEntities — the walk it extends by the second
///      state; prepareIntegrationCore2,
///      retireInstructionsInsideComputedCompounds.
bool IntegrationProcessor::holdDefinitionsOfComputedCompounds(const WorkInstruction& wi, Memory& mb,
        NameId scopeId, bool* held, bool closeDescribedOutputs) {
    constexpr int32_t kMax = ExecutionParameters::MAX_INSTRUCTION_ENTITIES;
    const int32_t entityN = wi.entityCount();
    assert(entityN <= kMax && "holdDefinitionsOfComputedCompounds: entity count exceeds the instruction table");
    assert(scopeId != 0 && "holdDefinitionsOfComputedCompounds: expected a registered scope");
    // The parts read once: computed compounds (a rule computes the value or
    // a statement names it), parts of the shape of a goal shot, and among
    // those the parts whose definition only describes their output
    // (D-1046). A part of the fixed-output shape (an integration name at the
    // output) is only marked here; its statement lookup waits for `listed`.
    bool computed[kMax] = {};
    bool goalShot[kMax] = {};
    bool describing[kMax] = {};
    bool fixedOutput[kMax] = {};
    bool anyComputed = false;
    bool anyDescribing = false;
    bool anyFixedOutput = false;
    for (int32_t e = 0; e < entityN; ++e) {
        if (held[e]) continue;
        const StrSpan part = wi.signature(e);
        if (ruleComputesCompound(mb, part, scopeId) || statementNamesCompound(mb, part, scopeId)) {
            computed[e] = true;
            anyComputed = true;
        } else {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            int32_t argN = 0;
            int outIdx = -1;
            fixedOutput[e] = fixedIntegrationOutputCompound(part, args, argN, outIdx);
            anyFixedOutput = anyFixedOutput || fixedOutput[e];
        }
        goalShot[e] = admissionPolicy.goalShotSlotQualifies(&part, 1, 0);
        describing[e] = closeDescribedOutputs && goalShot[e]
            && !admissionPolicy.definitionComputesOutput(extractExpressionSpan(part));
        anyDescribing = anyDescribing || describing[e];
    }
    if (!anyComputed && !anyDescribing && !anyFixedOutput) return false;
    // The parts another part lists as an element; the parts no other part
    // lists are the roots of the walk below.
    bool listed[kMax] = {};
    for (int32_t p = 0; p < entityN; ++p)
        for (int32_t j = 0; j < wi.elemCount(p); ++j) {
            const int32_t c = findEntityBySignature(wi, wi.elemAt(p, j));
            if (c >= 0 && c != p) listed[c] = true;
        }
    // A part of the fixed-output shape is named only when another part lists
    // it (never the instruction's root, whose ground value is to be proved)
    // and it lists a part itself (else holding it changes nothing)
    // (D-1112).
    if (anyFixedOutput) {
        for (int32_t e = 0; e < entityN; ++e) {
            if (!fixedOutput[e] || !listed[e] || !partListsInstructionEntity(wi, e)) continue;
            if (!statementNamesFixedOutputCompound(mb, wi.signature(e), scopeId)) continue;
            computed[e] = true;
            anyComputed = true;
        }
        if (!anyComputed && !anyDescribing) return false;
    }
    // The reachability of markReachableInstructionEntities over two states
    // per part: reached[0] on a path with no part of goal-shot shape above
    // it, reached[1] below such a part. Each state is expanded once, so a
    // part reached on both kinds of path is expanded in both.
    bool reached[2][kMax] = {};
    bool expanded[2][kMax] = {};
    for (int32_t e = 0; e < entityN; ++e) reached[0][e] = !listed[e] && !held[e];
    bool describingClosed = false;
    for (bool changed = true; changed;) {
        changed = false;
        for (int32_t below = 0; below < 2; ++below)
            for (int32_t p = 0; p < entityN; ++p) {
                if (!reached[below][p] || expanded[below][p]) continue;
                expanded[below][p] = true;
                changed = true;
                if (computed[p]) continue;
                if (below == 1 && describing[p]) {
                    describingClosed = true;
                    continue;
                }
                const int32_t childState = (below == 1 || goalShot[p]) ? 1 : 0;
                for (int32_t j = 0; j < wi.elemCount(p); ++j) {
                    const int32_t c = findEntityBySignature(wi, wi.elemAt(p, j));
                    if (c >= 0 && !held[c]) reached[childState][c] = true;
                }
            }
    }
    if (!anyComputed && !describingClosed) return false;
    bool newlyHeld = false;
    for (int32_t e = 0; e < entityN; ++e) {
        if (held[e] || reached[0][e] || reached[1][e]) continue;
        held[e] = true;
        newlyHeld = true;
    }
    return newlyHeld;
}

/// @brief Whether the payload of an implication subproof is an instance of
///        an implication part of an integration instruction
///        (D-1049).
///
/// @details
/// The inverse of how a stored part becomes a payload. Case A of
/// `prepareIntegrationCore2` (`ImplicationSubproofs::openImplicationSubproof`)
/// opens an implication part only when every argument of its signature has
/// the `u_` prefix: the replay of a stored instruction replaces each open
/// argument (one without `u_`: `marker`, a `pi_` name, an existence
/// variable) at every place it stands by one `u_` value, the signature is
/// written in the canonical admission text of the scope, and the payload is
/// that signature with its `u_` prefixes removed. So @p payload is an
/// instance of @p part when it has the part's name and arity, at every `u_`
/// argument of the part it has that name without the prefix, and an open
/// variable that stands at several places has one value there. Names are
/// compared through the classes of @p scope
/// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`, as
/// `statementNamesCompound` compares arguments): the opening wrote the
/// canonical names of its time, and classes may have merged since.
///
/// @param mb      The owning block; its canonical view at @p scope is
///                initialized.
/// @param part    The part's signature in `u_` form, a positive compact
///                `(name[...])`.
/// @param payload The bare payload of an implication subproof, or a marked
///                compound premise whose `marker` stands against the part's
///                open argument (`markedPremiseInsideComputedCompound`); a
///                positive compact `(name[...])`.
/// @param scope   The scope the names are compared at: the subproof's parent
///                scope, or the demand's scope (registered).
/// @return True iff @p payload is an instance of @p part at @p scope.
/// @invariant Reads only: non-minting `NameMap::lookup`, the member
///            representatives and `NameMap::decodeView`; allocates nothing.
/// @see retireInstructionsInsideComputedCompounds,
///      markedPremiseInsideComputedCompound — the callers;
///      ImplicationSubproofs::openImplicationSubproof — the construction it
///      inverts; statementNamesCompound — the same comparison of arguments.
bool IntegrationProcessor::payloadIsInstanceOfPart(Memory& mb, StrSpan part, StrSpan payload, NameId scope) {
    assert(scope != 0 && "payloadIsInstanceOfPart: expected a registered scope");
    assert(part.len > 0 && part.ptr[0] == '(' && payload.len > 0 && payload.ptr[0] == '('
        && "payloadIsInstanceOfPart: the part and the payload are positive compacts");
    const StrSpan name = extractExpressionUniversalSpan(part);
    assert(name.len > 0 && "payloadIsInstanceOfPart: the part is a compact with arguments");
    if (!equalSpans(name, extractExpressionUniversalSpan(payload))) return false;
    StrSpan partArgs[ExecutionParameters::MAX_ARITY];
    StrSpan payloadArgs[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(part, partArgs, ExecutionParameters::MAX_ARITY);
    const int32_t payloadArgN = getArgsSpans(payload, payloadArgs, ExecutionParameters::MAX_ARITY);
    assert(payloadArgN == argN && "payloadIsInstanceOfPart: a compact of the part's name has the part's arity");
    (void)payloadArgN;
    const auto sameAtScope = [&](StrSpan a, StrSpan b) {
        return equalSpans(canonicalTemplates.canonicalArgumentAtScope(mb, a, scope),
                          canonicalTemplates.canonicalArgumentAtScope(mb, b, scope));
    };
    for (int32_t a = 0; a < argN; ++a) {
        if (startsWithSpan(partArgs[a], "u_", 2)) {
            if (!sameAtScope(StrSpan(partArgs[a].ptr + 2, partArgs[a].len - 2), payloadArgs[a])) return false;
            continue;
        }
        // An open variable has one value at every place it stands.
        for (int32_t b = 0; b < a; ++b) {
            if (!equalSpans(partArgs[b], partArgs[a])) continue;
            if (!sameAtScope(payloadArgs[b], payloadArgs[a])) return false;
            break;
        }
    }
    return true;
}

/// @brief Remove the filed integration instructions whose key lies inside
///        the definition of a compound operator that a visible rule now
///        computes (D-893) or a known statement now names
///        (D-1044).
///
/// @details
/// A key filed before the computing rule became visible (a theorem of the
/// same batch reaches the block through its theorem store in a later burst)
/// or before the naming statement became known would go on catching
/// candidates for the definition's inner objects. When the block's visible
/// rules have changed since the last check
/// (`Memory::computedCompoundRulesStamp`: the count of
/// `overallHashMemory.originals` and `theoremStoreCursor`), its class view
/// has (`Memory::computedCompoundClassVersion`) or its known statements have
/// (`Memory::computedCompoundKnownStamp`: the key-set generation of
/// `intKnownStatements`, which moves whenever a statement becomes known in
/// the block), every key of `admissionMapIntegration` is visited in key
/// order: each stored instruction whose part with the key's text is held by
/// `holdDefinitionsOfComputedCompounds` at the key's scope is removed, the
/// others stay with their consumed values, and a key left without an
/// instruction is erased. Called at the start of phase 1, after the theorem
/// store cursor moved and before the mail absorb. The hold also holds the
/// definition of a compound that only describes its open output where it
/// stands below an open-output compound
/// (D-1046); that test reads the configuration
/// and the instruction alone, so `prepareIntegrationCore2` applies it from
/// the first preparation on and the retire needs no stamp of its own for it.
///
/// It then queues implication subproofs on `pendingWipeScopes`
/// (D-1049). Nothing records which
/// instruction opened a subproof, so the selection is an instance match
/// against the held implication parts of the removed instructions, minus
/// the subproofs that a present requester can still use. After all keys are
/// visited, an open bare implication subproof (`<parent>_boundary_<payload>`
/// without a `<goal>_subproof_` prefix, which only `main` carries; a goal
/// preparation below `main` makes a bare payload too) whose parent scope P is
/// the scope of a key that lost an instruction is queued when
/// (a) its payload is an instance (`payloadIsInstanceOfPart`, at P) of an
///     implication part of a removed instruction of a key at P that the hold
///     held, and
/// (b) no instruction still filed in `admissionMapIntegration` and no
///     instruction parked in `rejectedMapSubproof` whose key scope is P, an
///     ancestor of P or a descendant of P has an implication part of which
///     the payload is an instance and that its hold does not hold. The hold
///     is read at the requester's key scope: a filed instruction as stored;
///     a parked instruction of `kOutputParkCategory` without its entity 0, as
///     `reviveUnprovedOutputParks` prepares it; a parked implication with no
///     hold, as `openImplicationSubproof` reopens it.
/// The wipe drain at the end of the same phase 1's `standardProcessing`
/// removes each queued scope with its nested scopes, and its reductio
/// follows. The payload is then closed for good: its prepared key stays, so
/// every later request at P, and a continuation below P, finds it prepared.
/// Requests that arise after the retire are not asked. A scope already
/// closed or queued is not queued again.
///
/// When the stamps moved, the pass first runs the re-check of evaluated
/// compound premises (`prepareEvaluatedCompoundPremises`,
/// D-1048): a filed
/// marked recipe compound premise whose parts the block now knows gets its
/// ground instance prepared. Its count is not part of the answer.
///
/// @param mb The owning block (single-threaded seam).
/// @return The number of removed instructions.
/// @invariant Writes `admissionMapIntegration`, the three stamps, the change
///            mark of `canonicalUses.integrationDemands` for a key that kept
///            instructions, and `pendingWipeScopes`. The holds it asks
///            synchronize the derived statement index, initialize canonical
///            scope views and mint into the head index's derived interners
///            (`ruleComputesCompound`); the selection initializes the
///            canonical view of each scope of a removed part. An instruction
///            whose key part is not held is kept with its values; only open
///            bare implication subproofs are queued; proof history is not
///            written; 0% heap.
/// @see holdDefinitionsOfComputedCompounds, prepareIntegrationCore2,
///      payloadIsInstanceOfPart,
///      ImplicationSubproofs::forEachPreparedImplicationSubproof,
///      ImplicationSubproofs::retireSettledImplicationSubproofs — the other
///      retirements of implication subproofs.
int32_t IntegrationProcessor::retireInstructionsInsideComputedCompounds(Memory& mb) {
    auto& filed = mb.overallHashMemory.admissionMapIntegration;
    const int64_t stamp = packInt32Pair(mb.overallHashMemory.originals.count(), mb.theoremStoreCursor);
    const int32_t classVersion = mb.lbMemory.canonicalUses.version;
    const int64_t knownStamp = static_cast<int64_t>(mb.intKnownStatements.inner().insertEpoch());
    if (stamp == mb.computedCompoundRulesStamp && classVersion == mb.computedCompoundClassVersion
            && knownStamp == mb.computedCompoundKnownStamp) return 0;
    mb.computedCompoundRulesStamp = stamp;
    mb.computedCompoundClassVersion = classVersion;
    mb.computedCompoundKnownStamp = knownStamp;
    // The known statements, rules or classes changed: a filed marked recipe
    // compound premise may evaluate now
    // (D-1048).
    {
        RT_SCOPE_HERE("COMPUTED_COMPOUND_EVALUATE");
        prepareEvaluatedCompoundPremises(mb);
    }
    const int32_t keyN = filed.count();
    if (keyN == 0) return 0;
    RT_SCOPE_HERE("COMPUTED_COMPOUND_RETIRE");
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), textFrame(strings);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<int64_t> keys(&arena, &dirty);
    for (int32_t id = 1; id <= keyN; ++id) keys.push_back(filed.keyAt(id));
    // An entry of a part set is the scope id of the part's key followed by
    // the part's signature; the sets ride the page tier, so the per-key
    // frames below do not reclaim them.
    const auto entryScope = [](StrSpan entry) {
        NameId scope = 0;
        std::memcpy(&scope, entry.ptr, sizeof(NameId));
        return scope;
    };
    const auto entryPart = [](StrSpan entry) {
        return StrSpan(entry.ptr + sizeof(NameId), entry.len - static_cast<int32_t>(sizeof(NameId)));
    };
    const auto collectImplicationParts = [&](ColdHashSet<BytesKeyStore>& parts, const WorkInstruction& record,
            const bool* held, bool wantHeld, NameId scope) {
        assert(record.entityCount() <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
            && "retireInstructionsInsideComputedCompounds: entity count exceeds the instruction table");
        for (int32_t e = 0; e < record.entityCount(); ++e) {
            if (held[e] != wantHeld || !equalSpans(record.category(e), StrSpan("implication", 11))) continue;
            ScratchScope entryFrame(strings);
            const ScratchString entry = concatScratch(strings, {
                StrSpan(reinterpret_cast<const char*>(&scope), static_cast<int32_t>(sizeof(NameId))),
                record.signature(e) });
            parts.mint(StrSpan(entry));
        }
    };
    // The held implication parts of the removed instructions
    // (D-1049).
    ColdHashSet<BytesKeyStore> retiredParts(&arena, &dirty);
    int32_t removed = 0;
    for (int32_t i = 0; i < keys.size(); ++i) {
        const int64_t pk = keys[i];
        if (filed.lookup(pk) == 0) continue;
        ScratchScope keyFrame(arena), keyTextFrame(strings);
        const StatementKey key = Codec<StatementKey>::decode(pk);
        // Owned copy of the key's text, independent of every later mint.
        const StrSpan keyView = mb.templateInterner.decodeView(key.orig);
        const ScratchString keyText = ScratchString::copyFrom(strings, keyView.ptr, keyView.len);
        int32_t keptCount = 0;
        const int32_t dropped = ImplicationSubproofs::rewriteIntegrationMapKey(filed, pk, arena, mb.valueInterner,
            /*preserveValues=*/true,
            [&](const ArenaIntegrationMap&, int32_t, const WorkInstruction& record) {
                const int32_t keyEntity = findEntityBySignature(record, StrSpan(keyText));
                bool held[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
                const bool drop = keyEntity >= 0
                    && holdDefinitionsOfComputedCompounds(record, mb, key.validity, held,
                        /*closeDescribedOutputs=*/true)
                    && held[keyEntity];
                if (drop) collectImplicationParts(retiredParts, record, held, /*wantHeld=*/true, key.validity);
                return !drop;
            },
            [](int32_t) { return true; },
            &keptCount);
        if (dropped == 0) continue;
        removed += dropped;
        if (keptCount > 0) mb.lbMemory.canonicalUses.integrationDemands.changed(pk);
    }
    if (retiredParts.count() == 0) return removed;

    // The subproofs the removed instructions opened
    // (D-1049). Every scope of a retired part
    // is a filing scope, whose canonical view the filing initialized; the
    // call only makes sure before the comparisons read it.
    RT_SCOPE_HERE("COMPUTED_COMPOUND_RETIRE_SUBPROOFS");
    for (int32_t id = 1; id <= retiredParts.count(); ++id)
        canonicalizer.initializeCanonicalScope(mb, entryScope(retiredParts.decode(id)));
    // (a) Open bare subproofs at the scope of a retired part whose payload is
    // an instance of it. The visitor rewinds its own lookups before calling,
    // so the payload copies stay on the string tier until the return.
    struct Candidate { NameId scope; NameId parent; StrSpan payload; };
    PagedVector<Candidate> candidates(&arena, &dirty);
    ImplicationSubproofs::forEachPreparedImplicationSubproof(mb, strings, /*wantOpen=*/true, /*bareOnly=*/true,
        [&](NameId scope, NameId parent, StrSpan bareView, StrSpan, StrSpan) {
            for (int32_t id = 1; id <= retiredParts.count(); ++id) {
                const StrSpan entry = retiredParts.decode(id);
                if (entryScope(entry) != parent
                        || !payloadIsInstanceOfPart(mb, entryPart(entry), bareView, parent)) continue;
                const ScratchString payload = ScratchString::copyFrom(strings, bareView.ptr, bareView.len);
                candidates.push_back(Candidate{ scope, parent, StrSpan(payload) });
                break;
            }
            return true;
        });
    if (candidates.empty()) return removed;
    // (b) Every requester that exists at this moment: an instruction still
    // filed in admissionMapIntegration or parked in rejectedMapSubproof at a
    // candidate's parent, at an ancestor of it (an instruction owned there
    // continues below it, D-572) or at a descendant of it (a request there
    // finds the payload prepared at its ancestor). A wiped subproof's
    // prepared key stays, so none of them could open the payload again.
    // Their implication parts that the hold does not hold, at the scope of
    // their key, are what they may still open.
    const auto onCandidateChain = [&](NameId scope) {
        for (int32_t c = 0; c < candidates.size(); ++c) {
            const NameId parent = candidates[c].parent;
            if (scope == parent || mb.nameMap.isStrictAncestor(scope, parent)
                    || mb.nameMap.isStrictAncestor(parent, scope)) return true;
        }
        return false;
    };
    const StrSpan outputPark(ImplicationSubproofs::kOutputParkCategory,
        static_cast<int32_t>(std::strlen(ImplicationSubproofs::kOutputParkCategory)));
    ColdHashSet<BytesKeyStore> neededParts(&arena, &dirty);
    const auto collectRequesterParts = [&](auto& map, bool parks) {
        forEachStoredInstruction(mb, map, arena, onCandidateChain,
            [&](const WorkInstruction& record, NameId scope) {
                bool held[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
                if (!parks) {
                    holdDefinitionsOfComputedCompounds(record, mb, scope, held, /*closeDescribedOutputs=*/true);
                    collectImplicationParts(neededParts, record, held, /*wantHeld=*/false, scope);
                } else if (equalSpans(record.category(0), outputPark)) {
                    // A parked instruction is prepared again without its
                    // entity 0 (`reviveUnprovedOutputParks`), so the hold
                    // reads it that way.
                    WorkInstruction replay(&arena);
                    for (int32_t r = 1; r < record.entityCount(); ++r)
                        ImplicationSubproofs::appendInstructionEntity(record, r, replay);
                    holdDefinitionsOfComputedCompounds(replay, mb, scope, held, /*closeDescribedOutputs=*/true);
                    collectImplicationParts(neededParts, replay, held, /*wantHeld=*/false, scope);
                } else {
                    // A parked implication reopens through
                    // `openImplicationSubproof`, which applies no hold; the
                    // other parks (a reductio, a joint premise, a
                    // contradiction demand) hold no implication part.
                    collectImplicationParts(neededParts, record, held, /*wantHeld=*/false, scope);
                }
                return false;
            });
    };
    collectRequesterParts(filed, /*parks=*/false);
    collectRequesterParts(mb.overallHashMemory.rejectedMapSubproof, /*parks=*/true);
    for (int32_t c = 0; c < candidates.size(); ++c) {
        const Candidate candidate = candidates[c];
        if (gl::scopeClosedOrQueued(mb, candidate.scope)) continue;
        bool needed = false;
        for (int32_t id = 1; id <= neededParts.count() && !needed; ++id) {
            const StrSpan entry = neededParts.decode(id);
            const NameId scope = entryScope(entry);
            needed = (scope == candidate.parent || mb.nameMap.isStrictAncestor(scope, candidate.parent)
                    || mb.nameMap.isStrictAncestor(candidate.parent, scope))
                && payloadIsInstanceOfPart(mb, entryPart(entry), candidate.payload, candidate.parent);
        }
        if (!needed) mb.pendingWipeScopes.mint(candidate.scope);
    }
    return removed;
}

/// @brief Serve one near-miss of a goal's flat integration rule: install
///        the goal-driven marked-head implications for the missing
///        expression (D-574).
///
/// @details
/// Called by `AdmissionMemory::drainAdmissionKeysOrdis2` for a demand record
/// whose variant was a goal near-miss (`Ordis2DemandRecord::goalNearMiss`),
/// in canonical firing order at the post-fixpoint seam. The rule search
/// (`forEachGoalDemandVariant`) yields the marked-head implications of the
/// rules that can conclude @p expression; each is installed at @p validity
/// (`HashRuleInstaller::installGoalDemandVariant`) once:
/// `LbMemory::goalDemandInstalls` holds the rule owner (identity text,
/// scope) of every implication installed, since a marker LMV run appends
/// without dedup. Under `ban_disintegration` (the compressor included)
/// nothing is served: the witness a demand wakes needs a disintegration such
/// a batch bans.
///
/// A goal shot is served the same way, with its marked expression (one
/// `marker` at its operator's output), and the search demands the premise
/// that carries the value the shot asks for. Three callers pass shots:
/// `AdmissionMemory::drainDeferredIntegrationPreps` a fired shot of a goal's
/// flat integration rule (D-892), `AdmissionMemory::askRulesOfGoals` a shot
/// the rule read forms from a rule that concludes a goal
/// (D-1051), and `AdmissionMemory::rerunGoalShots`
/// every recorded shot again when the block's rules or goals changed.
///
/// @param mb         The owning LB (single-threaded seam, I-83).
/// @param expression The ground missing expression, or a goal shot's marked
///                   expression; span stable across the call.
/// @param validity   The scope the near-miss fired at, or the shot's scope
///                   (its firing scope, or its goal's scope for a rule-read
///                   shot), an existing scope name; span stable across the
///                   call.
/// @return Nothing.
/// @invariant Each (implication, scope) pair is installed at most once per
///            block; 0% heap.
/// @see forEachGoalDemandVariant, AdmissionMemory::drainAdmissionKeysOrdis2,
///      AdmissionMemory::askRulesOfGoals, AdmissionMemory::rerunGoalShots.
void IntegrationProcessor::serveGoalNearMiss(Memory& mb, StrSpan expression, StrSpan validity) {
    if (parameters.ban_disintegration) return;
    RT_SCOPE_HERE("GOAL_NEAR_MISS");
    ensureOriginalsHeadIndexBuilt(mb);
    if (!containsSpan(expression, StrSpan("marker", 6))
        && expression.len > 0 && expression.ptr[0] == '(') {
        const StaticLogicalEntity* ent = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(expression));
        if (ent != nullptr && ent->category == EntityCategory::Implication) {
            const NameId scopeId = mb.nameMap.encode(validity);
            mb.lbMemory.goalNearMisses.mint(
                packInt32Pair(mb.valueInterner.encode(expression), static_cast<int32_t>(scopeId)));
        }
    }
    ScratchArena& strArena = workerStringScratch();
    ScratchArena& genArena = workerGenScratch();
    ScratchScope strFrame(strArena);
    forEachGoalDemandVariant(mb, expression, validity, strArena, genArena,
        [&](const StrSpan* key, int32_t keyN, StrSpan markedArg, StrSpan identity) {
            const RuleOwner installed = packRuleOwner(mb.ruleInterner.encode(identity),
                mb.nameMap.encode(validity));
            if (mb.lbMemory.goalDemandInstalls.contains(installed)) return;
            mb.lbMemory.goalDemandInstalls.mint(installed);
            hashRuleInstaller.installGoalDemandVariant(mb, key, keyN, markedArg, identity, validity);
        });
}

/// @brief Decide whether a demand prepares the integration of a marked
///        premise: the one test both demand sites read
///        (D-1041).
///
/// @details
/// Called where the install-time demand (`AdmissionMemory::updateAdmissionMap`,
/// an element with one unbound argument) and the derived demand of a
/// recursion-owned chain (`AdmissionMemory::updateAdmissionMapRecursion`)
/// would prepare the integration of @p markedExpression at @p validityName,
/// at that moment. The answer is:
/// - `namedByStatement` when a statement known at the scope or an ancestor
///   names the premise's value (`markedCompoundPremiseIsSettled`);
/// - else `offeredByParkedSource` when the premise has the shape of
///   `markedUniqueCompoundOutput` and a source is parked under the very key
///   whose wake the demand runs (`RejectedSourceReplay::sourceParkedUnderKey`
///   with the same expression and scope as the caller's `revisitRejected2`):
///   that law, once woken, names the value;
/// - else `insideComputedCompound` when the premise has that shape and is
///   an instance of a part, with its one open argument at the premise's
///   marker, that the hold holds in an integration instruction stored under a
///   key the demand's scope reads (`markedPremiseInsideComputedCompound`,
///   D-1045): the part lies inside the
///   definition of a compound whose value is computed or named, so its
///   construction can only rebuild what the rule or the statement states;
/// - else `needed`, and the caller prepares as before.
/// Only `needed` prepares. A caller that skips because a parked source offers
/// the value wakes that source in the same call; the other two answers do
/// nothing else. The third preparation site, the drain of the staged marker
/// preparations (`AdmissionMemory::drainDeferredIntegrationPreps`), asks the
/// known check of D-568 and `markedPremiseInsideComputedCompound` directly.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The demand's scope, registered in the block's name
///                         map.
/// @return The construction the demand needs.
/// @invariant Reads only, as its three tests: no proof state changes in the
///            proof containers; allocates nothing on the heap.
/// @see markedCompoundPremiseIsSettled, markedUniqueCompoundOutput,
///      markedPremiseInsideComputedCompound,
///      RejectedSourceReplay::sourceParkedUnderKey,
///      AdmissionMemory::updateAdmissionMap,
///      AdmissionMemory::updateAdmissionMapRecursion — the callers.
IntegrationProcessor::MarkedPremiseConstruction IntegrationProcessor::markedCompoundPremiseConstruction(
        Memory& mb, StrSpan markedExpression, StrSpan validityName) {
    if (markedCompoundPremiseIsSettled(mb, markedExpression, validityName))
        return MarkedPremiseConstruction::namedByStatement;
    StrSpan fixed[ExecutionParameters::MAX_ARITY];
    int32_t fixedN = 0;
    if (!markedUniqueCompoundOutput(markedExpression, fixed, fixedN)) return MarkedPremiseConstruction::needed;
    if (rejectedSourceReplay.sourceParkedUnderKey(markedExpression, mb, validityName))
        return MarkedPremiseConstruction::offeredByParkedSource;
    if (markedPremiseInsideComputedCompound(mb, markedExpression, validityName))
        return MarkedPremiseConstruction::insideComputedCompound;
    return MarkedPremiseConstruction::needed;
}

/// @brief The name a statement known at a scope or an ancestor gives to the
///        open output of a marked function-value premise
///        (D-1048).
///
/// @details
/// The value-returning form of `knownVersionSettlesMarkedPremise`.
/// @p markedExpression is a positive configured expression with exactly one
/// argument `marker` (asserted) and block names elsewhere. A statement names
/// its value when it has the same core, is positive, is known at
/// @p validityName or at an ancestor of it (the statement index's shape
/// postings, local and non-local rows alike, as
/// `knownVersionSettlesMarkedPremise` reads them), and holds at every other
/// position an argument equal to the expression's by equivalence class at
/// the scope; the marked position must be listed in the core's
/// `uniquely_definable`. The first such statement in the order that lookup
/// walks (the scope, then each ancestor; at each scope the postings in index
/// order) gives the value: its argument at the marked position, read as its
/// class representative at the scope
/// (`CanonicalTemplateMatcher::canonicalArgumentAtScope`). Two known names of
/// one class give the same representative; names of two different classes
/// (a uniquely definable value whose names are not merged yet) give the
/// first one in that order.
///
/// Not named: no such statement. The caller passes a positive premise whose
/// core has a configuration and whose marked position is uniquely definable
/// (each asserted): the leaves of a recipe are read-off function values
/// (`AdmissionPolicy::functionValueIsReadOff`).
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The scope, registered in the block's name map
///                         (asserted by the lookup).
/// @param arena            String scratch arena that receives the value; the
///                         caller's scope keeps it.
/// @param value            Receives the value when the answer is true.
/// @return True iff a known statement names the value.
/// @invariant Mints nothing into the name map; like
///            `knownVersionSettlesMarkedPremise` it synchronizes only the
///            derived statement index and the canonical view of a scope seen
///            for the first time; 0% heap (writes only to @p arena).
/// @see knownVersionSettlesMarkedPremise — the same lookup as a yes or no;
///      evaluateRecipeFromKnownStatements — the caller.
bool IntegrationProcessor::namedValueOfMarkedPremise(Memory& mb, StrSpan markedExpression,
        StrSpan validityName, ScratchArena& arena, ScratchString& value) {
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t argN = getArgsSpans(markedExpression, args, ExecutionParameters::MAX_ARITY);
    StrSpan fixedSorted[ExecutionParameters::MAX_ARITY];
    int32_t fixedN = 0;
    int32_t open = -1;
    for (int32_t a = 0; a < argN; ++a) {
        if (equalSpans(args[a], StrSpan("marker", 6))) {
            assert(open < 0 && "namedValueOfMarkedPremise: one marker");
            open = a;
            continue;
        }
        AdmissionMemory::insertSortedUniqueSpan(fixedSorted, fixedN, ExecutionParameters::MAX_ARITY, args[a],
            "namedValueOfMarkedPremise: fixed arguments exceed MAX_ARITY");
    }
    assert(open >= 0 && "namedValueOfMarkedPremise: the premise holds its marker");
    assert(markedExpression.len > 0 && markedExpression.ptr[0] == '('
        && "namedValueOfMarkedPremise: a function value is positive");
    const StaticCoreConfig* config =
        this->definitions.staticImage().coreConfig(extractExpressionUniversalSpan(markedExpression));
    assert(config != nullptr && "namedValueOfMarkedPremise: a function value's core has a configuration");
    bool isUnique = false;
    for (const int32_t idx : config->uniquelyDefinableIndices)
        if (idx == open) { isUnique = true; break; }
    assert(isUnique
        && "namedValueOfMarkedPremise: the marked position is uniquely definable");
    (void)config;
    // The statement found is kept by its id; its text is read after the
    // walk, so nothing found is copied inside the lookup's frames.
    NameId knownId = 0;
    const bool named = settledByUniquelyDefinableVersion(markedExpression, fixedSorted, fixedN, mb, validityName,
        /*fallbackToMain=*/false,
        [&](StrSpan, NameId scope, auto&& matchesCandidate) {
            const int32_t label = canonicalTemplates.knownStatementShapeLabel(mb, markedExpression);
            return label != 0 && CanonicalTemplateMatcher::anyKnownStatementOfShapeAtOrAbove(
                mb, label, scope, [&](StrSpan known) {
                    if (!matchesCandidate(known)) return false;
                    knownId = mb.nameMap.lookup(known);
                    return true;
                });
        });
    if (!named) return false;
    assert(knownId != 0 && "namedValueOfMarkedPremise: the naming statement is registered");
    const NameId scope = mb.nameMap.lookup(validityName);
    assert(scope != 0 && "namedValueOfMarkedPremise: the scope is registered");
    const StrSpan knownText = mb.nameMap.decodeView(knownId);
    StrSpan knownArgs[ExecutionParameters::MAX_ARITY];
    const int32_t knownN = getArgsSpans(knownText, knownArgs, ExecutionParameters::MAX_ARITY);
    assert(knownN == argN && "namedValueOfMarkedPremise: the naming statement has the premise's arity");
    (void)knownN;
    const StrSpan representative = canonicalTemplates.canonicalArgumentAtScope(mb, knownArgs[open], scope);
    value = ScratchString::copyFrom(arena, representative.ptr, representative.len);
    return true;
}

/// @brief Evaluate the definition of a marked recipe compound from the
///        statements known at a scope: the compound with its output named, or
///        not evaluable now
///        (D-1048).
///
/// @details
/// @p markedExpression has the shape of `markedUniqueCompoundOutput` (a
/// positive compound operator with `marker` at its one uniquely definable
/// output, block names elsewhere; asserted) and its definition is a recipe
/// (`AdmissionPolicy::compoundDefinitionIsRecipe`, the caller's test, not
/// asked again: the flattening is asserted, and a complete evaluation
/// asserts that every leaf was evaluated and that the output is
/// determined). The definition is flattened as the recipe test flattens it
/// (`AdmissionPolicy::flattenRecipeDefinition`: numbered existences and
/// conjunctions followed), and its leaves are taken in the order of the
/// recipe walk (`AdmissionPolicy::premisesEvaluate`): a leaf whose output is
/// not determined yet and whose other arguments are determined (a fixed
/// argument of the compound, or the output of an earlier leaf). Its value is
/// looked up among the statements known at @p validityName or an ancestor,
/// local or not, through the scope's classes (`namedValueOfMarkedPremise`,
/// asked of the leaf with its determined names and `marker` at its output).
///
/// When every leaf is named, @p ground receives the compound with the name
/// of its output in place of `marker`: for termAt, A(i) = a, W(i) = w and
/// a·w = t known give `(termAt[*,i,W,A,t])`. When some leaf has no named
/// value the answer is false: the compound is not evaluable now, a defined
/// result that a later call may change. A leaf whose value statements of two
/// different classes name takes the first, as `namedValueOfMarkedPremise`
/// does. A leaf that is itself a recipe compound is looked up as a statement
/// of that compound; its own definition is not evaluated here.
///
/// @param mb               The owning block.
/// @param markedExpression The marked compound premise (span over a stable
///                         buffer).
/// @param validityName     The scope, registered in the block's name map.
/// @param arena            String scratch arena for the spelled leaves, the
///                         looked-up names and the result; the caller's
///                         scope keeps them.
/// @param ground           Receives the ground instance when the answer is
///                         true.
/// @return True iff every leaf of the recipe has a named value.
/// @invariant Mints nothing into the name map; synchronizes only the derived
///            statement index and canonical scope views; 0% heap (stack
///            tables and @p arena).
/// @see prepareEvaluatedCompoundPremise — the caller;
///      AdmissionPolicy::flattenRecipeDefinition, namedValueOfMarkedPremise.
bool IntegrationProcessor::evaluateRecipeFromKnownStatements(Memory& mb, StrSpan markedExpression,
        StrSpan validityName, ScratchArena& arena, ScratchString& ground) {
    StrSpan fixed[ExecutionParameters::MAX_ARITY];
    int32_t fixedN = 0;
    assert(markedUniqueCompoundOutput(markedExpression, fixed, fixedN)
        && "evaluateRecipeFromKnownStatements: a compound premise marked at its unique output");
    (void)fixed;
    (void)fixedN;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    int32_t argN = 0;
    int outputSlot = -1;
    const StaticCoreConfig* config =
        admissionPolicy.uniqueOutputCompoundOperator(markedExpression, args, argN, outputSlot);
    assert(config != nullptr && "evaluateRecipeFromKnownStatements: a compound operator with a unique output");
    (void)config;
    StrSpan leaves[AdmissionPolicy::kRecipeLeafCap];
    int32_t leafN = 0;
    const bool flattened = admissionPolicy.flattenRecipeDefinition(markedExpression, outputSlot, 0, arena,
        leaves, leafN);
    assert(flattened && "evaluateRecipeFromKnownStatements: the compound's definition is a recipe, so it flattens");
    (void)flattened;
    const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(extractExpressionSpan(markedExpression));
    assert(entity != nullptr && "evaluateRecipeFromKnownStatements: the compound is compiled");
    StrSpan parameters[ExecutionParameters::MAX_ARITY];
    const int32_t parameterN = getArgsSpans(entity->signature, parameters, ExecutionParameters::MAX_ARITY);
    assert(parameterN == argN && "evaluateRecipeFromKnownStatements: the premise has its entity's arity");
    // The names determined so far: each parameter at its argument, then the
    // output of each evaluated leaf at its value. One slot more holds the
    // marker of the leaf being looked up.
    constexpr int32_t kNameCap = ExecutionParameters::MAX_ARITY + AdmissionPolicy::kRecipeLeafCap + 1;
    StrReplacement names[kNameCap];
    int32_t nameN = 0;
    for (int32_t a = 0; a < parameterN; ++a)
        if (a != outputSlot) names[nameN++] = StrReplacement{ parameters[a], args[a] };
    const auto determined = [&](StrSpan token) {
        for (int32_t n = 0; n < nameN; ++n)
            if (equalSpans(names[n].key, token)) return true;
        return false;
    };
    bool used[AdmissionPolicy::kRecipeLeafCap] = {};
    int32_t outputOf[AdmissionPolicy::kRecipeLeafCap] = {};
    for (int32_t k = 0; k < leafN; ++k) {
        assert(!(leaves[k].len >= 7 && equalSpans(StrSpan(leaves[k].ptr, 7), StrSpan("(Anchor", 7)))
            && "evaluateRecipeFromKnownStatements: a definition holds no anchor element");
        const bool readOff = admissionPolicy.functionValueIsReadOff(leaves[k], 1, outputOf[k]);
        assert(readOff && "evaluateRecipeFromKnownStatements: every leaf of a recipe is a function value");
        (void)readOff;
    }
    for (bool progress = true; progress;) {
        progress = false;
        for (int32_t k = 0; k < leafN; ++k) {
            if (used[k]) continue;
            StrSpan leafArgs[ExecutionParameters::MAX_ARITY];
            const int32_t leafArgN = getArgsSpans(leaves[k], leafArgs, ExecutionParameters::MAX_ARITY);
            const int32_t out = outputOf[k];
            assert(out >= 0 && out < leafArgN && "evaluateRecipeFromKnownStatements: a leaf's output lies within it");
            if (determined(leafArgs[out])) continue;
            bool inputsDetermined = true;
            for (int32_t a = 0; a < leafArgN && inputsDetermined; ++a)
                if (a != out) inputsDetermined = determined(leafArgs[a]);
            if (!inputsDetermined) continue;
            assert(nameN < kNameCap && "evaluateRecipeFromKnownStatements: the name table holds the marker");
            names[nameN] = StrReplacement{ leafArgs[out], StrSpan("marker", 6) };
            const ScratchString marked = replaceKeysScratch(arena, leaves[k], names, nameN + 1);
            ScratchString value;
            if (!namedValueOfMarkedPremise(mb, StrSpan(marked), validityName, arena, value)) return false;
            names[nameN++] = StrReplacement{ leafArgs[out], StrSpan(value) };
            used[k] = true;
            progress = true;
        }
    }
    for (int32_t k = 0; k < leafN; ++k)
        assert(used[k] && "evaluateRecipeFromKnownStatements: a recipe evaluates every leaf");
    StrSpan output;
    for (int32_t n = 0; n < nameN && output.len == 0; ++n)
        if (equalSpans(names[n].key, StrSpan("o_", 2))) output = names[n].value;
    assert(output.len > 0 && "evaluateRecipeFromKnownStatements: a recipe determines its output");
    const StrReplacement toOutput[1] = { { StrSpan("marker", 6), output } };
    ground = replaceKeysScratch(arena, markedExpression, toOutput, 1);
    return true;
}

/// @brief Whether `prepareIntegration` refuses every preparation at a scope
///        before it reads the expression: the run is the compressor, or the
///        scope is an integration trial scope, the usefulness scope or a
///        scope below either.
///
/// @details
/// The scope tests of `prepareIntegration`, shared with a caller that does
/// work of its own before it hands an expression over
/// (`prepareEvaluatedCompoundPremise`), so that the caller returns before
/// that work where the preparation would be refused anyway. A compressor
/// node proves its head directly and prepares no integration (D-662,
/// D-695); a restricted scope only fires rules and joins classes
/// (`ScopeSyntax::atOrBelowRestrictedScope`, D-481, D-521). A scope name
/// that the name map does not hold (id 0) is no restricted scope, as
/// `prepareIntegration` has always read it. The known check of the
/// expression itself stays in `prepareIntegration`.
///
/// @param mb      The owning block.
/// @param scopeId The scope's id in the block's name map, or 0 for a name
///                the map does not hold.
/// @return True iff the run is the compressor or @p scopeId is a restricted
///         scope or below one.
/// @invariant Mints nothing; reads the run parameters and the name map only;
///            0% heap.
/// @see prepareIntegration, prepareEvaluatedCompoundPremise,
///      ScopeSyntax::atOrBelowRestrictedScope.
bool IntegrationProcessor::scopePreparesNoIntegration(const Memory& mb, NameId scopeId) const {
    if (parameters.compressor_mode) return true;
    return scopeId != 0 && gl::ScopeSyntax::atOrBelowRestrictedScope(mb.nameMap, scopeId);
}

/// @brief Prepare the ground instance of a marked recipe compound premise
///        whose value its parts already give, as a fully bound hypothesis
///        premise is prepared
///        (D-1048).
///
/// @details
/// The inner form: it shares the caller's active `LogicalBlockWorkQueue`
/// and prepares through `prepareIntegrationNoDrain`, so the deposits the
/// preparation defers are drained by the caller (D-1011). Asked for a
/// marked premise that the install-time demand files
/// (`AdmissionMemory::updateAdmissionMapNoDrain`, single-marker branch) and
/// again, through the draining form @ref prepareEvaluatedCompoundPremise, by
/// the re-check `prepareEvaluatedCompoundPremises`. The tests run cheapest
/// first, and nothing is done unless
/// - `prepareIntegration` would not refuse the scope anyway
///   (`scopePreparesNoIntegration`: not the compressor, not an integration
///   trial scope, the usefulness scope or a scope below either);
/// - the premise has the shape of `markedUniqueCompoundOutput`;
/// - the compound's definition is a recipe
///   (`AdmissionPolicy::compoundDefinitionIsRecipe`, asked once);
/// - the demand's decision is `needed` (`markedCompoundPremiseConstruction`:
///   no statement known at the scope or an ancestor names the value, which
///   is its first test, no source is parked under the key, and the premise
///   is no held part inside a computed compound). The demand site has just
///   asked it and passes @p constructionNeeded; the re-check passes false,
///   and the decision is asked here, after the cheaper tests;
/// - the recipe evaluates from known statements
///   (`evaluateRecipeFromKnownStatements`).
/// Then the ground instance is prepared with every argument unchangeable:
/// the call `prepareHypothesisPremise` makes for a positive fully bound
/// premise (`prepareIntegration` with no root goal). The reductio gate and
/// the joint-match park of that function read a hypothesis chain and do not
/// apply to an instance whose parts are known. Its root is fixed, so no hold
/// of D-893 closes it; Case B of `prepareIntegrationCore2` installs the
/// one-level rule and the root family, whose flat rule the join fires on the
/// parts, local and inherited rows alike, and the statement it concludes
/// fills the premise's own key. A repeat is a no-op: `prepareIntegration`
/// returns at its prepared probes (the root's entry in
/// `integrationPrepared`, which Case B mints, and the ground text's entry in
/// `integrationPreparedMarker`) and at its known check once the instance is
/// known. The marked preparation of the same premise is not touched.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a buffer that no
///                         mint moves).
/// @param validityName     The demand's scope (span over a buffer that no
///                         mint moves).
/// @param constructionNeeded True when the caller has just asked
///                         `markedCompoundPremiseConstruction` for this
///                         premise at this scope and it answered `needed`
///                         (the demand site); false makes this function ask
///                         it after its cheaper tests (the re-check).
/// @return True iff the ground instance was handed to `prepareIntegration`.
/// @invariant 0% heap of its own (the slot's string scratch arena); the
///            preparation writes what `prepareIntegration` writes; never
///            creates or drains a nested `LogicalBlockWorkQueue`.
/// @see evaluateRecipeFromKnownStatements, prepareIntegrationNoDrain,
///      prepareHypothesisPremise, AdmissionMemory::updateAdmissionMap,
///      prepareEvaluatedCompoundPremises, scopePreparesNoIntegration.
bool IntegrationProcessor::prepareEvaluatedCompoundPremiseNoDrain(Memory& mb, StrSpan markedExpression,
        StrSpan validityName, bool constructionNeeded) {
    if (scopePreparesNoIntegration(mb, mb.nameMap.lookup(validityName))) return false;
    StrSpan fixed[ExecutionParameters::MAX_ARITY];
    int32_t fixedN = 0;
    if (!markedUniqueCompoundOutput(markedExpression, fixed, fixedN)) return false;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    int32_t argN = 0;
    int outputSlot = -1;
    const StaticCoreConfig* config =
        admissionPolicy.uniqueOutputCompoundOperator(markedExpression, args, argN, outputSlot);
    assert(config != nullptr && "prepareEvaluatedCompoundPremise: the shape has a unique output");
    (void)config;
    if (!admissionPolicy.compoundDefinitionIsRecipe(markedExpression, outputSlot, 0)) return false;
    // The decision's first test is the settled test, so a value a known
    // statement names stops here, before the evaluation.
    if (!constructionNeeded
            && markedCompoundPremiseConstruction(mb, markedExpression, validityName)
                != MarkedPremiseConstruction::needed)
        return false;
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(strings);
    ScratchString ground;
    if (!evaluateRecipeFromKnownStatements(mb, markedExpression, validityName, strings, ground)) return false;
    // Every argument unchangeable, as a fully bound premise is prepared.
    StrSpan groundArgs[ExecutionParameters::MAX_ARITY];
    const int32_t groundArgN = getArgsSpans(StrSpan(ground), groundArgs, ExecutionParameters::MAX_ARITY);
    StrSpan unchangeable[ExecutionParameters::MAX_ARITY];
    int32_t unchangeableN = 0;
    for (int32_t a = 0; a < groundArgN; ++a)
        AdmissionMemory::insertSortedUniqueSpan(unchangeable, unchangeableN, ExecutionParameters::MAX_ARITY,
            groundArgs[a], "prepareEvaluatedCompoundPremise: arguments exceed MAX_ARITY");
    prepareIntegrationNoDrain(StrSpan(ground), unchangeable, unchangeableN, mb, validityName, StrSpan());
    return true;
}

/// @brief Prepare the ground instance of a marked recipe compound premise
///        whose parts the block knows, draining the work it defers
///        (D-1048).
///
/// @details
/// The draining form of @ref prepareEvaluatedCompoundPremiseNoDrain, for a
/// caller that holds no active `LogicalBlockWorkQueue` (the re-check
/// `prepareEvaluatedCompoundPremises` at the phase-1 seam): it binds a fresh
/// work queue to the worker slot, runs the inner form, which defers its
/// statement deposits onto that queue, and drains the queue before it
/// returns (D-1011). A caller inside a `NoDrain` context calls the inner
/// form instead.
///
/// @param mb               The owning block.
/// @param markedExpression The marked premise (span over a buffer that no
///                         mint moves).
/// @param validityName     The demand's scope (span over a buffer that no
///                         mint moves).
/// @param constructionNeeded True when the caller has just asked
///                         `markedCompoundPremiseConstruction` for this
///                         premise at this scope and it answered `needed`;
///                         false makes the inner form ask it.
/// @return True iff the ground instance was handed to the preparation.
/// @invariant No work queue is active on the slot at entry (asserted by
///            `ActiveWorkQueueGuard`); the queue is empty at the return.
/// @see prepareEvaluatedCompoundPremiseNoDrain, prepareIntegration,
///      StatementMemory::drainWorkQueue.
bool IntegrationProcessor::prepareEvaluatedCompoundPremise(Memory& mb, StrSpan markedExpression,
        StrSpan validityName, bool constructionNeeded) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    const bool prepared = prepareEvaluatedCompoundPremiseNoDrain(mb, markedExpression, validityName,
        constructionNeeded);
    drainWorkQueue(workQueue);
    return prepared;
}

/// @brief Prepare the ground instance of every filed marked recipe compound
///        premise that its parts give now
///        (D-1048).
///
/// @details
/// The re-check of `prepareEvaluatedCompoundPremise`: at its demand a
/// premise's parts may not be known yet. Called by
/// `retireInstructionsInsideComputedCompounds` when its stamps moved (the
/// block's rules, its class view or its known statements changed since its
/// last check), so it keeps no state of its own. The keys of the algebra
/// admission map (`overallHashMemory.admissionMap`, where the demands of
/// rule installs are filed) are snapshotted; each key whose marked
/// expression has the shape `AdmissionPolicy::marksCompoundOutput` tests is
/// copied with its scope and asked through `prepareEvaluatedCompoundPremise`
/// at that scope, which applies the other conditions, among them the
/// demand's decision (`markedCompoundPremiseConstruction` must answer
/// `needed`, the test the demand site applies), and makes a repeat a no-op.
/// The caller times the pass under the runtime-tracker section
/// `COMPUTED_COMPOUND_EVALUATE`.
///
/// @param mb The owning block (single-threaded seam).
/// @return The number of ground instances handed to `prepareIntegration`.
/// @invariant Adds no persistent state; writes what the preparations write;
///            0% heap of its own (the slot's scratch arenas).
/// @see prepareEvaluatedCompoundPremise,
///      retireInstructionsInsideComputedCompounds — the caller.
int32_t IntegrationProcessor::prepareEvaluatedCompoundPremises(Memory& mb) {
    const auto& demands = mb.overallHashMemory.admissionMap;
    const int32_t keyN = demands.count();
    if (keyN == 0) return 0;
    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope frame(arena), textFrame(strings);
    DirtyState dirty = DirtyState::Clean;
    // The keys snapshotted: a preparation files new demands.
    PagedVector<int64_t> keys(&arena, &dirty);
    for (int32_t id = 1; id <= keyN; ++id) keys.push_back(demands.keyAt(id));
    int32_t prepared = 0;
    for (int32_t i = 0; i < keys.size(); ++i) {
        ScratchScope keyFrame(strings);
        const StatementKey key = Codec<StatementKey>::decode(keys[i]);
        const StrSpan markedView = mb.templateInterner.decodeView(key.orig);
        if (!admissionPolicy.marksCompoundOutput(markedView)) continue;
        // Owned copies: the preparation mints into the template interner and
        // the name map.
        const ScratchString marked = ScratchString::copyFrom(strings, markedView.ptr, markedView.len);
        const StrSpan scopeView = mb.nameMap.decodeView(key.validity);
        const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
        if (prepareEvaluatedCompoundPremise(mb, StrSpan(marked), StrSpan(scope), /*constructionNeeded=*/false))
            ++prepared;
    }
    return prepared;
}

/// @brief Whether a marked compound premise is an instance of a part that the
///        hold holds in a stored integration instruction the demand's scope
///        reads (D-1045).
///
/// @details
/// Read by three preparation sites: the two demand sites through
/// `markedCompoundPremiseConstruction` (its last answer before `needed`) and the drain of
/// the staged marker preparations
/// (`AdmissionMemory::drainDeferredIntegrationPreps`) directly. @p markedExpression
/// has the shape of `markedUniqueCompoundOutput` (asserted). Read are the
/// instructions stored in `admissionMapIntegration` under a key whose scope
/// is the demand's scope or the scope whose integration demands it reads
/// (`AdmissionMemory::ancestorDemandOwner`: for an induction scope, an `_if_`
/// fence or an OR case, the fence root of its parent; the visibility of the
/// route-3 admission, `AdmissionMemory::matchingVisibleIntegrationDemands`).
/// A record none of whose parts has the premise's operator is skipped before
/// any hold is computed. For the others the held parts are computed as the
/// retire computes them for a stored record
/// (`holdDefinitionsOfComputedCompounds` at the record's key scope, the
/// record loaded with all its fields). A held part is taken only when it has
/// exactly one argument without the `u_` prefix and that argument stands at
/// the slot where the premise holds `marker`; a held part with a second open
/// argument (`fold[…,T,…,v]` with the hidden sequence T open) is not the
/// demanded object and refuses nothing. The answer is true when the premise
/// is an instance of such a part (`payloadIsInstanceOfPart`, the premise with
/// its `marker` as the payload, compared through the classes of the demand's
/// scope): the part's operator and arity, and at every `u_` argument of the
/// part that name. Such a part is the one object inside the definition of a
/// compound whose value a visible rule computes or a known statement names
/// that the fixed arguments determine, so its construction can only rebuild
/// what the rule or the statement states. The hold is asked without its
/// closure of describing compounds (`closeDescribedOutputs` false,
/// D-1046): a part held only because a
/// describing compound is closed below an open output has no stated value,
/// so its demand is not refused here. A record is asked as stored, as the
/// retire asks it.
///
/// @param mb               The owning block (single-threaded seam).
/// @param markedExpression The marked premise (span over a stable buffer).
/// @param validityName     The demand's scope, registered in the block's
///                         name map (asserted).
/// @return True iff the premise is an instance of a held part of a stored
///         instruction the demand's scope reads.
/// @invariant Writes no proof container; like the hold, it may extend the
///            head index's derived interners, the derived statement index and
///            the canonical view of a scope seen for the first time; 0% heap
///            (the slot's scratch arenas).
/// @see markedCompoundPremiseConstruction,
///      AdmissionMemory::drainDeferredIntegrationPreps — the callers;
///      forEachStoredInstruction — the walk it shares with the retire;
///      holdDefinitionsOfComputedCompounds, payloadIsInstanceOfPart.
bool IntegrationProcessor::markedPremiseInsideComputedCompound(Memory& mb, StrSpan markedExpression,
        StrSpan validityName) {
    StrSpan fixed[ExecutionParameters::MAX_ARITY];
    int32_t fixedN = 0;
    assert(markedUniqueCompoundOutput(markedExpression, fixed, fixedN)
        && "markedPremiseInsideComputedCompound: a compound premise marked at its unique output");
    (void)fixed;
    (void)fixedN;
    const auto& filed = mb.overallHashMemory.admissionMapIntegration;
    if (filed.count() == 0) return false;
    const NameId scopeId = mb.nameMap.lookup(validityName);
    assert(scopeId != 0 && "markedPremiseInsideComputedCompound: the demand's scope is registered");
    const NameId owner = admissionMemory.ancestorDemandOwner(mb, scopeId);
    canonicalizer.initializeCanonicalScope(mb, scopeId);
    const StrSpan operatorName = extractExpressionSpan(markedExpression);
    StrSpan markedArgs[ExecutionParameters::MAX_ARITY];
    const int32_t markedArgN = getArgsSpans(markedExpression, markedArgs, ExecutionParameters::MAX_ARITY);
    int32_t markerSlot = -1;
    for (int32_t a = 0; a < markedArgN && markerSlot < 0; ++a)
        if (equalSpans(markedArgs[a], StrSpan("marker", 6))) markerSlot = a;
    assert(markerSlot >= 0 && "markedPremiseInsideComputedCompound: the premise holds its marker");
    // The demanded object: a held part whose one open argument stands at the
    // marker's slot.
    const auto openOnlyAtMarker = [&](StrSpan part) {
        StrSpan partArgs[ExecutionParameters::MAX_ARITY];
        const int32_t partArgN = getArgsSpans(part, partArgs, ExecutionParameters::MAX_ARITY);
        if (partArgN != markedArgN) return false;
        int32_t openSlot = -1;
        for (int32_t a = 0; a < partArgN; ++a) {
            if (startsWithSpan(partArgs[a], "u_", 2)) continue;
            if (openSlot >= 0) return false;
            openSlot = a;
        }
        return openSlot == markerSlot;
    };
    ScratchArena& arena = workerGenScratch();
    return forEachStoredInstruction(mb, filed, arena,
        [&](NameId keyScope) { return keyScope == scopeId || (owner != 0 && keyScope == owner); },
        [&](const WorkInstruction& record, NameId keyScope) {
            const int32_t entityN = record.entityCount();
            assert(entityN <= ExecutionParameters::MAX_INSTRUCTION_ENTITIES
                && "markedPremiseInsideComputedCompound: entity count exceeds the instruction table");
            const auto hasOperator = [&](int32_t e) {
                const StrSpan part = record.signature(e);
                return part.len > 0 && part.ptr[0] == '(' && equalSpans(extractExpressionSpan(part), operatorName);
            };
            bool candidate = false;
            for (int32_t e = 0; e < entityN && !candidate; ++e) candidate = hasOperator(e);
            if (!candidate) return false;
            bool held[ExecutionParameters::MAX_INSTRUCTION_ENTITIES] = {};
            // Only the parts held for a computed or named compound: nothing
            // states the value of a part inside a closed describing compound
            // (D-1046).
            if (!holdDefinitionsOfComputedCompounds(record, mb, keyScope, held,
                    /*closeDescribedOutputs=*/false)) return false;
            for (int32_t e = 0; e < entityN; ++e)
                if (held[e] && hasOperator(e) && openOnlyAtMarker(record.signature(e))
                        && payloadIsInstanceOfPart(mb, record.signature(e), markedExpression, scopeId))
                    return true;
            return false;
        });
}

/// @brief Collect the rule chains whose head matches an input under CNFE's
///        head match, in ascending chain-id order.
///
/// @details
/// One probe of the masked family per argument slot of the input, and one
/// per pair of slots when a third slot remains; each probe carries the
/// input's sign. The answers are disjoint (a key fixes its set of masked
/// slots); their union restricted to `[firstChainId, lastChainId]` is sorted
/// ascending and appended to @p chainIdx. The index must be built
/// (`ensureOriginalsHeadIndexBuilt`).
///
/// @param genericInput The input with every argument `u_`-prefixed (span over
///                     a caller-stable buffer).
/// @param mb           The block whose head index is probed: a grid block,
///                     or a theorem store block (D-663).
/// @param firstChainId The smallest chain id to collect; `>= 1`.
/// @param lastChainId  The largest chain id to collect.
/// @param ocArena      The gen-scratch arena holding the candidate run; the
///                     byte-bump run is popped before the return.
/// @param chainIdx     Receives the chain ids (appended).
/// @return The number of chain ids appended.
/// @invariant Zero heap; reads the index only.
/// @see checkNecessityForEquality, maskedHeadKey.
int32_t IntegrationProcessor::collectHeadMatchChains(StrSpan genericInput, const Memory& mb,
        int32_t firstChainId, int32_t lastChainId, ScratchArena& ocArena,
        PagedVector<int32_t>& chainIdx) const {
    assert(firstChainId >= 1 && "collectHeadMatchChains: chain ids start at 1");
    const OriginalsHeadIndex& headIndex = mb.overallHashMemory.originalsHeadIndex;
    assert(headIndex.built() && "collectHeadMatchChains: probe on an unbuilt head index");
    const StrSpan inputName = extractExpressionSpan(genericInput);
    StrSpan inputArgs[ExecutionParameters::MAX_ARITY];
    const int32_t inputArgN = getArgsSpans(genericInput, inputArgs,
                                           ExecutionParameters::MAX_ARITY);
    const bool negatedInput = genericInput.len > 0 && genericInput.ptr[0] == '!';
    char keyBuf[kMaxMaskedHeadKeyBytes];
    const ArenaOffset candMark = ocArena.cursor();
    int32_t candCap = 0;
    int32_t* cand = nullptr;
    int32_t candN = 0;
    const auto collect = [&](int32_t id) {
        if (id < firstChainId || id > lastChainId) return;
        if (candN == candCap) {
            // Grow the byte-bump candidate run (doubling; the old run stays
            // below the cursor until the pop).
            const int32_t newCap = candCap == 0 ? 64 : candCap * 2;
            int32_t* grown = reinterpret_cast<int32_t*>(ocArena.resolve(
                ocArena.alloc(newCap * static_cast<int32_t>(sizeof(int32_t)),
                              static_cast<int32_t>(alignof(int32_t)))));
            for (int32_t c = 0; c < candN; ++c) grown[c] = cand[c];
            cand = grown;
            candCap = newCap;
        }
        cand[candN++] = id;
    };
    for (int32_t slot = 0; slot < inputArgN; ++slot) {
        const StrSpan probe = maskedHeadKey(inputName, negatedInput, inputArgs, inputArgN,
                                            slot, keyBuf, kMaxMaskedHeadKeyBytes);
        headIndex.chainsWithMaskedKey(probe, collect);
    }
    if (inputArgN > 2) {
        for (int32_t slotA = 0; slotA < inputArgN; ++slotA) {
            for (int32_t slotB = slotA + 1; slotB < inputArgN; ++slotB) {
                const StrSpan probe = maskedHeadKey(inputName, negatedInput, inputArgs,
                    inputArgN, slotA, keyBuf, kMaxMaskedHeadKeyBytes, slotB);
                headIndex.chainsWithMaskedKey(probe, collect);
            }
        }
    }
    std::sort(cand, cand + candN);
    for (int32_t c = 0; c < candN; ++c) chainIdx.push_back(cand[c]);
    ocArena.popTo(candMark);
    return candN;
}

/// @brief Locate the constant slots of a head that the masked family
///        matched against an input, asserting the rest of the match.
///
/// @details
/// The index guarantees the verdict: the head names the input's operator with
/// the input's sign and arity, carries one constant (a non-`u_` argument), or
/// two beside at least one other argument, each at a `(1)` definition slot,
/// and equals the input at every other slot. This function finds the
/// constant slots and asserts each of those facts (Rule 19).
///
/// @param headView      The chain's head text.
/// @param inputName     The input's operator name.
/// @param negatedInput  Whether the input is negated.
/// @param inputArgs     The input's `u_`-prefixed argument spans.
/// @param inputArgN     Their count.
/// @param constantSlots Receives the 0-based constant slots (unused entries
///                      `-1`).
/// @return The number of constant slots, 1 or 2.
/// @invariant Pure; allocates nothing.
/// @see collectHeadMatchChains, checkNecessityForEquality.
int32_t IntegrationProcessor::headMatchConstantSlots(StrSpan headView, StrSpan inputName,
        bool negatedInput, const StrSpan* inputArgs, int32_t inputArgN,
        int32_t constantSlots[2]) const {
    const StrSpan headName = extractExpressionSpan(headView);
    // Structural check: the index guarantees the name and the sign.
    assert(equalSpans(headName, inputName)
        && "headMatchConstantSlots: the head index yielded a chain of another operator");
    assert((headView.len > 0 && headView.ptr[0] == '!') == negatedInput
        && "headMatchConstantSlots: the head index yielded a chain of the opposite sign");
    StrSpan headArgs[ExecutionParameters::MAX_ARITY];
    const int32_t headArgN = getArgsSpans(headView, headArgs,
                                          ExecutionParameters::MAX_ARITY);
    constantSlots[0] = -1;
    constantSlots[1] = -1;
    int32_t constantCount = 0;
    for (int32_t i = 0; i < headArgN; ++i) {
        const bool isVar = (headArgs[i].len >= 2 && headArgs[i].ptr[0] == 'u' && headArgs[i].ptr[1] == '_');
        if (isVar) continue;
        assert(constantCount < 2
            && "headMatchConstantSlots: the head index yielded a head with more than two constants");
        constantSlots[constantCount++] = i;
    }
    assert(headArgN == inputArgN
        && "headMatchConstantSlots: the head index yielded a head of another arity");
    assert((constantCount == 1 || (constantCount == 2 && headArgN > 2))
        && "headMatchConstantSlots: the head index yielded a head without one or two constants");
    const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(headName);
    assert(cfg != nullptr
        && "headMatchConstantSlots: the head index yielded an operator without a config");
    for (int32_t t = 0; t < constantCount; ++t) {
        const StaticDefSetEntry* ds =
            gl::StaticDefinitionImage::findDefinitionSet(cfg, constantSlots[t] + 1);
        assert(ds != nullptr && equalSpans(ds->pattern, StrSpan("(1)", 3))
            && "headMatchConstantSlots: the head index yielded a constant outside a (1) slot");
        (void)ds;
    }
    (void)cfg;
    for (int32_t i = 0; i < headArgN; ++i) {
        if (i == constantSlots[0] || i == constantSlots[1]) continue;
        assert(equalSpans(headArgs[i], inputArgs[i])
            && "headMatchConstantSlots: the head index yielded a head differing outside its constants");
    }
    return constantCount;
}

//#pragma optimize("", off)

/// @brief Return whether @p chainId has at least one live owner visible at @p goalScope.
///
/// @details
/// For a theorem-store chain (@p fromStore is true), every recorded owner
/// lives at `main` (asserted), and cumulative store-side filtering was already
/// applied by the caller. For a block chain (@p fromStore is false), an owner
/// passes when its scope is not ignored by Phase-3 exclusion
/// (`Memory::phase3IgnoresScope`), has no filtered or wipe-queued ancestor
/// (`intValidityNamesToFilter`, `pendingWipeScopes`), and combines with
/// @p goalScope via `ScopeSyntax::joinFactScopes` yielding `@p goalScope` or a
/// strict ancestor of `@p goalScope` (covering ancestor/self owners, an `_if_`
/// owner seen by a negated contradiction scope or below it, and sibling `_if_`
/// scopes under one negated contradiction scope, `D-1005`).
///
/// @param mb        The owning logical block.
/// @param src       The block holding @p chainId (`mb` or the theorem store block).
/// @param chainId   Chain id in `src.overallHashMemory.originals` (`>= 1`).
/// @param goalScope Minted validity scope id of the goal (`!= 0`).
/// @param fromStore `true` when @p src is the theorem store block.
/// @return `true` iff at least one owner of @p chainId is live and visible at @p goalScope.
/// @invariant Pure read; allocates nothing and mints nothing.
/// @see checkNecessityForEquality, ScopeSyntax::joinFactScopes.
bool IntegrationProcessor::chainOwnerVisibleAtGoalScope(const Memory& mb, const Memory& src,
                                                         int32_t chainId, NameId goalScope,
                                                         bool fromStore) const {
    assert(goalScope != 0 && "chainOwnerVisibleAtGoalScope: goal scope must be minted");
    assert(chainId >= 1 && chainId <= src.overallHashMemory.originals.count()
        && "chainOwnerVisibleAtGoalScope: chain id out of range");
    const int32_t ownerCount = src.overallHashMemory.originals.runLen(chainId);
    if (fromStore) {
        assert(ownerCount > 0 && "chainOwnerVisibleAtGoalScope: store chain has no owners");
        for (int32_t o = 0; o < ownerCount; ++o) {
            const RuleOwner owner = readRuleOwnerAt(src.overallHashMemory.originals, chainId, o);
            const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
            assert(ownerScope == NameMap::MAIN_ID
                && "chainOwnerVisibleAtGoalScope: a store chain owned below main");
            (void)ownerScope;
        }
        return true;
    }
    for (int32_t o = 0; o < ownerCount; ++o) {
        const RuleOwner owner = readRuleOwnerAt(src.overallHashMemory.originals, chainId, o);
        const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
        if (mb.phase3IgnoresScope(ownerScope)) continue;
        bool filteredOrWiped = false;
        for (NameId s = ownerScope; s != 0; s = mb.nameMap.parentOf(s)) {
            if (mb.intValidityNamesToFilter.lookup(s) != 0
                || mb.pendingWipeScopes.lookup(s) != 0) {
                filteredOrWiped = true;
                break;
            }
        }
        if (filteredOrWiped) continue;
        NameId joined = 0;
        if (ScopeSyntax::joinFactScopes(mb.nameMap, goalScope, ownerScope, joined, mb.stepHeadContradictionScope)
            && (joined == goalScope || mb.nameMap.isStrictAncestor(joined, goalScope))) {
            return true;
        }
    }
    return false;
}

/// @brief Prepare the integration of every premise of every rule chain whose
///        head can establish a goal up to one or two `(1)`-typed constants
///        (CNFE), and add the demanded variable copies.
///
/// @details
/// Candidates are the chains of the masked-key family of `OriginalsHeadIndex`
/// whose key equals the goal's key masked at one slot, or at two slots when
/// at least one other slot remains, and whose rule chain has at least one
/// live owner visible at @p validityName
/// (`chainOwnerVisibleAtGoalScope`, `D-1005`); the key
/// carries the sign, so a rule
/// concluding the goal's negation is never a candidate. Each constant is
/// replaced in every premise by the goal's argument at its slot, and every
/// premise whose arguments are then all fixed is prepared for integration. A
/// premise that still holds a bound argument the head does not fix is neither
/// prepared nor counted for a copy verdict: removing the `u_` prefixes would
/// read that variable as the block's same-spelled name
/// (D-534). A premise that reads `!(=[Y,Y])` after
/// the replacement is skipped the same way: it can never hold, so it is
/// neither prepared nor counted for a copy verdict
/// (D-535). A constant demands a variable copy
/// `(=[Y,Y_copy])` of its goal argument Y when the replacement makes Y occur
/// at least twice in a premise where it occurred once (the premise already
/// held Y as a fixed argument), unless Y is already in an equivalence class at
/// the goal's scope; with two constants each gets its own verdict and copy
/// (D-483). The class test reads Y by its block name and the copy is written
/// at the goal's scope (D-536). Once a chain's copies are written, each of
/// its determined OR premises shaped like a registered equality
/// introduction's head requests that introduction's instance, spelled with
/// the copies (`RejectedSourceReplay::requestEqualityIntroductions`,
/// D-815); a copy an earlier visit
/// wrote counts as written; an anchor argument whose
/// anchor slot is not `(1)` is never a copy target (asserted,
/// I-327). In a join batch no copy verdict is
/// taken and nothing is requested: the premise is prepared as it reads,
/// since the join binds two variables to one name
/// (D-863). Only chains with an id of at least
/// @p firstChainId are visited: the goal door passes `1`, the goal rescan
/// passes the first chain its previous rescans left unvisited, since a
/// repeated visit of a (goal, chain) pair changes nothing. The candidate list
/// is snapshotted at entry; chains minted by the preparations are left to the
/// next call.
/// A registered open goal can request the sole remaining bound argument of
/// a positive atomic single premise, when an installed owner is visible at
/// the goal scope. The argument is marked before removing u_ prefixes; every
/// other argument stays fixed. Existing preparation and admission own the
/// resulting demand and its witness replay (D-488).
///
/// @param inputExprStr The goal (span over a caller-stable buffer).
/// @param mb           The owning LB.
/// @param validityName The goal's scope (span over a caller-stable buffer).
/// @param firstChainId The smallest chain id to visit; `>= 1`.
/// @param firstStoreChainId The smallest chain id of the block's theorem
///                     store to visit; `>= 1`. With shared theorem storage the
///                     store's chains the block has received are visited after
///                     the block's own, through the store's head index and
///                     rule interner (D-663).
/// @return Nothing.
/// @invariant Zero heap; visits the block's candidates, then the store's, each
///            in ascending chain-id order.
/// @see OriginalsHeadIndex, maskedHeadKey, prepareIntegration.
void IntegrationProcessor::checkNecessityForEquality(StrSpan inputExprStr, Memory& mb, StrSpan validityName,
                                                   int32_t firstChainId, int32_t firstStoreChainId) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    checkNecessityForEqualityNoDrain(inputExprStr, mb, validityName, firstChainId, firstStoreChainId);
    drainWorkQueue(workQueue);
}

/// @brief Tier-2 inner twin of @ref checkNecessityForEquality sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Scans matching chains in `[firstChainId..]` and theorem-store chains, updating algebra admission via `updateAdmissionMapNoDrain`, preparing determined premises via `prepareIntegrationNoDrain`, and queueing variable-copy equalities via `depositVariableCopyEqualityNoDrain`.
/// @param inputExprStr      Target expression or goal text.
/// @param mb                Owning logic block.
/// @param validityName      Goal's validity scope spelling.
/// @param firstChainId      Smallest chain id to inspect (`>= 1`).
/// @param firstStoreChainId Smallest theorem-store chain id to inspect (`>= 1`).
/// @return Nothing.
/// @invariant Zero heap; never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see checkNecessityForEquality, rescanGoalsAgainstNewChainsNoDrain, StatementMemory::drainWorkQueue.
void IntegrationProcessor::checkNecessityForEqualityNoDrain(StrSpan inputExprStr, Memory& mb, StrSpan validityName,
                                                   int32_t firstChainId, int32_t firstStoreChainId) {
    assert(firstChainId >= 1 && "checkNecessityForEquality: chain ids start at 1");
    assert(firstStoreChainId >= 1 && "checkNecessityForEquality: store chain ids start at 1");

    if (parameters.ban_disintegration) return;
    unaryIntegrationProcessor.transferUnaryIntegrationDemands(mb);

    // Atomic RT attribution: self-time = the whole-registry chain scan
    // (decode + head match); the mint-heavy premise handling below opens
    // its own nested rows.
    RT_SCOPE_HERE("CNFE");

    // Use special function to make all args "u_" (D7). ONE ScratchScope spans the
    // whole function; genericInput's name/args are read throughout — held named, no
    // rewind inside the chain loop (all fresh bytes byte-bump forward, reclaimed at
    // exit; prepareIntegration's own nested scopes rewind only their allocations).
    ScratchArena& sArena = workerStringScratch();
    ScratchScope sc(sArena);
    const ScratchString genericInput = gl::DefinitionExpansion::prefixArgumentsWithUScratch(sArena, StrSpan(inputExprStr));

    // Parse the input expression string (D8).
    const StrSpan inputName = extractExpressionSpan(StrSpan(genericInput));
    StrSpan inputArgs[ExecutionParameters::MAX_ARITY];
    const int32_t inputArgN = getArgsSpans(StrSpan(genericInput), inputArgs,
                                           ExecutionParameters::MAX_ARITY);

    // Head prefilter (exact): an input whose operator has no config or no
    // `(1)` slot cannot match any chain (headMatchPossible), so the walk is
    // skipped before any chain is touched, with the same (empty) effect.
    if (!headMatchPossible(inputName, inputArgN)) return;

    // Candidate chains (D9): the masked family of the derived head index over
    // the originals rule registry (`OriginalsHeadIndex`), probed per argument
    // slot and per pair of argument slots of the input
    // (collectHeadMatchChains), in the ascending id order of the registry, the
    // order the former full walk visited. The loop writes (prepareIntegration
    // per matched premise), so order is observable (I-84). The candidate list
    // is snapshotted before the loop: the loop mints `originals`, and only the
    // chains present at entry are visited. Each chain's rule ids are read
    // zero-copy (IdVecKeyView) into a stack buffer, then copyFrom'd onto
    // sArena (0% heap; the ids extracted BEFORE any originals mint).
    ScratchArena& ocArena = workerGenScratch();
    const ArenaOffset ocMark = ocArena.cursor();
    DirtyState chainIdxDirty = DirtyState::Clean;
    PagedVector<int32_t> chainIdx(&ocArena, &chainIdxDirty);
    int32_t chainN = 0;
    const bool negatedInput = genericInput.size() > 0 && StrSpan(genericInput).ptr[0] == '!';
    {
        RT_SCOPE_HERE("CNFE_HEAD_INDEX");
        ensureOriginalsHeadIndexBuilt(mb);
        chainN = collectHeadMatchChains(StrSpan(genericInput), mb, firstChainId,
            mb.overallHashMemory.originals.count(), ocArena, chainIdx);
    }
    RT_NOTE_ITERATIONS_HERE(chainN);
    // One chain of a rule source: the block itself, or the block's theorem
    // store (D-663), whose chain ids and rule ids are the
    // store's; the preparations still write into the block.
    const NameId goalScope = mb.nameMap.lookup(validityName);
    assert(goalScope != 0 && "checkNecessityForEquality: goal scope must be minted");
    const auto visitChain = [&](const Memory& src, int32_t chainId, bool fromStore) {
        if (fromStore && !mb.theoremStore->cumulativeSide(mb).allowsOwners(
                src.overallHashMemory.originals, chainId)) return;
        if (!chainOwnerVisibleAtGoalScope(mb, src, chainId, goalScope, fromStore)) return;
        // Per-cix scope (mirrors the former chain.clear()): chainSpans + the
        // premise-loop temporaries are freed each iteration; genericInput /
        // inputArgs (below the mark) survive.
        ScratchScope cixScope(sArena);
        // Read the chain key's rule ids ZERO-COPY into a stack buffer BEFORE any
        // mint (prepareIntegration -> addToHashMemory mints `originals`, the SAME
        // set, so a held keyAt span would dangle -- I-3).
        int32_t chainIds[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
        int32_t count;
        {
            const StrSpan kb = src.overallHashMemory.originals.inner().keyAt(chainId);
            const IdVecKeyView kv = viewIdVecKey(kb);
            count = kv.count();
            assert(count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS && "checkNecessityForEquality: chain exceeds MAX_RULE_CHAIN_ELEMENTS");
            for (int32_t i = 0; i < count; ++i) chainIds[i] = kv.idAt(i);
        }
        assert(count > 0
            && "checkNecessityForEquality: the head index yielded an empty chain");

        // Head-first read. The checks below are pure reads (no mint), so the
        // head -- the last element of the implication chain (D10) -- is
        // inspected through a raw decodeView span and the chain is copied onto
        // sArena only after them.
        const StrSpan headView = src.ruleInterner.decodeView(chainIds[count - 1]);
        assert(chainId >= (fromStore ? firstStoreChainId : firstChainId)
            && "checkNecessityForEquality: a chain below the floor reached the walk");
        StrSpan headArgs[ExecutionParameters::MAX_ARITY];
        const int32_t headArgN = getArgsSpans(headView, headArgs,
                                              ExecutionParameters::MAX_ARITY);

        // The index guarantees the verdict: the head equals the input except
        // at its one constant (non-`u_`) argument, or at its two constants
        // beside at least one other argument, each constant at a `(1)`
        // definition slot (headMatchConstantSlots locates them and asserts
        // the rest).
        int32_t constantSlots[2] = { -1, -1 };
        const int32_t constantCount = headMatchConstantSlots(headView, inputName, negatedInput,
            inputArgs, inputArgN, constantSlots);

        // Matched: copy each chain element onto sArena BEFORE the premise loop
        // (which mints ruleInterner via prepareIntegration -> addToHashMemory,
        // so the raw decodeView spans above would dangle -- I-3). Held under
        // cixScope. The head's argument spans are re-derived from the stable
        // copy because the constants feed the replacement pairs used across
        // those mints.
        StrSpan chainSpans[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
        for (int32_t i = 0; i < count; ++i) {
            const StrSpan dv = src.ruleInterner.decodeView(chainIds[i]);
            chainSpans[i] = StrSpan(ScratchString::copyFrom(sArena, dv.ptr, dv.len));
        }
        const StrSpan headStr = chainSpans[count - 1];
        const int32_t headArgNCopy = getArgsSpans(headStr, headArgs,
                                                  ExecutionParameters::MAX_ARITY);
        assert(headArgNCopy == headArgN
               && "checkNecessityForEquality: head copy parses differently");
        (void)headArgNCopy;

        // Each constant is replaced by the input's argument at its slot; that
        // argument is the variable the constant's copy verdict tracks.
        StrReplacement rp[2] = {};
        StrSpan targetVars[2];
        for (int32_t t = 0; t < constantCount; ++t) {
            rp[t] = { headArgs[constantSlots[t]], inputArgs[constantSlots[t]] };
            targetVars[t] = inputArgs[constantSlots[t]];
        }

        bool conditionMet[2] = { false, false };

        // Determined OR premises shaped like an equality introduction's head
        // (D-815): each requests the
        // introduction's instance once the copies below are written. Spans on
        // sArena, held under cixScope.
        const bool introductions = parameters.inference_engine == InferenceEngine::hash
            && DemandBuiltRuleRegistry::instance().hasEqualityIntroductions();
        StrSpan introductionPremises[64];
        int32_t introductionPremiseN = 0;

        // Every premise after the head match, for the necessity wait of a
        // compound premise on the chain's determined atomic premises
        // (D-731).
        ScratchString instantiatedAll[64];
        StrSpan instantiatedSpans[64];
        for (int32_t k = 0; k + 1 < count; ++k) {
            instantiatedAll[k] = replaceKeysScratch(sArena, chainSpans[k], rp, constantCount);
            instantiatedSpans[k] = StrSpan(instantiatedAll[k]);
        }

        // Iterate over premises (all elements except the last one)
        for (int32_t k = 0; k + 1 < count; ++k) {
            const StrSpan premise = chainSpans[k];   // stable copy on sArena (cixScope)

            // Apply replacement (each constant of the head becomes the input's
            // argument at its slot)
            const ScratchString instantiatedPremise =
                replaceKeysScratch(sArena, premise, rp, constantCount);

            // A premise that reads `!(=[Y,Y])` after the replacement can never
            // hold, with or without a copy of Y: it takes no part in the goal's
            // decisions, neither prepared nor counted for a copy verdict
            // (D-535).
            {
                const StrSpan instantiated(instantiatedPremise);
                if (startsWithSpan(instantiated, "!(=[", 4)) {
                    StrSpan pair[2];
                    const int32_t pairN = getArgsSpans(instantiated, pair, 2);
                    assert(pairN == 2 && "checkNecessityForEquality: an equality premise has two arguments");
                    (void)pairN;
                    if (equalSpans(pair[0], pair[1])) continue;
                }
            }

            // A one-premise projection can need a witness absent from its head.
            // Preserve its bound role before stripping fixed u_ arguments, whose
            // unprefixed spelling may equal the bound variable's numeric name.
            StrSpan preparationPremise(instantiatedPremise);
            bool projectionWitness = false;
            const NameId goalId = mb.nameMap.lookup(inputExprStr);
            const StaticLogicalEntity* premiseEntity = definitions.staticImage().compiledEntity(
                extractExpressionUniversalSpan(premise));
            if (count == 2 && premise.ptr[0] == '(' && premiseEntity != nullptr
                && premiseEntity->category == EntityCategory::Atomic && goalId != 0
                && !mb.phase3IgnoresScope(goalScope)
                && mb.intToBeProved.lookup(packStatementKey(goalId, goalScope)) != 0) {
                bool visibleOwner = false;
                const int32_t ownerCount = src.overallHashMemory.originals.runLen(chainId);
                for (int32_t o = 0; o < ownerCount && !visibleOwner; ++o) {
                    const RuleOwner owner = readRuleOwnerAt(src.overallHashMemory.originals, chainId, o);
                    const NameId ownerScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
                    // A store rule's scope is the store's main, the block's main.
                    assert((!fromStore || ownerScope == NameMap::MAIN_ID)
                        && "checkNecessityForEquality: a store chain owned below main");
                    visibleOwner = !mb.phase3IgnoresScope(ownerScope)
                        && (ownerScope == goalScope || mb.nameMap.isStrictAncestor(ownerScope, goalScope));
                }
                StrSpan premiseArgs[ExecutionParameters::MAX_ARITY];
                const int32_t premiseArgN = getArgsSpans(instantiatedPremise, premiseArgs,
                    ExecutionParameters::MAX_ARITY);
                StrSpan freeWitness;
                int32_t freeCount = 0;
                for (int32_t a = 0; a < premiseArgN; ++a) {
                    if (startsWithSpan(premiseArgs[a], "u_", 2)) continue;
                    if (freeCount == 0) {
                        freeWitness = premiseArgs[a];
                        freeCount = 1;
                    } else if (!equalSpans(freeWitness, premiseArgs[a])) {
                        freeCount = 2;
                        break;
                    }
                }
                if (visibleOwner && freeCount == 1) {
                    const StrReplacement markWitness[] = {{freeWitness, StrSpan("marker", 6)}};
                    preparationPremise = StrSpan(replaceKeysScratch(sArena, instantiatedPremise,
                        markWitness, 1));
                    projectionWitness = true;
                }
            }
            // Outside the projection, a premise that still holds a bound
            // argument after the replacement names an object the goal does not
            // determine. Removing the u_ prefixes would read that variable as
            // the block's same-spelled name, so the premise is neither prepared
            // nor counted for a copy verdict (D-534).
            if (!projectionWitness) {
                StrSpan instantiatedArgs[ExecutionParameters::MAX_ARITY];
                const int32_t instantiatedArgN = getArgsSpans(StrSpan(instantiatedPremise),
                    instantiatedArgs, ExecutionParameters::MAX_ARITY);
                if (!allSpansPrefixedWithU(instantiatedArgs, instantiatedArgN)) continue;
            }
            const ScratchString removed =
                gl::DefinitionExpansion::removeUPrefixScratch(sArena, preparationPremise);
            if (introductions && !projectionWitness
                && DemandBuiltRuleRegistry::instance().hasOrTrigger(StrSpan(removed), DemandBuiltTrigger::Goal)) {
                assert(introductionPremiseN < 64
                    && "checkNecessityForEquality: more OR premises than a chain holds");
                introductionPremises[introductionPremiseN++] = StrSpan(removed);
            }
            // argsSet: sorted-unique StrSpan run over `removed` (the prepareIntegration
            // span core's @pre); spans into `removed` (on sArena, held).
            StrSpan removedArgs[ExecutionParameters::MAX_ARITY];
            const int32_t removedArgN = getArgsSpans(StrSpan(removed), removedArgs,
                                                     ExecutionParameters::MAX_ARITY);
            StrSpan argsSet[ExecutionParameters::MAX_ARITY];
            int32_t argsSetN = 0;
            for (int32_t a = 0; a < removedArgN; ++a) {
                if (projectionWitness && equalSpans(removedArgs[a], StrSpan("marker", 6))) continue;
                AdmissionMemory::insertSortedUniqueSpan(argsSet, argsSetN,
                    ExecutionParameters::MAX_ARITY, removedArgs[a],
                    "checkNecessityForEquality: argsSet exceeds arity cap");
            }

            if (projectionWitness) {
                // An atomic premise needs algebra admission, not an instruction
                // assembling that same atom from itself.
                const StrSpan bindingChain[] = {StrSpan(instantiatedPremise)};
                admissionMemory.updateAdmissionMapNoDrain(mb, bindingChain, 1, argsSet, argsSetN,
                    parameters.maxIterationNumberVariable, parameters.standardMaxSecondaryNumber,
                    false, validityName);
                rejectedSourceReplay.revisitRejected2(StrSpan(removed), mb, validityName);
            } else if (!deferNecessityPremise(StrSpan(removed), instantiatedSpans, count - 1, k, mb,
                           StrSpan(validityName), inputExprStr)) {
                RT_SCOPE_HERE("CNFE_PREPARE_INTEGRATION");
                prepareIntegrationNoDrain(StrSpan(removed), argsSet, argsSetN, mb, StrSpan(validityName), inputExprStr);
            }

            // Copy verdict per constant: its target variable occurs at least
            // twice in the instantiated premise but exactly once in the
            // original one (the premise already held it as a fixed argument).
            // The loop does not stop at a met verdict — every determined
            // premise of a matched chain is prepared, and a projection is
            // admitted for its missing witness.
            StrSpan pArgs[ExecutionParameters::MAX_ARITY];
            const int32_t pArgN = getArgsSpans(StrSpan(instantiatedPremise), pArgs,
                                               ExecutionParameters::MAX_ARITY);
            StrSpan origArgs[ExecutionParameters::MAX_ARITY];
            const int32_t origArgN = getArgsSpans(premise, origArgs,
                                                  ExecutionParameters::MAX_ARITY);
            for (int32_t t = 0; t < constantCount; ++t) {
                int countAfter = 0;
                for (int32_t a = 0; a < pArgN; ++a) {
                    if (equalSpans(pArgs[a], targetVars[t])) countAfter++;
                }
                int countBefore = 0;
                for (int32_t a = 0; a < origArgN; ++a) {
                    if (equalSpans(origArgs[a], targetVars[t])) countBefore++;
                }
                if (countAfter >= 2 && countBefore == 1) conditionMet[t] = true;
            }
        }

        // In a join batch a premise that repeats a goal argument is prepared
        // as it reads: the join binds two variables to one name, so no copy
        // and no introduction request spelled with one is written
        // (D-863).
        if (parameters.inference_engine == InferenceEngine::join) return;

        // The copies the equality-introduction requests spell: each copied
        // goal argument with its copy, and each argument whose verdict holds
        // while an equivalence class already holds it and no copy of it is
        // known (D-815).
        StrSpan copiedNames[2];
        StrSpan copyNames[2];
        int32_t copiedN = 0;
        StrSpan uncopiedNames[2];
        int32_t uncopiedN = 0;
        for (int32_t t = 0; t < constantCount; ++t) {
            if (!conditionMet[t]) continue;
            const StrSpan targetVar = targetVars[t];
            // The goal's arguments carry the u_ prefix here; the block knows
            // the copied object by its bare name.
            assert(targetVar.len > 2 && startsWithSpan(targetVar, "u_", 2)
                && "checkNecessityForEquality: a copy target without its u_ prefix");
            const StrSpan copiedName(targetVar.ptr + 2, targetVar.len - 2);
            const ScratchString copyNameBuf = concatScratch(sArena, { copiedName, StrSpan("_copy", 5) });
            const StrSpan copyName(copyNameBuf);
            // A copy target sits at a (1) slot of the goal, so it names a
            // natural number. An anchor argument outside a (1) slot (the set
            // N, the successor, the operations) reaches that slot only through
            // a captured variable (I-327).
            {
                const Memory* top = &mb;
                while (top->parentMemory != nullptr && top->parentMemory->parentMemory != nullptr)
                    top = top->parentMemory;
                const StrSpan topKey = top->exprKeyView();
                if (startsWithSpan(topKey, "(Anchor", 7)) {
                    const StaticCoreConfig* anchorCfg =
                        this->definitions.staticImage().coreConfig(extractExpressionSpan(topKey));
                    assert(anchorCfg != nullptr
                        && "checkNecessityForEquality: an anchor without a config");
                    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t anchorArgN = getArgsSpans(topKey, anchorArgs,
                                                            ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < anchorArgN; ++a) {
                        if (!equalSpans(anchorArgs[a], copiedName)) continue;
                        const StaticDefSetEntry* ds =
                            gl::StaticDefinitionImage::findDefinitionSet(anchorCfg, a + 1);
                        assert(ds != nullptr && equalSpans(ds->pattern, StrSpan("(1)", 3))
                            && "checkNecessityForEquality: a variable copy of an anchor argument outside a (1) slot");
                        (void)ds;
                    }
                }
            }
            // Reuse an equality already visible at the goal's scope before
            // introducing another variable copy.
            const bool hasExistingEquality = disintegrationProcessor.variableHasMultiMemberClass(
                mb, copiedName, validityName, /*assertMultiMember=*/true);

            // If yes, do not add a new copy. A request still spells a copy an
            // earlier visit wrote.
            if (hasExistingEquality) {
                if (introductionPremiseN > 0) {
                    NameId copyEquality = 0;
                    {
                        ScratchScope eqScope(sArena);
                        const ScratchString knownEq = concatScratch(sArena, {
                            StrSpan("(=[", 3), copiedName, StrSpan(",", 1), copyName, StrSpan("])", 2)
                        });
                        copyEquality = mb.nameMap.lookup(StrSpan(knownEq));
                    }
                    if (copyEquality != 0
                        && gl::StatementKnowledge::ancestorKnown(mb, copyEquality, goalScope, true)) {
                        copiedNames[copiedN] = copiedName;
                        copyNames[copiedN++] = copyName;
                    } else {
                        uncopiedNames[uncopiedN++] = copiedName;
                    }
                }
                continue;
            }

            // Do not deposit anchor-constant copies at `main` on shared premise blocks
            // (D-1204).
            if (mb.sharedPremiseBlock && goalScope == NameMap::MAIN_ID
                && isBlockAnchorArgument(mb, copiedName)) {
                if (introductionPremiseN > 0) uncopiedNames[uncopiedN++] = copiedName;
                continue;
            }
            // Deposit "(=[Y,Y_copy])" at the goal's scope (D14, D-536).
            const int lvRun[1] = { mb.level };
            disintegrationProcessor.depositVariableCopyEqualityNoDrain(mb, targetVar, validityName, lvRun, 1);
            copiedNames[copiedN] = copiedName;
            copyNames[copiedN++] = copyName;
        }
        for (int32_t i = 0; i < introductionPremiseN; ++i)
            rejectedSourceReplay.requestEqualityIntroductions(mb, introductionPremises[i], copiedNames,
                copyNames, copiedN, uncopiedNames, uncopiedN, validityName);
    };
    for (int32_t cix = 0; cix < chainN; ++cix) visitChain(mb, chainIdx[cix], false);
    // The store's chains the block has received, after the block's own.
    const Phase3StoreView store = phase3ResolveTheoremStore(mb);
    if (store.storeBlock != nullptr && firstStoreChainId <= store.storeEnd) {
        DirtyState storeIdxDirty = DirtyState::Clean;
        PagedVector<int32_t> storeIdx(&ocArena, &storeIdxDirty);
        const int32_t storeN = collectHeadMatchChains(StrSpan(genericInput), *store.storeBlock,
            firstStoreChainId, store.storeEnd, ocArena, storeIdx);
        for (int32_t k = 0; k < storeN; ++k) visitChain(*store.storeBlock, storeIdx[k], true);
        storeIdx.clear();
    }
    chainIdx.clear();
    ocArena.popTo(ocMark);
}
/// @brief Run CNFE for every open goal over the rule chains no earlier
        ///        rescan visited.
        ///
        /// @details
        /// Every goal has been visited against chains 1..goalScanChainMark,
        /// so each goal is visited from the first chain above the mark; the
        /// mark is raised to the chain count seen at entry when the walk ends.
        /// Without new chains no goal is visited, but the unary-demand
        /// transfer runs once when goals exist. Goals are walked in the sorted
        /// order of their decoded statement and scope (I-87). Called by the
        /// door after it installs implications and by the unary composition
        /// drain after it installs composed rules.
        ///
        /// @param memoryBlock The owning LB.
        /// @return Nothing.
        /// @invariant Zero heap; the chain map never shrinks during the walk
        ///            (I-60).
        /// @see checkNecessityForEquality, HashMemory::goalScanChainMark,
        ///      drainUnaryComposition.
void IntegrationProcessor::rescanGoalsAgainstNewChains(Memory& memoryBlock) {
    LogicalBlockWorkQueue workQueue;
    ActiveWorkQueueGuard workGuard(workQueue);
    rescanGoalsAgainstNewChainsNoDrain(memoryBlock);
    drainWorkQueue(workQueue);
}

/// @brief Tier-2 inner twin of @ref rescanGoalsAgainstNewChains sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Scans goals in `intToBeProved` across new chains via `checkNecessityForEqualityNoDrain` without creating a top-level work queue.
/// @param memoryBlock The owning logic block.
/// @return Nothing.
/// @invariant Zero heap; the chain map never shrinks during the walk (I-60).
/// @see rescanGoalsAgainstNewChains, checkNecessityForEqualityNoDrain, StatementMemory::drainWorkQueue.
void IntegrationProcessor::rescanGoalsAgainstNewChainsNoDrain(Memory& memoryBlock) {
    HashMemory& goalScanHm = memoryBlock.overallHashMemory;
    const bool readsStore = theoremStoreMode() == 1 && memoryBlock.theoremStore != nullptr;
    bool ranFirstCheck = false;
    for (;;) {
        const int32_t firstNewChain = goalScanHm.goalScanChainMark + 1;
        const int32_t chainsAtStart = goalScanHm.originals.count();
        assert(firstNewChain <= chainsAtStart + 1
            && "rescanGoalsAgainstNewChains: goal-rescan floor above the chain count");
        // The theorem store's chains the block has received carry their own
        // floor (D-663).
        const int32_t firstNewStoreChain = memoryBlock.storeGoalScanChainMark + 1;
        const int32_t storeChainsAtStart = readsStore
            ? memoryBlock.theoremStore->chainEndOfSegment(*memoryBlock.theoremStoreStream,
                                                          memoryBlock.theoremStoreCursor)
            : 0;
        assert((!readsStore || firstNewStoreChain <= storeChainsAtStart + 1)
            && "rescanGoalsAgainstNewChains: store goal-rescan floor above the store's chain count");
        if (firstNewChain > chainsAtStart && (!readsStore || firstNewStoreChain > storeChainsAtStart)) {
            if (!ranFirstCheck && memoryBlock.intToBeProved.count() > 0
                && !memoryBlock.overallHashMemory.admissionMapIntegration.empty()) {
                unaryIntegrationProcessor.transferUnaryIntegrationDemands(memoryBlock);
            }
            break;
        }
        ranFirstCheck = true;
        // Advance the floors before visiting open goals so any mid-rescan flush
        // adding a new owner scope to an existing chain <= chainsAtStart sees
        // existingIdCap >= chainId and lowers goalScanChainMark below
        // chainsAtStart without getting clobbered at exit (I-272,
        // D-1005).
        if (goalScanHm.goalScanChainMark < chainsAtStart)
            goalScanHm.goalScanChainMark = chainsAtStart;
        if (readsStore && memoryBlock.storeGoalScanChainMark < storeChainsAtStart)
            memoryBlock.storeGoalScanChainMark = storeChainsAtStart;
        ScratchArena& tbpArena = workerGenScratch();
        ScratchScope tbpScope(tbpArena);
        int32_t tbpN = 0;
        int64_t* tbpKeys = sortToBeProvedKeys(memoryBlock.intToBeProved,
            memoryBlock.nameMap, tbpArena, tbpN);
        ScratchArena& goalStrArena = workerStringScratch();
        for (int32_t i = 0; i < tbpN; ++i) {
            const int64_t k = tbpKeys[i];
            const NameId oid = Codec<StatementKey>::decode(k).orig;
            const NameId vid = Codec<StatementKey>::decode(k).validity;
            ScratchScope goalRowScope(goalStrArena);
            const StrSpan os = memoryBlock.nameMap.decodeView(oid);
            const ScratchString original =
                ScratchString::copyFrom(goalStrArena, os.ptr, os.len);
            const StrSpan vs = memoryBlock.nameMap.decodeView(vid);
            const ScratchString validity =
                ScratchString::copyFrom(goalStrArena, vs.ptr, vs.len);
            checkNecessityForEqualityNoDrain(StrSpan(original), memoryBlock, StrSpan(validity),
                                             firstNewChain, firstNewStoreChain);
        }
        // The chain map never shrinks during a goal rescan (I-60). If a
        // mid-rescan preparation lowered goalScanChainMark below chainsAtStart
        // because an existing non-main chain gained a new owner scope, loop so
        // open goals revisit it immediately.
        assert(goalScanHm.originals.count() >= chainsAtStart
            && "rescanGoalsAgainstNewChains: the chain map shrank during the goal rescan");
        if (memoryBlock.intToBeProved.count() == 0
            || goalScanHm.goalScanChainMark >= chainsAtStart) {
            break;
        }
    }
}

/// @brief File the case demand of, and wake or build the OR cohorts under, a
///        disjunct that is the sole open premise of a rule concluding an
///        active goal or prepared subgoal.
///
/// @details
/// Scans active parked OR keys in `mb.overallHashMemory.rejectedMapOrdis2`
/// against open `intToBeProved` goals and prepared `integrationPrepared` subgoals
/// visible below the parked key's scope (`D-976`). Also scans held gated OR rules
/// (`GatedOrCopyRegistry`, collected through
/// `RejectedSourceReplay::collectSortedHeldGatedRules`) whose `CaseDemand` trigger
/// shapes match a premise of a rule concluding an active open goal, even when
/// `rejectedMapOrdis2` holds no entry for that disjunct
/// (`D-1268`). Unparked free
/// disjunctions from `DemandBuiltRuleRegistry` are never scanned or built here.
/// A parked key that holds only free disjunctions
/// (`DemandBuiltRuleRegistry::isFreeDisjunction`, `D-727`) is matched only against
/// an open goal at the key's own scope; for such a parked key, the filed demand
/// satisfies `CaseProcessor::goalRuleDemandedAt`, so `revisitRejectedOrdis2` wakes
/// the parked free disjunction (`D-1224`).
/// When a visible rule chain concludes a goal `G` and matches one missing parked
/// disjunct or eligible held gated-OR trigger disjunct `D` at premise slot `j`,
/// while its anchor premises match known `main` anchor statements and every
/// remaining premise is already known at `G`'s scope (up to complete equivalence
/// classes via `equivalenceQueries.elementKnownAtOrAbove`), parked entries file
/// `D` as an `admissionMapOrdis2` demand, mark `mutatedThisBurst`, and call
/// `rejectedSourceReplay.revisitRejectedOrdis2`. Unparked held gated-OR trigger
/// entries call `rejectedSourceReplay.buildGatedOrCaseInstancesForHeld` directly
/// and file `admissionMapOrdis2` plus mark `mutatedThisBurst` only when a gated
/// OR instance is actually emitted into internal mail.
/// Phase E executes all unparked held gated-OR builds (`w.pk == 0`) with one lazy
/// `GatedOrKnownIndex` before any parked `revisitRejectedOrdis2` wake (`w.pk != 0`)
/// so `mb.intKnownStatements` stays unmodified across the entire gated-OR sweep.
///
/// @param mb Owning logical block at the Phase-3 local-quiescence seam (`performElemPhase3`, after `phase3IgnoredOrRoots` is cleared).
/// @return Nothing.
/// @invariant Deterministic across candidate/owner order (`I-84`); zero heap; no-op when
///            `ban_disintegration` or `compressor_mode` is set, the block is inactive or
///            discharged, `intToBeProved` is empty, or no eligible parked key / held gated-OR
///            `CaseDemand` trigger exists. Closed, ignored, frozen, and restricted
///            (`ScopeSyntax::atOrBelowRestrictedScope`) scopes are excluded.
/// @see Prover::performElemPhase3, forEachVisibleHeadChainWithOwner, phase3ExtendBareBindingAtScope,
///      RejectedSourceReplay::collectSortedHeldGatedRules, RejectedSourceReplay::buildGatedOrCaseInstancesForHeld.
void IntegrationProcessor::wakeGoalDemandedParkedOrs(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode
        || mb.intToBeProved.empty()) {
        return;
    }
    const auto& rmo2 = mb.overallHashMemory.rejectedMapOrdis2;
    const DemandBuiltRuleRegistry& registry = DemandBuiltRuleRegistry::instance();
    const GatedOrCopyRegistry& gatedRegistry = GatedOrCopyRegistry::instance();

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    struct HeldTriggerShape {
        bool negated;
        int32_t arity;
        StrSpan predName;
    };
    PagedVector<HeldTriggerShape> heldTriggers(&gArena, &dirty);
    int32_t heldGatedN = 0;
    int32_t* heldGatedOrder = RejectedSourceReplay::collectSortedHeldGatedRules(mb, gArena, heldGatedN);
    for (int32_t h = 0; h < heldGatedN; ++h) {
        const DemandBuiltRule& rule = gatedRegistry.ruleAt(heldGatedOrder[h]);
        for (int32_t t = 0; t < rule.triggerCount; ++t) {
            if (rule.triggerKinds[t] != DemandBuiltTrigger::CaseDemand) continue;
            bool neg = false;
            StrSpan pos;
            if (!phase3IsSignedFlatAtom(rule.triggerSpan(t), neg, pos)) continue;
            StrSpan tArgs[ExecutionParameters::MAX_ARITY];
            const int32_t arity = getArgsSpans(pos, tArgs, ExecutionParameters::MAX_ARITY);
            if (arity < ExecutionParameters::kOrdis2DemandMinArity) continue;
            const StrSpan predName = extractExpressionUniversalSpan(pos);
            bool dup = false;
            for (int32_t k = 0; k < heldTriggers.size(); ++k) {
                if (heldTriggers[k].negated == neg && heldTriggers[k].arity == arity
                    && equalSpans(heldTriggers[k].predName, predName)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) heldTriggers.push_back(HeldTriggerShape{ neg, arity, predName });
        }
    }
    if (rmo2.empty() && heldTriggers.empty()) return;

    RT_SCOPE_HERE("PH3_GOAL_ORDIS2_WAKE_BODY");

    const auto negationKnownAtOrAbove = [&](StrSpan expr, NameId scopeId) -> bool {
        ScratchScope negFrame(strArena);
        const StrSpan neg = gl::DefinitionExpansion::negateScratch(strArena, expr);
        return equivalenceQueries.elementKnownAtOrAbove(neg, scopeId, mb);
    };

    struct ParkedOrEntry {
        int64_t pk;
        NameId scopeId;
        bool negated;
        bool onlyFree;
        int32_t arity;
        StrSpan predName;
        StrSpan text;
    };
    struct AnchorEntry {
        int32_t arity;
        StrSpan predName;
        StrSpan text;
    };
    struct GoalEntry {
        NameId scopeId;
        bool negated;
        bool openGoal;
        int32_t arity;
        StrSpan predName;
        StrSpan text;
    };
    struct WakeEntry {
        int64_t pk;
        NameId parkedScopeId;
        PagedCharSlice disjunctSlice;
        PagedCharSlice ownerSlice;
    };

    // Phase A: Collect active parked OR keys from rejectedMapOrdis2. A key that
    // holds only free disjunctions is matched only against an open goal at
    // its own scope (Phase D); the filed demand satisfies goalRuleDemandedAt so
    // revisitRejectedOrdis2 wakes it (D-1224).
    PagedVector<ParkedOrEntry> parked(&gArena, &dirty);
    for (int32_t id = 1; id <= rmo2.count(); ++id) {
        const int64_t pk = rmo2.keyAt(id);
        const StatementKey sk = Codec<StatementKey>::decode(pk);
        if (phase3ScopeClosedOrIgnored(mb, sk.validity)) continue;
        if (mb.overallHashMemory.admissionMapOrdis2.lookup(pk) != 0) continue;

        bool hasNonFreeOr = false;
        const int32_t runN = rmo2.runLen(id);
        for (int32_t r = 0; r < runN && !hasNonFreeOr; ++r) {
            const ArenaOffset peekMark = gArena.cursor();
            int32_t blen = 0;
            const char* bptr = rmo2.peekRecordBytes(id, r, blen, gArena);
            const RejectedOrdisValueBlobView view(bptr, blen);
            const StrSpan orStmt = mb.valueInterner.decodeView(view.orStatementId());
            if (!registry.isFreeDisjunction(orStmt, mb, &definitions)) hasNonFreeOr = true;
            gArena.popTo(peekMark);
        }

        const StrSpan disjunctView = mb.templateInterner.decodeView(sk.orig);
        bool negated = false;
        StrSpan posView;
        if (!phase3IsSignedFlatAtom(disjunctView, negated, posView)) continue;
        const ScratchString disjunctCopy = ScratchString::copyFrom(strArena, disjunctView.ptr, disjunctView.len);
        const StrSpan disjunctSpan(disjunctCopy);
        if (equivalenceQueries.elementKnownAtOrAbove(disjunctSpan, sk.validity, mb)) continue;
        if (negationKnownAtOrAbove(disjunctSpan, sk.validity)) continue;

        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t arity = getArgsSpans(disjunctSpan, args, ExecutionParameters::MAX_ARITY);
        const StrSpan predName = extractExpressionUniversalSpan(disjunctSpan);
        parked.push_back(ParkedOrEntry{ pk, sk.validity, negated, !hasNonFreeOr, arity, predName, disjunctSpan });
    }
    if (parked.empty() && heldTriggers.empty()) return;

    // Phase B: Collect active open goals and active prepared subgoals visible to at least one parked key
    // (open goals are also collected when the block holds held gated OR CaseDemand triggers).
    PagedVector<GoalEntry> rawGoals(&gArena, &dirty);
    const auto addGoal = [&](StrSpan textView, NameId scopeId, bool openGoal) {
        if (phase3ScopeClosedOrIgnored(mb, scopeId)) return;
        if (containsSpan(textView, StrSpan("_subproof_", 10))
            || containsSpan(textView, StrSpan("marker", 6))) {
            return;
        }
        bool negated = false;
        StrSpan posView;
        if (!phase3IsSignedFlatAtom(textView, negated, posView)) return;
        bool visibleToParked = false;
        for (int32_t p = 0; p < parked.size() && !visibleToParked; ++p) {
            if (phase3IsRowVisibleAt(mb, parked[p].scopeId, scopeId)) visibleToParked = true;
        }
        if (!visibleToParked && !(openGoal && !heldTriggers.empty())) return;

        const ScratchString copy = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
        const StrSpan span(copy);
        if (equivalenceQueries.elementKnownAtOrAbove(span, scopeId, mb)) return;

        StrSpan args[ExecutionParameters::MAX_ARITY];
        const int32_t arity = getArgsSpans(span, args, ExecutionParameters::MAX_ARITY);
        rawGoals.push_back(GoalEntry{
            scopeId, negated, openGoal, arity, extractExpressionUniversalSpan(span), span
        });
    };

    for (int32_t i = 1; i <= mb.intToBeProved.count(); ++i) {
        const StatementKey sk = mb.intToBeProved.decodeKey(i);
        addGoal(mb.nameMap.decodeView(sk.orig), sk.validity, true);
    }
    for (int32_t i = 1; i <= mb.integrationPrepared.count(); ++i) {
        const StatementKey sk = Codec<StatementKey>::decode(mb.integrationPrepared.decode(i));
        addGoal(mb.templateInterner.decodeView(sk.orig), sk.validity, false);
    }
    if (rawGoals.empty()) return;

    // Phase C: Collect known positive anchor statements at main once open visible goals exist.
    PagedVector<AnchorEntry> anchors(&gArena, &dirty);
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.isAnchor == 0 || row.validityId != NameMap::MAIN_ID || row.negation != 0) continue;
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
        const StrSpan raw = mb.nameMap.decodeView(row.originalId);
        const ScratchString copy = ScratchString::copyFrom(strArena, raw.ptr, raw.len);
        const StrSpan span(copy);
        if (!phase3IsFlatAtom(span)) continue;
        anchors.push_back(AnchorEntry{ row.arity, extractExpressionUniversalSpan(span), span });
    }

    const int32_t rawGoalN = rawGoals.size();
    int32_t* goalOrder = phase3BuildSortedOrder(gArena, rawGoalN, [&](int32_t a, int32_t b) {
        const GoalEntry& ga = rawGoals[a];
        const GoalEntry& gb = rawGoals[b];
        const int tc = compareSpans(ga.text, gb.text);
        if (tc != 0) return tc < 0;
        const int sc = compareSpans(mb.nameMap.decodeView(ga.scopeId), mb.nameMap.decodeView(gb.scopeId));
        if (sc != 0) return sc < 0;
        // Of one statement at one scope the open goal is kept by the dedup below.
        return ga.openGoal && !gb.openGoal;
    });
    const int32_t uniqueGoalN = phase3CompactSortedUnique(goalOrder, rawGoalN,
        [&](int32_t prev, int32_t cur) {
            return rawGoals[prev].scopeId == rawGoals[cur].scopeId
                && equalSpans(rawGoals[prev].text, rawGoals[cur].text);
        });

    const auto matchesHeldTrigger = [&](bool neg, StrSpan pred, int32_t arity) -> bool {
        for (int32_t k = 0; k < heldTriggers.size(); ++k) {
            if (heldTriggers[k].negated == neg && heldTriggers[k].arity == arity
                && equalSpans(heldTriggers[k].predName, pred)) {
                return true;
            }
        }
        return false;
    };

    // Phase D: Match visible headed rule chains against (goal, parked key or held trigger, anchor rows).
    ensureOriginalsHeadIndexBuilt(mb);
    PagedVector<WakeEntry> wakes(&gArena, &dirty);
    PagedVector<char> ownerChars(&gArena, &dirty);
    PagedVector<int32_t> visibleParked(&gArena, &dirty);

    for (int32_t gi = 0; gi < uniqueGoalN; ++gi) {
        const GoalEntry& g = rawGoals[goalOrder[gi]];
        StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
        const int32_t goalArgN = getArgsSpans(g.text, goalArgs, ExecutionParameters::MAX_ARITY);
        assert(goalArgN == g.arity && "wakeGoalDemandedParkedOrs: goal arity mismatch");
        equivalenceQueries.initializeCanonicalScope(mb, g.scopeId);

        const auto isSameAsGoal = [&](bool neg, StrSpan pred, int32_t arity,
                                      StrSpan text, const StrSpan* args) -> bool {
            if (neg != g.negated || arity != g.arity || !equalSpans(pred, g.predName)) return false;
            if (equalSpans(text, g.text)) return true;
            for (int32_t a = 0; a < g.arity; ++a) {
                if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                        args[a], goalArgs[a], g.scopeId)) {
                    return false;
                }
            }
            return true;
        };

        visibleParked.clear();
        for (int32_t pi = 0; pi < parked.size(); ++pi) {
            const ParkedOrEntry& p = parked[pi];
            if (!phase3IsRowVisibleAt(mb, p.scopeId, g.scopeId)) continue;
            // Under a key of free disjunctions only the rule of an open goal
            // at the key's own scope files its demand: goalRuleDemandedAt reads
            // the open goals on the demand scope's chain, enabling both gated
            // OR rule builds (D-751, D-1124) and waking/opening the parked free
            // disjunction (D-1224).
            if (p.onlyFree && (!g.openGoal || p.scopeId != g.scopeId)) continue;
            if (p.negated == g.negated && p.arity == g.arity && equalSpans(p.predName, g.predName)) {
                StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                const int32_t pArgN = getArgsSpans(p.text, pArgs, ExecutionParameters::MAX_ARITY);
                assert(pArgN == g.arity && "wakeGoalDemandedParkedOrs: parked arity mismatch");
                if (isSameAsGoal(p.negated, p.predName, pArgN, p.text, pArgs)) continue;
            }
            if (equivalenceQueries.elementKnownAtOrAbove(p.text, g.scopeId, mb)) continue;
            if (negationKnownAtOrAbove(p.text, g.scopeId)) continue;
            visibleParked.push_back(pi);
        }
        const bool checkHeld = g.openGoal && !heldTriggers.empty();
        if (visibleParked.empty() && !checkHeld) continue;

        forEachVisibleHeadChainWithOwner(mb, g.predName, g.scopeId, strArena, gArena,
            [&](const StrSpan* elems, int32_t count, StrSpan ownerImplText) {
                const int32_t premiseN = count - 1;
                if (premiseN <= 0) return;
                const StrSpan head = elems[premiseN];
                bool headNeg = false;
                StrSpan headPos;
                if (!phase3IsSignedFlatAtom(head, headNeg, headPos) || headNeg != g.negated) return;

                StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                const int32_t headArgN = getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY);
                if (headArgN != g.arity) return;

                // Cheap prefilter: require at least one non-anchor premise matching a visible parked key or held trigger shape.
                bool anyPremiseShape = false;
                for (int32_t j = 0; j < premiseN && !anyPremiseShape; ++j) {
                    bool premNeg = false;
                    StrSpan premPos;
                    if (AdmissionPolicy::isAnchorSpan(elems[j])
                        || !phase3IsSignedFlatAtom(elems[j], premNeg, premPos)) {
                        continue;
                    }
                    const StrSpan premPred = extractExpressionUniversalSpan(elems[j]);
                    if (checkHeld) {
                        StrSpan premArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t premArgN = getArgsSpans(premPos, premArgs, ExecutionParameters::MAX_ARITY);
                        if (matchesHeldTrigger(premNeg, premPred, premArgN)) {
                            anyPremiseShape = true;
                            break;
                        }
                    }
                    for (int32_t v = 0; v < visibleParked.size(); ++v) {
                        const ParkedOrEntry& p = parked[visibleParked[v]];
                        if (p.negated == premNeg && equalSpans(p.predName, premPred)) {
                            anyPremiseShape = true;
                            break;
                        }
                    }
                }
                if (!anyPremiseShape) return;

                StrReplacement headBind[128];
                int32_t headBindN = 0;
                if (!phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                        headArgs, goalArgs, headArgN, g.scopeId, headBind, headBindN, 128)) {
                    return;
                }

                const auto matchAnchorsAndTail = [&](int32_t skipJ, StrReplacement* candBind,
                                                     int32_t& candBindN, auto&& onValid) {
                    StrSpan ancPreds[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    StrSpan ancPremArgs[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                    int32_t ancArgNs[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    int32_t ancCount = 0;
                    for (int32_t k = 0; k < premiseN; ++k) {
                        if (k == skipJ || !AdmissionPolicy::isAnchorSpan(elems[k])) continue;
                        bool aNeg = false;
                        StrSpan aPos;
                        if (!phase3IsSignedFlatAtom(elems[k], aNeg, aPos)) return;
                        assert(ancCount < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                            && "wakeGoalDemandedParkedOrs: anchor count exceeds cap");
                        ancPreds[ancCount] = extractExpressionUniversalSpan(elems[k]);
                        ancArgNs[ancCount] = getArgsSpans(elems[k], ancPremArgs[ancCount],
                            ExecutionParameters::MAX_ARITY);
                        ++ancCount;
                    }

                    int32_t savedBindNs[kPhase3MaxAnchorDepth]{};
                    int32_t ancCursors[kPhase3MaxAnchorDepth]{};
                    const int32_t anchorPoolN = anchors.size();
                    if (ancCount > 0 && anchorPoolN == 0) return;
                    assert(ancCount <= kPhase3MaxAnchorDepth
                        && "wakeGoalDemandedParkedOrs: anchor count exceeds stack cap");
                    int32_t depth = 0;
                    bool done = false;
                    while (!done) {
                        if (depth == ancCount) {
                            bool tailOk = true;
                            for (int32_t k = 0; k < premiseN && tailOk; ++k) {
                                if (k == skipJ || AdmissionPolicy::isAnchorSpan(elems[k])) continue;
                                bool kNeg = false;
                                StrSpan kPos;
                                if (!phase3IsSignedFlatAtom(elems[k], kNeg, kPos)) { tailOk = false; break; }
                                StrSpan rArgs[ExecutionParameters::MAX_ARITY];
                                const int32_t rArgN = getArgsSpans(kPos, rArgs, ExecutionParameters::MAX_ARITY);
                                StrSpan gArgs[ExecutionParameters::MAX_ARITY];
                                for (int32_t a = 0; a < rArgN; ++a) {
                                    if (!phase3ResolveArgBare(rArgs[a], candBind, candBindN, gArgs[a])) {
                                        tailOk = false;
                                        break;
                                    }
                                }
                                if (!tailOk || !phase3SignedAtomKnownAtOrAbove(
                                        equivalenceQueries, mb, strArena, kNeg,
                                        extractExpressionUniversalSpan(kPos), gArgs, rArgN, g.scopeId)) {
                                    tailOk = false;
                                }
                            }
                            if (tailOk && onValid(candBind, candBindN)) break;
                            --depth;
                            if (depth < 0) break;
                            candBindN = savedBindNs[depth];
                            continue;
                        }
                        bool descended = false;
                        while (ancCursors[depth] < anchorPoolN) {
                            const int32_t ai = ancCursors[depth]++;
                            const AnchorEntry& anc = anchors[ai];
                            if (anc.arity != ancArgNs[depth]
                                || !equalSpans(anc.predName, ancPreds[depth])) {
                                continue;
                            }
                            savedBindNs[depth] = candBindN;
                            StrSpan ancArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t ancArgN = getArgsSpans(anc.text, ancArgs,
                                ExecutionParameters::MAX_ARITY);
                            if (ancArgN != ancArgNs[depth]
                                || !phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                                        ancPremArgs[depth], ancArgs, ancArgNs[depth],
                                        g.scopeId, candBind, candBindN, 128)) {
                                continue;
                            }
                            ++depth;
                            if (depth < ancCount) ancCursors[depth] = 0;
                            descended = true;
                            break;
                        }
                        if (!descended) {
                            --depth;
                            if (depth < 0) {
                                done = true;
                            } else {
                                candBindN = savedBindNs[depth];
                            }
                        }
                    }
                };

                for (int32_t j = 0; j < premiseN; ++j) {
                    bool premNeg = false;
                    StrSpan premPos;
                    if (AdmissionPolicy::isAnchorSpan(elems[j])
                        || !phase3IsSignedFlatAtom(elems[j], premNeg, premPos)) {
                        continue;
                    }
                    const StrSpan premPred = extractExpressionUniversalSpan(elems[j]);
                    StrSpan premArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t premArgN = getArgsSpans(elems[j], premArgs, ExecutionParameters::MAX_ARITY);

                    for (int32_t v = 0; v < visibleParked.size(); ++v) {
                        const ParkedOrEntry& p = parked[visibleParked[v]];
                        if (p.negated != premNeg || p.arity != premArgN
                            || !equalSpans(p.predName, premPred)) {
                            continue;
                        }
                        StrReplacement candBind[128];
                        for (int32_t b = 0; b < headBindN; ++b) candBind[b] = headBind[b];
                        int32_t candBindN = headBindN;

                        StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t pArgN = getArgsSpans(p.text, pArgs, ExecutionParameters::MAX_ARITY);
                        if (pArgN != premArgN
                            || !phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                                    premArgs, pArgs, premArgN, g.scopeId, candBind, candBindN, 128)) {
                            continue;
                        }
                        matchAnchorsAndTail(j, candBind, candBindN,
                            [&](const StrReplacement*, int32_t) -> bool {
                                wakes.push_back(WakeEntry{
                                    p.pk, p.scopeId,
                                    phase3AppendSlice(ownerChars, p.text),
                                    phase3AppendSlice(ownerChars, ownerImplText)
                                });
                                return true;
                            });
                    }

                    if (checkHeld && matchesHeldTrigger(premNeg, premPred, premArgN)) {
                        StrReplacement candBind[128];
                        for (int32_t b = 0; b < headBindN; ++b) candBind[b] = headBind[b];
                        int32_t candBindN = headBindN;
                        matchAnchorsAndTail(j, candBind, candBindN,
                            [&](const StrReplacement* b, int32_t bN) -> bool {
                                ScratchScope trigFrame(strArena);
                                StrSpan jArgs[ExecutionParameters::MAX_ARITY];
                                for (int32_t a = 0; a < premArgN; ++a) {
                                    if (!phase3ResolveArgBare(premArgs[a], b, bN, jArgs[a])) return false;
                                }
                                const ScratchString missing = phase3BuildSignedFlatAtom(
                                    strArena, premNeg, premPred, jArgs, premArgN);
                                const StrSpan missingSpan(missing);
                                if (!admissionPolicy.ordis2KeyEligible(missingSpan)) return false;
                                if (isSameAsGoal(premNeg, premPred, premArgN, missingSpan, jArgs)) return false;
                                int64_t existingPk = 0;
                                if (lookupTemplateKey(mb.templateInterner, mb.nameMap, missingSpan,
                                        mb.nameMap.decodeView(g.scopeId), existingPk)
                                    && mb.overallHashMemory.admissionMapOrdis2.lookup(existingPk) != 0) {
                                    return false;
                                }
                                if (equivalenceQueries.elementKnownAtOrAbove(missingSpan, g.scopeId, mb)) return false;
                                if (negationKnownAtOrAbove(missingSpan, g.scopeId)) return false;
                                wakes.push_back(WakeEntry{
                                    0, g.scopeId,
                                    phase3AppendSlice(ownerChars, missingSpan),
                                    phase3AppendSlice(ownerChars, ownerImplText)
                                });
                                return true;
                            });
                    }
                }
            });
    }

    if (wakes.empty()) return;

    // Phase E: Sort deterministically (I-84), deduplicate per (scope, disjunct) keeping parked entries first,
    // file demand, and wake or build held OR instances.
    const int32_t wakeN = wakes.size();
    int32_t* wakeOrder = phase3BuildSortedOrder(gArena, wakeN, [&](int32_t a, int32_t b) {
        const WakeEntry& wa = wakes[a];
        const WakeEntry& wb = wakes[b];
        if (wa.parkedScopeId != wb.parkedScopeId) {
            const int sc = compareSpans(mb.nameMap.decodeView(wa.parkedScopeId),
                                        mb.nameMap.decodeView(wb.parkedScopeId));
            if (sc != 0) return sc < 0;
        }
        const int dc = phase3CompareSlices(ownerChars, wa.disjunctSlice, wb.disjunctSlice);
        if (dc != 0) return dc < 0;
        if ((wa.pk != 0) != (wb.pk != 0)) return wa.pk != 0;
        return phase3CompareSlices(ownerChars, wa.ownerSlice, wb.ownerSlice) < 0;
    });
    const int32_t uniqueWakeN = phase3CompactSortedUnique(wakeOrder, wakeN,
        [&](int32_t prev, int32_t cur) {
            return wakes[prev].parkedScopeId == wakes[cur].parkedScopeId
                && phase3CompareSlices(ownerChars, wakes[prev].disjunctSlice, wakes[cur].disjunctSlice) == 0;
        });

    // Pass 1 (w.pk == 0): execute all unparked held gated-OR builds while mb.intKnownStatements is
    // strictly unmodified so one lazy GatedOrKnownIndex satisfies buildGatedOrCaseInstancesForHeld's
    // sweep invariant and ancestor-scope parked disjunctions cannot be erased before descendant builds.
    {
        GatedOrKnownIndex gatedKnownIndex(gArena, heldGatedOrder, heldGatedN);
        for (int32_t i = 0; i < uniqueWakeN; ++i) {
            const WakeEntry& w = wakes[wakeOrder[i]];
            if (w.pk != 0) continue;

            ScratchScope wakeFrame(strArena);
            const StrSpan scopeView = mb.nameMap.decodeView(w.parkedScopeId);
            const ScratchString scopeCopy = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
            const ScratchString disjunctCopy = phase3CopySliceToScratch(strArena, ownerChars, w.disjunctSlice);
            const ScratchString ownerCopy = phase3CopySliceToScratch(strArena, ownerChars, w.ownerSlice);
            int64_t livePk = 0;
            if (lookupTemplateKey(mb.templateInterner, mb.nameMap, StrSpan(disjunctCopy), StrSpan(scopeCopy), livePk)
                && mb.overallHashMemory.admissionMapOrdis2.lookup(livePk) != 0) {
                continue;
            }
            const int32_t mailBefore = phase3TotalInternalMailStatements(mb);
            rejectedSourceReplay.buildGatedOrCaseInstancesForHeld(mb, StrSpan(disjunctCopy), StrSpan(scopeCopy),
                heldGatedOrder, heldGatedN, gatedKnownIndex);
            const int32_t mailAfter = phase3TotalInternalMailStatements(mb);
            if (mailAfter != mailBefore) {
                const int32_t sourceImplId = mb.ruleInterner.encode(StrSpan(ownerCopy));
                AdmissionMemory::fileOrdis2DemandKey(mb, StrSpan(disjunctCopy), StrSpan(scopeCopy),
                    sourceImplId, nullptr, 0, gArena);
                mb.mutatedThisBurst = true;
            }
        }
    }

    // Pass 2 (w.pk != 0): wake parked entries after gatedKnownIndex is no longer live.
    for (int32_t i = 0; i < uniqueWakeN; ++i) {
        const WakeEntry& w = wakes[wakeOrder[i]];
        if (w.pk == 0 || mb.overallHashMemory.rejectedMapOrdis2.lookup(w.pk) == 0) continue;

        ScratchScope wakeFrame(strArena);
        const StrSpan scopeView = mb.nameMap.decodeView(w.parkedScopeId);
        const ScratchString scopeCopy = ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
        const ScratchString disjunctCopy = phase3CopySliceToScratch(strArena, ownerChars, w.disjunctSlice);
        const ScratchString ownerCopy = phase3CopySliceToScratch(strArena, ownerChars, w.ownerSlice);
        const int32_t sourceImplId = mb.ruleInterner.encode(StrSpan(ownerCopy));
        mb.mutatedThisBurst = true;
        AdmissionMemory::fileOrdis2DemandKey(mb, StrSpan(disjunctCopy), StrSpan(scopeCopy),
            sourceImplId, nullptr, 0, gArena);
        rejectedSourceReplay.revisitRejectedOrdis2(StrSpan(disjunctCopy), mb, StrSpan(scopeCopy));
    }
}

/// @brief Prepare integration for atomic-bodied existences demanded by a
///        stalling rule whose witnessing atomic facts are already known.
///
/// @details
/// Triggered in `Prover::performElemPhase3` strictly when an active
/// undischarged block would otherwise enter local quiescence. Scans visible
/// headed rules across `overallHashMemory.originals` and allowed
/// `theoremStore` chains for premises qualifying under
/// `AdmissionPolicy::witnessedExistenceSlotQualifies`, matches all companion
/// premises and every conjunct of the existence's `elements` against the
/// fact rows (the positive known flat atoms, each in canonical spelling at
/// its own scope, one row per scope and canonical text) modulo scopes
/// (`ScopeSyntax::joinFactScopes`) and complete equivalence classes
/// (`phase3CanonicalArgument`), spells every candidate canonically at its
/// scope, enforces secondary/iteration bounds on that spelling, sorts
/// candidates deterministically (`I-84`), copies spans before minting
/// (`I-3`), and calls `prepareIntegration` while raising `mb.mutatedThisBurst`
/// only when preparation mutates the block (D-1059).
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; mints
///            only inside Phase D `prepareIntegration`; sorted by
///            `(scope, expression)` (`I-84`).
/// @see `AdmissionPolicy::witnessedExistenceSlotQualifies`,
///      `AdmissionPolicy::isAtomicBodiedExistenceCore`, `Prover::performElemPhase3`.
void IntegrationProcessor::prepareWitnessedAtomicExistences(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode) {
        return;
    }

    RT_SCOPE_HERE("PH3_WITNESSED_EXISTENCES_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    struct QualifyingSlot {
        bool fromStore;
        int32_t chainId;
        int32_t premiseN;
        int32_t exPremIdx;
        int32_t openArgIdx;
    };

    const Phase3StoreView store = phase3ResolveTheoremStore(mb);

    // Phase A: Scan visible headed chains in block + store for qualifying existence premises.
    PagedVector<QualifyingSlot> qualifying(&gArena, &dirty);
    PagedVector<NameId> extraScopes(&gArena, &dirty);
    phase3ForEachVisibleOriginalChain(mb, store, Phase3OwnerFilter::ActiveNonHypo,
        /*filterLocal=*/true,
        [&](const Memory& src, int32_t chainId, bool fromStore, IdVecKeyView kv) {
            const int32_t count = kv.count();
            assert(count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
                && "prepareWitnessedAtomicExistences: original chain exceeds MAX_RULE_CHAIN_ELEMENTS");
            if (count < ExecutionParameters::kWitnessedExistenceMinPremises + 1) return;
            const int32_t premiseN = count - 1;
            StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
            for (int32_t i = 0; i < count; ++i) elems[i] = src.ruleInterner.decodeView(kv.idAt(i));
            const StrSpan head = elems[premiseN];
            bool addedAny = false;
            for (int32_t k = 0; k < premiseN; ++k) {
                int32_t openArgIdx = -1;
                if (admissionPolicy.witnessedExistenceSlotQualifies(elems, premiseN, k, head, openArgIdx)) {
                    qualifying.push_back(QualifyingSlot{ fromStore, chainId, premiseN, k, openArgIdx });
                    addedAny = true;
                }
            }
            if (addedAny && !fromStore) {
                const auto& orig = mb.overallHashMemory.originals;
                const int32_t ownerN = orig.runLen(chainId);
                for (int32_t o = 0; o < ownerN; ++o) {
                    const NameId ownerSc = static_cast<NameId>(
                        static_cast<uint64_t>(readRuleOwnerAt(orig, chainId, o)) & 0xffffffffu);
                    if (ownerSc != 0 && !phase3ScopeClosedOrIgnored(mb, ownerSc)) {
                        extraScopes.push_back(ownerSc);
                    }
                }
            }
        });
    if (qualifying.empty()) return;

    // Collect predicate/arity keys needed by qualifying rule premises and existence bodies (D-1258).
    ColdHashSet<PodKeyStore<int64_t>> wantedPreds(&gArena, &dirty);
    {
        const auto addNeededAtom = [&](StrSpan atom) {
            if (!phase3IsFlatAtom(atom)) return;
            const StrSpan pred = extractExpressionUniversalSpan(atom);
            if (pred.empty()) return;
            const NameId predId = mb.nameMap.lookup(pred);
            if (predId == 0) return;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t arity = getArgsSpans(atom, args, ExecutionParameters::MAX_ARITY);
            if (arity > 0 && arity <= ExecutionParameters::MAX_ARITY) {
                wantedPreds.mint(phase3PackPredKey(static_cast<int32_t>(predId), 0, arity));
            }
        };
        for (int32_t qi = 0; qi < qualifying.size(); ++qi) {
            const QualifyingSlot& q = qualifying[qi];
            const Memory& src = q.fromStore ? *store.storeBlock : mb;
            const IdVecKeyView kv = phase3ChainKeyView(src, q.chainId);
            for (int32_t i = 0; i < q.premiseN; ++i) {
                const StrSpan elem = src.ruleInterner.decodeView(kv.idAt(i));
                if (i == q.exPremIdx) {
                    const StaticLogicalEntity* exEntity =
                        definitions.staticImage().compiledEntity(extractExpressionSpan(elem));
                    assert(exEntity != nullptr && exEntity->category == EntityCategory::Existence
                        && "prepareWitnessedAtomicExistences: qualifying slot must resolve to existence entity");
                    for (int32_t t = 0; t < exEntity->elements.size(); ++t) {
                        addNeededAtom(exEntity->elements[t]);
                    }
                    continue;
                }
                addNeededAtom(elem);
            }
        }
    }
    if (wantedPreds.count() == 0) return;

    // Phase B: Collect active scopes hosting positive flat known rows, equivalence classes, or rule owners.
    PagedVector<NameId> activeScopes(&gArena, &dirty);
    phase3CollectActiveFactScopes(mb, /*includeContraParents=*/true, gArena, activeScopes);
    NameId* extraScopeArr = nullptr;
    if (!extraScopes.empty()) {
        extraScopeArr = allocScratchArray<NameId>(gArena, extraScopes.size());
        for (int32_t i = 0; i < extraScopes.size(); ++i) extraScopeArr[i] = extraScopes[i];
    }
    phase3AppendUniqueActiveScopes(mb, gArena, activeScopes, extraScopeArr, extraScopes.size(),
        /*includeEqClassScopes=*/true);
    if (activeScopes.empty()) return;

    const auto candidateWithinLimits = [&](StrSpan candidate, NameId scope) {
        return admissionPolicy.extractMaxIterationNumber(candidate) <= parameters.maxIterationNumberVariable
            && admissionPolicy.countPatternOccurrences(candidate, mb, scope) <= parameters.maxNumberSecondaryVariables;
    };
    const auto internFn = [&](StrSpan tok) { return static_cast<int32_t>(mb.nameMap.lookup(tok)); };

    struct CandidateEntry {
        NameId scopeId;
        PagedCharSlice expr;
        PagedCharSlice scope;
        int32_t slot;
    };
    PagedVector<CandidateEntry> candidates(&gArena, &dirty);
    PagedVector<char> candChars(&gArena, &dirty);

    // Phase C: Match each qualifying rule and existence body over per-scope Phase3CanonTable.
    for (int32_t si = 0; si < activeScopes.size(); ++si) {
        const NameId scope = activeScopes[si];
        DirtyState scDirty = DirtyState::Clean;
        Phase3CanonTable table(gArena, &scDirty);
        table.build(mb, canonicalizer, scope, gArena, /*includeNeg=*/false,
            /*skipAnchors=*/false, /*excludeContraScopes=*/false, /*maxIter=*/-1,
            &wantedPreds, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/true,
            /*buildPostings=*/true, /*allowContradictionView=*/true);
        if (table.rows.empty()) continue;
        ColdHashSet<BytesKeyStore> seenExQueries(&gArena, &scDirty);

        for (int32_t qi = 0; qi < qualifying.size(); ++qi) {
            const QualifyingSlot& q = qualifying[qi];
            const NameId ownerScope = q.fromStore
                ? NameMap::MAIN_ID
                : phase3ShallowestVisibleLocalOwner(mb, q.chainId, scope, Phase3OwnerFilter::ActiveNonHypo);
            if (ownerScope == 0) continue;
            const Memory& src = q.fromStore ? *store.storeBlock : mb;
            const IdVecKeyView kv = phase3ChainKeyView(src, q.chainId);
            const int32_t premiseN = q.premiseN;
            StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
            for (int32_t i = 0; i < premiseN; ++i) elems[i] = src.ruleInterner.decodeView(kv.idAt(i));

            constexpr int32_t kMaxVars = ExecutionParameters::MAX_KEY_SLOTS;
            StrSpan varNames[kMaxVars];
            int32_t varCount = 0;
            Phase3CompiledAtom otherAtoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            NameId otherFixed[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
            int32_t otherBuckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t otherN = 0;
            bool premsOk = true;
            for (int32_t i = 0; i < premiseN; ++i) {
                if (i == q.exPremIdx) continue;
                if (!phase3IsFlatAtom(elems[i])
                    || !phase3CompileAtom(elems[i], false, varNames, varCount, kMaxVars,
                            internFn, internFn, otherAtoms[otherN])) {
                    premsOk = false;
                    break;
                }
                const int32_t bucket = table.lookupPredBucket(
                    static_cast<NameId>(otherAtoms[otherN].predId), 0, otherAtoms[otherN].arity);
                if (bucket == 0) { premsOk = false; break; }
                phase3CanonicalizeAtomFixed(mb, canonicalizer, scope, otherAtoms[otherN], otherFixed[otherN], gArena);
                otherBuckets[otherN++] = bucket;
            }
            if (!premsOk || otherN < ExecutionParameters::kWitnessedExistenceMinPremises - 1) continue;

            const StrSpan exPrem = elems[q.exPremIdx];
            const StrSpan exCore = extractExpressionSpan(exPrem);
            const StaticLogicalEntity* exEntity = definitions.staticImage().compiledEntity(exCore);
            assert(exEntity != nullptr && exEntity->category == EntityCategory::Existence
                && "prepareWitnessedAtomicExistences: qualifying slot must resolve to existence entity");
            StrSpan formals[ExecutionParameters::MAX_ARITY];
            const int32_t formalN = getArgsSpans(exEntity->signature, formals, ExecutionParameters::MAX_ARITY);
            StrSpan exPremArgs[ExecutionParameters::MAX_ARITY];
            const int32_t exArgN = getArgsSpans(exPrem, exPremArgs, ExecutionParameters::MAX_ARITY);
            assert(formalN == exArgN && exArgN >= 2 && exArgN <= ExecutionParameters::MAX_ARITY
                && "prepareWitnessedAtomicExistences: existence arity mismatch");

            int16_t exFormalRuleVar[ExecutionParameters::MAX_ARITY];
            NameId exFormalFixedRaw[ExecutionParameters::MAX_ARITY]{};
            NameId exFormalFixedCanon[ExecutionParameters::MAX_ARITY]{};
            bool formalsOk = true;
            for (int32_t f = 0; f < formalN; ++f) {
                if (f == q.openArgIdx) { exFormalRuleVar[f] = -1; continue; }
                if (startsWithSpan(exPremArgs[f], "u_", 2)) {
                    const NameId fid = mb.nameMap.lookup(stripUPrefixSpan(exPremArgs[f]));
                    if (fid == 0) { formalsOk = false; break; }
                    exFormalRuleVar[f] = -1;
                    exFormalFixedRaw[f] = fid;
                    exFormalFixedCanon[f] = phase3CanonicalIdAt(mb, canonicalizer, fid, scope, gArena);
                    continue;
                }
                int16_t vi = -1;
                for (int32_t v = 0; v < varCount; ++v) {
                    if (equalSpans(varNames[v], exPremArgs[f])) { vi = static_cast<int16_t>(v); break; }
                }
                if (vi < 0) { formalsOk = false; break; }
                exFormalRuleVar[f] = vi;
            }
            if (!formalsOk) continue;

            const int32_t exPatN = exEntity->elements.size();
            assert(exPatN >= 2 && exPatN <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                && "prepareWitnessedAtomicExistences: existence body element count out of bounds");
            StrSpan exVarNames[ExecutionParameters::MAX_KEY_SLOTS];
            int32_t exVarN = formalN;
            for (int32_t f = 0; f < formalN; ++f) exVarNames[f] = formals[f];

            Phase3CompiledAtom exAtoms[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            NameId exFixedCanon[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS][ExecutionParameters::MAX_ARITY]{};
            int32_t exBuckets[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            bool bodyOk = true;
            for (int32_t t = 0; t < exPatN; ++t) {
                const StrSpan bodyElem = exEntity->elements[t];
                const StrSpan pred = extractExpressionUniversalSpan(bodyElem);
                const NameId predId = mb.nameMap.lookup(pred);
                StrSpan patArgs[ExecutionParameters::MAX_ARITY];
                const int32_t arity = getArgsSpans(bodyElem, patArgs, ExecutionParameters::MAX_ARITY);
                if (predId == 0 || arity <= 0 || arity > ExecutionParameters::MAX_ARITY) {
                    bodyOk = false;
                    break;
                }
                const int32_t bucket = table.lookupPredBucket(predId, 0, arity);
                if (bucket == 0) { bodyOk = false; break; }
                Phase3CompiledAtom& atom = exAtoms[t];
                atom = Phase3CompiledAtom{};
                atom.predId = static_cast<int32_t>(predId);
                atom.arity = arity;
                // Existence body formals are u_-prefixed (e.g. (in[1,u_1])); match them
                // literally against formals[] so phase3CompileAtom never treats them as fixed.
                for (int32_t s = 0; s < arity; ++s) {
                    atom.argVar[s] = phase3InternVar(exVarNames, exVarN, kMaxVars, patArgs[s],
                        "prepareWitnessedAtomicExistences: existence body vars exceed cap");
                }
                exBuckets[t] = bucket;
            }
            if (!bodyOk) continue;

            NameId ruleBound[kMaxVars]{};
            phase3MatchAtomsMRV(table, otherAtoms, otherFixed, otherBuckets, otherN, ruleBound,
                [&](const NameId* matchedRule, const int32_t* matchedOtherRows) -> bool {
                    NameId outerScope = 0;
                    if (!phase3JoinedMatchScope(mb, ownerScope, table, matchedOtherRows, otherN, outerScope)) {
                        return false;
                    }
                    const bool outerReqScope = phase3MatchRequiresScope(mb, canonicalizer, scope, outerScope,
                        [&](NameId candScope) {
                            NameId vb[kMaxVars]{};
                            return phase3RawRowsUnifyAtScope(mb, canonicalizer, table, candScope,
                                otherAtoms, matchedOtherRows, otherN, vb, gArena);
                        });
                    int32_t qKeyBuf[3 + ExecutionParameters::MAX_ARITY];
                    qKeyBuf[0] = qi;
                    qKeyBuf[1] = static_cast<int32_t>(outerScope);
                    qKeyBuf[2] = outerReqScope ? 1 : 0;
                    int32_t qKeyLen = 3;
                    NameId fixedValsAtScope[ExecutionParameters::MAX_ARITY]{};
                    for (int32_t a = 0; a < exArgN; ++a) {
                        if (a == q.openArgIdx) continue;
                        const NameId val = (exFormalRuleVar[a] >= 0)
                            ? matchedRule[exFormalRuleVar[a]] : exFormalFixedCanon[a];
                        assert(val != 0 && "prepareWitnessedAtomicExistences: fixed existence slot must be bound");
                        fixedValsAtScope[a] = val;
                        qKeyBuf[qKeyLen++] = static_cast<int32_t>(val);
                    }
                    const StrSpan qKey(reinterpret_cast<const char*>(qKeyBuf),
                        qKeyLen * static_cast<int32_t>(sizeof(int32_t)));
                    if (seenExQueries.contains(qKey)) return false;
                    seenExQueries.mint(qKey);

                    // Fix non-open formal positions inside exAtoms before matching the existence body.
                    Phase3CompiledAtom patchedEx[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
                    NameId patchedFixed[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS][ExecutionParameters::MAX_ARITY];
                    for (int32_t t = 0; t < exPatN; ++t) {
                        patchedEx[t] = exAtoms[t];
                        for (int32_t s = 0; s < exAtoms[t].arity; ++s) {
                            const int16_t v = exAtoms[t].argVar[s];
                            if (v >= 0 && v < formalN && v != q.openArgIdx) {
                                patchedEx[t].argVar[s] = -1;
                                patchedFixed[t][s] = fixedValsAtScope[v];
                            } else {
                                patchedFixed[t][s] = exFixedCanon[t][s];
                            }
                        }
                    }
                    NameId exBound[kMaxVars]{};
                    phase3MatchAtomsMRV(table, patchedEx, patchedFixed, exBuckets, exPatN, exBound,
                        [&](const NameId* matchedEx, const int32_t* matchedExRows) -> bool {
                            NameId finalBase = 0;
                            if (!phase3JoinedMatchScope(mb, outerScope, table, matchedExRows, exPatN, finalBase)) {
                                return false;
                            }
                            const bool requiresScope = phase3MatchRequiresScope(mb, canonicalizer, scope, finalBase,
                                [&](NameId candScope) {
                                    NameId vbRule[kMaxVars]{};
                                    if (!phase3RawRowsUnifyAtScope(mb, canonicalizer, table, candScope,
                                            otherAtoms, matchedOtherRows, otherN, vbRule, gArena)) {
                                        return false;
                                    }
                                    NameId vbEx[kMaxVars]{};
                                    for (int32_t f = 0; f < formalN; ++f) {
                                        if (f == q.openArgIdx) continue;
                                        const NameId rawVal = (exFormalRuleVar[f] >= 0)
                                            ? vbRule[exFormalRuleVar[f]]
                                            : phase3CanonicalIdAt(mb, canonicalizer, exFormalFixedRaw[f], candScope, gArena);
                                        if (rawVal == 0) return false;
                                        vbEx[f] = rawVal;
                                    }
                                    return phase3RawRowsUnifyAtScope(mb, canonicalizer, table, candScope,
                                        exAtoms, matchedExRows, exPatN, vbEx, gArena);
                                });
                            if (!requiresScope) return false;
                            const NameId finalScope = scope;
                            const NameId openId = matchedEx[q.openArgIdx];
                            assert(openId != 0);
                            canonicalizer.initializeCanonicalScope(mb, finalScope);
                            StrSpan candArgs[ExecutionParameters::MAX_ARITY];
                            for (int32_t a = 0; a < exArgN; ++a) {
                                const NameId rawId = (a == q.openArgIdx) ? openId : fixedValsAtScope[a];
                                candArgs[a] = phase3CanonicalArgument(mb, canonicalizer, canonicalTemplates,
                                    mb.nameMap.decodeView(rawId), finalScope);
                            }
                            ScratchScope candFrame(strArena);
                            const ScratchString candExpr = phase3BuildFlatAtom(strArena, exCore, candArgs, exArgN);
                            const StrSpan candSpan(candExpr);
                            if (candidateWithinLimits(candSpan, finalScope)
                                && !equivalenceQueries.elementKnownAtOrAbove(candSpan, finalScope, mb)) {
                                candidates.push_back(CandidateEntry{
                                    finalScope,
                                    phase3AppendSlice(candChars, candSpan),
                                    phase3AppendSlice(candChars, mb.nameMap.decodeView(finalScope)),
                                    qi
                                });
                            }
                            return false;
                        });
                    return false;
                });
        }
    }
    if (candidates.empty()) return;

    // Phase D: Sort deterministically by (scopeText, exprText), deduplicate, and prepareIntegration.
    const int32_t candN = candidates.size();
    int32_t uniqueCandN = 0;
    int32_t* candOrder = phase3SortDedupByComparator(gArena, candN, uniqueCandN, [&](int32_t a, int32_t b) {
        const int sc = phase3CompareSlices(candChars, candidates[a].scope, candidates[b].scope);
        return sc != 0 ? sc : phase3CompareSlices(candChars, candidates[a].expr, candidates[b].expr);
    });

    for (int32_t i = 0; i < uniqueCandN; ++i) {
        const CandidateEntry& c = candidates[candOrder[i]];
        ScratchScope candPrepFrame(strArena);
        const ScratchString exprStr = phase3CopySliceToScratch(strArena, candChars, c.expr);
        const ScratchString scopeStr = phase3CopySliceToScratch(strArena, candChars, c.scope);
        const StrSpan exprSpan(exprStr);
        const StrSpan scopeSpan(scopeStr);
        if (canonicalTemplates.canonicalTemplatePresentAtOrAbove(
                mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches, exprSpan, scopeSpan)) {
            continue;
        }
        if (equivalenceQueries.elementKnownAtOrAbove(exprSpan, c.scopeId, mb)) continue;

        StrSpan candArgs[ExecutionParameters::MAX_ARITY];
        const int32_t candArgN = getArgsSpans(exprSpan, candArgs, ExecutionParameters::MAX_ARITY);
        StrSpan argsSet[ExecutionParameters::MAX_ARITY];
        int32_t argsSetN = 0;
        for (int32_t a = 0; a < candArgN; ++a) {
            AdmissionMemory::insertSortedUniqueSpan(argsSet, argsSetN,
                ExecutionParameters::MAX_ARITY, candArgs[a],
                "prepareWitnessedAtomicExistences: argsSet exceeds arity cap");
        }
        const int32_t prepBefore = mb.integrationPrepared.count();
        const int32_t admBefore = mb.overallHashMemory.admissionMapIntegration.count();
        const int32_t origBefore = mb.overallHashMemory.originals.count();
        const int32_t stmtBefore = mb.intEncodedStatementsCount();
        const int32_t sameIterBefore = mb.sameIterationInternalMail.statements_.count();
        const int32_t nextIterBefore = mb.nextIterationInternalMail.statements_.count();
        prepareIntegration(exprSpan, argsSet, argsSetN, mb, scopeSpan, StrSpan(),
            /*typedEqualityGoal=*/false, /*twoChangeables=*/false,
            /*splitSets=*/nullptr, /*splitN=*/0, /*originalGoal=*/StrSpan());
        if (mb.integrationPrepared.count() != prepBefore
            || mb.overallHashMemory.admissionMapIntegration.count() != admBefore
            || mb.overallHashMemory.originals.count() != origBefore
            || mb.intEncodedStatementsCount() != stmtBefore
            || mb.sameIterationInternalMail.statements_.count() != sameIterBefore
            || mb.nextIterationInternalMail.statements_.count() != nextIterBefore) {
            mb.mutatedThisBurst = true;
        }
    }
}

/// @brief File goal-corridor algebra demands for open two-input operation slots,
///        functional chains between them, and associative/distributive factoring.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `prepareWitnessedAtomicExistences` and `wakeGoalDemandedParkedOrs`.
/// Scans active goal-owned rules in `mb.overallHashMemory.originals` (recorded in
/// `mb.lbMemory.integrationRuleGoals`, resolved directly or through
/// `JoinRuleStore::copyRuleOwners`) for qualifying two-input operation slots
/// (`AdmissionPolicy::goalOpenOperandOpSlotQualifies`) and ordered functional
/// chains linking one qualifying slot's open output to another's via
/// `AdmissionPolicy::goalFunctionalLinkSlotQualifies`. Executes three clean
/// goal-corridor sub-passes over visible positive flat 4-ary facts (`opRows`):
/// 1. **Decomposed-operand admission (`recursionStatus = true`):** for a
///    slot with goal-fixed operand `c`, proper `op2`-decomposition
///    `d op2 b = c` (`d != c`, `b != c`), and non-degenerate `op`-fact using
///    `comp in {d, b}` alongside non-algebra, non-test `y`, demands
///    `(c, y, marker, op)` with recursion status so derived products remain
///    pure for downstream marker rules.
/// 2. **Goal-rule functional chaining (`recursionStatus = true`):** when a
///    functional chain's seed slot binds a pure value `P` (not `Test`, and if
///    `Algebra`, in `productsOfRecursionIds`), handles both forward links
///    (`P linkOp fixed = Q`, demanding missing `Q` from `P` and `fixed`) and
///    reverse links (`Q linkOp fixed = P`, collecting visible `Q` witnesses
///    without speculative inverse minting).
/// 3. **Goal-output associative and distributive factoring (`recursionStatus = true`):**
///    when `Q` is bound and the target slot `(c, ?, Q, op)` is still
///    unfactored by `c`, demands missing inner associative products `q op y`
///    and distributive inner sums `k op2 x` over proper `op2`-decompositions
///    (`op2 != op`) of `Q`.
/// Joined scopes that cross downward into a guarded positive-product
/// contradiction scope strictly below the rule's owner scope are skipped
/// (preserving `mb.stepHeadContradictionScope` per `D-1023`, `D-1259`).
/// Candidates clear the minted-witness generation cap (`maxIteration + 1 <=
/// maxIterationNumberVariable`) and secondary-variable cap, are sorted
/// deterministically by `(scope, core, d0, d1, op)` (`I-84`), deduplicated and
/// filtered via `isKnownOpAt` strictly before any `fileTwoInputOpDemand`
/// minting (`I-3`), copied onto `strArena`, and filed with `recursionStatus = true`,
/// raising `mb.mutatedThisBurst` only when state mutates (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; mints only inside Phase D `fileTwoInputOpDemand`;
///            sorted deterministically by `(scope, core, d0, d1, op)` (`I-84`).
/// @see `AdmissionPolicy::goalOpenOperandOpSlotQualifies`,
///      `AdmissionPolicy::goalFunctionalLinkSlotQualifies`,
///      `AdmissionMemory::fileTwoInputOpDemand`, `Prover::performElemPhase3`.
void IntegrationProcessor::demandGoalDecomposedOperands(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode
        || mb.lbMemory.integrationRuleGoals.empty()) {
        return;
    }

    RT_SCOPE_HERE("PH3_GOAL_DECOMPOSED_OPERAND_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    struct Arity4SlotSpec {
        StrSpan core;
        StrSpan fixedArg;
        StrSpan op;
        int32_t pos;
        int32_t in0;
        int32_t in1;
        int32_t outIdx;
        int32_t opIdx;
    };
    const auto sameSlotSpec = [](const Arity4SlotSpec& a, const Arity4SlotSpec& b) -> bool {
        return a.pos == b.pos
            && equalSpans(a.core, b.core)
            && equalSpans(a.fixedArg, b.fixedArg)
            && equalSpans(a.op, b.op);
    };
    struct GoalOpSlot {
        NameId ownerScope;
        int32_t goalValueId;
        StrSpan outVar;
        Arity4SlotSpec spec;
    };
    struct LocalOpSlot {
        int32_t k;
        StrSpan outVar;
        Arity4SlotSpec spec;
    };
    struct GoalFunctionalLink {
        NameId ownerScope;
        int32_t goalValueId;
        Arity4SlotSpec seed;
        Arity4SlotSpec link;
        bool linkIsReverse;
        Arity4SlotSpec target;
    };

    // Phase A: Collect active goal-owned open-operand two-input operation slots
    // and ordered functional links between distinct open-operand outputs.
    PagedVector<GoalOpSlot> goalSlots(&gArena, &dirty);
    PagedVector<GoalFunctionalLink> goalLinks(&gArena, &dirty);
    PagedVector<Phase3GoalRuleOwner> liveOwners(&gArena, &dirty);
    const auto& orig = mb.overallHashMemory.originals;
    for (int32_t chainId = 1; chainId <= orig.count(); ++chainId) {
        if (phase3CollectGoalRuleOwners(mb, chainId, liveOwners) == 0) continue;

        const StrSpan kb = orig.inner().keyAt(chainId);
        const IdVecKeyView kv = viewIdVecKey(kb);
        const int32_t count = kv.count();
        assert(count >= 1 && count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
            && "demandGoalDecomposedOperands: original chain exceeds MAX_RULE_CHAIN_ELEMENTS");
        const int32_t premiseN = count - 1;
        if (premiseN <= 0) continue;

        StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
        for (int32_t i = 0; i < count; ++i) elems[i] = mb.ruleInterner.decodeView(kv.idAt(i));

        LocalOpSlot localSlots[64];
        int32_t localSlotN = 0;

        for (int32_t k = 0; k < premiseN; ++k) {
            int32_t fixedInputPos = -1;
            int32_t opIdx = -1;
            if (!admissionPolicy.goalOpenOperandOpSlotQualifies(elems, premiseN, k, fixedInputPos, opIdx)) {
                continue;
            }
            Phase3Arity4Op op{};
            phase3ExtractArity4Op(definitions.staticImage().coreConfig(extractExpressionSpan(elems[k])),
                elems[k], opIdx, op,
                "demandGoalDecomposedOperands: qualifying slot must have arity-4 config");
            const Arity4SlotSpec spec{
                op.core,
                stripUPrefixSpan(op.args[fixedInputPos == 0 ? op.in0 : op.in1]),
                stripUPrefixSpan(op.args[opIdx]),
                fixedInputPos, op.in0, op.in1, op.outIdx, opIdx
            };
            const StrSpan outVar = op.args[op.outIdx];

            assert(localSlotN < 64
                && "demandGoalDecomposedOperands: localSlots cap exceeded");
            localSlots[localSlotN++] = LocalOpSlot{ k, outVar, spec };

            for (int32_t li = 0; li < liveOwners.size(); ++li) {
                const Phase3GoalRuleOwner& lo = liveOwners[li];
                bool dup = false;
                for (int32_t gi = 0; gi < goalSlots.size(); ++gi) {
                    const GoalOpSlot& gs = goalSlots[gi];
                    if (gs.ownerScope == lo.scope
                        && gs.goalValueId == lo.goalId
                        && sameSlotSpec(gs.spec, spec)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) goalSlots.push_back(GoalOpSlot{ lo.scope, lo.goalId, outVar, spec });
            }
        }

        if (localSlotN >= 2) {
            for (int32_t sIdx = 0; sIdx < localSlotN; ++sIdx) {
                const LocalOpSlot& seed = localSlots[sIdx];
                for (int32_t tIdx = 0; tIdx < localSlotN; ++tIdx) {
                    if (sIdx == tIdx) continue;
                    const LocalOpSlot& target = localSlots[tIdx];
                    if (equalSpans(seed.outVar, target.outVar)) continue;

                    for (int32_t kLink = 0; kLink < premiseN; ++kLink) {
                        if (kLink == seed.k || kLink == target.k) continue;
                        int32_t linkVarInputPos = -1;
                        int32_t linkOpIdx = -1;
                        bool linkIsReverse = false;
                        if (!admissionPolicy.goalFunctionalLinkSlotQualifies(
                                elems, premiseN, kLink, seed.outVar, target.outVar,
                                linkVarInputPos, linkOpIdx, linkIsReverse)) {
                            continue;
                        }
                        Phase3Arity4Op linkOp{};
                        phase3ExtractArity4Op(definitions.staticImage().coreConfig(extractExpressionSpan(elems[kLink])),
                            elems[kLink], linkOpIdx, linkOp,
                            "demandGoalDecomposedOperands: functional link slot must have arity-4 config");
                        const Arity4SlotSpec linkSpec{
                            linkOp.core,
                            stripUPrefixSpan(linkOp.args[linkVarInputPos == 0 ? linkOp.in1 : linkOp.in0]),
                            stripUPrefixSpan(linkOp.args[linkOpIdx]),
                            linkVarInputPos, linkOp.in0, linkOp.in1, linkOp.outIdx, linkOpIdx
                        };

                        for (int32_t li = 0; li < liveOwners.size(); ++li) {
                            const Phase3GoalRuleOwner& lo = liveOwners[li];
                            bool dupLink = false;
                            for (int32_t gl = 0; gl < goalLinks.size(); ++gl) {
                                const GoalFunctionalLink& cur = goalLinks[gl];
                                if (cur.ownerScope == lo.scope
                                    && cur.goalValueId == lo.goalId
                                    && cur.linkIsReverse == linkIsReverse
                                    && sameSlotSpec(cur.seed, seed.spec)
                                    && sameSlotSpec(cur.link, linkSpec)
                                    && sameSlotSpec(cur.target, target.spec)) {
                                    dupLink = true;
                                    break;
                                }
                            }
                            if (!dupLink) {
                                goalLinks.push_back(GoalFunctionalLink{
                                    lo.scope, lo.goalId, seed.spec, linkSpec, linkIsReverse, target.spec
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    if (goalSlots.empty() && goalLinks.empty()) return;

    // Phase B: Collect positive known flat 4-ary atoms matching any slot or link core.
    struct OpRow {
        NameId scopeId;
        StrSpan core;
        StrSpan args[4];
    };
    PagedVector<OpRow> opRows(&gArena, &dirty);
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.negation != 0 || row.arity != 4
            || phase3ScopeClosedOrIgnored(mb, row.validityId)) {
            continue;
        }
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
        const StrSpan text = mb.nameMap.decodeView(row.originalId);
        if (!phase3IsFlatAtom(text)) continue;
        const StrSpan core = extractExpressionUniversalSpan(text);
        bool matchesCore = false;
        for (int32_t gi = 0; gi < goalSlots.size() && !matchesCore; ++gi) {
            if (equalSpans(goalSlots[gi].spec.core, core)) matchesCore = true;
        }
        for (int32_t li = 0; li < goalLinks.size() && !matchesCore; ++li) {
            const GoalFunctionalLink& lk = goalLinks[li];
            if (equalSpans(lk.seed.core, core)
                || equalSpans(lk.link.core, core)
                || equalSpans(lk.target.core, core)) {
                matchesCore = true;
            }
        }
        if (!matchesCore) continue;
        OpRow opRow{};
        opRow.scopeId = row.validityId;
        opRow.core = core;
        const int32_t argN = getArgsSpans(text, opRow.args, 4);
        assert(argN == 4 && "demandGoalDecomposedOperands: known op row arity mismatch");
        (void)argN;
        opRows.push_back(opRow);
    }
    if (opRows.empty()) return;

    PagedVector<Phase3TwoInputOpCandidate> candidates(&gArena, &dirty);
    PagedVector<char> candChars(&gArena, &dirty);

    const auto opRowMatches = [&](const OpRow& rk, int32_t in0, int32_t in1, int32_t opIdx,
            StrSpan a0, StrSpan a1, StrSpan op, bool isComm, NameId scope) -> bool {
        return phase3Arity4OpRowMatches(mb, canonicalizer, canonicalTemplates,
            rk.args, in0, in1, opIdx, a0, a1, op, isComm, scope);
    };

    const auto isNonTrivialOpRow = [&](const OpRow& r, const Arity4SlotSpec& spec, NameId scope) -> bool {
        return !phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[spec.outIdx], r.args[spec.in0], scope)
            && !phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[spec.outIdx], r.args[spec.in1], scope);
    };

    const auto isKnownOpAt = [&](StrSpan core, int32_t in0, int32_t in1, int32_t opIdx,
            StrSpan a0, StrSpan a1, StrSpan op, bool isComm, NameId scope) -> bool {
        for (int32_t ik = 0; ik < opRows.size(); ++ik) {
            const OpRow& rk = opRows[ik];
            if (!equalSpans(rk.core, core) || !phase3IsRowVisibleAt(mb, rk.scopeId, scope)) continue;
            if (opRowMatches(rk, in0, in1, opIdx, a0, a1, op, isComm, scope)) return true;
        }
        return false;
    };

    const auto tryAppendSpecDemand = [&](NameId scope, const Arity4SlotSpec& spec,
            StrSpan d0, StrSpan d1, StrSpan op, bool commCanon, bool isComm) {
        phase3QueueTwoInputOpDemand(mb, admissionPolicy, parameters, strArena,
            candChars, candidates, scope, spec.core, spec.in0, spec.in1, spec.outIdx, spec.opIdx,
            d0, d1, op, commCanon, isComm, 1, 0);
    };

    const auto pushUniqueSpan = [](PagedVector<StrSpan>& buf, StrSpan val) {
        for (int32_t i = 0; i < buf.size(); ++i) {
            if (equalSpans(buf[i], val)) return;
        }
        buf.push_back(val);
    };
    const auto isPureGoalValue = [&](StrSpan canonVal) -> bool {
        const WitnessNameKind k = classifyWitnessName(canonVal, false).kind;
        if (k == WitnessNameKind::Test) return false;
        if (k == WitnessNameKind::Algebra) {
            const NameId id = mb.nameMap.lookup(canonVal);
            return id != 0 && mb.overallHashMemory.productsOfRecursionIds.contains(id);
        }
        return true;
    };

    const auto crossesGuardedPositiveContradiction = [&](NameId ownerScope, NameId joinedScope) -> bool {
        return mb.nameMap.isStrictAncestor(ownerScope, joinedScope)
            && ScopeSyntax::hasPositiveContradictionBelow(
                mb.nameMap, joinedScope, ownerScope, mb.stepHeadContradictionScope);
    };

    // Phase C1 (Pass 1): Decomposed-operand demands (recursionStatus = true),
    // pre-filtered per slot into decompRows and opFacts to avoid O(N^3) scans.
    PagedVector<int32_t> decompRows(&gArena, &dirty);
    PagedVector<int32_t> opFacts(&gArena, &dirty);
    for (int32_t gi = 0; gi < goalSlots.size(); ++gi) {
        const GoalOpSlot& slot = goalSlots[gi];
        const Arity4SlotSpec& sp = slot.spec;
        const StrSpan goalText = mb.valueInterner.decodeView(slot.goalValueId);
        const bool goalHasMarker = containsSpan(goalText, StrSpan("marker", 6));

        decompRows.clear();
        opFacts.clear();
        for (int32_t ir = 0; ir < opRows.size(); ++ir) {
            const OpRow& r = opRows[ir];
            if (!equalSpans(r.core, sp.core)) continue;
            NameId sJoin = 0;
            if (!ScopeSyntax::joinFactScopes(mb.nameMap, slot.ownerScope, r.scopeId, sJoin, mb.stepHeadContradictionScope)) continue;
            if (phase3ScopeClosedOrIgnored(mb, sJoin)
                || crossesGuardedPositiveContradiction(slot.ownerScope, sJoin)) continue;

            if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[sp.outIdx], sp.fixedArg, sJoin)
                && !phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[sp.in0], sp.fixedArg, sJoin)
                && !phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[sp.in1], sp.fixedArg, sJoin)) {
                decompRows.push_back(ir);
            }
            if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[sp.opIdx], sp.op, sJoin)
                && isNonTrivialOpRow(r, sp, sJoin)) {
                opFacts.push_back(ir);
            }
        }
        if (decompRows.empty() || opFacts.empty()) continue;

        for (int32_t di = 0; di < decompRows.size(); ++di) {
            const int32_t i1 = decompRows[di];
            const OpRow& r1 = opRows[i1];
            NameId s1 = 0;
            const bool j1 = ScopeSyntax::joinFactScopes(mb.nameMap, slot.ownerScope, r1.scopeId, s1, mb.stepHeadContradictionScope);
            assert(j1 && "demandGoalDecomposedOperands: pre-filtered decomp row must join");
            (void)j1;

            for (int32_t fi = 0; fi < opFacts.size(); ++fi) {
                const int32_t i2 = opFacts[fi];
                if (i1 == i2) continue;
                const OpRow& r2 = opRows[i2];
                NameId targetScope = 0;
                if (!ScopeSyntax::joinFactScopes(mb.nameMap, s1, r2.scopeId, targetScope, mb.stepHeadContradictionScope)) continue;
                if (phase3ScopeClosedOrIgnored(mb, targetScope)
                    || crossesGuardedPositiveContradiction(slot.ownerScope, targetScope)) continue;

                if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r2.args[sp.opIdx], sp.op, targetScope)) continue;
                if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r1.args[sp.outIdx], sp.fixedArg, targetScope)
                    || phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r1.args[sp.in0], sp.fixedArg, targetScope)
                    || phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r1.args[sp.in1], sp.fixedArg, targetScope)) {
                    continue;
                }
                if (!isNonTrivialOpRow(r2, sp, targetScope)) continue;
                if (!goalHasMarker && equivalenceQueries.elementKnownAtOrAbove(goalText, targetScope, mb)) {
                    continue;
                }

                canonicalizer.initializeCanonicalScope(mb, targetScope);
                const StrSpan canonC = canonicalTemplates.canonicalArgumentAtScope(mb, sp.fixedArg, targetScope);
                const StrSpan canonOp = canonicalTemplates.canonicalArgumentAtScope(mb, sp.op, targetScope);
                const bool isComm = admissionMemory.isDeclaredCommutativeOperation(mb, canonOp);

                const StrSpan r1Comps[2] = { r1.args[sp.in0], r1.args[sp.in1] };
                const StrSpan r2Ins[2] = { r2.args[sp.in0], r2.args[sp.in1] };
                for (int32_t cIdx = 0; cIdx < 2; ++cIdx) {
                    const StrSpan comp = r1Comps[cIdx];
                    for (int32_t pos = 0; pos < 2; ++pos) {
                        if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                                r2Ins[pos], comp, targetScope)) continue;
                        const StrSpan yRaw = r2Ins[1 - pos];
                        const StrSpan canonY = canonicalTemplates.canonicalArgumentAtScope(mb, yRaw, targetScope);
                        const WitnessNameKind yKind = classifyWitnessName(canonY, false).kind;
                        if (yKind == WitnessNameKind::Algebra || yKind == WitnessNameKind::Test) continue;

                        const StrSpan d0 = (sp.pos == 0) ? canonC : canonY;
                        const StrSpan d1 = (sp.pos == 0) ? canonY : canonC;

                        tryAppendSpecDemand(targetScope, sp, d0, d1, canonOp,
                            /*commCanon=*/false, isComm);
                    }
                }
            }
        }
    }

    // Phase C2 & C3 (Pass 2 & Pass 3): Functional chaining and goal-output factoring.
    struct SeedKey {
        NameId sSeed;
        StrSpan canonP;
    };
    struct TargetKey {
        NameId sTarget;
        StrSpan canonQ;
    };
    struct FactorPair {
        StrSpan outCanon;
        StrSpan factorCanon;
    };
    PagedVector<SeedKey> seenSeeds(&gArena, &dirty);
    PagedVector<TargetKey> seenTargets(&gArena, &dirty);
    PagedVector<FactorPair> cFactors(&gArena, &dirty);
    PagedVector<StrSpan> qVals(&gArena, &dirty);
    PagedVector<int32_t> decomps(&gArena, &dirty);
    PagedVector<StrSpan> assocTargets(&gArena, &dirty);
    PagedVector<StrSpan> unfactored(&gArena, &dirty);
    PagedVector<StrSpan> wFactors(&gArena, &dirty);
    PagedVector<StrSpan> fA(&gArena, &dirty);
    PagedVector<StrSpan> fB(&gArena, &dirty);

    for (int32_t li = 0; li < goalLinks.size(); ++li) {
        const GoalFunctionalLink& link = goalLinks[li];
        const StrSpan goalText = mb.valueInterner.decodeView(link.goalValueId);
        const bool goalHasMarker = containsSpan(goalText, StrSpan("marker", 6));

        seenSeeds.clear();
        seenTargets.clear();

        for (int32_t iSeed = 0; iSeed < opRows.size(); ++iSeed) {
            const OpRow& rSeed = opRows[iSeed];
            if (!equalSpans(rSeed.core, link.seed.core)) continue;
            NameId sSeed = 0;
            if (!ScopeSyntax::joinFactScopes(mb.nameMap, link.ownerScope, rSeed.scopeId, sSeed, mb.stepHeadContradictionScope)) continue;
            if (phase3ScopeClosedOrIgnored(mb, sSeed)
                || crossesGuardedPositiveContradiction(link.ownerScope, sSeed)) continue;

            canonicalizer.initializeCanonicalScope(mb, sSeed);
            const StrSpan canonSeedC = canonicalTemplates.canonicalArgumentAtScope(mb, link.seed.fixedArg, sSeed);
            const StrSpan canonSeedOp = canonicalTemplates.canonicalArgumentAtScope(mb, link.seed.op, sSeed);
            const bool seedIsComm = admissionMemory.isDeclaredCommutativeOperation(mb, canonSeedOp);
            if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                    rSeed.args[link.seed.opIdx], canonSeedOp, sSeed)) continue;

            const StrSpan pVal = rSeed.args[link.seed.outIdx];
            const StrSpan canonP = canonicalTemplates.canonicalArgumentAtScope(mb, pVal, sSeed);
            if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, canonP, canonSeedC, sSeed)) continue;
            if (!isPureGoalValue(canonP)) continue;

            const StrSpan seedIn0 = rSeed.args[link.seed.in0];
            const StrSpan seedIn1 = rSeed.args[link.seed.in1];
            bool matchedSeed = false;
            StrSpan openSeedVal;
            if ((seedIsComm || link.seed.pos == 0)
                && phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, seedIn0, canonSeedC, sSeed)) {
                matchedSeed = true;
                openSeedVal = seedIn1;
            } else if ((seedIsComm || link.seed.pos == 1)
                && phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, seedIn1, canonSeedC, sSeed)) {
                matchedSeed = true;
                openSeedVal = seedIn0;
            }
            if (!matchedSeed) continue;

            const StrSpan canonOpenSeed = canonicalTemplates.canonicalArgumentAtScope(mb, openSeedVal, sSeed);
            if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, canonP, canonOpenSeed, sSeed)) continue;
            if (classifyWitnessName(canonOpenSeed, false).kind == WitnessNameKind::Test) continue;
            if (!goalHasMarker && equivalenceQueries.elementKnownAtOrAbove(goalText, sSeed, mb)) continue;

            bool dupSeed = false;
            for (int32_t si = 0; si < seenSeeds.size(); ++si) {
                if (seenSeeds[si].sSeed == sSeed && equalSpans(seenSeeds[si].canonP, canonP)) {
                    dupSeed = true;
                    break;
                }
            }
            if (dupSeed) continue;
            seenSeeds.push_back(SeedKey{ sSeed, canonP });

            const StrSpan canonLinkFixed = canonicalTemplates.canonicalArgumentAtScope(mb, link.link.fixedArg, sSeed);
            const StrSpan canonLinkOp = canonicalTemplates.canonicalArgumentAtScope(mb, link.link.op, sSeed);
            const bool linkIsComm = admissionMemory.isDeclaredCommutativeOperation(mb, canonLinkOp);

            qVals.clear();
            const auto pushUniqueQ = [&](StrSpan qRaw) {
                const StrSpan qCanon = canonicalTemplates.canonicalArgumentAtScope(mb, qRaw, sSeed);
                if (classifyWitnessName(qCanon, false).kind == WitnessNameKind::Test) return;
                pushUniqueSpan(qVals, qCanon);
            };
            if (!link.linkIsReverse) {
                const StrSpan linkD0 = (link.link.pos == 0) ? canonP : canonLinkFixed;
                const StrSpan linkD1 = (link.link.pos == 0) ? canonLinkFixed : canonP;
                for (int32_t iLink = 0; iLink < opRows.size(); ++iLink) {
                    const OpRow& rLink = opRows[iLink];
                    if (!equalSpans(rLink.core, link.link.core)
                        || !phase3IsRowVisibleAt(mb, rLink.scopeId, sSeed)) continue;
                    if (!opRowMatches(rLink, link.link.in0, link.link.in1, link.link.opIdx,
                            linkD0, linkD1, canonLinkOp, linkIsComm, sSeed)) {
                        continue;
                    }
                    pushUniqueQ(rLink.args[link.link.outIdx]);
                }
                if (qVals.empty()) {
                    tryAppendSpecDemand(sSeed, link.link, linkD0, linkD1, canonLinkOp,
                        /*commCanon=*/false, linkIsComm);
                    continue;
                }
            } else {
                for (int32_t iLink = 0; iLink < opRows.size(); ++iLink) {
                    const OpRow& rLink = opRows[iLink];
                    if (!equalSpans(rLink.core, link.link.core)
                        || !phase3IsRowVisibleAt(mb, rLink.scopeId, sSeed)) continue;
                    if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                            rLink.args[link.link.opIdx], canonLinkOp, sSeed)) continue;
                    if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                            rLink.args[link.link.outIdx], canonP, sSeed)) continue;
                    const StrSpan linkIns[2] = { rLink.args[link.link.in0], rLink.args[link.link.in1] };
                    for (int32_t side = 0; side < 2; ++side) {
                        if (!linkIsComm && side != link.link.pos) continue;
                        if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                                linkIns[1 - side], canonLinkFixed, sSeed)) continue;
                        pushUniqueQ(linkIns[side]);
                    }
                }
                if (qVals.empty()) continue;
            }

            // Pass 3: Q is known via visible rLink; factor target slot (targetC, ?, Q, targetOp).
            for (int32_t qi = 0; qi < qVals.size(); ++qi) {
                const NameId sTarget = sSeed;
                const StrSpan canonQ = qVals[qi];
                bool dupTarget = false;
                for (int32_t ti = 0; ti < seenTargets.size(); ++ti) {
                    if (seenTargets[ti].sTarget == sTarget && equalSpans(seenTargets[ti].canonQ, canonQ)) {
                        dupTarget = true;
                        break;
                    }
                }
                if (dupTarget) continue;
                seenTargets.push_back(TargetKey{ sTarget, canonQ });

                const Arity4SlotSpec& tgt = link.target;
                const StrSpan canonC = canonicalTemplates.canonicalArgumentAtScope(mb, tgt.fixedArg, sTarget);
                const StrSpan canonOp = canonicalTemplates.canonicalArgumentAtScope(mb, tgt.op, sTarget);
                const bool isCommOp = admissionMemory.isDeclaredCommutativeOperation(mb, canonOp);

                cFactors.clear();
                bool qAlreadyFactored = false;
                decomps.clear();
                assocTargets.clear();
                const auto pushAssoc = [&](StrSpan t) {
                    pushUniqueSpan(assocTargets,
                        canonicalTemplates.canonicalArgumentAtScope(mb, t, sTarget));
                };
                pushAssoc(canonQ);

                for (int32_t ir = 0; ir < opRows.size(); ++ir) {
                    const OpRow& r = opRows[ir];
                    if (!equalSpans(r.core, tgt.core)
                        || !phase3IsRowVisibleAt(mb, r.scopeId, sTarget)) continue;
                    if (!isNonTrivialOpRow(r, tgt, sTarget)) continue;
                    if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[tgt.opIdx], canonOp, sTarget)) {
                        const StrSpan ins[2] = { r.args[tgt.in0], r.args[tgt.in1] };
                        StrSpan outC;
                        bool haveOutC = false;
                        for (int32_t side = 0; side < 2; ++side) {
                            if (!isCommOp && side != tgt.pos) continue;
                            if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, ins[side], canonC, sTarget)) continue;
                            const StrSpan other = canonicalTemplates.canonicalArgumentAtScope(
                                mb, ins[1 - side], sTarget);
                            if (classifyWitnessName(other, false).kind == WitnessNameKind::Test) continue;
                            if (!haveOutC) {
                                outC = canonicalTemplates.canonicalArgumentAtScope(
                                    mb, r.args[tgt.outIdx], sTarget);
                                haveOutC = true;
                                if (equalSpans(outC, canonQ)) {
                                    qAlreadyFactored = true;
                                    break;
                                }
                            }
                            bool dupFactor = false;
                            for (int32_t fi = 0; fi < cFactors.size(); ++fi) {
                                if (equalSpans(cFactors[fi].outCanon, outC)
                                    && equalSpans(cFactors[fi].factorCanon, other)) {
                                    dupFactor = true;
                                    break;
                                }
                            }
                            if (!dupFactor) cFactors.push_back(FactorPair{ outC, other });
                        }
                        if (qAlreadyFactored) break;
                    } else {
                        if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, r.args[tgt.outIdx], canonQ, sTarget)) {
                            decomps.push_back(ir);
                            pushAssoc(r.args[tgt.in0]);
                            pushAssoc(r.args[tgt.in1]);
                        }
                    }
                }
                if (qAlreadyFactored) continue;

                const auto hasCachedFactor = [&](StrSpan canonT) -> bool {
                    for (int32_t fi = 0; fi < cFactors.size(); ++fi) {
                        if (equalSpans(cFactors[fi].outCanon, canonT)) return true;
                    }
                    return false;
                };
                const auto collectFactorsCached = [&](StrSpan canonT, PagedVector<StrSpan>& outBuf) {
                    outBuf.clear();
                    for (int32_t fi = 0; fi < cFactors.size(); ++fi) {
                        if (equalSpans(cFactors[fi].outCanon, canonT)) {
                            outBuf.push_back(cFactors[fi].factorCanon);
                        }
                    }
                };

                // Pass 3a (Associative factoring): for unfactored T in {Q} U comp(Q),
                // if T = w op y and w = c op q (or commuted), demand q op y.
                unfactored.clear();
                for (int32_t ai = 0; ai < assocTargets.size(); ++ai) {
                    if (!hasCachedFactor(assocTargets[ai])) {
                        unfactored.push_back(assocTargets[ai]);
                    }
                }
                if (!unfactored.empty() && !cFactors.empty()) {
                    for (int32_t ir = 0; ir < opRows.size(); ++ir) {
                        const OpRow& rp = opRows[ir];
                        if (!equalSpans(rp.core, tgt.core)
                            || !phase3IsRowVisibleAt(mb, rp.scopeId, sTarget)) continue;
                        if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                                rp.args[tgt.opIdx], canonOp, sTarget)) continue;
                        if (!isNonTrivialOpRow(rp, tgt, sTarget)) continue;
                        const StrSpan rpOut = canonicalTemplates.canonicalArgumentAtScope(
                            mb, rp.args[tgt.outIdx], sTarget);
                        bool isUnfactoredTarget = false;
                        for (int32_t ui = 0; ui < unfactored.size(); ++ui) {
                            if (equalSpans(unfactored[ui], rpOut)) {
                                isUnfactoredTarget = true;
                                break;
                            }
                        }
                        if (!isUnfactoredTarget) continue;

                        const StrSpan rpIns[2] = { rp.args[tgt.in0], rp.args[tgt.in1] };
                        for (int32_t side = 0; side < 2; ++side) {
                            if (!isCommOp && side != tgt.pos) continue;
                            const StrSpan canonY = canonicalTemplates.canonicalArgumentAtScope(
                                mb, rpIns[1 - side], sTarget);
                            if (classifyWitnessName(canonY, false).kind == WitnessNameKind::Test) continue;
                            const StrSpan canonW = canonicalTemplates.canonicalArgumentAtScope(
                                mb, rpIns[side], sTarget);
                            collectFactorsCached(canonW, wFactors);
                            for (int32_t fi = 0; fi < wFactors.size(); ++fi) {
                                const StrSpan qFac = wFactors[fi];
                                const StrSpan a0 = (side == 0) ? qFac : canonY;
                                const StrSpan a1 = (side == 0) ? canonY : qFac;
                                tryAppendSpecDemand(sTarget, tgt, a0, a1, canonOp,
                                    /*commCanon=*/true, isCommOp);
                            }
                        }
                    }
                }

                // Pass 3b (Distributive factoring): for A op2 B = Q with A = c op k and B = c op x,
                // demand k op2 x.
                for (int32_t di = 0; di < decomps.size(); ++di) {
                    const OpRow& rd = opRows[decomps[di]];
                    const StrSpan canonOp2 = canonicalTemplates.canonicalArgumentAtScope(
                        mb, rd.args[tgt.opIdx], sTarget);
                    const bool isCommOp2 = admissionMemory.isDeclaredCommutativeOperation(mb, canonOp2);
                    const StrSpan canonIn0 = canonicalTemplates.canonicalArgumentAtScope(
                        mb, rd.args[tgt.in0], sTarget);
                    const StrSpan canonIn1 = canonicalTemplates.canonicalArgumentAtScope(
                        mb, rd.args[tgt.in1], sTarget);
                    collectFactorsCached(canonIn0, fA);
                    if (fA.empty()) continue;
                    collectFactorsCached(canonIn1, fB);
                    if (fB.empty()) continue;
                    for (int32_t ia = 0; ia < fA.size(); ++ia) {
                        for (int32_t ib = 0; ib < fB.size(); ++ib) {
                            tryAppendSpecDemand(sTarget, tgt, fA[ia], fB[ib], canonOp2,
                                /*commCanon=*/true, isCommOp2);
                        }
                    }
                }
            }
        }
    }
    if (candidates.empty()) return;

    // Phase D: Sort deterministically, deduplicate, filter strictly before minting (I-3), and file.
    phase3FlushTwoInputOpCandidates(mb, admissionMemory, gArena, strArena, candChars, candidates,
        /*skipCommTwins=*/false, /*recursionStatus=*/true,
        [&](const Phase3TwoInputOpCandidate& rep) {
            ScratchScope chkFrame(strArena);
            const ScratchString coreStr = phase3CopySliceToScratch(strArena, candChars, rep.core);
            const ScratchString d0Str = phase3CopySliceToScratch(strArena, candChars, rep.d0);
            const ScratchString d1Str = phase3CopySliceToScratch(strArena, candChars, rep.d1);
            const ScratchString opStr = phase3CopySliceToScratch(strArena, candChars, rep.op);
            return !isKnownOpAt(StrSpan(coreStr), rep.in0, rep.in1, rep.opIdx,
                StrSpan(d0Str), StrSpan(d1Str), StrSpan(opStr), rep.isComm, rep.scopeId);
        });
}

/// @brief File goal-reverse algebra demands for two-open-variable bridge operators
///        of active open goals at local quiescence.
///
/// @details
/// Scans active open positive ground compound goals in `mb.intToBeProved`,
/// snapshots visible positive flat known facts and `main` anchors (`I-3`),
/// matches visible theorem/rule chains whose head concludes a goal (plus anchor
/// premises), and locates qualifying bridge operator premises via
/// `AdmissionPolicy::goalBridgeOperatorSlotQualifies`. Prefilters visible
/// goal-concluding chains containing an arity-4 bridge operator premise into
/// `wantedPreds` before building per-scope `Phase3CanonTable` views (`D-1258`).
/// Forward output-slot demands (`demandSlot == outIdx`) are permitted only for
/// block-local anchor-free rules (such as an induction hypothesis) or rules
/// matching the single-predicate closure-law bridge shape
/// (`AdmissionPolicy::goalBridgeIsClosureLaw`, `D-1259`). Input-slot demands
/// (`in0` or `in1`) run only when `mb.overallHashMemory.rejectedMap` is
/// non-empty and unconditionally require a matching parked existence at the
/// joined scope or a strict ancestor (direct or `in0`/`in1`-commuted under a
/// declared commutative operation). Joined scopes that cross downward into a
/// guarded positive-product contradiction scope strictly below the goal scope
/// are skipped (preserving `mb.stepHeadContradictionScope` per `D-1023`).
/// For each eligible direction where the opposite premise group (plus fixed
/// premises) binds a non-`Test` canonical witness `val` and the fixed triple is
/// not yet known at the matched scope, enforces the generation and
/// secondary-variable budgets, sorts deterministically (`I-84`), deduplicates,
/// and files each demand via `AdmissionMemory::fileTwoInputOpSlotDemand`
/// (`recursionStatus = false`), raising `mb.mutatedThisBurst` only when state
/// mutates (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; copies all spans onto scratch before interning (`I-3`);
///            sorted deterministically by `(scope, core, markedSlot, args[0..3])` (`I-84`).
/// @see `AdmissionPolicy::goalBridgeOperatorSlotQualifies`,
///      `AdmissionPolicy::goalBridgeIsClosureLaw`,
///      `AdmissionMemory::fileTwoInputOpSlotDemand`, `Prover::performElemPhase3`.
void IntegrationProcessor::demandGoalBridgeOperands(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode
        || mb.intToBeProved.empty()) {
        return;
    }

    RT_SCOPE_HERE("PH3_GOAL_BRIDGE_OPERAND_BODY");
    ensureOriginalsHeadIndexBuilt(mb);

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    // Phase A: Collect active open positive ground compound goals from intToBeProved.
    PagedVector<char> textBuf(&gArena, &dirty);
    PagedVector<Phase3OpenGoal> rawGoals(&gArena, &dirty);
    int32_t* goalOrder = nullptr;
    int32_t uniqueGoalN = 0;
    phase3CollectOpenCompoundGoals(mb, admissionPolicy, equivalenceQueries,
        gArena, strArena, textBuf, /*includePrimedContra=*/false,
        /*excludeContraScopes=*/false, Phase3GoalSortMode::GoalScope,
        rawGoals, goalOrder, uniqueGoalN);
    if (uniqueGoalN == 0) return;

    const Phase3StoreView store = phase3ResolveTheoremStore(mb);

    // Phase A.5: Prefilter visible goal-concluding chains containing an arity-4
    // bridge operator premise and collect their needed positive premise keys (D-1258).
    ColdHashSet<PodKeyStore<int64_t>> wantedPreds(&gArena, &dirty);
    bool anyBridgeChain = false;
    {
        const auto& ownHeadIndex = mb.overallHashMemory.originalsHeadIndex;
        assert(ownHeadIndex.built() && "demandGoalBridgeOperands: block head index must be built");
        const auto tryAcceptBridgeChain = [&](const Memory& src, bool fromStore, int32_t chainId,
                const Phase3OpenGoal& g) {
            if (fromStore) {
                if (!phase3StoreChainAllowed(mb, store, chainId)) return;
            } else if (!phase3LocalChainVisible(mb, chainId, g.scopeId, Phase3OwnerFilter::NotPhase3Ignored)) {
                return;
            }
            const IdVecKeyView kv = phase3ChainKeyView(src, chainId);
            const int32_t count = kv.count();
            if (count < 2) return;
            assert(count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
                && "demandGoalBridgeOperands: chain exceeds MAX_RULE_CHAIN_ELEMENTS");
            const int32_t premiseN = count - 1;
            const StrSpan head = src.ruleInterner.decodeView(kv.idAt(premiseN));
            if (!phase3IsFlatAtom(head) || head.ptr[0] != '(') return;
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            if (getArgsSpans(head, headArgs, ExecutionParameters::MAX_ARITY) != g.arity) return;
            bool hasBridgeOp = false;
            for (int32_t k = 0; k < premiseN && !hasBridgeOp; ++k) {
                const StrSpan prem = src.ruleInterner.decodeView(kv.idAt(k));
                if (AdmissionPolicy::isAnchorSpan(prem) || !phase3IsFlatAtom(prem)) continue;
                const StaticCoreConfig* opCfg = definitions.staticImage().coreConfig(extractExpressionSpan(prem));
                if (opCfg != nullptr && opCfg->arity == 4) hasBridgeOp = true;
            }
            if (!hasBridgeOp) return;
            anyBridgeChain = true;
            for (int32_t k = 0; k < premiseN; ++k) {
                const StrSpan prem = src.ruleInterner.decodeView(kv.idAt(k));
                if (AdmissionPolicy::isAnchorSpan(prem) || !phase3IsFlatAtom(prem)) continue;
                const StrSpan pCore = extractExpressionUniversalSpan(prem);
                if (pCore.empty()) continue;
                const NameId pNameId = mb.nameMap.lookup(pCore);
                if (pNameId == 0) continue;
                StrSpan pArgs[ExecutionParameters::MAX_ARITY];
                const int32_t pArity = getArgsSpans(prem, pArgs, ExecutionParameters::MAX_ARITY);
                if (pArity > 0 && pArity <= ExecutionParameters::MAX_ARITY) {
                    wantedPreds.mint(phase3PackPredKey(static_cast<int32_t>(pNameId), 0, pArity));
                }
            }
        };
        for (int32_t gi = 0; gi < uniqueGoalN; ++gi) {
            const Phase3OpenGoal& g = rawGoals[goalOrder[gi]];
            ScratchScope gf(strArena);
            const ScratchString gCoreStr = phase3CopySliceToScratch(strArena, textBuf, g.predSlice);
            ownHeadIndex.chainsWithHead(StrSpan(gCoreStr), [&](int32_t id) {
                tryAcceptBridgeChain(mb, /*fromStore=*/false, id, g);
            });
            if (store.storeBlock != nullptr && store.storeEnd > 0) {
                const OriginalsHeadIndex& storeIndex = store.storeBlock->overallHashMemory.originalsHeadIndex;
                assert(storeIndex.built() && "demandGoalBridgeOperands: store head index must be built");
                storeIndex.chainsWithHead(StrSpan(gCoreStr), [&](int32_t id) {
                    if (id <= store.storeEnd) tryAcceptBridgeChain(*store.storeBlock, /*fromStore=*/true, id, g);
                });
            }
        }
    }
    if (!anyBridgeChain || wantedPreds.count() == 0) return;

    // Phase B: Collect main anchors and active scopes (including equivalence-class and open-goal scopes).
    PagedVector<Phase3MainAnchorIds> mainAnchors(&gArena, &dirty);
    phase3CollectMainAnchorIds(mb, mainAnchors);
    PagedVector<NameId> activeScopes(&gArena, &dirty);
    phase3CollectActiveFactScopes(mb, /*includeContraParents=*/true, gArena, activeScopes);
    NameId* goalScopeArr = allocScratchArray<NameId>(gArena, uniqueGoalN);
    for (int32_t gi = 0; gi < uniqueGoalN; ++gi) goalScopeArr[gi] = rawGoals[goalOrder[gi]].scopeId;
    phase3AppendUniqueActiveScopes(mb, gArena, activeScopes, goalScopeArr, uniqueGoalN,
        /*includeEqClassScopes=*/true);
    if (activeScopes.empty()) return;

    const auto crossesGuardedPositiveContradiction = [&](NameId ownerScope, NameId joinedScope) -> bool {
        return mb.nameMap.isStrictAncestor(ownerScope, joinedScope)
            && ScopeSyntax::hasPositiveContradictionBelow(
                mb.nameMap, joinedScope, ownerScope, mb.stepHeadContradictionScope);
    };
    const auto internFn = [&](StrSpan tok) { return static_cast<int32_t>(mb.nameMap.lookup(tok)); };
    PagedVector<Phase3TwoInputSlotCandidate> candidates(&gArena, &dirty);
    PagedVector<char> candChars(&gArena, &dirty);
    PagedVector<Phase3ChainRef> chainRefs(&gArena, &dirty);
    const bool hasParks = !mb.overallHashMemory.rejectedMap.empty();

    // Phase C: Match visible goal-concluding rules over per-scope Phase3CanonTable + phase3MatchAtomsMRV.
    for (int32_t si = 0; si < activeScopes.size(); ++si) {
        const NameId scope = activeScopes[si];
        bool anyGoalVisible = false;
        for (int32_t gi = 0; gi < uniqueGoalN; ++gi) {
            const NameId gs = rawGoals[goalOrder[gi]].scopeId;
            if ((phase3IsRowVisibleAt(mb, gs, scope)
                    || ScopeSyntax::contradictionViewSees(mb.nameMap, scope, gs, mb.stepHeadContradictionScope))
                && !crossesGuardedPositiveContradiction(gs, scope)) {
                anyGoalVisible = true;
                break;
            }
        }
        if (!anyGoalVisible) continue;

        DirtyState scDirty = DirtyState::Clean;
        Phase3CanonTable table(gArena, &scDirty);
        table.build(mb, canonicalizer, scope, gArena, /*includeNeg=*/false,
            /*skipAnchors=*/false, /*excludeContraScopes=*/false, /*maxIter=*/-1,
            &wantedPreds, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/true,
            /*buildPostings=*/true, /*allowContradictionView=*/true);
        if (table.rows.empty()) continue;

        for (int32_t gi = 0; gi < uniqueGoalN; ++gi) {
            const Phase3OpenGoal& g = rawGoals[goalOrder[gi]];
            if ((!phase3IsRowVisibleAt(mb, g.scopeId, scope)
                    && !ScopeSyntax::contradictionViewSees(mb.nameMap, scope, g.scopeId, mb.stepHeadContradictionScope))
                || crossesGuardedPositiveContradiction(g.scopeId, scope)) {
                continue;
            }
            ScratchScope gGoalFrame(strArena);
            const ScratchString gCoreStr = phase3CopySliceToScratch(strArena, textBuf, g.predSlice);
            const ScratchString gTextStr = phase3CopySliceToScratch(strArena, textBuf, g.goalSlice);
            StrSpan goalArgs[ExecutionParameters::MAX_ARITY];
            const int32_t goalArgN = getArgsSpans(StrSpan(gTextStr), goalArgs, ExecutionParameters::MAX_ARITY);
            assert(goalArgN == g.arity && "demandGoalBridgeOperands: goal arity mismatch");
            NameId goalRawIds[ExecutionParameters::MAX_ARITY]{};
            bool goalArgsMinted = true;
            for (int32_t a = 0; a < goalArgN; ++a) {
                goalRawIds[a] = mb.nameMap.lookup(goalArgs[a]);
                if (goalRawIds[a] == 0) { goalArgsMinted = false; break; }
            }
            if (!goalArgsMinted) continue;
            StrSpan goalCanonArgs[ExecutionParameters::MAX_ARITY];
            for (int32_t a = 0; a < goalArgN; ++a) {
                const NameId cid = phase3CanonicalIdAt(mb, canonicalizer, goalRawIds[a], scope, gArena);
                const StrSpan view = mb.nameMap.decodeView(cid);
                const ScratchString copy = ScratchString::copyFrom(strArena, view.ptr, view.len);
                goalCanonArgs[a] = StrSpan(copy);
            }
            constexpr int32_t kMaxVars = ExecutionParameters::MAX_KEY_SLOTS;
            bool curChainFromStore = false;
            phase3ForEachGoalHeadChainMatch(mb, canonicalizer, store, textBuf, g, scope,
                Phase3OwnerFilter::NotPhase3Ignored, /*sortAndDedupChains=*/false,
                /*verifyHeadPredSpan=*/false, kMaxVars, gArena, strArena, chainRefs,
                [&](const StrSpan* elems, int32_t premiseN, StrSpan* varNames,
                    int32_t& varCount, NameId* baseBound) {
                    Phase3CompiledAtom ancAtoms[kPhase3MaxAnchorDepth];
                    NameId ancFixed[kPhase3MaxAnchorDepth][ExecutionParameters::MAX_ARITY];
                    int32_t anchorN = 0;
                    if (!phase3CompileAnchorAtoms(mb, canonicalizer, scope, elems, premiseN,
                            varNames, varCount, kMaxVars, internFn, ancAtoms, ancFixed, anchorN,
                            gArena, /*requireFlat=*/true,
                            "demandGoalBridgeOperands: anchor count exceeds cap")) {
                        return;
                    }

                    int32_t matchedAncRows[kPhase3MaxAnchorDepth]{};
                    phase3MatchMainAnchors(mb, canonicalizer, scope, mainAnchors, ancAtoms, ancFixed,
                    anchorN, baseBound, gArena, [&](const NameId* ancBound) {
                        ScratchScope boundFrame(strArena);
                        StrReplacement repls[kMaxVars];
                        int32_t replN = 0;
                        for (int32_t v = 0; v < varCount; ++v) {
                            if (ancBound[v] == 0) continue;
                            const ScratchString uVal = concatScratch(strArena,
                                { StrSpan("u_", 2), mb.nameMap.decodeView(ancBound[v]) });
                            repls[replN++] = StrReplacement{ varNames[v], StrSpan(uVal) };
                        }
                        StrSpan bound[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
                        for (int32_t k = 0; k < premiseN; ++k) {
                            bound[k] = StrSpan(replaceKeysScratch(strArena, elems[k], repls, replN));
                        }

                        for (int32_t slot = 0; slot < premiseN; ++slot) {
                            int32_t openSlotA = -1;
                            int32_t openSlotB = -1;
                            int32_t opIdx = -1;
                            if (!admissionPolicy.goalBridgeOperatorSlotQualifies(
                                    bound, premiseN, slot, openSlotA, openSlotB, opIdx)) {
                                continue;
                            }
                            Phase3Arity4Op bridgeOp{};
                            phase3ExtractArity4Op(definitions.staticImage().coreConfig(extractExpressionSpan(bound[slot])),
                                bound[slot], opIdx, bridgeOp,
                                "demandGoalBridgeOperands: bridge operator must have arity-4 config");
                            const NameId opPredId = mb.nameMap.lookup(bridgeOp.core);
                            if (opPredId == 0) continue;
                            const StrSpan varA = bridgeOp.args[openSlotA];
                            const StrSpan varB = bridgeOp.args[openSlotB];

                            StrSpan pVars[kMaxVars];
                            int32_t pVarN = 2;
                            pVars[0] = varA;
                            pVars[1] = varB;
                            struct SideAtoms {
                                Phase3CompiledAtom atoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                                NameId fixed[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                                int32_t buckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                                int32_t elemIdx[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                                int32_t n = 0;
                                bool possible = false;
                            };
                            Phase3CompiledAtom fixedAtoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            NameId fixedConst[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                            int32_t fixedBuckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            int32_t fixedElemIdx[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            int32_t fixedN = 0;
                            bool fixedPossible = true;
                            SideAtoms sides[2]{};
                            const bool allowOutputSlot = (!curChainFromStore && anchorN == 0)
                                || admissionPolicy.goalBridgeIsClosureLaw(
                                    StrSpan(gCoreStr), goalCanonArgs, goalArgN, bound, premiseN, slot, openSlotA, openSlotB);
                            sides[0].possible = (openSlotB == bridgeOp.outIdx) ? allowOutputSlot : hasParks;
                            sides[1].possible = (openSlotA == bridgeOp.outIdx) ? allowOutputSlot : hasParks;
                            for (int32_t k = 0; k < premiseN; ++k) {
                                if (k == slot || AdmissionPolicy::isAnchorSpan(bound[k])) continue;
                                Phase3CompiledAtom atom{};
                                NameId fCanon[ExecutionParameters::MAX_ARITY]{};
                                const bool compiled = phase3CompileAtom(bound[k], false, pVars, pVarN, kMaxVars,
                                    internFn, internFn, atom);
                                const int32_t bucket = compiled
                                    ? table.lookupPredBucket(static_cast<NameId>(atom.predId), 0, atom.arity) : 0;
                                int32_t sideIdx = -1;
                                if (compiled) {
                                    phase3CanonicalizeAtomFixed(mb, canonicalizer, scope, atom, fCanon, gArena);
                                    for (int32_t a = 0; a < atom.arity; ++a) {
                                        if (atom.argVar[a] == 0) { sideIdx = 0; break; }
                                        if (atom.argVar[a] == 1 && sideIdx < 0) sideIdx = 1;
                                    }
                                } else {
                                    StrSpan tArgs[ExecutionParameters::MAX_ARITY];
                                    const int32_t tN = getArgsSpans(bound[k], tArgs, ExecutionParameters::MAX_ARITY);
                                    for (int32_t a = 0; a < tN; ++a) {
                                        if (equalSpans(tArgs[a], varA)) { sideIdx = 0; break; }
                                        if (equalSpans(tArgs[a], varB) && sideIdx < 0) sideIdx = 1;
                                    }
                                }
                                if (sideIdx >= 0) {
                                    SideAtoms& sd = sides[sideIdx];
                                    if (bucket == 0) sd.possible = false;
                                    else {
                                        sd.atoms[sd.n] = atom;
                                        for (int32_t a = 0; a < atom.arity; ++a) sd.fixed[sd.n][a] = fCanon[a];
                                        sd.elemIdx[sd.n] = k;
                                        sd.buckets[sd.n++] = bucket;
                                    }
                                } else {
                                    if (bucket == 0) { fixedPossible = false; break; }
                                    fixedAtoms[fixedN] = atom;
                                    for (int32_t a = 0; a < atom.arity; ++a) fixedConst[fixedN][a] = fCanon[a];
                                    fixedElemIdx[fixedN] = k;
                                    fixedBuckets[fixedN++] = bucket;
                                }
                            }
                            if (!fixedPossible || (!sides[0].possible && !sides[1].possible)) continue;

                            const auto considerDir = [&](const SideAtoms& side,
                                    int32_t knownVarIdx, int32_t knownSlot, int32_t demandSlot,
                                    NameId baseScope, const int32_t* fRows) {
                                NameId kBound[kMaxVars]{};
                                phase3MatchAtomsMRV(table, side.atoms, side.fixed, side.buckets, side.n, kBound,
                                    [&](const NameId* matchedK, const int32_t* matchedRows) -> bool {
                                        NameId curBase = 0;
                                        if (!phase3JoinedMatchScope(mb, baseScope, table, matchedRows, side.n, curBase)
                                            || crossesGuardedPositiveContradiction(g.scopeId, curBase)) {
                                            return false;
                                        }
                                        const bool needsColdCheck = (curBase != scope)
                                            && !mb.nameMap.isStrictAncestor(scope, curBase);
                                        if (!needsColdCheck) {
                                            if (curBase != scope) return false;
                                        } else {
                                            StrSpan uVars[kMaxVars];
                                            int32_t uVarN = 0;
                                            Phase3CompiledAtom uHead{};
                                            const bool uHeadOk = phase3CompileAtom(elems[premiseN], false,
                                                uVars, uVarN, kMaxVars, [](StrSpan) { return 1; }, internFn, uHead);
                                            assert(uHeadOk && "demandGoalBridgeOperands: matched head must recompile");
                                            (void)uHeadOk;
                                            Phase3CompiledAtom uAncs[kPhase3MaxAnchorDepth];
                                            int32_t uAncN = 0;
                                            for (int32_t k = 0; k < premiseN; ++k) {
                                                if (!AdmissionPolicy::isAnchorSpan(elems[k])) continue;
                                                const bool ok = phase3CompileAtom(elems[k], false,
                                                    uVars, uVarN, kMaxVars, internFn, internFn, uAncs[uAncN++]);
                                                assert(ok && "demandGoalBridgeOperands: matched anchor must recompile");
                                                (void)ok;
                                            }
                                            assert(uAncN == anchorN && "demandGoalBridgeOperands: anchor count drift");
                                            Phase3CompiledAtom uFixed[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                                            for (int32_t i = 0; i < fixedN; ++i) {
                                                const bool ok = phase3CompileAtom(elems[fixedElemIdx[i]], false,
                                                    uVars, uVarN, kMaxVars, internFn, internFn, uFixed[i]);
                                                assert(ok && "demandGoalBridgeOperands: fixed premise must recompile");
                                                (void)ok;
                                            }
                                            Phase3CompiledAtom uK[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                                            for (int32_t i = 0; i < side.n; ++i) {
                                                const bool ok = phase3CompileAtom(elems[side.elemIdx[i]], false,
                                                    uVars, uVarN, kMaxVars, internFn, internFn, uK[i]);
                                                assert(ok && "demandGoalBridgeOperands: side premise must recompile");
                                                (void)ok;
                                            }
                                            const bool requiresScope = phase3MatchRequiresScope(
                                                mb, canonicalizer, scope, curBase,
                                                [&](NameId candScope) {
                                                    NameId vb[kMaxVars]{};
                                                    if (!phase3UnifyAtomRawArgsAtScope(mb, canonicalizer,
                                                            candScope, uHead, goalRawIds, vb, gArena)) {
                                                        return false;
                                                    }
                                                    for (int32_t ai = 0; ai < uAncN; ++ai) {
                                                        if (!phase3UnifyAtomRawArgsAtScope(mb, canonicalizer,
                                                                candScope, uAncs[ai],
                                                                mainAnchors[matchedAncRows[ai]].args, vb, gArena)) {
                                                            return false;
                                                        }
                                                    }
                                                    if (!phase3RawRowsUnifyAtScope(mb, canonicalizer, table,
                                                            candScope, uFixed, fRows, fixedN, vb, gArena)) {
                                                        return false;
                                                    }
                                                    return phase3RawRowsUnifyAtScope(mb, canonicalizer, table,
                                                        candScope, uK, matchedRows, side.n, vb, gArena);
                                                });
                                            if (!requiresScope) return false;
                                        }
                                        const NameId curScope = scope;
                                        const NameId knownRawId = matchedK[knownVarIdx];
                                        assert(knownRawId != 0 && "demandGoalBridgeOperands: expected matched witness");
                                        canonicalizer.initializeCanonicalScope(mb, curScope);
                                        const StrSpan canonVal = canonicalTemplates.canonicalArgumentAtScope(
                                            mb, mb.nameMap.decodeView(knownRawId), curScope);
                                        if (classifyWitnessName(canonVal, false).kind == WitnessNameKind::Test) {
                                            return false;
                                        }
                                        StrSpan candArgs[4];
                                        NameId candIds[4]{};
                                        for (int32_t s = 0; s < 4; ++s) {
                                            if (s == demandSlot) {
                                                candArgs[s] = StrSpan("marker", 6);
                                                candIds[s] = 0;
                                            } else if (s == knownSlot) {
                                                candArgs[s] = canonVal;
                                                candIds[s] = knownRawId;
                                            } else {
                                                const StrSpan rawTok = stripUPrefixSpan(bridgeOp.args[s]);
                                                candArgs[s] = canonicalTemplates.canonicalArgumentAtScope(
                                                    mb, rawTok, curScope);
                                                const NameId rawId = mb.nameMap.lookup(rawTok);
                                                if (rawId != 0) {
                                                    candIds[s] = phase3CanonicalIdAt(
                                                        mb, canonicalizer, rawId, curScope, gArena);
                                                }
                                            }
                                        }
                                        if (demandSlot != bridgeOp.outIdx) {
                                            assert(hasParks
                                                && "demandGoalBridgeOperands: input-slot bridge demands require non-empty rejectedMap");
                                        }
                                        phase3TryQueueParkedTwoInputSlotDemand(
                                            mb, admissionMemory, admissionPolicy, canonicalTemplates, parameters,
                                            table, strArena, candChars, candidates, curScope,
                                            bridgeOp.core, opPredId, demandSlot,
                                            bridgeOp.in0, bridgeOp.in1, bridgeOp.outIdx, bridgeOp.opIdx,
                                            candArgs, candIds, demandSlot != bridgeOp.outIdx);
                                        return false;
                                    });
                            };

                            NameId fBound[kMaxVars]{};
                            phase3MatchAtomsMRV(table, fixedAtoms, fixedConst, fixedBuckets, fixedN, fBound,
                                [&](const NameId*, const int32_t* fRows) -> bool {
                                    NameId baseScope = 0;
                                    if (!phase3JoinedMatchScope(mb, g.scopeId, table, fRows, fixedN, baseScope)
                                        || crossesGuardedPositiveContradiction(g.scopeId, baseScope)) {
                                        return false;
                                    }
                                    if (sides[1].possible) considerDir(sides[1], 1, openSlotB, openSlotA, baseScope, fRows);
                                    if (sides[0].possible) considerDir(sides[0], 0, openSlotA, openSlotB, baseScope, fRows);
                                    return false;
                                });
                        }
                    }, matchedAncRows);
                }, &curChainFromStore);
        }
    }
    if (candidates.empty()) return;

    // Phase D: Sort deterministically by (scope, core, markedSlot, args[0..3]), deduplicate, and file.
    phase3FlushTwoInputSlotCandidates(mb, admissionMemory, gArena, strArena, candChars, candidates,
        /*skipCommTwins=*/false, /*recursionStatus=*/false);
}

/// @brief Open positive-product scoped complement reductios for recorded
///        implication-defined ground goal near-misses at Phase-3 quiescence.
///
/// @details
/// Iterates `mb.lbMemory.goalNearMisses` deterministically by `(scope, expr)`,
/// skipping closed, ignored, hypothetical, restricted, nested-contradiction, or
/// already-known entries, and opens `contradiction_(expr)` via
/// `ImplicationSubproofs::preparePositiveCompoundContradiction`, setting
/// `mb.mutatedThisBurst = true` when a new reductio scope is prepared.
///
/// When exact-scope opening prepares nothing new and `mb.orLiveBranches` is
/// non-empty (exact-scope reductio stalled without settling the near-miss),
/// falls back deterministically to active leaf live `_ordis_` disintegration
/// branches strictly below `c.scopeId` whose `StatementKnowledge::innermostGoalScope`
/// matches `c.scopeId`, where `expr` is still unknown (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; copies spans before interning (`I-3`); sorted
///            deterministically by `(scope, expr)` (`I-84`).
/// @see serveGoalNearMiss, ImplicationSubproofs::preparePositiveCompoundContradiction,
///      StatementKnowledge::innermostGoalScope, Prover::performElemPhase3.
void IntegrationProcessor::prepareGoalNearMissImplicationReductios(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode
        || mb.lbMemory.goalNearMisses.count() == 0
        || implicationSubproofs.ownGoalsSettled(mb)) {
        return;
    }

    RT_SCOPE_HERE("PH3_GOAL_NEAR_MISS_REDUCTIO_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    PagedVector<char> textBuf(&gArena, &dirty);
    PagedVector<Phase3ReductioCandidate> candidates(&gArena, &dirty);
    const int32_t count = mb.lbMemory.goalNearMisses.count();
    for (int32_t id = 1; id <= count; ++id) {
        const int64_t key = mb.lbMemory.goalNearMisses.keyAt(id);
        const int32_t exprId = static_cast<int32_t>(static_cast<uint64_t>(key) >> 32);
        const NameId scopeId = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(key)));
        assert(exprId > 0 && scopeId != 0
            && "prepareGoalNearMissImplicationReductios: invalid packed near-miss key");
        if (phase3ScopeClosedOrIgnored(mb, scopeId)) {
            continue;
        }
        if (phase3IsInsideContradictionScope(mb, scopeId)) continue;
        const StrSpan exprView = mb.valueInterner.decodeView(exprId);
        if (equivalenceQueries.elementKnownAtOrAbove(exprView, scopeId, mb)) continue;
        candidates.push_back(Phase3ReductioCandidate{
            scopeId, 0,
            phase3AppendSlice(textBuf, mb.nameMap.decodeView(scopeId)),
            phase3AppendSlice(textBuf, exprView),
            {}, {}
        });
    }
    if (candidates.empty()) return;

    const auto noExtraSkip = [](const Phase3ReductioCandidate&, StrSpan, StrSpan) { return false; };
    if (phase3OpenSortedReductios(mb, implicationSubproofs, gArena, strArena, textBuf,
            candidates, /*positive=*/true, /*sortByDepth=*/false, /*dedupAncestors=*/false,
            noExtraSkip)
        || mb.orLiveBranches.empty()) {
        return;
    }

    // Exact-scope reductios opened nothing new; fall back to active leaf live
    // _ordis_ disintegration branches sharing the same innermostGoalScope where
    // the missing near-miss expression is still unknown.
    PagedVector<NameId> leafBranches(&gArena, &dirty);
    phase3CollectLeafDisintegrationBranches(mb, gArena, /*excludeContraScopes=*/true, leafBranches);
    if (leafBranches.empty()) return;

    PagedVector<Phase3ReductioCandidate> branchCandidates(&gArena, &dirty);
    for (int32_t bi = 0; bi < leafBranches.size(); ++bi) {
        const NameId branchId = leafBranches[bi];
        const NameId branchGoalScope = StatementKnowledge::innermostGoalScope(mb, branchId);
        const PagedCharSlice branchSlice = phase3AppendSlice(textBuf, mb.nameMap.decodeView(branchId));
        for (int32_t ci = 0; ci < candidates.size(); ++ci) {
            const Phase3ReductioCandidate& c = candidates[ci];
            if (!mb.nameMap.isStrictAncestor(c.scopeId, branchId)) continue;
            if (branchGoalScope != StatementKnowledge::innermostGoalScope(mb, c.scopeId)) continue;
            ScratchScope exprFrame(strArena);
            const ScratchString exprCopy = phase3CopySliceToScratch(strArena, textBuf, c.exprSlice);
            if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(exprCopy), branchId, mb)) continue;
            branchCandidates.push_back(Phase3ReductioCandidate{
                branchId, 0, branchSlice, c.exprSlice, {}, {}
            });
        }
    }
    phase3OpenSortedReductios(mb, implicationSubproofs, gArena, strArena, textBuf,
        branchCandidates, /*positive=*/true, /*sortByDepth=*/false, /*dedupAncestors=*/false,
        noExtraSkip);
}

/// @brief File rule-driven goal-target algebra demands for unsatisfied
///        fixed-endpoint existence targets at local quiescence.
///
/// @details
/// Scans open fixed-endpoint existence targets via `Phase3CanonTable` and
/// files qualifying goal-target algebra demands deterministically.
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; copies spans onto scratch before interning (`I-3`);
///            sorted deterministically by `(scope, core, d0, d1, op)` (`I-84`).
/// @see Prover::performElemPhase3.
void IntegrationProcessor::demandGoalTargetAlgebraOperands(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode
        || (mb.intToBeProved.empty() && !mb.primedForContradiction)) {
        return;
    }

    RT_SCOPE_HERE("PH3_GOAL_TARGET_ALGEBRA_BODY");
    ensureOriginalsHeadIndexBuilt(mb);

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    // Phase A: Collect active fixed-endpoint operator targets.
    struct GoalTargetEntry {
        NameId scopeId;
        StrSpan scopeText;
        StrSpan goalText;
        ExistenceGoalOperatorTarget parsed;
        bool isComm;
    };
    PagedVector<GoalTargetEntry> rawTargets(&gArena, &dirty);
    phase3ForEachRawOpenGoal(mb, /*includePrimedContra=*/true,
        [&](StrSpan rawGoal, NameId scopeId, StrSpan scopeRaw) {
            assert(scopeId != 0 && "demandGoalTargetAlgebraOperands: goal scope must be non-zero");
            if (phase3ScopeClosedOrIgnored(mb, scopeId)) return;
            if (!phase3IsFlatAtom(rawGoal) || rawGoal.ptr[0] != '(') return;
            if (containsSpan(rawGoal, StrSpan("marker", 6))
                || containsSpan(rawGoal, StrSpan("_subproof_", 10))) {
                return;
            }
            const ScratchString goalCopy = ScratchString::copyFrom(strArena, rawGoal.ptr, rawGoal.len);
            const StrSpan goalSpan(goalCopy);
            if (equivalenceQueries.elementKnownAtOrAbove(goalSpan, scopeId, mb)) return;
            ExistenceGoalOperatorTarget parsed;
            if (!admissionPolicy.extractExistenceGoalOperatorTarget(goalSpan, parsed)) return;
            const ScratchString scopeCopy = ScratchString::copyFrom(strArena, scopeRaw.ptr, scopeRaw.len);
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            const StrSpan canonOp = canonicalTemplates.canonicalArgumentAtScope(mb, parsed.op, scopeId);
            rawTargets.push_back(GoalTargetEntry{
                scopeId, StrSpan(scopeCopy), goalSpan, parsed,
                admissionMemory.isDeclaredCommutativeOperation(mb, canonOp)
            });
        });
    if (rawTargets.empty()) return;

    int32_t uniqueTargetN = 0;
    int32_t* targetOrder = phase3SortDedupByComparator(gArena, rawTargets.size(), uniqueTargetN,
        [&](int32_t ia, int32_t ib) -> int {
            const GoalTargetEntry& a = rawTargets[ia];
            const GoalTargetEntry& b = rawTargets[ib];
            int c = compareSpans(a.scopeText, b.scopeText);
            if (c != 0) return c;
            c = compareSpans(a.parsed.core, b.parsed.core);
            if (c != 0) return c;
            c = compareSpans(a.parsed.fixedArg, b.parsed.fixedArg);
            if (c != 0) return c;
            c = compareSpans(a.parsed.targetOut, b.parsed.targetOut);
            if (c != 0) return c;
            c = compareSpans(a.parsed.op, b.parsed.op);
            if (c != 0) return c;
            if (a.parsed.fixedInputPos != b.parsed.fixedInputPos) {
                return a.parsed.fixedInputPos < b.parsed.fixedInputPos ? -1 : 1;
            }
            return compareSpans(a.goalText, b.goalText);
        });

    // Phase B: Collect main anchors and active scopes (including equivalence-class, target, and rule-owner scopes).
    PagedVector<Phase3MainAnchorIds> mainAnchors(&gArena, &dirty);
    phase3CollectMainAnchorIds(mb, mainAnchors);
    PagedVector<NameId> activeScopes(&gArena, &dirty);
    phase3CollectActiveFactScopes(mb, /*includeContraParents=*/true, gArena, activeScopes);
    {
        PagedVector<NameId> extraScopes(&gArena, &dirty);
        for (int32_t ti = 0; ti < uniqueTargetN; ++ti) {
            extraScopes.push_back(rawTargets[targetOrder[ti]].scopeId);
        }
        const auto& orig = mb.overallHashMemory.originals;
        const int32_t origN = orig.count();
        for (int32_t cid = 1; cid <= origN; ++cid) {
            const int32_t ownerN = orig.runLen(cid);
            for (int32_t o = 0; o < ownerN; ++o) {
                const NameId ownerSc = static_cast<NameId>(
                    static_cast<uint64_t>(readRuleOwnerAt(orig, cid, o)) & 0xffffffffu);
                if (ownerSc != 0 && !phase3ScopeClosedOrIgnored(mb, ownerSc)) {
                    extraScopes.push_back(ownerSc);
                }
            }
        }
        NameId* extraArr = allocScratchArray<NameId>(gArena, extraScopes.size());
        for (int32_t i = 0; i < extraScopes.size(); ++i) extraArr[i] = extraScopes[i];
        phase3AppendUniqueActiveScopes(mb, gArena, activeScopes, extraArr, extraScopes.size(),
            /*includeEqClassScopes=*/true);
    }
    if (activeScopes.empty()) return;

    const Phase3StoreView store = phase3ResolveTheoremStore(mb);
    const auto internFn = [&](StrSpan tok) { return static_cast<int32_t>(mb.nameMap.lookup(tok)); };
    const bool hasParkedMap = !mb.overallHashMemory.rejectedMap.empty();

    PagedVector<Phase3TwoInputOpCandidate> candidates(&gArena, &dirty);
    PagedVector<Phase3TwoInputSlotCandidate> parkedCandidates(&gArena, &dirty);
    PagedVector<char> candChars(&gArena, &dirty);
    PagedVector<Phase3ChainRef> chainRefs(&gArena, &dirty);

    // Phase C: Per-scope Phase3CanonTable + single MRV match over head and remaining premises.
    for (int32_t si = 0; si < activeScopes.size(); ++si) {
        const NameId scope = activeScopes[si];
        DirtyState scDirty = DirtyState::Clean;
        PagedVector<int32_t> scopeTargets(&gArena, &scDirty);
        for (int32_t ti = 0; ti < uniqueTargetN; ++ti) {
            const NameId ts = rawTargets[targetOrder[ti]].scopeId;
            if (phase3IsRowVisibleAt(mb, ts, scope)
                || ScopeSyntax::contradictionViewSees(mb.nameMap, scope, ts, mb.stepHeadContradictionScope)) {
                scopeTargets.push_back(targetOrder[ti]);
            }
        }
        if (scopeTargets.empty()) continue;

        Phase3CanonTable table(gArena, &scDirty);
        table.build(mb, canonicalizer, scope, gArena, /*includeNeg=*/false,
            /*skipAnchors=*/false, /*excludeContraScopes=*/false, /*maxIter=*/-1,
            /*wantedPreds=*/nullptr, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/true,
            /*buildPostings=*/true, /*allowContradictionView=*/true);
        if (table.rows.empty()) continue;

        const auto isTargetKnownAt = [&](const GoalTargetEntry& t) -> bool {
            const NameId coreId = mb.nameMap.lookup(t.parsed.core);
            const NameId opRaw = mb.nameMap.lookup(t.parsed.op);
            const NameId outRaw = mb.nameMap.lookup(t.parsed.targetOut);
            const NameId fixRaw = mb.nameMap.lookup(t.parsed.fixedArg);
            if (coreId == 0 || opRaw == 0 || outRaw == 0 || fixRaw == 0) return false;
            const NameId opId = phase3CanonicalIdAt(mb, canonicalizer, opRaw, scope, gArena);
            const NameId outId = phase3CanonicalIdAt(mb, canonicalizer, outRaw, scope, gArena);
            const NameId fixId = phase3CanonicalIdAt(mb, canonicalizer, fixRaw, scope, gArena);
            const NameId a0 = (t.parsed.fixedInputPos == 0) ? fixId : NameId{ 0 };
            const NameId a1 = (t.parsed.fixedInputPos == 1) ? fixId : NameId{ 0 };
            return phase3HasArity4OpMatch(table, coreId, t.parsed.in0, t.parsed.in1,
                t.parsed.outIdx, t.parsed.opIdx, a0, a1, outId, opId, t.isComm, &mb, scope);
        };

        PagedVector<int32_t> liveTargets(&gArena, &scDirty);
        for (int32_t i = 0; i < scopeTargets.size(); ++i) {
            const GoalTargetEntry& t = rawTargets[scopeTargets[i]];
            if (t.scopeId != scope && equivalenceQueries.elementKnownAtOrAbove(t.goalText, scope, mb)) {
                continue;
            }
            if (!isTargetKnownAt(t)) liveTargets.push_back(scopeTargets[i]);
        }
        if (liveTargets.empty()) continue;

        // Collect distinct arity-4 configured two-input atomic operator cores present in table.
        chainRefs.clear();
        ColdHashSet<PodKeyStore<NameId>> seenHeadPreds(&gArena, &scDirty);
        for (int32_t ri = 0; ri < table.rows.size(); ++ri) {
            const Phase3CanonRow& row = table.rows[ri];
            if (row.arity != 4) continue;
            const int32_t before = seenHeadPreds.count();
            seenHeadPreds.mint(row.predId);
            if (seenHeadPreds.count() == before) continue;
            const StrSpan predSpan = mb.nameMap.decodeView(row.predId);
            const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(predSpan);
            if (cfg == nullptr) continue;
            const StaticLogicalEntity* ent = definitions.staticImage().compiledEntity(predSpan);
            if (ent != nullptr && ent->category != EntityCategory::Atomic) continue;
            int opSlot = -1;
            if (!ce::twoInputOperationSlot(cfg->arity, cfg->inputIndices.ptr,
                    cfg->inputIndices.size(), cfg->outputIndices.ptr, cfg->outputIndices.size(), opSlot)) {
                continue;
            }
            phase3GatherHeadChains(mb, store, predSpan, 0, Phase3OwnerFilter::ActiveNonHypo,
                /*filterLocalOwners=*/false, /*filterStoreOwners=*/false,
                chainRefs, gArena, /*clearOut=*/false, /*sortAndDedup=*/false);
        }
        if (chainRefs.empty()) continue;
        phase3SortDedupChainRefs(gArena, chainRefs);

        for (int32_t ci = 0; ci < chainRefs.size(); ++ci) {
            const Phase3ChainRef& cr = chainRefs[ci];
            NameId ownerScope = 0;
            if (cr.fromStore) {
                if (!phase3StoreChainAllowed(mb, store, cr.chainId)) continue;
                ownerScope = NameMap::MAIN_ID;
            } else {
                ownerScope = phase3ShallowestVisibleLocalOwner(mb, cr.chainId, scope, Phase3OwnerFilter::ActiveNonHypo);
                if (ownerScope == 0) continue;
            }
            const Memory& src = phase3ResolveChainSource(mb, store, cr);
            const IdVecKeyView kv = phase3ChainKeyView(src, cr.chainId);
            const int32_t count = kv.count();
            if (count < ExecutionParameters::kWitnessedExistenceMinPremises + 1) continue;
            const int32_t premiseN = count - 1;

            ScratchScope chainFrame(strArena);
            StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
            phase3CopyChainViews(src, kv, strArena, elems, ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS);
            const StrSpan head = elems[premiseN];
            if (!phase3IsFlatAtom(head) || head.ptr[0] != '(') continue;
            const StrSpan headCore = extractExpressionSpan(head);
            const StaticCoreConfig* headCfg = definitions.staticImage().coreConfig(headCore);
            if (headCfg == nullptr || headCfg->arity != 4
                || headCfg->inputIndices.size() != 2 || headCfg->outputIndices.size() != 1) {
                continue;
            }
            const NameId headPredId = mb.nameMap.lookup(headCore);
            const int32_t headBucket = table.lookupPredBucket(headPredId, 0, 4);
            if (headBucket == 0) continue;
            const int32_t headIn0 = headCfg->inputIndices[0];
            const int32_t headIn1 = headCfg->inputIndices[1];
            const int32_t headOutIdx = headCfg->outputIndices[0];

            constexpr int32_t kMaxVars = ExecutionParameters::MAX_KEY_SLOTS;
            StrSpan varNames[kMaxVars];
            int32_t varCount = 0;
            Phase3CompiledAtom headAtom{};
            if (!phase3CompileAtom(head, false, varNames, varCount, kMaxVars,
                    internFn, internFn, headAtom)) {
                continue;
            }
            NameId headFixed[ExecutionParameters::MAX_ARITY];
            phase3CanonicalizeAtomFixed(mb, canonicalizer, scope, headAtom, headFixed, gArena);

            Phase3CompiledAtom ancAtoms[kPhase3MaxAnchorDepth];
            NameId ancFixed[kPhase3MaxAnchorDepth][ExecutionParameters::MAX_ARITY];
            int32_t anchorN = 0;
            if (!phase3CompileAnchorAtoms(mb, canonicalizer, scope, elems, premiseN,
                    varNames, varCount, kMaxVars, internFn, ancAtoms, ancFixed, anchorN,
                    gArena, /*requireFlat=*/false,
                    "demandGoalTargetAlgebraOperands: anchor count exceeds cap")) {
                continue;
            }

            for (int32_t missSlot = 0; missSlot < premiseN; ++missSlot) {
                int32_t headTargetSlot = -1, missOpSlot = -1, headOpSlot = -1;
                if (!admissionPolicy.goalTargetAlgebraSlotQualifies(
                        elems, premiseN, head, missSlot, headTargetSlot, missOpSlot, headOpSlot)) {
                    continue;
                }
                Phase3Arity4Op missOp{};
                phase3ExtractArity4Op(definitions.staticImage().coreConfig(extractExpressionSpan(elems[missSlot])),
                    elems[missSlot], missOpSlot, missOp,
                    "demandGoalTargetAlgebraOperands: qualified miss slot must have arity-4 config");

                bool anyMatchingTarget = false;
                for (int32_t lti = 0; lti < liveTargets.size(); ++lti) {
                    const GoalTargetEntry& t = rawTargets[liveTargets[lti]];
                    if (equalSpans(missOp.core, t.parsed.core)
                        && missOp.in0 == t.parsed.in0 && missOp.in1 == t.parsed.in1
                        && missOp.outIdx == t.parsed.outIdx && missOpSlot == t.parsed.opIdx) {
                        anyMatchingTarget = true;
                        break;
                    }
                }
                if (!anyMatchingTarget) continue;

                // Compile miss slot so its variables live in varNames.
                StrSpan ruleVars[kMaxVars];
                int32_t ruleVarN = varCount;
                for (int32_t v = 0; v < varCount; ++v) ruleVars[v] = varNames[v];
                Phase3CompiledAtom missAtom{};
                if (!phase3CompileAtom(elems[missSlot], false, ruleVars, ruleVarN, kMaxVars,
                        [](StrSpan) { return 1; }, internFn, missAtom)) {
                    continue;
                }
                NameId missFixed[ExecutionParameters::MAX_ARITY];
                phase3CanonicalizeAtomFixed(mb, canonicalizer, scope, missAtom, missFixed, gArena);

                struct RemMeta {
                    Phase3CompiledAtom atom;
                    NameId fixed[ExecutionParameters::MAX_ARITY];
                    int32_t bucket;
                    int32_t elemIdx;
                    bool isTwoInputOp;
                    StrSpan core;
                    int32_t in0, in1, outIdx, opIdx;
                };
                RemMeta remMeta[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t remN = 0, emptyRemIdx = -1, emptyRemCount = 0;
                bool allRemOk = true;
                for (int32_t k = 0; k < premiseN; ++k) {
                    if (k == missSlot || AdmissionPolicy::isAnchorSpan(elems[k])) continue;
                    RemMeta& rm = remMeta[remN];
                    rm = RemMeta{};
                    rm.elemIdx = k;
                    rm.core = extractExpressionSpan(elems[k]);
                    StrSpan pOpArgs[4];
                    int pOpSlot = -1;
                    if (const StaticCoreConfig* pCfg =
                            admissionPolicy.resolveTwoInputAtomicOperator(elems[k], pOpArgs, pOpSlot)) {
                        rm.isTwoInputOp = true;
                        rm.in0 = pCfg->inputIndices[0];
                        rm.in1 = pCfg->inputIndices[1];
                        rm.outIdx = pCfg->outputIndices[0];
                        rm.opIdx = pOpSlot;
                    }
                    const bool comp = phase3CompileAtom(elems[k], false, ruleVars, ruleVarN, kMaxVars,
                        internFn, internFn, rm.atom);
                    rm.bucket = comp
                        ? table.lookupPredBucket(static_cast<NameId>(rm.atom.predId), 0, rm.atom.arity) : 0;
                    if (comp) {
                        phase3CanonicalizeAtomFixed(mb, canonicalizer, scope, rm.atom, rm.fixed, gArena);
                    }
                    if (rm.bucket == 0) {
                        if (hasParkedMap && rm.isTwoInputOp && comp && emptyRemCount == 0) {
                            emptyRemIdx = remN;
                            ++emptyRemCount;
                        } else {
                            allRemOk = false;
                            break;
                        }
                    }
                    ++remN;
                }
                if (!allRemOk) continue;

                for (int32_t lti = 0; lti < liveTargets.size(); ++lti) {
                    const GoalTargetEntry& t = rawTargets[liveTargets[lti]];
                    if (!equalSpans(missOp.core, t.parsed.core)
                        || missOp.in0 != t.parsed.in0 || missOp.in1 != t.parsed.in1
                        || missOp.outIdx != t.parsed.outIdx || missOpSlot != t.parsed.opIdx) {
                        continue;
                    }
                    const NameId tOpRaw = mb.nameMap.lookup(t.parsed.op);
                    const NameId tOutRaw = mb.nameMap.lookup(t.parsed.targetOut);
                    const NameId tFixRaw = mb.nameMap.lookup(t.parsed.fixedArg);
                    if (tOpRaw == 0 || tOutRaw == 0 || tFixRaw == 0) continue;
                    NameId ruleTargetBase = 0;
                    if (!ScopeSyntax::joinFactScopes(mb.nameMap, ownerScope, t.scopeId,
                            ruleTargetBase, mb.stepHeadContradictionScope)) {
                        continue;
                    }
                    const NameId tOpId = phase3CanonicalIdAt(mb, canonicalizer, tOpRaw, scope, gArena);
                    const NameId tOutId = phase3CanonicalIdAt(mb, canonicalizer, tOutRaw, scope, gArena);
                    const NameId tFixId = phase3CanonicalIdAt(mb, canonicalizer, tFixRaw, scope, gArena);

                    const bool allow0 = (t.parsed.fixedInputPos == 0 || t.isComm);
                    const bool allow1 = (t.parsed.fixedInputPos == 1 || t.isComm)
                        && !(allow0 && equalSpans(missOp.args[missOp.in0], missOp.args[missOp.in1]));
                    for (int32_t orient = 0; orient < 2; ++orient) {
                        if (!(orient == 0 ? allow0 : allow1)) continue;
                        const int32_t missFixedSlot = (orient == 0) ? missOp.in0 : missOp.in1;
                        const int32_t missOpenSlot = (orient == 0) ? missOp.in1 : missOp.in0;
                        const int16_t missOpenVar = missAtom.argVar[missOpenSlot];

                        int32_t parkedPremIdx = -1, parkedPremSlot = -1;
                        if (hasParkedMap && missOpenVar >= 0) {
                            int32_t ownerCount = 0, candP = -1, candSlot = -1;
                            for (int32_t p = 0; p < remN; ++p) {
                                int32_t hitCount = 0, hitSlot = -1;
                                const int32_t ar = remMeta[p].atom.arity;
                                if (ar == 0) {
                                    StrSpan tArgs[ExecutionParameters::MAX_ARITY];
                                    const int32_t tn = getArgsSpans(elems[remMeta[p].elemIdx], tArgs,
                                        ExecutionParameters::MAX_ARITY);
                                    for (int32_t a = 0; a < tn; ++a) {
                                        if (equalSpans(tArgs[a], ruleVars[missOpenVar])) { ++hitCount; hitSlot = a; }
                                    }
                                } else {
                                    for (int32_t a = 0; a < ar; ++a) {
                                        if (remMeta[p].atom.argVar[a] == missOpenVar) { ++hitCount; hitSlot = a; }
                                    }
                                }
                                if (hitCount > 0) {
                                    ++ownerCount;
                                    if (ownerCount == 1 && hitCount == 1 && remMeta[p].isTwoInputOp
                                        && (hitSlot == remMeta[p].in0 || hitSlot == remMeta[p].in1)) {
                                        candP = p;
                                        candSlot = hitSlot;
                                    }
                                }
                            }
                            if (ownerCount == 1 && candP >= 0
                                && (emptyRemCount == 0 || candP == emptyRemIdx)) {
                                parkedPremIdx = candP;
                                parkedPremSlot = candSlot;
                            }
                        }
                        if (emptyRemCount > 0 && parkedPremIdx < 0) continue;

                        NameId seedBound[kMaxVars]{};
                        const int32_t seedSlots[3] = { missOpSlot, missOp.outIdx, missFixedSlot };
                        const NameId seedVals[3] = { tOpId, tOutId, tFixId };
                        bool seedOk = true;
                        for (int32_t si2 = 0; si2 < 3; ++si2) {
                            const int32_t slotIdx = seedSlots[si2];
                            const int16_t v = missAtom.argVar[slotIdx];
                            if (v < 0) {
                                if (missFixed[slotIdx] != seedVals[si2]) { seedOk = false; break; }
                            } else if (seedBound[v] == 0) {
                                seedBound[v] = seedVals[si2];
                            } else if (seedBound[v] != seedVals[si2]) {
                                seedOk = false;
                                break;
                            }
                        }
                        if (!seedOk) continue;

                        const auto runMatch = [&](const NameId* ancBound, const int32_t* matchedAncRows,
                                int32_t skipParkedIdx, int32_t parkSlot) {
                            Phase3CompiledAtom mAtoms[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            NameId mFixed[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                            int32_t mBuckets[1 + ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            mAtoms[0] = headAtom;
                            for (int32_t a = 0; a < 4; ++a) mFixed[0][a] = headFixed[a];
                            mBuckets[0] = headBucket;
                            int32_t mN = 1;
                            for (int32_t p = 0; p < remN; ++p) {
                                if (p == skipParkedIdx) continue;
                                mAtoms[mN] = remMeta[p].atom;
                                for (int32_t a = 0; a < remMeta[p].atom.arity; ++a) mFixed[mN][a] = remMeta[p].fixed[a];
                                mBuckets[mN++] = remMeta[p].bucket;
                            }
                            NameId curBind[kMaxVars];
                            for (int32_t v = 0; v < ruleVarN; ++v) curBind[v] = ancBound[v];
                            phase3MatchAtomsMRV(table, mAtoms, mFixed, mBuckets, mN, curBind,
                                [&](const NameId* matched, const int32_t* matchedRows) -> bool {
                                    const Phase3CanonRow& fRow = table.rows[matchedRows[0]];
                                    if (fRow.args[headTargetSlot] != tOutId
                                        || fRow.args[headOutIdx] == fRow.args[headIn0]
                                        || fRow.args[headOutIdx] == fRow.args[headIn1]) {
                                        return false;
                                    }
                                    NameId matchBase = 0;
                                    if (!phase3JoinedMatchScope(mb, ruleTargetBase, table, matchedRows, mN, matchBase)) {
                                        return false;
                                    }
                                    const bool requiresScope = phase3MatchRequiresScope(
                                        mb, canonicalizer, scope, matchBase,
                                        [&](NameId candScope) {
                                            NameId vb[kMaxVars]{};
                                            const NameId rawSeeds[3] = { tOpRaw, tOutRaw, tFixRaw };
                                            for (int32_t si2 = 0; si2 < 3; ++si2) {
                                                const int32_t slotIdx = seedSlots[si2];
                                                const NameId sv = phase3CanonicalIdAt(mb, canonicalizer,
                                                    rawSeeds[si2], candScope, gArena);
                                                const int16_t v = missAtom.argVar[slotIdx];
                                                if (v < 0) {
                                                    const NameId fv = phase3CanonicalIdAt(mb, canonicalizer,
                                                        static_cast<NameId>(missAtom.argFixed[slotIdx]), candScope, gArena);
                                                    if (fv != sv) return false;
                                                } else if (vb[v] == 0) {
                                                    vb[v] = sv;
                                                } else if (vb[v] != sv) {
                                                    return false;
                                                }
                                            }
                                            for (int32_t ai = 0; ai < anchorN; ++ai) {
                                                if (!phase3UnifyAtomRawArgsAtScope(mb, canonicalizer, candScope,
                                                        ancAtoms[ai], mainAnchors[matchedAncRows[ai]].args, vb, gArena)) {
                                                    return false;
                                                }
                                            }
                                            if (!phase3RawRowsUnifyAtScope(mb, canonicalizer, table, candScope,
                                                    mAtoms, matchedRows, mN, vb, gArena)) {
                                                return false;
                                            }
                                            const NameId cHeadTarget = phase3CanonicalIdAt(mb, canonicalizer,
                                                fRow.rawArgs[headTargetSlot], candScope, gArena);
                                            const NameId cOut = phase3CanonicalIdAt(mb, canonicalizer,
                                                tOutRaw, candScope, gArena);
                                            const NameId cHeadOut = phase3CanonicalIdAt(mb, canonicalizer,
                                                fRow.rawArgs[headOutIdx], candScope, gArena);
                                            const NameId cHeadIn0 = phase3CanonicalIdAt(mb, canonicalizer,
                                                fRow.rawArgs[headIn0], candScope, gArena);
                                            const NameId cHeadIn1 = phase3CanonicalIdAt(mb, canonicalizer,
                                                fRow.rawArgs[headIn1], candScope, gArena);
                                            return cHeadTarget == cOut && cHeadOut != cHeadIn0 && cHeadOut != cHeadIn1;
                                        });
                                    if (!requiresScope) return false;
                                    const NameId curScope = scope;
                                    canonicalizer.initializeCanonicalScope(mb, curScope);

                                    if (skipParkedIdx < 0) {
                                        NameId missIds[4];
                                        if (!phase3ResolveCompiledArgs(4, missAtom.argVar, missFixed, matched, missIds)) {
                                            return false;
                                        }
                                        const StrSpan d0 = canonicalTemplates.canonicalArgumentAtScope(
                                            mb, mb.nameMap.decodeView(missIds[missOp.in0]), curScope);
                                        const StrSpan d1 = canonicalTemplates.canonicalArgumentAtScope(
                                            mb, mb.nameMap.decodeView(missIds[missOp.in1]), curScope);
                                        const StrSpan op = canonicalTemplates.canonicalArgumentAtScope(
                                            mb, mb.nameMap.decodeView(missIds[missOpSlot]), curScope);
                                        if (classifyWitnessName(d0, false).kind == WitnessNameKind::Test
                                            || classifyWitnessName(d1, false).kind == WitnessNameKind::Test) {
                                            return false;
                                        }
                                        const bool isComm = admissionMemory.isDeclaredCommutativeOperation(mb, op);
                                        const NameId coreId = mb.nameMap.lookup(t.parsed.core);
                                        if (phase3HasArity4OpMatch(table, coreId, t.parsed.in0, t.parsed.in1,
                                                t.parsed.outIdx, t.parsed.opIdx,
                                                missIds[missOp.in0], missIds[missOp.in1],
                                                NameId{ 0 }, missIds[missOpSlot], isComm, &mb, curScope)) {
                                            return false;
                                        }
                                        phase3QueueTwoInputOpDemand(mb, admissionPolicy, parameters, strArena,
                                            candChars, candidates, curScope, t.parsed.core,
                                            t.parsed.in0, t.parsed.in1, t.parsed.outIdx, t.parsed.opIdx,
                                            d0, d1, op, /*commCanon=*/false, isComm, 1, 1);
                                        return false;
                                    }

                                    if (missOpenVar >= 0 && matched[missOpenVar] != 0) return false;
                                    const RemMeta& pm = remMeta[skipParkedIdx];
                                    StrSpan candArgs[4];
                                    NameId candIds[4]{};
                                    for (int32_t s = 0; s < 4; ++s) {
                                        if (s == parkSlot) {
                                            candArgs[s] = StrSpan("marker", 6);
                                            continue;
                                        }
                                        const int16_t v = pm.atom.argVar[s];
                                        const NameId rid = (v < 0) ? pm.fixed[s] : matched[v];
                                        if (rid == 0) return false;
                                        candArgs[s] = canonicalTemplates.canonicalArgumentAtScope(
                                            mb, mb.nameMap.decodeView(rid), curScope);
                                        candIds[s] = rid;
                                    }
                                    const int32_t otherInSlot = (parkSlot == pm.in0) ? pm.in1 : pm.in0;
                                    if (classifyWitnessName(candArgs[otherInSlot], false).kind == WitnessNameKind::Test
                                        || classifyWitnessName(candArgs[pm.outIdx], false).kind == WitnessNameKind::Test) {
                                        return false;
                                    }
                                    phase3TryQueueParkedTwoInputSlotDemand(
                                        mb, admissionMemory, admissionPolicy, canonicalTemplates, parameters,
                                        table, strArena, candChars, parkedCandidates, curScope,
                                        pm.core, static_cast<NameId>(pm.atom.predId), parkSlot,
                                        pm.in0, pm.in1, pm.outIdx, pm.opIdx,
                                        candArgs, candIds, /*requireParked=*/true);
                                    return false;
                                });
                        };

                        int32_t matchedAncRows[kPhase3MaxAnchorDepth]{};
                        phase3MatchMainAnchors(mb, canonicalizer, scope, mainAnchors, ancAtoms, ancFixed,
                            anchorN, seedBound, gArena, [&](const NameId* ancBound) {
                                if (emptyRemCount == 0) runMatch(ancBound, matchedAncRows, -1, -1);
                                if (parkedPremIdx >= 0 && ancBound[missOpenVar] == 0) {
                                    runMatch(ancBound, matchedAncRows, parkedPremIdx, parkedPremSlot);
                                }
                            }, matchedAncRows);
                    }
                }
            }
        }
    }
    if (candidates.empty() && parkedCandidates.empty()) return;

    // Phase D: Sort deterministically, deduplicate commutative twins, and file.
    phase3FlushTwoInputOpCandidates(mb, admissionMemory, gArena, strArena, candChars, candidates,
        /*skipCommTwins=*/true, /*recursionStatus=*/false,
        [](const Phase3TwoInputOpCandidate&) { return true; });
    phase3FlushTwoInputSlotCandidates(mb, admissionMemory, gArena, strArena, candChars, parkedCandidates,
        /*skipCommTwins=*/true, /*recursionStatus=*/false);
}

/// @brief Return whether @p atom is a positive flat compound goal core.
///
/// @details
/// Thin façade over `AdmissionPolicy::isPositiveCompoundCore` for collaborators
/// (such as `GoalBacktrack`) that hold `IntegrationProcessor&` without holding
/// `AdmissionPolicy&`.
///
/// @param atom Candidate flat atom text.
/// @return True iff @p atom satisfies `AdmissionPolicy::isPositiveCompoundCore`.
/// @invariant Pure read; allocates nothing.
/// @see AdmissionPolicy::isPositiveCompoundCore, GoalBacktrack::searchParkedCatchers.
bool IntegrationProcessor::isPositiveCompoundGoalCore(StrSpan atom) const {
    return admissionPolicy.isPositiveCompoundCore(atom);
}

/// @brief Return whether @p expression holds at or above @p scopeId modulo equivalence classes.
///
/// @details
/// Thin façade over `EquivalenceQueries::elementKnownAtOrAbove` for collaborators
/// (such as `GoalBacktrack`) that hold `IntegrationProcessor&` without holding
/// `EquivalenceQueries&`.
///
/// @param expression Ground signed or positive statement text to check.
/// @param scopeId    Target validity scope identifier.
/// @param mb         Owning logical block.
/// @return True if and only if @p expression is known at @p scopeId or an ancestor.
/// @invariant Pure read modulo lazy scope-class initialization; allocates nothing.
/// @see EquivalenceQueries::elementKnownAtOrAbove, GoalBacktrack::searchParkedCatchers.
bool IntegrationProcessor::elementKnownAtOrAbove(StrSpan expression, NameId scopeId, Memory& mb) const {
    return equivalenceQueries.elementKnownAtOrAbove(expression, scopeId, mb);
}

/// @brief Collect active Route-4-eligible single-marker parked integration shapes.
///
/// @details
/// Scans `mb.overallHashMemory.rejectedMapIntegration` in active non-closed,
/// non-hypothetical scopes for positive flat single-`marker` keys (excluding
/// `u_`, `marker1`, `marker2`, and `pi_`) holding either at least one ordinary
/// record (`(flags() & (kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly)) == 0`)
/// or a positive compound whose `marker` sits at a `uniquely_definable` slot.
/// Appends predicate bytes into @p textBuf and descriptors into @p shapesOut.
///
/// @param mb        Owning logical block.
/// @param textBuf   Scratch-backed character buffer storing predicate slices.
/// @param shapesOut Output vector populated with visible parked-shape descriptors.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts non-zero map keys.
/// @see GoalBacktrack::seedAndSearch, GoalBacktrack::searchParkedCatchers.
void IntegrationProcessor::collectOrdinaryParkedIntegrationShapes(const Memory& mb,
        PagedVector<char>& textBuf, PagedVector<ParkedIntegrationShape>& shapesOut) const {
    ScratchArena& gArena = workerGenScratch();
    const auto& parks = mb.overallHashMemory.rejectedMapIntegration;
    const int32_t parkN = parks.count();
    for (int32_t id = 1; id <= parkN; ++id) {
        const int32_t runN = parks.runLen(id);
        if (runN == 0) continue;
        const int64_t pk = parks.keyAt(id);
        const int32_t keyId = static_cast<int32_t>(static_cast<uint64_t>(pk) >> 32);
        const NameId scopeId = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(pk)));
        assert(keyId > 0 && scopeId != 0
            && "collectOrdinaryParkedIntegrationShapes: rejectedMapIntegration entry must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, scopeId)) continue;
        const StrSpan keyView = mb.templateInterner.decodeView(keyId);
        if (!phase3IsFlatAtom(keyView)) continue;
        const bool isCompound = admissionPolicy.isPositiveCompoundCore(keyView);
        const bool isUniqDef = isCompound && MarkedPremiseGroups::markerAtUniquelyDefinable(definitions, keyView);
        bool hasOrdinaryRecord = false;
        if (!isUniqDef) {
            for (int32_t r = 0; r < runN; ++r) {
                const ArenaOffset peekMark = gArena.cursor();
                int32_t blen = 0;
                const char* bptr = parks.peekRecordBytes(id, r, blen, gArena);
                const RejectedIntegrationValueBlobView view(bptr, blen);
                const bool ordinary = (view.flags() & (kRejectedFlagDoubleMarkerOnly | kRejectedFlagStepValueOnly)) == 0;
                gArena.popTo(peekMark);
                if (ordinary) {
                    hasOrdinaryRecord = true;
                    break;
                }
            }
            if (!hasOrdinaryRecord) continue;
        }
        const StrSpan pred = extractExpressionSpan(keyView);
        if (pred.empty()) continue;
        bool negated = false;
        int32_t arity = 0;
        int32_t markerSlot = -1;
        StrSpan keyArgs[ExecutionParameters::MAX_ARITY];
        if (!phase3ParseSingleMarkerAtom(keyView, /*allowNegated=*/false, /*rejectPiAndU=*/true,
                negated, arity, markerSlot, keyArgs)) {
            continue;
        }
        (void)negated;
        const PagedCharSlice predSlice = phase3AppendSlice(textBuf, pred);
        shapesOut.push_back(ParkedIntegrationShape{
            scopeId, arity, markerSlot, isCompound, isUniqDef, predSlice.off, predSlice.len
        });
    }
}

/// @brief Serve one single-marker parked integration witness demand if eligible and parked.
///
/// @details
/// Checks generation and secondary-variable witness budgets, rejects
/// `WitnessNameKind::Test` non-marker arguments, checks `knownValueAtOutput`
/// and `admissionSetIntegration` (setting @p settledOut when the output is
/// already named or the demand is already admitted), and otherwise calls
/// `phase3TryFileIntegrationDemand` with `requireMailGrowth = true`.
///
/// @param mb         Owning logical block (single-threaded seam).
/// @param markedKey  Canonical single-`marker` atom text.
/// @param scope      Target validity scope id (non-zero, asserted).
/// @param scopeText  Decoded text of @p scope.
/// @param markerSlot Zero-based slot index of `"marker"` inside @p markedKey.
/// @param settledOut Receives `true` when `knownValueAtOutput` already settles
///                   the output or @p markedKey is already present in
///                   `admissionSetIntegration`.
/// @return True iff internal mail grew from replaying a parked witness.
/// @invariant Zero heap allocation; asserts `scope != 0`.
/// @see GoalBacktrack::drainCatcherFirings, GoalBacktrack::reviewAtPhase3End.
bool IntegrationProcessor::tryServeParkedIntegrationWitness(Memory& mb, StrSpan markedKey,
        NameId scope, StrSpan scopeText, int32_t markerSlot, bool& settledOut) {
    assert(scope != 0 && "tryServeParkedIntegrationWitness: scope must be non-zero");
    settledOut = false;
    if (!phase3WithinWitnessBudgets(admissionPolicy, parameters, mb, markedKey, scope, 0, 0)) {
        return false;
    }
    StrSpan args[ExecutionParameters::MAX_ARITY];
    const int32_t arity = getArgsSpans(markedKey, args, ExecutionParameters::MAX_ARITY);
    assert(markerSlot >= 0 && markerSlot < arity
        && "tryServeParkedIntegrationWitness: markerSlot out of range");
    for (int32_t a = 0; a < arity; ++a) {
        if (a != markerSlot && classifyWitnessName(args[a], false).kind == WitnessNameKind::Test) {
            return false;
        }
    }
    ScratchArena& strArena = workerStringScratch();
    ScratchScope frame(strArena);
    ScratchString settledVal;
    if (knownValueAtOutput(markedKey, markerSlot, mb, scope, strArena, settledVal)) {
        settledOut = true;
        return false;
    }
    if (canonicalTemplates.canonicalTemplatePresent(
            mb, mb.overallHashMemory.admissionSetIntegration,
            mb.lbMemory.canonicalUses.integrationSetMatches, markedKey, scopeText)) {
        settledOut = true;
        return false;
    }
    return phase3TryFileIntegrationDemand(mb, canonicalTemplates, rejectedSourceReplay,
        strArena, markedKey, scopeText, scope, /*requireMailGrowth=*/true);
}

/// @brief Serve stalled integration-route demands from held equality-introduction
///        rules and their visible one-premise consumers at Phase-3 quiescence.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `demandGoalTargetAlgebraOperands` (and before
/// `prepareGoalRuleImplicationReductios` and `GoalBacktrack::seedAndSearch`) in
/// hash-engine blocks only (`D-996`). Scans held `EqualityIntroduction`
/// rules in `mb.equalityIntroductionLevels` whose bound variables each equate
/// to one fixed constant, discovers the rule's direct ground OR head and any
/// concrete target fact derived by visible one-premise consumers in
/// `mb.overallHashMemory.originals`, and matches them against active integration
/// demands in `mb.overallHashMemory.admissionMapIntegration` (matching open
/// `marker` / `marker1` / `marker2` slots and equivalence-class equalities).
///
/// When a demand's exact scope does not yet satisfy the equality constraints,
/// checks an active integration trial scope (`ScopeSyntax::atOrBelowIntegrationTrial`)
/// strictly below the demand scope (excluding usefulness `is_useful` scopes and
/// positive-product contradiction scopes) sharing its `innermostGoalScope`, and
/// otherwise falls back deterministically (`I-84`) to active leaf live `_ordis_`
/// disintegration branches strictly below the demand scope sharing its
/// `StatementKnowledge::innermostGoalScope`. For each matched scope where the
/// target fact is not yet known, reuses existing valid equality class-mates
/// within `maxIterationNumberVariable` (distinct from other chosen/fixed head
/// arguments per `I-407` and checking non-diagonal premise equalities known
/// at/above the scope) or deposits only the missing variable copies
/// `(=[c,c_copy])` (enforcing `I-327` against non-`(1)` anchor constants)
/// after staging the exact equality-introduction instance through
/// `RejectedSourceReplay::stageEqualityIntroductionAtScope` (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; hash engine only; copies spans before interning (`I-3`);
///            sorted deterministically (`I-84`).
/// @see RejectedSourceReplay::stageEqualityIntroductionAtScope,
///      DisintegrationProcessor::depositVariableCopyEquality,
///      Prover::performElemPhase3.
void IntegrationProcessor::demandGoalEqualityIntroductions(Memory& mb) {
    if (parameters.inference_engine != InferenceEngine::hash
        || !mb.isActive || mb.contradictionRegistered()
        || parameters.ban_disintegration || parameters.compressor_mode
        || parameters.skip_eq_classes
        || !DemandBuiltRuleRegistry::instance().hasEqualityIntroductions()
        || mb.equalityIntroductionLevels.count() == 0
        || mb.overallHashMemory.admissionMapIntegration.empty()
        || (mb.intToBeProved.empty() && !mb.primedForContradiction)) {
        return;
    }

    RT_SCOPE_HERE("PH3_GOAL_EQUALITY_INTRO_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> textBuf(&gArena, &dirty);

    // Stage 1: Collect held EqualityIntroduction rules whose every bound variable
    // equates cleanly to one fixed constant across all equality premises.
    struct HeldEqRule {
        const DemandBuiltRule* rule;
        NameId ruleScopeId;
        PagedCharSlice scopeSlice;
        PagedCharSlice ruleSlice;
        PagedCharSlice targetConsts[kDemandBuiltBoundCap];
        int32_t premVars[kDemandBuiltPremiseCap];
    };
    PagedVector<HeldEqRule> heldRules(&gArena, &dirty);
    const int32_t lvlCount = mb.equalityIntroductionLevels.count();
    for (int32_t id = 1; id <= lvlCount; ++id) {
        const int64_t key = mb.equalityIntroductionLevels.keyAt(id);
        const int32_t textId = static_cast<int32_t>(static_cast<uint64_t>(key) >> 32);
        const int32_t scopeStateId = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(key)));
        assert(textId > 0 && scopeStateId > 0
            && "demandGoalEqualityIntroductions: equalityIntroductionLevels entry must be non-zero");
        if (mb.expandedImplications.lookup(LbStatePairKey{ textId, scopeStateId }) == 0) {
            continue;
        }
        const StrSpan ruleText = mb.lbStateInterner.decodeView(textId);
        const StrSpan scopeText = mb.lbStateInterner.decodeView(scopeStateId);
        const DemandBuiltRule* rule = DemandBuiltRuleRegistry::instance().find(ruleText);
        assert(rule != nullptr && rule->kind == DemandBuiltKind::EqualityIntroduction
            && "demandGoalEqualityIntroductions: held entry must resolve to registered EqualityIntroduction");
        const NameId ruleScopeId = mb.nameMap.lookup(scopeText);
        assert(ruleScopeId != 0
            && "demandGoalEqualityIntroductions: live expandedImplications scope must be minted");
        if (phase3ScopeClosedIgnoringTrial(mb, ruleScopeId)) {
            continue;
        }
        assert(rule->boundCount >= 0 && rule->boundCount <= kDemandBuiltBoundCap
            && rule->premiseCount > 0 && rule->premiseCount <= kDemandBuiltPremiseCap
            && "demandGoalEqualityIntroductions: equality introduction bounds out of contract");
        if (rule->boundCount == 0) continue;

        StrSpan boundTargets[kDemandBuiltBoundCap];
        int32_t premVarMap[kDemandBuiltPremiseCap];
        bool ruleValid = true;
        for (int32_t p = 0; p < rule->premiseCount; ++p) {
            const StrSpan prem = rule->sliceSpan(rule->premises[p]);
            assert(!prem.empty() && prem.ptr[0] == '('
                && equalSpans(extractExpressionSpan(prem), StrSpan("=", 1))
                && "demandGoalEqualityIntroductions: equality introduction premise must be positive equality");
            StrSpan eqArgs[ExecutionParameters::MAX_ARITY];
            const int32_t eqArgN = getArgsSpans(prem, eqArgs, ExecutionParameters::MAX_ARITY);
            assert(eqArgN == 2
                && "demandGoalEqualityIntroductions: equality premise must have two arguments");
            const auto findBound = [&](StrSpan tok) -> int32_t {
                for (int32_t b = 0; b < rule->boundCount; ++b) {
                    if (equalSpans(rule->sliceSpan(rule->bound[b]), tok)) return b;
                }
                return -1;
            };
            const int32_t b0 = findBound(eqArgs[0]);
            const int32_t b1 = findBound(eqArgs[1]);
            if ((b0 >= 0) == (b1 >= 0)) {
                ruleValid = false;
                break;
            }
            const int32_t bIdx = (b0 >= 0) ? b0 : b1;
            const StrSpan other = (b0 >= 0) ? eqArgs[1] : eqArgs[0];
            const StrSpan cVal = demandBuiltArgumentCore(other);
            if (cVal.empty()) {
                ruleValid = false;
                break;
            }
            if (boundTargets[bIdx].empty()) {
                boundTargets[bIdx] = cVal;
            } else if (!equalSpans(boundTargets[bIdx], cVal)) {
                ruleValid = false;
                break;
            }
            premVarMap[p] = bIdx;
        }
        if (!ruleValid) continue;
        for (int32_t b = 0; b < rule->boundCount; ++b) {
            if (boundTargets[b].empty()) {
                ruleValid = false;
                break;
            }
        }
        if (!ruleValid) continue;

        HeldEqRule entry{};
        entry.rule = rule;
        entry.ruleScopeId = ruleScopeId;
        entry.scopeSlice = phase3AppendSlice(textBuf, scopeText);
        entry.ruleSlice = phase3AppendSlice(textBuf, ruleText);
        for (int32_t b = 0; b < rule->boundCount; ++b) {
            entry.targetConsts[b] = phase3AppendSlice(textBuf, boundTargets[b]);
        }
        for (int32_t p = 0; p < rule->premiseCount; ++p) {
            entry.premVars[p] = premVarMap[p];
        }
        heldRules.push_back(entry);
    }
    if (heldRules.empty()) return;

    const int32_t heldN = heldRules.size();
    int32_t* heldOrder = phase3BuildSortedOrder(gArena, heldN, [&](int32_t a, int32_t b) {
        const int c = phase3CompareSlices(textBuf, heldRules[a].scopeSlice, heldRules[b].scopeSlice);
        if (c != 0) return c < 0;
        return phase3CompareSlices(textBuf, heldRules[a].ruleSlice, heldRules[b].ruleSlice) < 0;
    });

    // Stage 2: Collect active positive flat integration demands from admissionMapIntegration.
    struct IntegrationDemand {
        NameId scopeId;
        NameId goalScopeId;
        int32_t arity;
        PagedCharSlice scopeSlice;
        PagedCharSlice coreSlice;
        PagedCharSlice exprSlice;
    };
    PagedVector<IntegrationDemand> rawDemands(&gArena, &dirty);
    const auto& ami = mb.overallHashMemory.admissionMapIntegration;
    const int32_t amiN = ami.count();
    for (int32_t id = 1; id <= amiN; ++id) {
        if (ami.runLen(id) == 0) continue;
        const int64_t pk = ami.keyAt(id);
        const int32_t keyId = static_cast<int32_t>(static_cast<uint64_t>(pk) >> 32);
        const NameId scopeId = static_cast<NameId>(static_cast<uint32_t>(static_cast<uint64_t>(pk)));
        assert(keyId > 0 && scopeId != 0
            && "demandGoalEqualityIntroductions: admissionMapIntegration entry must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, scopeId)) {
            continue;
        }
        const StrSpan rawKey = mb.templateInterner.decodeView(keyId);
        if (rawKey.empty() || rawKey.ptr[0] != '(' || !phase3IsFlatAtom(rawKey)) continue;
        ScratchScope keyFrame(strArena);
        const ScratchString stripped = gl::DefinitionExpansion::removeUPrefixScratch(strArena, rawKey);
        const StrSpan expr(stripped);
        const StrSpan core = extractExpressionSpan(expr);
        StrSpan dArgs[ExecutionParameters::MAX_ARITY];
        const int32_t arity = getArgsSpans(expr, dArgs, ExecutionParameters::MAX_ARITY);
        if (core.empty() || arity <= 0) continue;
        rawDemands.push_back(IntegrationDemand{
            scopeId,
            StatementKnowledge::innermostGoalScope(mb, scopeId),
            arity,
            phase3AppendSlice(textBuf, mb.nameMap.decodeView(scopeId)),
            phase3AppendSlice(textBuf, core),
            phase3AppendSlice(textBuf, expr)
        });
    }
    if (rawDemands.empty()) return;

    const int32_t rawDemN = rawDemands.size();
    int32_t* demOrder = phase3BuildSortedOrder(gArena, rawDemN, [&](int32_t a, int32_t b) {
        int c = phase3CompareSlices(textBuf, rawDemands[a].scopeSlice, rawDemands[b].scopeSlice);
        if (c != 0) return c < 0;
        c = phase3CompareSlices(textBuf, rawDemands[a].coreSlice, rawDemands[b].coreSlice);
        if (c != 0) return c < 0;
        return phase3CompareSlices(textBuf, rawDemands[a].exprSlice, rawDemands[b].exprSlice) < 0;
    });
    const int32_t demN = phase3CompactSortedUnique(demOrder, rawDemN, [&](int32_t prev, int32_t cur) {
        return rawDemands[prev].scopeId == rawDemands[cur].scopeId
            && phase3CompareSlices(textBuf, rawDemands[prev].exprSlice, rawDemands[cur].exprSlice) == 0;
    });

    // Stage 3: Collect active leaf live _ordis_ disintegration branches.
    struct LeafBranch {
        NameId scopeId;
        NameId goalScopeId;
        PagedCharSlice scopeSlice;
    };
    PagedVector<NameId> rawLeafIds(&gArena, &dirty);
    phase3CollectLeafDisintegrationBranches(mb, gArena, /*excludeContraScopes=*/false, rawLeafIds);
    PagedVector<LeafBranch> leafBranches(&gArena, &dirty);
    for (int32_t i = 0; i < rawLeafIds.size(); ++i) {
        const NameId branchId = rawLeafIds[i];
        leafBranches.push_back(LeafBranch{
            branchId,
            StatementKnowledge::innermostGoalScope(mb, branchId),
            phase3AppendSlice(textBuf, mb.nameMap.decodeView(branchId))
        });
    }
    const int32_t leafN = leafBranches.size();
    int32_t* leafOrder = phase3BuildSortedOrder(gArena, leafN, [&](int32_t a, int32_t b) {
        return phase3CompareSlices(textBuf, leafBranches[a].scopeSlice, leafBranches[b].scopeSlice) < 0;
    });

    // Anchor metadata for checking I-327 before depositing any variable copy.
    const Memory* anchorOwner = &mb;
    while (anchorOwner->parentMemory != nullptr && anchorOwner->parentMemory->parentMemory != nullptr) {
        anchorOwner = anchorOwner->parentMemory;
    }
    const StrSpan anchorKey = anchorOwner->exprKeyView();
    const StaticCoreConfig* anchorCfg = nullptr;
    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
    int32_t anchorArgN = 0;
    if (startsWithSpan(anchorKey, "(Anchor", 7)) {
        anchorCfg = this->definitions.staticImage().coreConfig(extractExpressionSpan(anchorKey));
        assert(anchorCfg != nullptr
            && "demandGoalEqualityIntroductions: anchor block without CoreExpressionConfig");
        anchorArgN = getArgsSpans(anchorKey, anchorArgs, ExecutionParameters::MAX_ARITY);
    }
    const auto canCopyAnchorConst = [&](StrSpan c) -> bool {
        if (anchorCfg == nullptr) return true;
        for (int32_t a = 0; a < anchorArgN; ++a) {
            if (!equalSpans(anchorArgs[a], c)) continue;
            const StaticDefSetEntry* ds =
                gl::StaticDefinitionImage::findDefinitionSet(anchorCfg, a + 1);
            if (ds == nullptr || !equalSpans(ds->pattern, StrSpan("(1)", 3))) {
                return false;
            }
        }
        return true;
    };

    const StrSpan markerSpan("marker", 6);
    const StrSpan marker1Span("marker1", 7);
    const StrSpan marker2Span("marker2", 7);

    // Pre-collect live two-element flat consumer chain IDs whose premise predicate
    // matches some held rule head core once before the held-rule loop.
    PagedVector<StrSpan> heldHeadCores(&gArena, &dirty);
    for (int32_t ri = 0; ri < heldN; ++ri) {
        const HeldEqRule& hr = heldRules[heldOrder[ri]];
        const StrSpan headCore = extractExpressionSpan(hr.rule->sliceSpan(hr.rule->head));
        if (headCore.empty()) continue;
        bool seen = false;
        for (int32_t ci = 0; ci < heldHeadCores.size(); ++ci) {
            if (equalSpans(heldHeadCores[ci], headCore)) {
                seen = true;
                break;
            }
        }
        if (!seen) heldHeadCores.push_back(headCore);
    }
    PagedVector<int32_t> candidateConsumers(&gArena, &dirty);
    const auto& orig = mb.overallHashMemory.originals;
    const int32_t origN = orig.count();
    for (int32_t cid = 1; cid <= origN; ++cid) {
        if (orig.runLen(cid) == 0) continue;
        const IdVecKeyView kv = viewIdVecKey(orig.inner().keyAt(cid));
        if (kv.count() != 2) continue;
        const StrSpan prem = mb.ruleInterner.decodeView(kv.idAt(0));
        const StrSpan consHead = mb.ruleInterner.decodeView(kv.idAt(1));
        if (prem.empty() || prem.ptr[0] != '(' || !phase3IsFlatAtom(prem)) continue;
        if (consHead.empty() || consHead.ptr[0] != '(' || !phase3IsFlatAtom(consHead)) continue;
        const StrSpan premCore = extractExpressionSpan(prem);
        bool matchesHeldCore = false;
        for (int32_t ci = 0; ci < heldHeadCores.size(); ++ci) {
            if (equalSpans(heldHeadCores[ci], premCore)) {
                matchesHeldCore = true;
                break;
            }
        }
        if (matchesHeldCore) candidateConsumers.push_back(cid);
    }

    // Stage 4 & 5: Discover target facts for each held rule and serve matching demands.
    for (int32_t ri = 0; ri < heldN; ++ri) {
        const HeldEqRule& hr = heldRules[heldOrder[ri]];
        ScratchScope ruleFrame(strArena);
        StrSpan targetConsts[kDemandBuiltBoundCap];
        for (int32_t b = 0; b < hr.rule->boundCount; ++b) {
            targetConsts[b] = StrSpan(phase3CopySliceToScratch(strArena, textBuf, hr.targetConsts[b]));
        }

        char groundHeadBuf[kDemandBuiltTextCap];
        const int32_t groundHeadLen = instantiateDemandBuiltPart(
            *hr.rule, hr.rule->head, targetConsts, groundHeadBuf, kDemandBuiltTextCap);
        const StrSpan groundOrHead(groundHeadBuf, groundHeadLen);
        const StrSpan orCore = extractExpressionSpan(groundOrHead);
        StrSpan orArgs[ExecutionParameters::MAX_ARITY];
        const int32_t orArity = getArgsSpans(groundOrHead, orArgs, ExecutionParameters::MAX_ARITY);
        if (orCore.empty() || orArity <= 0) continue;

        // Collect fixed (non-bound) head constants to avoid I-407 distinct-binding collisions.
        const StrSpan ruleHeadSpan = hr.rule->sliceSpan(hr.rule->head);
        StrSpan rawHeadArgs[ExecutionParameters::MAX_ARITY];
        const int32_t rawHeadArgN = getArgsSpans(ruleHeadSpan, rawHeadArgs, ExecutionParameters::MAX_ARITY);
        StrSpan fixedHeadConsts[ExecutionParameters::MAX_ARITY];
        int32_t fixedHeadConstN = 0;
        for (int32_t ha = 0; ha < rawHeadArgN; ++ha) {
            if (hr.rule->boundIndex(rawHeadArgs[ha]) >= 0) continue;
            const StrSpan fc = demandBuiltArgumentCore(rawHeadArgs[ha]);
            if (!fc.empty()) fixedHeadConsts[fixedHeadConstN++] = fc;
        }

        struct TargetFact {
            NameId availScope;
            int32_t arity;
            PagedCharSlice availScopeSlice;
            PagedCharSlice coreSlice;
            PagedCharSlice factSlice;
        };
        ScratchScope tFrame(gArena);
        PagedVector<TargetFact> rawTargets(&gArena, &dirty);
        rawTargets.push_back(TargetFact{
            hr.ruleScopeId,
            orArity,
            hr.scopeSlice,
            phase3AppendSlice(textBuf, orCore),
            phase3AppendSlice(textBuf, groundOrHead)
        });

        for (int32_t ci = 0; ci < candidateConsumers.size(); ++ci) {
            const int32_t cid = candidateConsumers[ci];
            const IdVecKeyView kv = viewIdVecKey(orig.inner().keyAt(cid));
            const StrSpan prem = mb.ruleInterner.decodeView(kv.idAt(0));
            const StrSpan consHead = mb.ruleInterner.decodeView(kv.idAt(1));
            if (!equalSpans(extractExpressionSpan(prem), orCore)) continue;

            StrSpan premArgs[ExecutionParameters::MAX_ARITY];
            if (getArgsSpans(prem, premArgs, ExecutionParameters::MAX_ARITY) != orArity) continue;

            ScratchScope matchFrame(strArena);
            StrReplacement bind[ExecutionParameters::MAX_ARITY];
            int32_t bindN = 0;
            if (!phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                    premArgs, orArgs, orArity, hr.ruleScopeId, bind, bindN, ExecutionParameters::MAX_ARITY)) {
                continue;
            }
            StrSpan rawConsArgs[ExecutionParameters::MAX_ARITY];
            const int32_t subArgN = getArgsSpans(consHead, rawConsArgs, ExecutionParameters::MAX_ARITY);
            if (subArgN <= 0) continue;
            StrSpan subArgs[ExecutionParameters::MAX_ARITY];
            bool allConcrete = true;
            for (int32_t a = 0; a < subArgN; ++a) {
                if (!phase3ResolveArgBare(rawConsArgs[a], bind, bindN, subArgs[a])) {
                    allConcrete = false;
                    break;
                }
            }
            if (!allConcrete) continue;

            const StrSpan tCore = extractExpressionSpan(consHead);
            if (tCore.empty()) continue;
            const ScratchString targetFact = phase3BuildFlatAtom(strArena, tCore, subArgs, subArgN);
            const StrSpan targetSpan(targetFact);

            const int32_t ownerN = orig.runLen(cid);
            for (int32_t o = 0; o < ownerN; ++o) {
                const RuleOwner owner = readRuleOwnerAt(orig, cid, o);
                const NameId consScope = static_cast<NameId>(static_cast<uint64_t>(owner) & 0xffffffffu);
                assert(consScope != 0
                    && "demandGoalEqualityIntroductions: consumer rule owner scope must be non-zero");
                if (phase3ScopeClosedIgnoringTrial(mb, consScope)) {
                    continue;
                }
                NameId availScope = 0;
                if (phase3IsRowVisibleAt(mb, hr.ruleScopeId, consScope)) {
                    availScope = consScope;
                } else if (phase3IsRowVisibleAt(mb, consScope, hr.ruleScopeId)) {
                    availScope = hr.ruleScopeId;
                } else {
                    continue;
                }
                rawTargets.push_back(TargetFact{
                    availScope,
                    subArgN,
                    phase3AppendSlice(textBuf, mb.nameMap.decodeView(availScope)),
                    phase3AppendSlice(textBuf, tCore),
                    phase3AppendSlice(textBuf, targetSpan)
                });
            }
        }

        const int32_t rawTargN = rawTargets.size();
        int32_t targN = 0;
        int32_t* targOrder = phase3SortDedupByComparator(gArena, rawTargN, targN,
            [&](int32_t a, int32_t b) {
                const int c = phase3CompareSlices(textBuf, rawTargets[a].availScopeSlice, rawTargets[b].availScopeSlice);
                if (c != 0) return c;
                return phase3CompareSlices(textBuf, rawTargets[a].factSlice, rawTargets[b].factSlice);
            });

        for (int32_t ti = 0; ti < targN; ++ti) {
            const TargetFact& tf = rawTargets[targOrder[ti]];
            ScratchScope tfFrame(strArena);
            const ScratchString tfFact = phase3CopySliceToScratch(strArena, textBuf, tf.factSlice);
            StrSpan tArgs[ExecutionParameters::MAX_ARITY];
            const int32_t tArgN = getArgsSpans(StrSpan(tfFact), tArgs, ExecutionParameters::MAX_ARITY);
            assert(tArgN == tf.arity
                && "demandGoalEqualityIntroductions: target arity mismatch");

            for (int32_t di = 0; di < demN; ++di) {
                const IntegrationDemand& dem = rawDemands[demOrder[di]];
                if (dem.arity != tf.arity
                    || phase3CompareSlices(textBuf, dem.coreSlice, tf.coreSlice) != 0) {
                    continue;
                }
                ScratchScope demFrame(strArena);
                const ScratchString demExpr = phase3CopySliceToScratch(strArena, textBuf, dem.exprSlice);
                StrSpan dArgs[ExecutionParameters::MAX_ARITY];
                const int32_t dArgN = getArgsSpans(StrSpan(demExpr), dArgs, ExecutionParameters::MAX_ARITY);
                assert(dArgN == dem.arity
                    && "demandGoalEqualityIntroductions: demand arity mismatch");

                const auto tryServeAtScope = [&](NameId S) -> bool {
                    for (int32_t a = 0; a < tf.arity; ++a) {
                        if (equalSpans(dArgs[a], markerSpan) || equalSpans(dArgs[a], marker1Span)
                            || equalSpans(dArgs[a], marker2Span)) {
                            continue;
                        }
                        if (!phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                                dArgs[a], tArgs[a], S)) {
                            return false;
                        }
                    }
                    if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(tfFact), S, mb)) {
                        return true;
                    }

                    canonicalizer.initializeCanonicalScope(mb, S);
                    const int32_t bucketId = mb.canonicalEquivalenceClassesMap.lookup(S);

                    ScratchScope resolveFrame(strArena);
                    StrSpan values[kDemandBuiltBoundCap];
                    bool needCopy[kDemandBuiltBoundCap] = {};
                    StrSpan chosenPrems[kDemandBuiltPremiseCap];
                    int32_t chosenPremN = 0;
                    DirtyState clsDirty = DirtyState::Clean;

                    const auto conflictsWithAssignedOrFixed = [&](StrSpan cand, int32_t curB) -> bool {
                        for (int32_t j = 0; j < curB; ++j) {
                            if (equalSpans(values[j], cand)) return true;
                        }
                        for (int32_t k = 0; k < hr.rule->boundCount; ++k) {
                            if (equalSpans(targetConsts[k], cand)) return true;
                        }
                        for (int32_t fk = 0; fk < fixedHeadConstN; ++fk) {
                            if (equalSpans(fixedHeadConsts[fk], cand)) return true;
                        }
                        return false;
                    };

                    for (int32_t b = 0; b < hr.rule->boundCount; ++b) {
                        const StrSpan c = targetConsts[b];
                        const NameId cId = mb.nameMap.lookup(c);
                        bool foundMate = false;

                        if (bucketId != 0 && cId != 0) {
                            ScratchScope clsFrame(gArena);
                            PagedVector<char> mateTextBuf(&gArena, &clsDirty);
                            PagedVector<PagedCharSlice> mates(&gArena, &clsDirty);

                            const int32_t classCount = mb.canonicalEquivalenceClassesMap.runLen(bucketId);
                            for (int32_t ci = 0; ci < classCount; ++ci) {
                                int32_t blen = 0;
                                const char* bp = mb.canonicalEquivalenceClassesMap.peekRecordBytes(
                                    bucketId, ci, blen, gArena);
                                const EquivalenceClassView view{ bp, blen };
                                if (!classHasMember(view, cId)) continue;
                                for (int32_t k = 0; k < view.memberCount(); ++k) {
                                    const NameId mId = view.memberId(k);
                                    if (mId == cId) continue;
                                    const StrSpan mView = mb.nameMap.decodeView(mId);
                                    if (admissionPolicy.extractMaxIterationNumber(mView)
                                            > parameters.maxIterationNumberVariable
                                        || conflictsWithAssignedOrFixed(mView, b)) {
                                        continue;
                                    }
                                    mates.push_back(phase3AppendSlice(mateTextBuf, mView));
                                }
                                break;
                            }
                            const int32_t mateN = mates.size();
                            if (mateN > 0) {
                                int32_t* mateOrder = phase3BuildSortedOrder(gArena, mateN, [&](int32_t a, int32_t d) {
                                    return phase3CompareSlices(mateTextBuf, mates[a], mates[d]) < 0;
                                });
                                for (int32_t mi = 0; mi < mateN; ++mi) {
                                    const ArenaOffset mateMark = strArena.cursor();
                                    const ScratchString mStr =
                                        phase3CopySliceToScratch(strArena, mateTextBuf, mates[mateOrder[mi]]);
                                    const StrSpan mSpan(mStr);
                                    StrSpan premValues[kDemandBuiltBoundCap];
                                    for (int32_t k = 0; k < hr.rule->boundCount; ++k) premValues[k] = targetConsts[k];
                                    premValues[b] = mSpan;

                                    StrSpan candPrems[kDemandBuiltPremiseCap];
                                    int32_t candPremN = 0;
                                    bool allKnown = true;
                                    for (int32_t p = 0; p < hr.rule->premiseCount; ++p) {
                                        if (hr.premVars[p] != b) continue;
                                        char premBuf[kDemandBuiltTextCap];
                                        const int32_t premLen = instantiateDemandBuiltPart(
                                            *hr.rule, hr.rule->premises[p], premValues, premBuf, kDemandBuiltTextCap);
                                        const StrSpan premSpan(premBuf, premLen);
                                        const NameId eqId = mb.nameMap.lookup(premSpan);
                                        if (eqId == 0 || !StatementKnowledge::ancestorKnown(mb, eqId, S, true)) {
                                            allKnown = false;
                                            break;
                                        }
                                        bool dup = false;
                                        for (int32_t cp = 0; cp < chosenPremN; ++cp) {
                                            if (equalSpans(chosenPrems[cp], premSpan)) { dup = true; break; }
                                        }
                                        for (int32_t cp = 0; cp < candPremN && !dup; ++cp) {
                                            if (equalSpans(candPrems[cp], premSpan)) { dup = true; break; }
                                        }
                                        if (dup) { allKnown = false; break; }
                                        const ScratchString premCopy =
                                            ScratchString::copyFrom(strArena, premSpan.ptr, premSpan.len);
                                        candPrems[candPremN++] = StrSpan(premCopy);
                                    }
                                    if (allKnown) {
                                        values[b] = mSpan;
                                        needCopy[b] = false;
                                        for (int32_t cp = 0; cp < candPremN; ++cp) {
                                            chosenPrems[chosenPremN++] = candPrems[cp];
                                        }
                                        foundMate = true;
                                        break;
                                    }
                                    strArena.popTo(mateMark);
                                }
                            }
                        }

                        if (foundMate) continue;

                        if (admissionPolicy.extractMaxIterationNumber(c)
                                > parameters.maxIterationNumberVariable) {
                            return false;
                        }
                        if (!canCopyAnchorConst(c)) return false;
                        if (mb.sharedPremiseBlock && S == NameMap::MAIN_ID
                            && isBlockAnchorArgument(mb, c)) {
                            return false;
                        }

                        const ScratchString copyName = concatScratch(strArena, { c, StrSpan("_copy", 5) });
                        const StrSpan copySpan(copyName);
                        if (conflictsWithAssignedOrFixed(copySpan, b)) return false;
                        StrSpan premValues[kDemandBuiltBoundCap];
                        for (int32_t k = 0; k < hr.rule->boundCount; ++k) premValues[k] = targetConsts[k];
                        premValues[b] = copySpan;
                        for (int32_t p = 0; p < hr.rule->premiseCount; ++p) {
                            if (hr.premVars[p] != b) continue;
                            char premBuf[kDemandBuiltTextCap];
                            const int32_t premLen = instantiateDemandBuiltPart(
                                *hr.rule, hr.rule->premises[p], premValues, premBuf, kDemandBuiltTextCap);
                            const StrSpan premSpan(premBuf, premLen);
                            for (int32_t cp = 0; cp < chosenPremN; ++cp) {
                                if (equalSpans(chosenPrems[cp], premSpan)) return false;
                            }
                            const ScratchString keepPrem =
                                ScratchString::copyFrom(strArena, premSpan.ptr, premSpan.len);
                            chosenPrems[chosenPremN++] = StrSpan(keepPrem);
                        }

                        const ScratchString eqName = concatScratch(strArena, {
                            StrSpan("(=[", 3), c, StrSpan(",", 1), copySpan, StrSpan("])", 2)
                        });
                        const NameId eqId = mb.nameMap.lookup(StrSpan(eqName));
                        const bool eqKnown = (eqId != 0)
                            && StatementKnowledge::ancestorKnown(mb, eqId, S, true);
                        values[b] = copySpan;
                        needCopy[b] = !eqKnown;
                    }

                    char headInstBuf[kDemandBuiltTextCap];
                    const int32_t headInstLen = instantiateDemandBuiltPart(
                        *hr.rule, hr.rule->head, values, headInstBuf, kDemandBuiltTextCap);
                    const StrSpan headInst(headInstBuf, headInstLen);
                    const NameId headId = mb.nameMap.lookup(headInst);
                    if (headId != 0
                        && mb.equalityIntroductionRequests.lookup(packStatementKey(headId, S)) != 0) {
                        return true;
                    }

                    const StrSpan scopeView = mb.nameMap.decodeView(S);
                    const ScratchString scopeCopy =
                        ScratchString::copyFrom(strArena, scopeView.ptr, scopeView.len);
                    StrSpan valuesCopy[kDemandBuiltBoundCap];
                    StrSpan targetConstsCopy[kDemandBuiltBoundCap];
                    for (int32_t b = 0; b < hr.rule->boundCount; ++b) {
                        const ScratchString vc =
                            ScratchString::copyFrom(strArena, values[b].ptr, values[b].len);
                        valuesCopy[b] = StrSpan(vc);
                        const ScratchString tc =
                            ScratchString::copyFrom(strArena, targetConsts[b].ptr, targetConsts[b].len);
                        targetConstsCopy[b] = StrSpan(tc);
                    }

                    // Stage before depositing copies so re-entrant admission of a variable copy equality
                    // cannot pre-populate equalityIntroductionRequests and trip assert(staged).
                    const bool staged = rejectedSourceReplay.stageEqualityIntroductionAtScope(
                        mb, *hr.rule, valuesCopy, S);
                    assert(staged
                        && "demandGoalEqualityIntroductions: unrequested equality introduction must stage");
                    (void)staged;
                    const int lvRun[1] = { mb.level };
                    for (int32_t b = 0; b < hr.rule->boundCount; ++b) {
                        if (!needCopy[b]) continue;
                        disintegrationProcessor.depositVariableCopyEquality(
                            mb, targetConstsCopy[b], StrSpan(scopeCopy), lvRun, 1);
                    }
                    mb.mutatedThisBurst = true;
                    return true;
                };

                const NameId demGoal = dem.goalScopeId;
                bool handledAtDemand = false;
                if (phase3IsRowVisibleAt(mb, tf.availScope, dem.scopeId)) {
                    handledAtDemand = tryServeAtScope(dem.scopeId);
                } else if (mb.nameMap.isStrictAncestor(dem.scopeId, tf.availScope)
                    && ScopeSyntax::atOrBelowIntegrationTrial(mb.nameMap, tf.availScope)
                    && !ScopeSyntax::hasPositiveContradictionBelow(mb.nameMap, tf.availScope, dem.scopeId,
                        mb.stepHeadContradictionScope)
                    && StatementKnowledge::innermostGoalScope(mb, tf.availScope) == demGoal) {
                    handledAtDemand = tryServeAtScope(tf.availScope);
                }
                if (!handledAtDemand) {
                    for (int32_t bi = 0; bi < leafN; ++bi) {
                        const LeafBranch& lb = leafBranches[leafOrder[bi]];
                        if (lb.goalScopeId != demGoal) continue;
                        if (!mb.nameMap.isStrictAncestor(dem.scopeId, lb.scopeId)) continue;
                        if (!phase3IsRowVisibleAt(mb, tf.availScope, lb.scopeId)) continue;
                        tryServeAtScope(lb.scopeId);
                    }
                }
            }
        }
    }
}

/// @brief Open positive-product contradiction reductios at Phase-3 quiescence when
///        a visible goal-concluding rule (or a two-hop chain when one hop opens nothing)
///        lacks one ground named positive implication premise.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `demandGoalEqualityIntroductions` in hash-engine blocks only
/// (`D-997`, extended by
/// `D-997-two-hop`, tightened by
/// `D-1183`,
/// `D-1184`, and
/// `D-1260`). Scans active open positive flat
/// compound goals from `mb.intToBeProved` outside contradiction scopes, prefilters
/// candidate Depth-1 and bridged Depth-2 rules into `wantedPreds` (`D-1258`), and matches
/// visible goal-concluding rules from the block's `originals` or `theoremStore`.
///
/// At depth 1, when all non-missing premises of such a rule (including up to one
/// `main`-scope anchor) are satisfied at or above the goal scope (up to canonical
/// equivalence classes) and every argument of the sole missing slot resolves to a
/// ground term whose named (`!isNumberedCompilationName`) positive `implication`-category
/// atom is already bound by the goal head and anchor and is settled neither
/// positively nor negatively at or above the goal scope,
/// deterministically opens `contradiction_(expr)` via
/// `ImplicationSubproofs::preparePositiveCompoundContradiction`. Simultaneously collects
/// single missing ground non-named-implication positive compound subgoals that are
/// either head-and-anchor bound or bridged to another non-anchor head variable through
/// singleton-free side premises (`phase3Depth1SubgoalSlotBridged`) and are
/// settled neither positively nor negatively at or above the goal scope; if depth 1
/// prepares no new reductio, chains lazily one hop through those unique subgoals and
/// opens any missing ground named positive implication reductios whose arguments are
/// already bound by the intermediate subgoal head and anchor and are settled neither
/// positively nor negatively at or above the goal scope (`0%` heap).
///
/// @param mb The active block reaching quiescence (single-logical-block Phase 3 seam).
/// @return (void)
/// @invariant Zero heap; hash engine only; copies spans before interning (`I-3`);
///            sorted deterministically (`I-84`).
/// @see ImplicationSubproofs::preparePositiveCompoundContradiction,
///      AdmissionPolicy::isNamedPositiveImplicationCore,
///      AdmissionPolicy::isPositiveCompoundCore,
///      Prover::performElemPhase3.
void IntegrationProcessor::prepareGoalRuleImplicationReductios(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.inference_engine != InferenceEngine::hash
        || parameters.ban_disintegration || parameters.compressor_mode
        || parameters.skip_eq_classes
        || mb.intToBeProved.empty()
        || implicationSubproofs.ownGoalsSettled(mb)) {
        return;
    }

    RT_SCOPE_HERE("PH3_GOAL_RULE_IMPLICATION_REDUCTIO_BODY");
    ensureOriginalsHeadIndexBuilt(mb);

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> textBuf(&gArena, &dirty);

    // Stage 1: Collect active open positive flat compound goals outside contradiction scopes.
    PagedVector<Phase3OpenGoal> rawGoals(&gArena, &dirty);
    int32_t* goalOrder = nullptr;
    int32_t uniqueGoalN = 0;
    phase3CollectOpenCompoundGoals(mb, admissionPolicy, equivalenceQueries, gArena, strArena,
        textBuf, /*includePrimedContra=*/false, /*excludeContraScopes=*/true,
        Phase3GoalSortMode::ScopeGoal, rawGoals, goalOrder, uniqueGoalN);
    if (uniqueGoalN == 0) return;

    PagedVector<Phase3MainAnchorIds> mainAnchors(&gArena, &dirty);
    phase3CollectMainAnchorIds(mb, mainAnchors);

    const Phase3StoreView store = phase3ResolveTheoremStore(mb);
    const auto& ownHeadIndex = mb.overallHashMemory.originalsHeadIndex;
    assert(ownHeadIndex.built()
        && "prepareGoalRuleImplicationReductios: block head index must be built");

    // Stage 1.5: Prefilter visible Depth-1 and bridged Depth-2 implication-reductio
    // rules before Stage 3 builds per-scope Phase3CanonTable views (D-1258, D-1260).
    ColdHashSet<PodKeyStore<int64_t>> wantedPreds(&gArena, &dirty);
    {
        struct PreD2Target {
            PagedCharSlice predSlice;
            int32_t arity;
        };
        PagedVector<char> preChars(&gArena, &dirty);
        ColdHashSet<BytesKeyStore> d2PredIds(&gArena, &dirty);
        ColdHashSet<PodKeyStore<int64_t>> d2Seen(&gArena, &dirty);
        PagedVector<PreD2Target> d2Targets(&gArena, &dirty);
        const StrSpan markerSpan("marker", 6);
        const StrSpan subproofSpan("_subproof_", 10);
        bool anyDepth1Candidate = false;

        const auto inspectPreChain = [&](const Memory& src, bool fromStore, int32_t chainId,
                StrSpan headPred, int32_t headArity, bool allowSubgoals, NameId scopeFilter) {
            if (fromStore) {
                if (!phase3StoreChainAllowed(mb, store, chainId)) return;
            } else if (!phase3LocalChainVisible(mb, chainId, scopeFilter, Phase3OwnerFilter::ActiveNonHypo)) {
                return;
            }
            const IdVecKeyView kv = phase3ChainKeyView(src, chainId);
            const int32_t count = kv.count();
            if (count < 2) return;
            assert(count <= ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS
                && "prepareGoalRuleImplicationReductios: chain exceeds MAX_RULE_CHAIN_ELEMENTS");
            const int32_t premiseN = count - 1;
            const StrSpan rawHead = src.ruleInterner.decodeView(kv.idAt(premiseN));
            if (!phase3IsFlatAtom(rawHead) || rawHead.ptr[0] != '(') return;
            if (!equalSpans(extractExpressionSpan(rawHead), headPred)) return;
            StrSpan rawHeadArgs[ExecutionParameters::MAX_ARITY];
            if (getArgsSpans(rawHead, rawHeadArgs, ExecutionParameters::MAX_ARITY) != headArity) return;

            int32_t anchorIdx = -1;
            StrSpan ancArgs[ExecutionParameters::MAX_ARITY];
            int32_t ancArgN = 0;
            int32_t nonAnchorN = 0;
            Phase3ParsedPremise prePrems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            uint8_t preIsNamedImp[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
            uint8_t preIsRawSubgoal[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
            uint8_t preSlotQualifies[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};

            for (int32_t k = 0; k < premiseN; ++k) {
                const StrSpan elem = src.ruleInterner.decodeView(kv.idAt(k));
                if (AdmissionPolicy::isAnchorSpan(elem)) {
                    if (anchorIdx >= 0) return;
                    anchorIdx = k;
                    ancArgN = getArgsSpans(elem, ancArgs, ExecutionParameters::MAX_ARITY);
                    assert(ancArgN >= 0 && ancArgN <= ExecutionParameters::MAX_ARITY
                        && "prepareGoalRuleImplicationReductios: anchor arity out of bounds");
                    continue;
                }
                if (containsSpan(elem, markerSpan)) return;
                bool neg = false;
                StrSpan pos;
                if (!phase3IsSignedFlatAtom(elem, neg, pos)) return;
                Phase3ParsedPremise& pp = prePrems[k];
                pp.pred = extractExpressionUniversalSpan(pos);
                pp.arity = getArgsSpans(pos, pp.args, ExecutionParameters::MAX_ARITY);
                if (pp.pred.empty() || pp.arity <= 0 || pp.arity > ExecutionParameters::MAX_ARITY) return;
                pp.neg = neg ? 1 : 0;
                const bool isNamedImp = admissionPolicy.isNamedPositiveImplicationCore(elem);
                const bool isRawSubgoal = allowSubgoals && !isNamedImp
                    && admissionPolicy.isPositiveCompoundCore(elem)
                    && !containsSpan(elem, subproofSpan);
                preIsNamedImp[k] = isNamedImp ? 1 : 0;
                preIsRawSubgoal[k] = isRawSubgoal ? 1 : 0;
                ++nonAnchorN;
            }
            if (nonAnchorN < 2) return;

            bool hasCandidateSlot = false;
            for (int32_t k = 0; k < premiseN; ++k) {
                if (k == anchorIdx) continue;
                const bool qualifies = preIsNamedImp[k] != 0
                    || (preIsRawSubgoal[k] != 0
                        && phase3Depth1SubgoalSlotBridged(
                            rawHeadArgs, headArity,
                            anchorIdx >= 0 ? ancArgs : nullptr, ancArgN,
                            prePrems, premiseN, anchorIdx, k));
                preSlotQualifies[k] = qualifies ? 1 : 0;
                if (qualifies) hasCandidateSlot = true;
            }
            if (!hasCandidateSlot) return;
            if (allowSubgoals) anyDepth1Candidate = true;
            for (int32_t k = 0; k < premiseN; ++k) {
                if (k == anchorIdx) continue;
                const Phase3ParsedPremise& pp = prePrems[k];
                const NameId pNameId = mb.nameMap.lookup(pp.pred);
                if (pNameId != 0) {
                    wantedPreds.mint(phase3PackPredKey(static_cast<int32_t>(pNameId), pp.neg, pp.arity));
                }
                if (preIsRawSubgoal[k] != 0 && preSlotQualifies[k] != 0) {
                    const int32_t subPid = d2PredIds.mint(pp.pred);
                    const int64_t subKey = packInt32Pair(subPid, pp.arity);
                    if (!d2Seen.contains(subKey)) {
                        d2Seen.mint(subKey);
                        d2Targets.push_back(PreD2Target{
                            phase3AppendSlice(preChars, pp.pred), pp.arity
                        });
                    }
                }
            }
        };

        for (int32_t gi = 0; gi < uniqueGoalN; ++gi) {
            const Phase3OpenGoal& g = rawGoals[goalOrder[gi]];
            ScratchScope gf(strArena);
            const ScratchString gPred = phase3CopySliceToScratch(strArena, textBuf, g.predSlice);
            ownHeadIndex.chainsWithHead(StrSpan(gPred), [&](int32_t id) {
                inspectPreChain(mb, /*fromStore=*/false, id, StrSpan(gPred), g.arity,
                    /*allowSubgoals=*/true, g.scopeId);
            });
            if (store.storeBlock != nullptr && store.storeEnd > 0) {
                const OriginalsHeadIndex& storeIndex = store.storeBlock->overallHashMemory.originalsHeadIndex;
                assert(storeIndex.built()
                    && "prepareGoalRuleImplicationReductios: store head index must be built");
                storeIndex.chainsWithHead(StrSpan(gPred), [&](int32_t id) {
                    if (id <= store.storeEnd) {
                        inspectPreChain(*store.storeBlock, /*fromStore=*/true, id, StrSpan(gPred), g.arity,
                            /*allowSubgoals=*/true, g.scopeId);
                    }
                });
            }
        }
        if (!anyDepth1Candidate) return;

        for (int32_t ti = 0; ti < d2Targets.size(); ++ti) {
            const PreD2Target& t = d2Targets[ti];
            ScratchScope tf(strArena);
            const ScratchString tPred = phase3CopySliceToScratch(strArena, preChars, t.predSlice);
            ownHeadIndex.chainsWithHead(StrSpan(tPred), [&](int32_t id) {
                inspectPreChain(mb, /*fromStore=*/false, id, StrSpan(tPred), t.arity,
                    /*allowSubgoals=*/false, /*scopeFilter=*/0);
            });
            if (store.storeBlock != nullptr && store.storeEnd > 0) {
                const OriginalsHeadIndex& storeIndex = store.storeBlock->overallHashMemory.originalsHeadIndex;
                storeIndex.chainsWithHead(StrSpan(tPred), [&](int32_t id) {
                    if (id <= store.storeEnd) {
                        inspectPreChain(*store.storeBlock, /*fromStore=*/true, id, StrSpan(tPred), t.arity,
                            /*allowSubgoals=*/false, /*scopeFilter=*/0);
                    }
                });
            }
        }
    }

    PagedVector<Phase3ChainRef> chainRefs(&gArena, &dirty);
    const auto internFn = [&](StrSpan tok) { return static_cast<int32_t>(mb.nameMap.lookup(tok)); };

    const auto isMissSettledAtScope = [&](StrSpan missSpan, NameId scopeId) -> bool {
        if (equivalenceQueries.elementKnownAtOrAbove(missSpan, scopeId, mb)) return true;
        ScratchScope negFrame(strArena);
        const ScratchString negAtom = concatScratch(strArena, { StrSpan("!", 1), missSpan });
        return equivalenceQueries.elementKnownAtOrAbove(StrSpan(negAtom), scopeId, mb);
    };

    // Propagate positive equality premises until fixed point; returns false on mismatch.
    const auto propagatePosEqs = [](const Phase3CompiledAtom* eqs,
            const NameId (*eqFixed)[ExecutionParameters::MAX_ARITY],
            int32_t eqN, NameId* bound) -> bool {
        bool progressed = true;
        while (progressed) {
            progressed = false;
            for (int32_t i = 0; i < eqN; ++i) {
                const int16_t v0 = eqs[i].argVar[0];
                const int16_t v1 = eqs[i].argVar[1];
                const NameId c0 = (v0 < 0) ? eqFixed[i][0] : bound[v0];
                const NameId c1 = (v1 < 0) ? eqFixed[i][1] : bound[v1];
                if (c0 != 0 && c1 != 0) {
                    if (c0 != c1) return false;
                } else if (c0 != 0) {
                    bound[v1] = c0;
                    progressed = true;
                } else if (c1 != 0) {
                    bound[v0] = c1;
                    progressed = true;
                }
            }
        }
        return true;
    };

    // Stage 3: Match visible rules concluding each target via per-scope Phase3CanonTable + MRV.
    const auto collectMissingForScopeTargets = [&](const PagedVector<Phase3OpenGoal>& targets,
            const int32_t* targetIdxs, int32_t targetN,
            bool collectSubgoals, PagedVector<Phase3ReductioCandidate>& impCandidatesOut,
            PagedVector<Phase3OpenGoal>* subgoalsOut) {
        assert((collectSubgoals == (subgoalsOut != nullptr))
            && "prepareGoalRuleImplicationReductios: subgoalsOut must match collectSubgoals");
        int32_t ti = 0;
        while (ti < targetN) {
            const NameId scopeId = targets[targetIdxs[ti]].scopeId;
            int32_t tEnd = ti + 1;
            while (tEnd < targetN && targets[targetIdxs[tEnd]].scopeId == scopeId) ++tEnd;

            ScratchScope scFrame(gArena);
            DirtyState scDirty = DirtyState::Clean;
            Phase3CanonTable table(gArena, &scDirty);
            table.build(mb, canonicalizer, scopeId, gArena, /*includeNeg=*/true,
                /*skipAnchors=*/false, /*excludeContraScopes=*/false, /*maxIter=*/-1,
                &wantedPreds, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/false,
                /*buildPostings=*/true);

            for (int32_t gi = ti; gi < tEnd; ++gi) {
                const Phase3OpenGoal& g = targets[targetIdxs[gi]];
                constexpr int32_t kMaxVars = ExecutionParameters::MAX_ADMISSION_REM_ARGS;
                phase3ForEachGoalHeadChainMatch(mb, canonicalizer, store, textBuf, g, g.scopeId,
                    Phase3OwnerFilter::ActiveNonHypo, /*sortAndDedupChains=*/true,
                    /*verifyHeadPredSpan=*/true, kMaxVars, gArena, strArena, chainRefs,
                    [&](const StrSpan* elems, int32_t premiseN, StrSpan* varNames,
                        int32_t& varCount, NameId* baseBound) {
                        const int32_t anchorIdx = phase3FindSingleAnchorIndex(elems, premiseN);
                        if (anchorIdx == -2) return;
                        const int32_t nonAnchorPremiseN = premiseN - (anchorIdx >= 0 ? 1 : 0);
                        if (nonAnchorPremiseN < 2) return;
                        StrSpan rawHeadArgs[ExecutionParameters::MAX_ARITY];
                        const int32_t rawHeadArgN = getArgsSpans(elems[premiseN], rawHeadArgs, ExecutionParameters::MAX_ARITY);
                        assert(rawHeadArgN == g.arity
                            && "prepareGoalRuleImplicationReductios: head arity mismatch");
                        StrSpan ancArgs[ExecutionParameters::MAX_ARITY];
                        int32_t ancArgN = 0;
                        if (anchorIdx >= 0) {
                            ancArgN = getArgsSpans(elems[anchorIdx], ancArgs, ExecutionParameters::MAX_ARITY);
                            assert(ancArgN >= 0 && ancArgN <= ExecutionParameters::MAX_ARITY
                                && "prepareGoalRuleImplicationReductios: anchor arity out of bounds");
                        }

                    Phase3ParsedPremise parsedPrems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    Phase3CompiledAtom prems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    NameId premFixed[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                    int32_t premBuckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
                    bool premCompiled[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
                    bool isPosEqSlot[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
                    bool isNamedImpSlot[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
                    bool isSubgoalSlotArr[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS]{};
                    StrSpan missPredSpans[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    StrSpan posAtomSpans[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    Phase3CompiledAtom ancAtom{};
                    NameId ancFixed[ExecutionParameters::MAX_ARITY]{};
                    bool allOk = true;
                    // Pass 1: parse all premises so phase3Depth1SubgoalSlotBridged sees the full rule.
                    for (int32_t k = 0; k < premiseN; ++k) {
                        bool pNeg = false;
                        StrSpan pPos;
                        if (k == anchorIdx) continue;
                        if (containsSpan(elems[k], StrSpan("marker", 6))
                            || !phase3IsSignedFlatAtom(elems[k], pNeg, pPos)) {
                            allOk = false;
                            break;
                        }
                        Phase3ParsedPremise& pp = parsedPrems[k];
                        pp.neg = pNeg ? 1 : 0;
                        pp.pred = extractExpressionUniversalSpan(pPos);
                        pp.arity = getArgsSpans(pPos, pp.args, ExecutionParameters::MAX_ARITY);
                        if (pp.pred.empty() || pp.arity <= 0 || pp.arity > ExecutionParameters::MAX_ARITY) {
                            allOk = false;
                            break;
                        }
                        posAtomSpans[k] = pPos;
                        missPredSpans[k] = pp.pred;
                        isNamedImpSlot[k] = admissionPolicy.isNamedPositiveImplicationCore(elems[k]);
                        isPosEqSlot[k] = (pp.neg == 0 && pp.arity == 2 && equalSpans(pp.pred, StrSpan("=", 1)));
                    }
                    if (!allOk) return;
                    // Pass 2: gate subgoal slots with D-1260 and compile premises (reflexive `=` compiles uninterned).
                    for (int32_t k = 0; k < premiseN; ++k) {
                        if (k == anchorIdx) {
                            if (!phase3CompileAtom(elems[k], false, varNames, varCount, kMaxVars,
                                    internFn, internFn, ancAtom)) {
                                allOk = false;
                                break;
                            }
                            phase3CanonicalizeAtomFixed(mb, canonicalizer, g.scopeId, ancAtom, ancFixed, gArena);
                            continue;
                        }
                        isSubgoalSlotArr[k] = collectSubgoals && !isNamedImpSlot[k]
                            && admissionPolicy.isPositiveCompoundCore(elems[k])
                            && !containsSpan(elems[k], StrSpan("_subproof_", 10))
                            && phase3Depth1SubgoalSlotBridged(
                                rawHeadArgs, rawHeadArgN,
                                anchorIdx >= 0 ? ancArgs : nullptr, ancArgN,
                                parsedPrems, premiseN, anchorIdx, k);
                        if (isPosEqSlot[k]) {
                            premCompiled[k] = phase3CompileAtom(posAtomSpans[k], false, varNames, varCount, kMaxVars,
                                [](StrSpan) { return 1; }, internFn, prems[k]);
                        } else {
                            premCompiled[k] = phase3CompileAtom(posAtomSpans[k], parsedPrems[k].neg != 0,
                                varNames, varCount, kMaxVars, internFn, internFn, prems[k]);
                        }
                        if (premCompiled[k]) {
                            phase3CanonicalizeAtomFixed(mb, canonicalizer, g.scopeId, prems[k], premFixed[k], gArena);
                            premBuckets[k] = isPosEqSlot[k] ? 0 : table.lookupPredBucket(
                                static_cast<NameId>(prems[k].predId), parsedPrems[k].neg, prems[k].arity);
                        } else if (!isNamedImpSlot[k] && !isSubgoalSlotArr[k]) {
                            allOk = false;
                            break;
                        } else {
                            premBuckets[k] = 0;
                        }
                    }
                    if (!allOk) return;

                    const auto resolveMissArgs = [&](int32_t missSlot, const NameId* bound,
                            StrSpan* outArgs, int32_t& outArity) -> bool {
                        StrSpan rawArgs[ExecutionParameters::MAX_ARITY];
                        outArity = getArgsSpans(elems[missSlot], rawArgs, ExecutionParameters::MAX_ARITY);
                        if (outArity <= 0) return false;
                        for (int32_t a = 0; a < outArity; ++a) {
                            if (startsWithSpan(rawArgs[a], "u_", 2)) {
                                outArgs[a] = stripUPrefixSpan(rawArgs[a]);
                                continue;
                            }
                            int32_t vi = -1;
                            for (int32_t v = 0; v < varCount; ++v) {
                                if (equalSpans(varNames[v], rawArgs[a])) { vi = v; break; }
                            }
                            if (vi < 0 || bound[vi] == 0) return false;
                            outArgs[a] = mb.nameMap.decodeView(bound[vi]);
                        }
                        return true;
                    };

                    const auto checkMissAndEmit = [&](int32_t missSlot, bool isNamedImp,
                            const NameId* bound) -> bool {
                        ScratchScope missFrame(strArena);
                        StrSpan argSpans[ExecutionParameters::MAX_ARITY];
                        int32_t missArity = 0;
                        if (!resolveMissArgs(missSlot, bound, argSpans, missArity)) return false;
                        const ScratchString missAtom = phase3BuildFlatAtom(
                            strArena, missPredSpans[missSlot], argSpans, missArity);
                        const StrSpan missSpan(missAtom);
                        if (isMissSettledAtScope(missSpan, g.scopeId)) return false;
                        if (isNamedImp) {
                            impCandidatesOut.push_back(Phase3ReductioCandidate{
                                g.scopeId, 0, g.scopeSlice, phase3AppendSlice(textBuf, missSpan), {}, {}
                            });
                            return true;
                        }
                        if (containsSpan(missSpan, StrSpan("marker", 6))
                            || containsSpan(missSpan, StrSpan("_subproof_", 10))) {
                            return false;
                        }
                        subgoalsOut->push_back(Phase3OpenGoal{
                            g.scopeId, missArity, g.scopeSlice,
                            phase3AppendSlice(textBuf, missPredSpans[missSlot]),
                            phase3AppendSlice(textBuf, missSpan)
                        });
                        return true;
                    };

                    const auto processWithBound = [&](const NameId* ancBound) {
                        for (int32_t missSlot = 0; missSlot < premiseN; ++missSlot) {
                            if (missSlot == anchorIdx) continue;
                            const bool isNamedImp = isNamedImpSlot[missSlot];
                            if (!isNamedImp && !isSubgoalSlotArr[missSlot]) continue;

                            Phase3CompiledAtom matchAtoms[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            NameId matchFixed[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                            int32_t matchBuckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            Phase3CompiledAtom posEqs[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                            NameId posEqFixed[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                            int32_t matchN = 0;
                            int32_t posEqN = 0;
                            int32_t otherN = 0;
                            bool bucketsOk = true;
                            for (int32_t k = 0; k < premiseN; ++k) {
                                if (k == missSlot || k == anchorIdx) continue;
                                ++otherN;
                                if (!premCompiled[k]) { bucketsOk = false; break; }
                                if (isPosEqSlot[k]) {
                                    posEqs[posEqN] = prems[k];
                                    posEqFixed[posEqN][0] = premFixed[k][0];
                                    posEqFixed[posEqN][1] = premFixed[k][1];
                                    ++posEqN;
                                    continue;
                                }
                                if (premBuckets[k] == 0) { bucketsOk = false; break; }
                                matchAtoms[matchN] = prems[k];
                                for (int32_t a = 0; a < prems[k].arity; ++a) matchFixed[matchN][a] = premFixed[k][a];
                                matchBuckets[matchN] = premBuckets[k];
                                ++matchN;
                            }
                            assert(otherN >= 1
                                && "prepareGoalRuleImplicationReductios: nonAnchorPremiseN >= 2 requires a side premise");
                            if (!bucketsOk) continue;

                            StrSpan initMissArgs[ExecutionParameters::MAX_ARITY];
                            int32_t initMissArity = 0;
                            const bool initMissBound = resolveMissArgs(missSlot, ancBound, initMissArgs, initMissArity);
                            if (isNamedImp && !initMissBound) continue;
                            if (initMissBound) {
                                ScratchScope mf(strArena);
                                const ScratchString mAtom = phase3BuildFlatAtom(
                                    strArena, missPredSpans[missSlot], initMissArgs, initMissArity);
                                if (isMissSettledAtScope(StrSpan(mAtom), g.scopeId)) continue;
                            }

                            NameId curBind[kMaxVars];
                            for (int32_t v = 0; v < varCount; ++v) curBind[v] = ancBound[v];
                            if (!propagatePosEqs(posEqs, posEqFixed, posEqN, curBind)) continue;

                            phase3MatchAtomsMRV(table, matchAtoms, matchFixed, matchBuckets, matchN, curBind,
                                [&](const NameId* matched, const int32_t*) -> bool {
                                    NameId localBound[kMaxVars];
                                    for (int32_t v = 0; v < varCount; ++v) localBound[v] = matched[v];
                                    if (!propagatePosEqs(posEqs, posEqFixed, posEqN, localBound)) return false;
                                    for (int32_t ei = 0; ei < posEqN; ++ei) {
                                        const int16_t v0 = posEqs[ei].argVar[0];
                                        const int16_t v1 = posEqs[ei].argVar[1];
                                        const NameId c0 = (v0 < 0) ? posEqFixed[ei][0] : localBound[v0];
                                        const NameId c1 = (v1 < 0) ? posEqFixed[ei][1] : localBound[v1];
                                        if (c0 != c1 && !(c0 == 0 && c1 == 0 && v0 == v1)) return false;
                                    }
                                    return checkMissAndEmit(missSlot, isNamedImp, localBound)
                                        && (isNamedImp || initMissBound);
                                });
                        }
                    };

                    if (anchorIdx < 0) {
                        processWithBound(baseBound);
                    } else {
                        NameId ancBind[kMaxVars];
                        for (int32_t v = 0; v < varCount; ++v) ancBind[v] = baseBound[v];
                        NameId ancFixedRow[1][ExecutionParameters::MAX_ARITY];
                        for (int32_t a = 0; a < ancAtom.arity; ++a) ancFixedRow[0][a] = ancFixed[a];
                        phase3MatchMainAnchors(mb, canonicalizer, g.scopeId, mainAnchors,
                            &ancAtom, ancFixedRow, 1, ancBind, gArena,
                            [&](const NameId* bound) { processWithBound(bound); });
                    }
                    });
            }
            ti = tEnd;
        }
    };

    // Stage 4: Sort, deduplicate, and deterministically open missing named implication reductios (I-84).
    const auto skipSettled = [&](const Phase3ReductioCandidate& c, StrSpan expr, StrSpan) {
        return isMissSettledAtScope(expr, c.scopeId);
    };

    PagedVector<Phase3ReductioCandidate> depth1Candidates(&gArena, &dirty);
    PagedVector<Phase3OpenGoal> rawSubgoals(&gArena, &dirty);
    collectMissingForScopeTargets(rawGoals, goalOrder, uniqueGoalN, true, depth1Candidates, &rawSubgoals);
    if (phase3OpenSortedReductios(mb, implicationSubproofs, gArena, strArena, textBuf,
            depth1Candidates, /*positive=*/true, /*sortByDepth=*/false, /*dedupAncestors=*/false,
            skipSettled)
        || rawSubgoals.empty()) {
        return;
    }

    int32_t dedupSubN = 0;
    int32_t* subOrder = phase3SortDedupByComparator(gArena, rawSubgoals.size(), dedupSubN,
        [&](int32_t a, int32_t b) {
            const int sc = phase3CompareSlices(textBuf, rawSubgoals[a].scopeSlice, rawSubgoals[b].scopeSlice);
            if (sc != 0) return sc;
            return phase3CompareSlices(textBuf, rawSubgoals[a].goalSlice, rawSubgoals[b].goalSlice);
        });
    int32_t* uniqueSubArr = allocScratchArray<int32_t>(gArena, dedupSubN);
    int32_t uniqueSubN = 0;
    for (int32_t i = 0; i < dedupSubN; ++i) {
        const int32_t idx = subOrder[i];
        const Phase3OpenGoal& cur = rawSubgoals[idx];
        bool alreadyRootGoal = false;
        for (int32_t gi = 0; gi < uniqueGoalN; ++gi) {
            const Phase3OpenGoal& rootG = rawGoals[goalOrder[gi]];
            if (rootG.scopeId == cur.scopeId
                && phase3CompareSlices(textBuf, rootG.goalSlice, cur.goalSlice) == 0) {
                alreadyRootGoal = true;
                break;
            }
        }
        if (!alreadyRootGoal) uniqueSubArr[uniqueSubN++] = idx;
    }
    if (uniqueSubN == 0) return;

    PagedVector<Phase3ReductioCandidate> depth2Candidates(&gArena, &dirty);
    collectMissingForScopeTargets(rawSubgoals, uniqueSubArr, uniqueSubN, false, depth2Candidates, nullptr);
    phase3OpenSortedReductios(mb, implicationSubproofs, gArena, strArena, textBuf,
        depth2Candidates, /*positive=*/true, /*sortByDepth=*/false, /*dedupAncestors=*/false,
        skipSettled);
}

/// @brief Open extensionality subproofs inside open `_if_` scopes for typed
///        equality goals (`D-1004`).
///
/// @details
/// In an active hash-engine induction block whose own goals are not yet settled,
/// collects open `_if_` scopes (`IfScopeIdentity::collectOpenIfScopes`) that are
/// live under `phase3ScopeClosedOrIgnored`, and
/// collects open non-reflexive positive `=` goals from `mb.intToBeProved`.
/// For each live `_if_` scope, finds its innermost enclosing goal scope via
/// `StatementKnowledge::innermostGoalScope`, skips if none or if any
/// intermediate scope up to that goal scope is a contradiction
/// scope, and pairs the `_if_` scope only with `=` goals living at that
/// active goal scope. Sorted deterministically (`I-84`) with all strings
/// copied to `textBuf` before any interning (`I-3`):
/// - skips pairs already recorded in `mb.integrationPrepared` (non-minting
///   lookup via `templateInterner` + `integrationPrepared`) or already known
///   at or above `ifScope` (`equivalenceQueries.elementKnownAtOrAbove`);
/// - resolves the equality's type via `scopeTypes.resolveEqualityGoalLabel`
///   at the goal's own scope and skips `(1)`-typed integer equalities;
/// - asserts a non-null `definitions.typedEqualityEntity(label)`, records
///   `(goal, ifScope)` in `mb.integrationPrepared`, replaces both arguments with
///   `u_`-prefixed tokens, unfolds `rootEntity` through
///   `integrationBuilder.prepareIntegrationCore`, and opens each `implication`
///   sub-entity inside `ifScope` via `implicationSubproofs.openImplicationSubproof`
///   with `primeReductio = false` (matching goal-driven subproofs on `main` and
///   setting `mb.mutatedThisBurst = true` whenever a subproof opens).
///
/// @param mb The active logical block executing Phase 3.
/// @return Nothing.
/// @invariant Zero heap allocation; hash engine and induction blocks only;
///            copies all scopes/goals before minting (`I-3`); deterministic
///            order (`I-84`/`I-87`).
/// @see IfScopeIdentity::collectOpenIfScopes, ScopeTypeResolver::resolveEqualityGoalLabel,
///      ImplicationSubproofs::openImplicationSubproof, Prover::performElemPhase3.
void IntegrationProcessor::prepareTypedEqualityGoalsInIfScopes(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.inference_engine != InferenceEngine::hash
        || parameters.ban_disintegration || parameters.compressor_mode
        || parameters.skip_eq_classes
        || mb.recursionAuxyImplId == 0
        || mb.intToBeProved.empty()
        || implicationSubproofs.ownGoalsSettled(mb)) {
        return;
    }

    RT_SCOPE_HERE("PH3_TYPED_EQ_IF_SCOPE_SUBPROOFS_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;

    PagedVector<NameId> rawIfScopes(&gArena, &dirty);
    IfScopeIdentity::collectOpenIfScopes(mb, rawIfScopes);
    if (rawIfScopes.empty()) return;

    PagedVector<char> textBuf(&gArena, &dirty);

    struct ScopeEntry {
        NameId scopeId;
        PagedCharSlice scopeSlice;
    };
    PagedVector<ScopeEntry> liveIfScopes(&gArena, &dirty);
    for (int32_t i = 0; i < rawIfScopes.size(); ++i) {
        const NameId sid = rawIfScopes[i];
        assert(sid > 0 && "prepareTypedEqualityGoalsInIfScopes: open if scope id must be positive");
        if (phase3ScopeClosedOrIgnored(mb, sid)) continue;
        const StrSpan view = mb.nameMap.decodeView(sid);
        liveIfScopes.push_back(ScopeEntry{ sid, phase3AppendSlice(textBuf, view) });
    }
    if (liveIfScopes.empty()) return;

    struct GoalEntry {
        NameId scopeId;
        PagedCharSlice scopeSlice;
        PagedCharSlice goalSlice;
    };
    PagedVector<GoalEntry> eqGoals(&gArena, &dirty);
    phase3ForEachRawOpenGoal(mb, /*includePrimedContra=*/false,
        [&](StrSpan rawGoal, NameId scopeId, StrSpan scopeRaw) {
            if (phase3ScopeClosedOrIgnored(mb, scopeId)) return;
            if (!startsWithSpan(rawGoal, "(=[", 3)) return;
            if (containsSpan(rawGoal, StrSpan("marker", 6))
                || containsSpan(rawGoal, StrSpan("_subproof_", 10))
                || gl::isReflexiveEquality(rawGoal)) {
                return;
            }
            eqGoals.push_back(GoalEntry{
                scopeId,
                phase3AppendSlice(textBuf, scopeRaw),
                phase3AppendSlice(textBuf, rawGoal)
            });
        });
    if (eqGoals.empty()) return;

    struct Candidate {
        NameId scopeId;
        PagedCharSlice scopeSlice;
        PagedCharSlice goalScopeSlice;
        PagedCharSlice goalSlice;
    };
    PagedVector<Candidate> candidates(&gArena, &dirty);
    for (int32_t si = 0; si < liveIfScopes.size(); ++si) {
        const ScopeEntry& sc = liveIfScopes[si];
        const NameId activeGoalScope = StatementKnowledge::innermostGoalScope(mb, sc.scopeId);
        if (activeGoalScope == 0) continue;
        if (phase3IsInsideContradictionScope(mb, sc.scopeId, activeGoalScope)) continue;
        for (int32_t gi = 0; gi < eqGoals.size(); ++gi) {
            const GoalEntry& ge = eqGoals[gi];
            if (ge.scopeId != activeGoalScope) continue;
            candidates.push_back(Candidate{ sc.scopeId, sc.scopeSlice, ge.scopeSlice, ge.goalSlice });
        }
    }
    if (candidates.empty()) return;

    const int32_t candN = candidates.size();
    int32_t uniqueN = 0;
    int32_t* order = phase3SortDedupByComparator(gArena, candN, uniqueN,
        [&](int32_t a, int32_t b) {
            const int sc = phase3CompareSlices(textBuf, candidates[a].scopeSlice, candidates[b].scopeSlice);
            if (sc != 0) return sc;
            return phase3CompareSlices(textBuf, candidates[a].goalSlice, candidates[b].goalSlice);
        });

    for (int32_t i = 0; i < uniqueN; ++i) {
        const Candidate& c = candidates[order[i]];
        if (implicationSubproofs.ownGoalsSettled(mb)) break;

        ScratchScope itemFrame(strArena);
        const ScratchString scopeCopy = phase3CopySliceToScratch(strArena, textBuf, c.scopeSlice);
        const ScratchString goalScopeCopy = phase3CopySliceToScratch(strArena, textBuf, c.goalScopeSlice);
        const ScratchString goalCopy = phase3CopySliceToScratch(strArena, textBuf, c.goalSlice);
        const StrSpan scopeSpan(scopeCopy);
        const StrSpan goalScopeSpan(goalScopeCopy);
        const StrSpan goalSpan(goalCopy);

        const NameId goalTid = mb.templateInterner.lookup(goalSpan);
        if (goalTid != 0
            && mb.integrationPrepared.lookup(packStatementKey(goalTid, c.scopeId)) != 0) {
            continue;
        }
        if (equivalenceQueries.elementKnownAtOrAbove(goalSpan, c.scopeId, mb)) {
            continue;
        }

        const StrSpan label = scopeTypes.resolveEqualityGoalLabel(goalSpan, mb, goalScopeSpan);
        if (equalSpans(label, StrSpan("(1)", 3))) continue;
        const StaticLogicalEntity* rootEntity = this->definitions.staticImage().typedEqualityEntity(label);
        assert(rootEntity != nullptr
            && "prepareTypedEqualityGoalsInIfScopes: no extensionality entity for a typed `=` goal");

        const int64_t preparedKey = mintTemplateKey(mb.templateInterner, mb.nameMap, goalSpan, scopeSpan);
        mb.integrationPrepared.mint(preparedKey);

        StrSpan exprArgs[ExecutionParameters::MAX_ARITY];
        const int32_t exprArgN = getArgsSpans(goalSpan, exprArgs, ExecutionParameters::MAX_ARITY);
        assert(exprArgN == 2
            && "prepareTypedEqualityGoalsInIfScopes: equality goal must have two arguments");
        StrReplacement pairs[ExecutionParameters::MAX_ARITY];
        int32_t pairN = 0;
        for (int32_t ai = 0; ai < exprArgN; ++ai) {
            const StrSpan arg = exprArgs[ai];
            if (startsWithSpan(arg, "u_", 2) || replacementPairsContainKey(pairs, pairN, arg)) continue;
            pairs[pairN].key = arg;
            pairs[pairN].value = StrSpan(uPrefixScratch(strArena, arg));
            ++pairN;
        }
        const ScratchString exprU = replaceKeysScratch(strArena, goalSpan, pairs, pairN);

        ScratchScope instrScope(gArena);
        WorkInstruction instructions(&gArena);
        integrationBuilder.prepareIntegrationCore(StrSpan(exprU), instructions, mb,
            goalSpan, false, rootEntity);
        for (int32_t li = 0; li < instructions.entityCount(); ++li) {
            if (!equalSpans(instructions.category(li), StrSpan("implication", 11))) continue;
            StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
            const int32_t sigArgN = getArgsSpans(instructions.signature(li), sigArgs,
                ExecutionParameters::MAX_ARITY);
            if (!allSpansPrefixedWithU(sigArgs, sigArgN)) continue;
            if (implicationSubproofs.openImplicationSubproof(
                    instructions, li, mb, scopeSpan, StrSpan(),
                    /*continuation=*/false, /*primeReductio=*/false) == ImplicationSubproofOutcome::Opened) {
                mb.mutatedThisBurst = true;
            }
        }
    }
}

/// @brief Whether an integration compact carrier is already installed at
///        the scope (or optionally at any strict ancestor).
///
/// @details
/// Non-minting carrier lookup over `Memory::compactExpansions`
/// (`CompactRuleProcessor::carrierKinds`). Used by
/// `prepareIntegrationCore2` Case B on occupied-witness existence
/// continuations to tell apart a new witness (whose occupied
/// introduction rule is not yet installed) from an already-covered
/// witness or universal bound-witness (`OneLevel`) rule
/// (`D-1003`).
///
/// @param mb               Owning logic block.
/// @param cleanCompact     Unprefixed compact implication text (`u_` stripped).
/// @param validityName     Target installation scope name.
/// @param includeAncestors When true, checks strict ancestor scopes of
///                         @p validityName as well (`continuation` path).
/// @return True iff an integration carrier for @p cleanCompact is
///         installed at @p validityName (or a strict ancestor when
///         @p includeAncestors is true).
/// @invariant Pure read; 0% heap; mints nothing.
/// @see prepareIntegrationCore2, occupiedWitness,
///      CompactRuleProcessor::carrierKinds.
bool IntegrationProcessor::integrationCompactInstalledAtScope(Memory& mb, StrSpan cleanCompact,
        StrSpan validityName, bool includeAncestors) {
    const NameId oid = mb.nameMap.lookup(cleanCompact);
    const NameId vid = mb.nameMap.lookup(validityName);
    if (oid == 0 || vid == 0) return false;
    if (CompactRuleProcessor::carrierKinds(mb, packStatementKey(oid, vid)).integration) return true;
    if (!includeAncestors) return false;
    const int32_t ancN = mb.nameMap.ancLen(vid);
    for (int32_t i = 0; i + 1 < ancN; ++i) {
        if (CompactRuleProcessor::carrierKinds(
                mb, packStatementKey(oid, mb.nameMap.ancAt(vid, i))).integration) {
            return true;
        }
    }
    return false;
}

/// @brief Transfer eligible rejected-source parks from a finished `_int_scope_`
///        to its parent before the scope is wiped.
///
/// @details
/// When `StatementMemory::promoteIntScope` promotes every known statement from
/// an `_int_scope_` (`@p scopeId`) to its parent (`@p parentId`), parked
/// existences whose sources were just promoted would otherwise remain stranded
/// under `@p scopeId` until `finishIntScope` queues it for wiping, leaving the
/// promoted existence statement without a park to wake on later demands
/// (`D-1001`).
///
/// Walks both `overallHashMemory.rejectedMap` (`Integration = false`) and
/// `overallHashMemory.rejectedMapIntegration` (`Integration = true`) in
/// deterministic decoded `(template, scope)` order (`I-84`), snapshots each run at
/// `@p scopeId`, verifies that the parked source expression is registered
/// in `mb.intKnownStatements` at `@p parentId` (so `queueSourceReplay`
/// finds its `intScope` or `parentId` origin row without crossing into
/// unwiped ancestor parks) and not already completed for its construction
/// kind at `@p parentId` in `existenceReplays`, transfers levels with
/// cleared deferred rewrites (`nullptr, 0`, since the promoted source already
/// carries its justified origin row at `@p parentId`) into `@p parentId`
/// via `RejectedSourceMemory::updateRejectedMap` /
/// `updateRejectedMapIntegration`, and wakes any newly added park keys at `@p parentId` via
/// `revisitRejected2` / `revisitRejectedIntegration2` and
/// `wakeParkedExistencesAtExistingDemands`.
///
/// @param mb       Owning logic block (single-threaded Phase 1/3 promotion seam).
/// @param scopeId  Open `_int_scope_` id being promoted (must be distinct from `@p parentId`).
/// @param parentId Parent scope id receiving promoted statements and parks.
/// @return Nothing.
/// @invariant Zero heap (`I-3` copy-before-mint onto worker scratch arenas);
///            deterministic wake order (`I-84`); no-op when
///            `compressor_mode`, `ban_disintegration`, or `parentId` is ignored.
/// @see StatementMemory::promoteIntScope,
///      RejectedSourceMemory::updateRejectedMap,
///      RejectedSourceReplay::wakeParkedExistencesAtExistingDemands.
void IntegrationProcessor::promoteIntScopeRejectedParks(Memory& mb, NameId scopeId, NameId parentId) {
    assert(scopeId != 0 && "promoteIntScopeRejectedParks: scopeId must be minted");
    assert(parentId != 0 && "promoteIntScopeRejectedParks: parentId must be minted");
    assert(scopeId != parentId && "promoteIntScopeRejectedParks: scopeId must differ from parentId");
    assert(gl::ScopeSyntax::isIntScope(mb.nameMap, scopeId)
        && "promoteIntScopeRejectedParks: scopeId must be an int scope");

    if (parameters.compressor_mode || parameters.ban_disintegration
        || mb.phase3IgnoresScope(parentId)) {
        return;
    }
    if (mb.overallHashMemory.rejectedMap.empty()
        && mb.overallHashMemory.rejectedMapIntegration.empty()) {
        return;
    }

    ScratchArena& arena = workerGenScratch();
    ScratchArena& strings = workerStringScratch();
    ScratchScope arenaFrame(arena);
    ScratchScope strFrame(strings);
    DirtyState dirty = DirtyState::Clean;

    canonicalizer.initializeCanonicalScope(mb, parentId);
    const StrSpan parentView = mb.nameMap.decodeView(parentId);
    const ScratchString parentName = ScratchString::copyFrom(strings, parentView.ptr, parentView.len);
    const StrSpan parentSpan(parentName);
    RejectedSourceMemory& rejectedSources = rejectedSourceReplay.sourceMemory();

    ColdHashSet<BytesKeyStore> promotedAlg(&arena, &dirty);
    ColdHashSet<BytesKeyStore> promotedInt(&arena, &dirty);

    const auto transferMap = [&](auto& map, auto integrationTag, ColdHashSet<BytesKeyStore>& promoted) {
        if (map.empty()) return;
        constexpr bool Integration = decltype(integrationTag)::value;
        constexpr int32_t kindBit = Integration ? 2 : 1;
        ScratchScope mapFrame(arena);
        DirtyState mapDirty = DirtyState::Clean;
        PagedVector<int64_t> rawKeys(&arena, &mapDirty);
        for (int32_t id = 1; id <= map.count(); ++id) {
            const int64_t pk = map.keyAt(id);
            if (Codec<StatementKey>::decode(pk).validity == scopeId) {
                rawKeys.push_back(pk);
            }
        }
        if (rawKeys.empty()) return;

        PagedVector<int64_t> sortedKeys(&arena, &mapDirty);
        gl::sortTemplateKeysDecoded(mb, arena, rawKeys, sortedKeys);

        for (int32_t k = 0; k < sortedKeys.size(); ++k) {
            ScratchScope keyFrame(arena);
            ScratchScope keyStrFrame(strings);
            const int64_t pk = sortedKeys[k];
            const StrSpan keyView = mb.templateInterner.decodeView(Codec<StatementKey>::decode(pk).orig);
            const ScratchString markedKey = ScratchString::copyFrom(strings, keyView.ptr, keyView.len);
            const StrSpan markedSpan(markedKey);

            const auto snapshot = [&]() {
                if constexpr (Integration) {
                    return snapshotRejectedRun(
                        mb.overallHashMemory.rejectedMapIntegration, pk, arena);
                } else {
                    return snapshotRejectedRun(
                        mb.overallHashMemory.rejectedMap, pk, arena);
                }
            }();

            for (int32_t r = 0; r < snapshot.count; ++r) {
                ScratchScope recFrame(arena);
                ScratchScope recStrFrame(strings);
                const auto& rec = snapshot.views[r];
                const StrSpan srcView = mb.valueInterner.decodeView(rec.sourceExpressionId());
                const ScratchString source = ScratchString::copyFrom(strings, srcView.ptr, srcView.len);
                const StrSpan srcSpan(source);

                const NameId srcId = mb.nameMap.lookup(srcSpan);
                if (srcId == 0 || mb.intKnownStatements.find(StatementKey{ srcId, parentId }) == nullptr) {
                    continue;
                }

                if (!mb.existenceReplays.empty()) {
                    const NameId canonSrc = rejectedSources.lookupCanonicalExistenceIdOfParked(
                        mb, rec.sourceExpressionId(), srcSpan, parentId);
                    const int32_t* receipt = canonSrc == 0 ? nullptr
                        : mb.existenceReplays.find(packOriginKey(canonSrc, parentId));
                    if (receipt != nullptr && (*receipt & kindBit) != 0) {
                        continue;
                    }
                }

                int levels[256];
                assert(rec.levelCount() <= 256
                    && "promoteIntScopeRejectedParks: parked record level count exceeds cap");
                rec.copyLevels(levels);
                const int32_t levelCount = rec.levelCount();

                const int32_t tidBefore = mb.templateInterner.lookup(markedSpan);
                const int64_t parentPkBefore = tidBefore != 0 ? packStatementKey(tidBefore, parentId) : 0;
                const int32_t beforeId = parentPkBefore != 0 ? map.lookup(parentPkBefore) : 0;
                const int32_t beforeCount = beforeId != 0 ? map.runLen(beforeId) : 0;

                // Clear scopeId-local deferred rewrites: `srcSpan` is already known at
                // `parentId` (e.g. via `OriginTag::intScope`), and any rewrite equality
                // recorded inside `scopeId` may have no origin row at `parentId`.
                if constexpr (Integration) {
                    rejectedSources.updateRejectedMapIntegration(
                        markedSpan, srcSpan, rec.iteration(), rec.flags(),
                        levels, levelCount, mb.overallHashMemory, mb, parentSpan,
                        nullptr, 0, rec.integrationDepth());
                } else {
                    rejectedSources.updateRejectedMap(
                        markedSpan, srcSpan, rec.iteration(), rec.flags(),
                        levels, levelCount, mb.overallHashMemory, mb, parentSpan,
                        nullptr, 0, rec.integrationDepth());
                }

                const int32_t tidAfter = mb.templateInterner.lookup(markedSpan);
                assert(tidAfter != 0
                    && "promoteIntScopeRejectedParks: updated park template must be interned");
                const int32_t afterId = map.lookup(packStatementKey(tidAfter, parentId));
                assert(afterId != 0
                    && "promoteIntScopeRejectedParks: updated park run must exist at parentId");
                const int32_t afterCount = map.runLen(afterId);
                if (afterCount > beforeCount) {
                    promoted.mint(markedSpan);
                }
            }
        }
    };

    transferMap(mb.overallHashMemory.rejectedMap, std::false_type{}, promotedAlg);
    transferMap(mb.overallHashMemory.rejectedMapIntegration, std::true_type{}, promotedInt);

    if (!promotedAlg.empty() || !promotedInt.empty()) {
        ScopedExistenceIdCache parkCache(mb, arena, /*requireUnbound=*/false, !mb.existenceReplays.empty());
        DirtyState revisitDirty = DirtyState::Clean;
        const bool trackRevisited = !mb.lbMemory.canonicalUses.deferWakes;
        ColdHashSet<BytesKeyStore> seenRevisitTexts(&arena, &revisitDirty);
        ColdHashSet<PodKeyStore<int64_t>> visitedAlg(&arena, &revisitDirty);
        ColdHashSet<PodKeyStore<int64_t>> visitedInt(&arena, &revisitDirty);
        const auto revisitPromoted = [&](const ColdHashSet<BytesKeyStore>& parks, bool integration,
                                         ColdHashSet<PodKeyStore<int64_t>>& visited) {
            for (int32_t i = 1; i <= parks.count(); ++i) {
                const StrSpan parkKey = parks.keyAt(i);
                if (integration) rejectedSourceReplay.revisitRejectedIntegration2(parkKey, mb, parentSpan);
                else rejectedSourceReplay.revisitRejected2(parkKey, mb, parentSpan);
                if (trackRevisited) visited.mint(packInt32Pair(seenRevisitTexts.mint(parkKey), parentId));
            }
        };
        revisitPromoted(promotedAlg, false, visitedAlg);
        revisitPromoted(promotedInt, true, visitedInt);
        rejectedSourceReplay.wakeParkedExistencesAtExistingDemands(
            mb, promotedAlg, promotedInt, true,
            trackRevisited ? &seenRevisitTexts : nullptr,
            trackRevisited ? &visitedAlg : nullptr,
            trackRevisited ? &visitedInt : nullptr);
        mb.mutatedThisBurst = true;
    }
}

namespace {

/// @brief Sort, deduplicate, admit, and replay queued single-marker demand candidates.
///
/// @details
/// Orders @p candidates deterministically by `(scopeText, demandText)` (`I-84`),
/// replaces each unique candidate's `marker` slot with a fresh digit variable in
/// `1..32`, calls `AdmissionMemory::updateAdmissionMap` with
/// `recursionStatus = false`, replays parked sources via
/// `RejectedSourceReplay::revisitRejected2` whenever the admission entry grows,
/// and raises `mb.mutatedThisBurst` whenever admission or internal mail mutates.
///
/// @param mb                   Active logical block (single-LB Phase 3 seam).
/// @param gArena               Worker general scratch arena.
/// @param strArena             Worker string scratch arena.
/// @param candChars            Backing character buffer for candidate slices.
/// @param candidates           Queued single-marker demand candidates.
/// @param admissionMemory      Admission-map writer.
/// @param rejectedSourceReplay Parked-source replay coordinator.
/// @param parameters           Batch prover parameters supplying iteration and secondary caps.
/// @return Nothing.
/// @invariant Zero heap allocation (`I-3`); deterministic filing order (`I-84`).
/// @see IntegrationProcessor::wakeQuiescentParkedAlgebraWitnesses,
///      IntegrationProcessor::demandQuiescentDeepPreimageWitnesses.
void admitAndReplaySingleMarkerCandidates(Memory& mb, ScratchArena& gArena, ScratchArena& strArena,
        const PagedVector<char>& candChars,
        const PagedVector<Phase3SingleMarkerDemandCandidate>& candidates,
        AdmissionMemory& admissionMemory, RejectedSourceReplay& rejectedSourceReplay,
        const ProverParameters& parameters) {
    if (candidates.empty()) return;
    int32_t uniqueN = 0;
    int32_t* order = phase3SortDedupByComparator(gArena, candidates.size(), uniqueN,
        [&](int32_t a, int32_t b) {
            const int sc = phase3CompareSlices(candChars, candidates[a].scopeText, candidates[b].scopeText);
            if (sc != 0) return sc;
            return phase3CompareSlices(candChars, candidates[a].demandText, candidates[b].demandText);
        });
    for (int32_t i = 0; i < uniqueN; ++i) {
        const Phase3SingleMarkerDemandCandidate& rep = candidates[order[i]];
        ScratchScope candStrFrame(strArena);
        const ScratchString scopeCopy = phase3CopySliceToScratch(strArena, candChars, rep.scopeText);
        const ScratchString demandCopy = phase3CopySliceToScratch(strArena, candChars, rep.demandText);
        const ScratchString predCopy = phase3CopySliceToScratch(strArena, candChars, rep.pred);
        const StrSpan scopeSpan(scopeCopy);
        const StrSpan demandSpan(demandCopy);

        StrSpan dArgs[ExecutionParameters::MAX_ARITY];
        const int32_t dArgN = getArgsSpans(demandSpan, dArgs, ExecutionParameters::MAX_ARITY);
        assert(dArgN == rep.arity
            && "admitAndReplaySingleMarkerCandidates: demand arity mismatch");
        StrSpan fixed[ExecutionParameters::MAX_ARITY];
        int32_t fixedN = 0;
        for (int32_t a = 0; a < dArgN; ++a) {
            if (a == rep.markerSlot) continue;
            AdmissionMemory::insertSortedUniqueSpan(fixed, fixedN, ExecutionParameters::MAX_ARITY,
                dArgs[a], "admitAndReplaySingleMarkerCandidates: fixed arg overflow");
        }
        char freeDigitBuf[16];
        int32_t freeDigitLen = 0;
        for (int32_t d = 1; d <= 32; ++d) {
            const int32_t len = writeDecimalDigits(freeDigitBuf, d);
            const StrSpan probe(freeDigitBuf, len);
            bool used = false;
            for (int32_t f = 0; f < fixedN; ++f) {
                if (equalSpans(fixed[f], probe)) { used = true; break; }
            }
            if (!used) { freeDigitLen = len; break; }
        }
        assert(freeDigitLen > 0
            && "admitAndReplaySingleMarkerCandidates: expected free digit variable in 1..32");

        StrSpan chainArgs[ExecutionParameters::MAX_ARITY];
        for (int32_t a = 0; a < dArgN; ++a) {
            chainArgs[a] = (a == rep.markerSlot) ? StrSpan(freeDigitBuf, freeDigitLen) : dArgs[a];
        }
        const ScratchString chainAtom = phase3BuildSignedFlatAtom(
            strArena, rep.negated, StrSpan(predCopy), chainArgs, rep.arity);
        const StrSpan chainSpan(chainAtom);
        const auto lookupRunLen = [&](StrSpan templ, StrSpan sc) -> int32_t {
            const int32_t tid = mb.templateInterner.lookup(templ);
            const NameId vid = mb.nameMap.lookup(sc);
            if (tid == 0 || vid == 0) return 0;
            const int32_t runId = mb.overallHashMemory.admissionMap.lookup(packInt32Pair(tid, vid));
            return runId == 0 ? 0 : mb.overallHashMemory.admissionMap.runLen(runId);
        };

        const int32_t admCountBefore = mb.overallHashMemory.admissionMap.count();
        const int32_t runLenBefore = lookupRunLen(demandSpan, scopeSpan);
        const int32_t mailBefore = phase3TotalInternalMailStatements(mb);

        admissionMemory.updateAdmissionMap(mb, &chainSpan, 1, fixed, fixedN,
            parameters.maxIterationNumberVariable, parameters.standardMaxSecondaryNumber,
            /*admissionFlags=*/0, scopeSpan, /*recursionStatus=*/false);

        const int32_t admCountAfter = mb.overallHashMemory.admissionMap.count();
        const int32_t runLenAfter = lookupRunLen(demandSpan, scopeSpan);
        if (admCountAfter != admCountBefore || runLenAfter != runLenBefore) {
            rejectedSourceReplay.revisitRejected2(demandSpan, mb, scopeSpan);
        }
        if (admCountAfter != admCountBefore || runLenAfter != runLenBefore
            || phase3TotalInternalMailStatements(mb) != mailBefore) {
            mb.mutatedThisBurst = true;
        }
    }
}

} // namespace

/// @brief Wake parked single-marker algebra witnesses at Phase-3 local
///        quiescence via visible projection rules or rules blocked solely by
///        D-370 condition (7).
///
/// @details
/// Unified quiescent driver triggered in `Prover::performElemPhase3` strictly
/// at local quiescence when earlier quiescent goal-demand passes made no
/// mutation (`!compressor_mode`, `!ban_disintegration`, hash engine only).
/// Collects active open goal scopes from `mb.intToBeProved` (plus live
/// positive-product contradiction child scopes owning `rejectedMap` entries) and
/// snapshots live single-marker `rejectedMap` keys visible to any collected
/// scope:
/// - **Branch 1 (local 1-premise projections first):** scans local
///   `mb.overallHashMemory.originals` two-element chains (`elemN == 2`)
///   qualifying under `AdmissionPolicy::projectionEliminatedArgMask`, waking
///   matching parked keys (positive or negated) when the grounded conclusion is
///   unknown at `sMin` (and complements a known literal for contradiction-only
///   scopes). Flushes candidates and returns immediately if `mb.mutatedThisBurst`
///   is raised (skipping the `theoremStore` scan and Branch 2).
/// - **Branch 2 (multi-premise unconnected relations):** when Branch 1 makes no
///   mutation and any positive eligible park exists, scans visible local and
///   cumulative `theoremStore` chains (`3 <= elemN <= MAX_ADMISSION_KEY_ELEMENTS + 1`)
///   with a positive flat non-equality head and a slot failing
///   `AdmissionPolicy::theoremRelationDemandSlotQualifies` strictly on head
///   connection (7), waking matching positive parked keys (direct or declared
///   commutative twin via `commutedDemandAtomScratch`) at a non-`main`,
///   witness-minting minimal ancestor `sMin` where all remaining premises hold.
///
/// Candidates in each branch are sorted deterministically by
/// `(scopeText, demandText)` (`I-84`), deduplicated, admitted via
/// `AdmissionMemory::updateAdmissionMap`, replayed via
/// `RejectedSourceReplay::revisitRejected2` only when `admissionMap` grew, and
/// flag `mb.mutatedThisBurst = true` on observable admission or internal-mail
/// growth.
///
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return Nothing.
/// @invariant Zero heap (`I-3` copy-before-mint onto worker scratch arenas);
///            hash engine only; deterministic filing order (`I-84`); no mutation
///            when no new demand or replay mail is produced.
/// @see AdmissionPolicy::projectionEliminatedArgMask,
///      AdmissionPolicy::theoremRelationDemandSlotQualifiesWithoutHeadConnection,
///      AdmissionMemory::updateAdmissionMap,
///      RejectedSourceReplay::revisitRejected2,
///      Prover::performElemPhase3.
void IntegrationProcessor::wakeQuiescentParkedAlgebraWitnesses(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.inference_engine != InferenceEngine::hash
        || parameters.ban_disintegration || parameters.compressor_mode
        || mb.overallHashMemory.rejectedMap.empty()
        || mb.intToBeProved.empty()
        || implicationSubproofs.ownGoalsSettled(mb)) {
        return;
    }

    RT_SCOPE_HERE("PH3_QUIESCENT_PARKED_ALGEBRA_WITNESS_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> candChars(&gArena, &dirty);

    // Stage 1: Collect active open goal scopes plus live positive-product
    // contradiction child scopes that own rejectedMap entries.
    PagedVector<NameId> goalScopes(&gArena, &dirty);
    PagedVector<uint8_t> isContraOnlyScope(&gArena, &dirty);
    PagedVector<uint8_t> isNoWitnessScope(&gArena, &dirty);
    {
        ColdHashSet<PodKeyStore<NameId>> seenGoalScopes(&gArena, &dirty);
        phase3CollectOpenGoalScopes(mb, gArena,
            /*excludeContraScopes=*/false, /*excludeNoWitnessScopes=*/false,
            goalScopes, &seenGoalScopes);
        for (int32_t g = 0; g < goalScopes.size(); ++g) {
            isContraOnlyScope.push_back(0);
            isNoWitnessScope.push_back(
                ScopeSyntax::mintsNoWitness(mb.nameMap, goalScopes[g], mb.stepHeadContradictionScope) ? 1 : 0);
        }
        const auto& rmSeed = mb.overallHashMemory.rejectedMap;
        for (int32_t id = 1; id <= rmSeed.count(); ++id) {
            const StatementKey sk = Codec<StatementKey>::decode(rmSeed.keyAt(id));
            assert(sk.orig != 0 && sk.validity != 0
                && "wakeQuiescentParkedAlgebraWitnesses: rejectedMap key must be non-zero");
            if (seenGoalScopes.contains(sk.validity)
                || phase3ScopeClosedOrIgnored(mb, sk.validity)
                || ScopeSyntax::mintsNoWitness(mb.nameMap, sk.validity, mb.stepHeadContradictionScope)
                || !ScopeSyntax::isPositiveContradictionScope(mb.nameMap, sk.validity)) {
                continue;
            }
            seenGoalScopes.mint(sk.validity);
            goalScopes.push_back(sk.validity);
            isContraOnlyScope.push_back(1);
            isNoWitnessScope.push_back(0);
        }
    }
    if (goalScopes.empty()) return;

    // Stage 2: Collect eligible single-marker parked algebra keys visible to any goal scope.
    struct ParkedAlgKey {
        NameId scopeId;
        bool negated;
        bool eligibleUnconnected;
        int32_t arity;
        int32_t markerSlot;
        PagedCharSlice pred;
        PagedCharSlice keyText;
        PagedCharSlice args[ExecutionParameters::MAX_ARITY];
    };
    PagedVector<ParkedAlgKey> parks(&gArena, &dirty);
    const auto& rm = mb.overallHashMemory.rejectedMap;
    bool hasAnyUnconnectedPark = false;
    for (int32_t id = 1; id <= rm.count(); ++id) {
        const StatementKey sk = Codec<StatementKey>::decode(rm.keyAt(id));
        assert(sk.orig != 0 && sk.validity != 0
            && "wakeQuiescentParkedAlgebraWitnesses: rejectedMap key must be non-zero");
        if (phase3ScopeClosedOrIgnored(mb, sk.validity)
            || !phase3VisibleToAnyScope(mb, sk.validity, goalScopes)) {
            continue;
        }
        const StrSpan keyView = mb.templateInterner.decodeView(sk.orig);
        bool negated = false;
        int32_t arity = 0;
        int32_t markerSlot = -1;
        StrSpan rawArgs[ExecutionParameters::MAX_ARITY];
        if (!phase3ParseSingleMarkerAtom(keyView, /*allowNegated=*/true, /*rejectPiAndU=*/false,
                negated, arity, markerSlot, rawArgs)) {
            continue;
        }
        const bool eligUnconn = !negated
            && !ScopeSyntax::mintsNoWitness(mb.nameMap, sk.validity, mb.stepHeadContradictionScope);
        if (eligUnconn) hasAnyUnconnectedPark = true;

        ParkedAlgKey p{};
        p.scopeId = sk.validity;
        p.negated = negated;
        p.eligibleUnconnected = eligUnconn;
        p.arity = arity;
        p.markerSlot = markerSlot;
        p.pred = phase3AppendSlice(candChars, extractExpressionUniversalSpan(keyView));
        p.keyText = phase3AppendSlice(candChars, keyView);
        for (int32_t a = 0; a < arity; ++a) p.args[a] = phase3AppendSlice(candChars, rawArgs[a]);
        parks.push_back(p);
    }
    if (parks.empty()) return;

    const auto hasParkFor = [&](StrSpan pred, int32_t arity, bool positiveOnly) -> bool {
        for (int32_t p = 0; p < parks.size(); ++p) {
            if (positiveOnly && !parks[p].eligibleUnconnected) continue;
            if (parks[p].arity == arity && phase3CompareSliceToSpan(candChars, parks[p].pred, pred) == 0) {
                return true;
            }
        }
        return false;
    };

    const auto liftMinimalScope = [&](NameId parkScope, NameId ownerScope, NameId goalScope,
            auto&& matchesAt) -> NameId {
        const NameId baseJoin = (mb.nameMap.ancLen(parkScope) >= mb.nameMap.ancLen(ownerScope))
            ? parkScope : ownerScope;
        const int32_t baseIdx = mb.nameMap.ancLen(baseJoin) - 1;
        const int32_t goalAncN = mb.nameMap.ancLen(goalScope);
        assert(baseIdx >= 0 && baseIdx < goalAncN
            && mb.nameMap.ancAt(goalScope, baseIdx) == baseJoin
            && "wakeQuiescentParkedAlgebraWitnesses: baseJoin must be an ancestor of goalScope");
        for (int32_t k = baseIdx; k < goalAncN; ++k) {
            const NameId candScope = mb.nameMap.ancAt(goalScope, k);
            if (matchesAt(candScope)) return candScope;
        }
        assert(false && "wakeQuiescentParkedAlgebraWitnesses: goalScope itself must match");
        return 0;
    };

    StrSpan anchorArgs[ExecutionParameters::MAX_ARITY];
    const int32_t anchorN = (hasAnyUnconnectedPark && parameters.commutativeAnchorPositionCount > 0)
        ? ScopeSyntax::anchorArgumentSpans(mb, rejectedSourceReplay.batchAnchorName(),
              anchorArgs, ExecutionParameters::MAX_ARITY)
        : 0;

    // Stage 3: Run Branch 1 (local 1-premise projection rules) first and
    // short-circuit Branch 2 (and the theoremStore scan) whenever it mutates.
    constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    PagedVector<Phase3SingleMarkerDemandCandidate> candidates(&gArena, &dirty);


    // Branch 1: Local 1-premise projection rules (elemN == 2, local originals only).
    {
        const auto& orig = mb.overallHashMemory.originals;
        const int32_t localChainN = orig.count();
        for (int32_t chainId = 1; chainId <= localChainN; ++chainId) {
            if (!phase3LocalChainVisible(mb, chainId, 0, Phase3OwnerFilter::ActiveNonHypo)) continue;
            const IdVecKeyView kv = viewIdVecKey(orig.inner().keyAt(chainId));
            if (kv.count() != 2) continue;
            const StrSpan premView = mb.ruleInterner.decodeView(kv.idAt(0));
            const StrSpan headView = mb.ruleInterner.decodeView(kv.idAt(1));
            const uint32_t elimMask = admissionPolicy.projectionEliminatedArgMask(premView, headView);
            if (elimMask == 0u) continue;

            const StrSpan premPred = extractExpressionUniversalSpan(premView);
            const bool premNeg = premView.len > 1 && premView.ptr[0] == '!';
            const bool headNeg = headView.len > 1 && headView.ptr[0] == '!';
            StrSpan premRawArgs[ExecutionParameters::MAX_ARITY];
            const int32_t premArity = getArgsSpans(premView, premRawArgs, ExecutionParameters::MAX_ARITY);
            if (!hasParkFor(premPred, premArity, /*positiveOnly=*/false)) continue;
            StrSpan headRawArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArity = getArgsSpans(headView, headRawArgs, ExecutionParameters::MAX_ARITY);
            const StrSpan headPred = extractExpressionUniversalSpan(headView);

            PagedVector<NameId> owners(&gArena, &dirty);
            phase3CollectVisibleChainOwners(mb, mb, chainId, /*fromStore=*/false, goalScopes, owners);
            for (int32_t oi = 0; oi < owners.size(); ++oi) {
                const NameId ownerScope = owners[oi];

                for (int32_t pIdx = 0; pIdx < parks.size(); ++pIdx) {
                    const ParkedAlgKey& park = parks[pIdx];
                    if (park.negated != premNeg || park.arity != premArity || park.markerSlot >= 32
                        || (elimMask & (uint32_t{1} << park.markerSlot)) == 0u
                        || phase3CompareSliceToSpan(candChars, park.pred, premPred) != 0) {
                        continue;
                    }
                    for (int32_t g = 0; g < goalScopes.size(); ++g) {
                        const NameId goalScope = goalScopes[g];
                        if (!phase3IsRowVisibleAt(mb, park.scopeId, goalScope)
                            || !phase3IsRowVisibleAt(mb, ownerScope, goalScope)) {
                            continue;
                        }
                        ScratchScope matchStrFrame(strArena);
                        StrSpan filtRuleSpans[ExecutionParameters::MAX_ARITY];
                        StrSpan filtParkSpans[ExecutionParameters::MAX_ARITY];
                        int32_t filtN = 0;
                        for (int32_t a = 0; a < premArity; ++a) {
                            if (a == park.markerSlot) continue;
                            filtRuleSpans[filtN] = premRawArgs[a];
                            filtParkSpans[filtN] = StrSpan(
                                phase3CopySliceToScratch(strArena, candChars, park.args[a]));
                            ++filtN;
                        }
                        StrReplacement sMinBinds[ExecutionParameters::MAX_ARITY];
                        int32_t sMinBindN = 0;
                        const auto matchesAt = [&](NameId sc, StrReplacement* out, int32_t& outN) -> bool {
                            outN = 0;
                            return phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                                filtRuleSpans, filtParkSpans, filtN, sc, out, outN, ExecutionParameters::MAX_ARITY);
                        };
                        StrReplacement goalBinds[ExecutionParameters::MAX_ARITY];
                        int32_t goalBindN = 0;
                        if (!matchesAt(goalScope, goalBinds, goalBindN)) continue;

                        const NameId sMin = liftMinimalScope(park.scopeId, ownerScope, goalScope,
                            [&](NameId sc) { return matchesAt(sc, sMinBinds, sMinBindN); });
                        if (phase3ScopeClosedOrIgnored(mb, sMin)) continue;

                        canonicalizer.initializeCanonicalScope(mb, sMin);
                        StrSpan groundHeadArgs[ExecutionParameters::MAX_ARITY];
                        for (int32_t h = 0; h < headArity; ++h) {
                            StrSpan resolvedVal;
                            const bool resolved = phase3ResolveArgBare(
                                headRawArgs[h], sMinBinds, sMinBindN, resolvedVal);
                            assert(resolved
                                && "wakeQuiescentParkedAlgebraWitnesses: projection head variable must bind");
                            (void)resolved;
                            groundHeadArgs[h] = canonicalTemplates.canonicalArgumentAtScope(
                                mb, resolvedVal, sMin);
                        }
                        const ScratchString posHead = phase3BuildFlatAtom(
                            strArena, headPred, groundHeadArgs, headArity);
                        const ScratchString negHead = concatScratch(
                            strArena, { StrSpan("!", 1), StrSpan(posHead) });
                        const StrSpan ownHead = headNeg ? StrSpan(negHead) : StrSpan(posHead);
                        const StrSpan oppHead = headNeg ? StrSpan(posHead) : StrSpan(negHead);
                        if (equivalenceQueries.elementKnownAtOrAbove(ownHead, sMin, mb)) continue;
                        if (isContraOnlyScope[g] != 0
                            && !equivalenceQueries.elementKnownAtOrAbove(oppHead, sMin, mb)) {
                            continue;
                        }
                        const ScratchString rawParkKey = phase3CopySliceToScratch(
                            strArena, candChars, park.keyText);
                        phase3TryAppendSingleMarkerDemandCandidate(mb, admissionPolicy, canonicalizer,
                            canonicalTemplates, parameters, strArena, candChars, sMin,
                            park.negated, park.arity, park.markerSlot, park.pred,
                            StrSpan(rawParkKey), candidates);
                    }
                }
            }
        }
    }
    admitAndReplaySingleMarkerCandidates(mb, gArena, strArena, candChars,
        candidates, admissionMemory, rejectedSourceReplay, parameters);
    if (mb.mutatedThisBurst || !hasAnyUnconnectedPark) return;

    // Branch 2: Multi-premise rule blocked solely by D-370 condition (7).
    candidates.clear();
    const Phase3StoreView store = phase3ResolveTheoremStore(mb);
    phase3ForEachVisibleOriginalChain(mb, store, Phase3OwnerFilter::ActiveNonHypo,
        /*filterLocal=*/false,
        [&](const Memory& src, int32_t chainId, bool fromStore, IdVecKeyView kv) {
            const int32_t elemN = kv.count();
            if (elemN < 3 || elemN > kKeyCap + 1) return;
            const int32_t keyN = elemN - 1;
            ScratchScope ruleStrFrame(strArena);
            StrSpan keySpans[kKeyCap];
            bool anyParkMatch = false;
            for (int32_t k = 0; k < keyN; ++k) {
                keySpans[k] = src.ruleInterner.decodeView(kv.idAt(k));
                if (!AdmissionPolicy::isAnchorSpan(keySpans[k])
                    && keySpans[k].len > 0 && keySpans[k].ptr[0] != '!'
                    && phase3IsFlatAtom(keySpans[k])) {
                    StrSpan tmpArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t tmpArity = getArgsSpans(keySpans[k], tmpArgs, ExecutionParameters::MAX_ARITY);
                    if (hasParkFor(extractExpressionUniversalSpan(keySpans[k]), tmpArity, /*positiveOnly=*/true)) {
                        anyParkMatch = true;
                    }
                }
            }
            if (!anyParkMatch) return;
            const StrSpan headSpan = src.ruleInterner.decodeView(kv.idAt(keyN));
            if (headSpan.len == 0 || headSpan.ptr[0] == '!' || !phase3IsFlatAtom(headSpan)
                || equalSpans(extractExpressionUniversalSpan(headSpan), StrSpan("=", 1))) {
                return;
            }
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArity = getArgsSpans(headSpan, headArgs, ExecutionParameters::MAX_ARITY);

            for (int32_t slotIdx = 0; slotIdx < keyN; ++slotIdx) {
                if (AdmissionPolicy::isAnchorSpan(keySpans[slotIdx])
                    || keySpans[slotIdx].len == 0 || keySpans[slotIdx].ptr[0] == '!'
                    || !phase3IsFlatAtom(keySpans[slotIdx])) {
                    continue;
                }
                const StaticCoreConfig* cfg =
                    definitions.staticImage().coreConfig(extractExpressionSpan(keySpans[slotIdx]));
                if (cfg == nullptr) continue;
                StrSpan slotArgs[ExecutionParameters::MAX_ARITY];
                const int32_t slotArity = getArgsSpans(keySpans[slotIdx], slotArgs, ExecutionParameters::MAX_ARITY);
                const StrSpan slotPred = extractExpressionUniversalSpan(keySpans[slotIdx]);
                if (!hasParkFor(slotPred, slotArity, /*positiveOnly=*/true)) continue;

                const int32_t inputN = static_cast<int32_t>(cfg->inputIndices.size());
                for (int32_t ip = 0; ip < inputN; ++ip) {
                    if (admissionPolicy.theoremRelationDemandSlotQualifies(
                            keySpans, keyN, slotIdx, ip, headSpan, /*integrationJustified=*/false)
                        || !admissionPolicy.theoremRelationDemandSlotQualifiesWithoutHeadConnection(
                            keySpans, keyN, slotIdx, ip, headSpan, /*integrationJustified=*/false)) {
                        continue;
                    }
                    const int32_t markedArgSlot = cfg->inputIndices[ip];
                    assert(markedArgSlot >= 0 && markedArgSlot < slotArity);
                    bool headHasCand = false;
                    for (int32_t ha = 0; ha < headArity; ++ha) {
                        if (equalSpans(headArgs[ha], slotArgs[markedArgSlot])) {
                            headHasCand = true;
                            break;
                        }
                    }
                    if (!headHasCand) continue;

                    PagedVector<NameId> owners(&gArena, &dirty);
                    phase3CollectVisibleChainOwners(mb, src, chainId, fromStore, goalScopes, owners);
                    for (int32_t oi = 0; oi < owners.size(); ++oi) {
                        const NameId ownerScope = owners[oi];

                        for (int32_t pIdx = 0; pIdx < parks.size(); ++pIdx) {
                            const ParkedAlgKey& park = parks[pIdx];
                            if (!park.eligibleUnconnected || park.arity != slotArity
                                || phase3CompareSliceToSpan(candChars, park.pred, slotPred) != 0) {
                                continue;
                            }
                            ScratchScope parkStrFrame(strArena);
                            const ScratchString parkKeyCopy = phase3CopySliceToScratch(
                                strArena, candChars, park.keyText);
                            const StrSpan parkKeySpan(parkKeyCopy);
                            StrSpan matchedParkSpan;
                            ScratchString parkTwinBuf;
                            if (park.markerSlot == markedArgSlot) {
                                matchedParkSpan = parkKeySpan;
                            } else if (commutedDemandAtomScratch(
                                    parkKeySpan, cfg, anchorArgs, anchorN,
                                    parameters.commutativeAnchorPositions,
                                    parameters.commutativeAnchorPositionCount, strArena, parkTwinBuf)) {
                                StrSpan twinArgs[ExecutionParameters::MAX_ARITY];
                                const int32_t twinArity = getArgsSpans(
                                    StrSpan(parkTwinBuf), twinArgs, ExecutionParameters::MAX_ARITY);
                                if (twinArity == slotArity
                                    && equalSpans(twinArgs[markedArgSlot], StrSpan("marker", 6))) {
                                    matchedParkSpan = StrSpan(parkTwinBuf);
                                } else {
                                    continue;
                                }
                            } else {
                                continue;
                            }

                            StrSpan parkArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t pArity = getArgsSpans(
                                matchedParkSpan, parkArgs, ExecutionParameters::MAX_ARITY);
                            assert(pArity == slotArity);
                            (void)pArity;

                            for (int32_t g = 0; g < goalScopes.size(); ++g) {
                                if (isContraOnlyScope[g] != 0 || isNoWitnessScope[g] != 0) continue;
                                const NameId goalScope = goalScopes[g];
                                if (!phase3IsRowVisibleAt(mb, park.scopeId, goalScope)
                                    || !phase3IsRowVisibleAt(mb, ownerScope, goalScope)) {
                                    continue;
                                }
                                const auto allPremisesHoldAt = [&](NameId sc) -> bool {
                                    canonicalizer.initializeCanonicalScope(mb, sc);
                                    StrReplacement binds[kKeyCap * ExecutionParameters::MAX_ARITY];
                                    int32_t bindN = 0;
                                    for (int32_t k = 0; k < keyN; ++k) {
                                        if (!AdmissionPolicy::isAnchorSpan(keySpans[k])) continue;
                                        if (!equivalenceQueries.elementKnownAtOrAbove(keySpans[k], sc, mb)) {
                                            return false;
                                        }
                                        StrSpan aArgs[ExecutionParameters::MAX_ARITY];
                                        StrSpan aBare[ExecutionParameters::MAX_ARITY];
                                        const int32_t aArity = getArgsSpans(
                                            keySpans[k], aArgs, ExecutionParameters::MAX_ARITY);
                                        for (int32_t a = 0; a < aArity; ++a) {
                                            aBare[a] = startsWithSpan(aArgs[a], "u_", 2)
                                                ? stripUPrefixSpan(aArgs[a]) : aArgs[a];
                                        }
                                        if (!phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                                                aArgs, aBare, aArity, sc,
                                                binds, bindN, kKeyCap * ExecutionParameters::MAX_ARITY)) {
                                            return false;
                                        }
                                    }
                                    StrSpan filtRule[ExecutionParameters::MAX_ARITY];
                                    StrSpan filtPark[ExecutionParameters::MAX_ARITY];
                                    int32_t filtN = 0;
                                    for (int32_t a = 0; a < slotArity; ++a) {
                                        if (a == markedArgSlot) continue;
                                        filtRule[filtN] = slotArgs[a];
                                        filtPark[filtN] = parkArgs[a];
                                        ++filtN;
                                    }
                                    if (!phase3ExtendBareBindingAtScope(mb, canonicalizer, canonicalTemplates,
                                            filtRule, filtPark, filtN, sc,
                                            binds, bindN, kKeyCap * ExecutionParameters::MAX_ARITY)) {
                                        return false;
                                    }
                                    for (int32_t k = 0; k < keyN; ++k) {
                                        if (k == slotIdx || AdmissionPolicy::isAnchorSpan(keySpans[k])) continue;
                                        const bool pNeg = keySpans[k].len > 0 && keySpans[k].ptr[0] == '!';
                                        StrSpan rArgs[ExecutionParameters::MAX_ARITY];
                                        const int32_t rArity = getArgsSpans(
                                            keySpans[k], rArgs, ExecutionParameters::MAX_ARITY);
                                        StrSpan groundArgs[ExecutionParameters::MAX_ARITY];
                                        for (int32_t a = 0; a < rArity; ++a) {
                                            StrSpan resolved;
                                            if (!phase3ResolveArgBare(rArgs[a], binds, bindN, resolved)) return false;
                                            groundArgs[a] = canonicalTemplates.canonicalArgumentAtScope(
                                                mb, resolved, sc);
                                        }
                                        if (!phase3SignedAtomKnownAtOrAbove(equivalenceQueries, mb, strArena,
                                                pNeg, extractExpressionUniversalSpan(keySpans[k]),
                                                groundArgs, rArity, sc)) {
                                            return false;
                                        }
                                    }
                                    return true;
                                };
                                if (!allPremisesHoldAt(goalScope)) continue;
                                const NameId sMin = liftMinimalScope(
                                    park.scopeId, ownerScope, goalScope, allPremisesHoldAt);
                                if (sMin == NameMap::MAIN_ID
                                    || phase3ScopeClosedOrIgnored(mb, sMin)
                                    || ScopeSyntax::mintsNoWitness(mb.nameMap, sMin, mb.stepHeadContradictionScope)) {
                                    continue;
                                }
                                phase3TryAppendSingleMarkerDemandCandidate(mb, admissionPolicy, canonicalizer,
                                    canonicalTemplates, parameters, strArena, candChars, sMin,
                                    /*negated=*/false, park.arity, park.markerSlot, park.pred,
                                    parkKeySpan, candidates);
                            }
                        }
                    }
                }
            }
        });
    admitAndReplaySingleMarkerCandidates(mb, gArena, strArena, candChars,
        candidates, admissionMemory, rejectedSourceReplay, parameters);
}

/// @brief Wake parked deep single-input operator preimage existences at
///        Phase-3 local quiescence when a visible closed theorem rule connects
///        the open input witness back to known facts and the conclusion.
///
/// @details
/// Runs in `Prover::performElemPhase3` strictly at local quiescence after
/// `prepareQuiescentRuleEqualityReductios` (`D-1255`,
/// `!compressor_mode`, `!ban_disintegration`, `maxIterationNumberVariable >= 2`,
/// both `hash` and `join` engines). Targets
/// strictly `D-1146`-refused deep preimage parks in
/// `mb.overallHashMemory.rejectedMap` — positive flat single-input operator
/// keys (`isConfiguredOperatorCore`, `inputIndices.size() == 1`, non-empty
/// `outputIndices`) whose `"marker"` sits at `inputIndices[0]`, whose
/// non-input/non-output parameters satisfy `isNumberArgument`, and whose output
/// carries iteration depth `>= 1` (`it_1` or deeper) — living at a non-`main`,
/// non-closed, non-ignored, witness-minting scope visible to an active open
/// goal.
///
/// Scans visible anchored closed theorem rules (local `originals` and
/// cumulative `theoremStore`, `D-904`) whose head is a positive flat
/// non-equality `u_`-free atom and whose remaining non-anchor premises are all
/// positive flat non-equality `u_`-free atoms (such as `Peano:6`, excluded from
/// `theoremRelationDemandSlotQualifies` because its premises are atomic).
/// When the candidate slot's input variable is confined, every other argument
/// of that slot is bound, at least one output slot is non-anchor and bound by
/// another non-anchor premise, and the head satisfies `D-1157` head connection,
/// runs bounded iterative backtracking (`D-1011`, `kMaxBacktrackSteps = 4096`)
/// at `goalScope`, then advances from the joined row scope along
/// `[joinedRowScope, goalScope]` to the shallowest non-`main` scope `emitScope`
/// where all anchors, marked-slot bindings, and matched premises hold modulo
/// equivalence classes. Enforces both `maxIterationNumberVariable` and
/// `maxNumberSecondaryVariables` at `emitScope` before queueing and dispatching
/// through `admitAndReplaySingleMarkerCandidates` (`0%` heap, deterministic
/// `I-84` order).
///
/// @param mb The active block reaching quiescence (single-LB Phase 3 seam).
/// @return Nothing.
/// @invariant Zero heap (`I-3` copy-before-mint onto worker scratch arenas);
///            both `hash` and `join` engines (`maxIterationNumberVariable >= 2`);
///            zero recursion (`D-1011`); deterministic filing order (`I-84`);
///            bounded backtracking (`kMaxBacktrackSteps = 4096`); refuses dead
///            demands exceeding `maxNumberSecondaryVariables`.
/// @see wakeQuiescentParkedAlgebraWitnesses,
///      AdmissionPolicy::isAllowedAsOperatorInput,
///      AdmissionMemory::updateAdmissionMap,
///      RejectedSourceReplay::revisitRejected2,
///      Prover::performElemPhase3.
void IntegrationProcessor::demandQuiescentDeepPreimageWitnesses(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.maxIterationNumberVariable < 2
        || parameters.ban_disintegration || parameters.compressor_mode
        || mb.overallHashMemory.rejectedMap.empty()
        || mb.intToBeProved.empty()
        || implicationSubproofs.ownGoalsSettled(mb)) {
        return;
    }

    RT_SCOPE_HERE("PH3_QUIESCENT_DEEP_PREIMAGE_WITNESS_BODY");

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> candChars(&gArena, &dirty);

    // Stage 1: Collect unique active open goal scopes from intToBeProved.
    PagedVector<NameId> goalScopes(&gArena, &dirty);
    {
        ColdHashSet<PodKeyStore<NameId>> seenGoalScopes(&gArena, &dirty);
        for (int32_t i = 1; i <= mb.intToBeProved.count(); ++i) {
            const StatementKey sk = mb.intToBeProved.decodeKey(i);
            assert(sk.orig != 0 && sk.validity != 0
                && "demandQuiescentDeepPreimageWitnesses: intToBeProved entry must be non-zero");
            if (phase3ScopeClosedOrIgnored(mb, sk.validity)
                || ScopeSyntax::mintsNoWitness(mb.nameMap, sk.validity, mb.stepHeadContradictionScope)) {
                continue;
            }
            const int32_t before = seenGoalScopes.count();
            seenGoalScopes.mint(sk.validity);
            if (seenGoalScopes.count() != before) {
                goalScopes.push_back(sk.validity);
            }
        }
    }
    if (goalScopes.empty()) return;

    const auto visibleToAnyGoal = [&](NameId ownerScope) -> bool {
        for (int32_t g = 0; g < goalScopes.size(); ++g) {
            if (phase3IsRowVisibleAt(mb, ownerScope, goalScopes[g])) return true;
        }
        return false;
    };

    // Stage 2: Collect strictly D-1146-refused deep single-input operator preimage parks.
    struct DeepPreimagePark {
        NameId scopeId;
        int32_t arity;
        int32_t markerSlot;
        PagedCharSlice pred;
        PagedCharSlice keyText;
    };
    PagedVector<DeepPreimagePark> parks(&gArena, &dirty);
    const auto& rm = mb.overallHashMemory.rejectedMap;
    for (int32_t id = 1; id <= rm.count(); ++id) {
        const StatementKey sk = Codec<StatementKey>::decode(rm.keyAt(id));
        assert(sk.orig != 0 && sk.validity != 0
            && "demandQuiescentDeepPreimageWitnesses: rejectedMap key must be non-zero");
        if (sk.validity == NameMap::MAIN_ID
            || phase3ScopeClosedOrIgnored(mb, sk.validity)
            || ScopeSyntax::mintsNoWitness(mb.nameMap, sk.validity, mb.stepHeadContradictionScope)
            || !visibleToAnyGoal(sk.validity)) {
            continue;
        }
        const StrSpan keyView = mb.templateInterner.decodeView(sk.orig);
        if (keyView.len == 0 || keyView.ptr[0] == '!' || !phase3IsFlatAtom(keyView)) continue;
        const StrSpan coreSpan = extractExpressionSpan(keyView);
        if (!admissionPolicy.isConfiguredOperatorCore(coreSpan)) continue;
        const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(coreSpan);
        if (cfg == nullptr || cfg->inputIndices.size() != 1 || cfg->outputIndices.empty()) {
            continue;
        }
        StrSpan rawArgs[ExecutionParameters::MAX_ARITY];
        const int32_t arity = getArgsSpans(keyView, rawArgs, ExecutionParameters::MAX_ARITY);
        if (arity <= 0) continue;
        const int32_t inputIdx = cfg->inputIndices[0];
        if (inputIdx < 0 || inputIdx >= arity) continue;
        if (!equalSpans(rawArgs[inputIdx], StrSpan("marker", 6))) continue;
        bool validArgs = true;
        bool hasDeepOutput = false;
        for (int32_t a = 0; a < arity; ++a) {
            if (a == inputIdx) continue;
            if (equalSpans(rawArgs[a], StrSpan("marker", 6))
                || equalSpans(rawArgs[a], StrSpan("marker1", 7))
                || equalSpans(rawArgs[a], StrSpan("marker2", 7))) {
                validArgs = false;
                break;
            }
            bool isOutput = false;
            for (const int32_t out : cfg->outputIndices) {
                if (out == a) { isOutput = true; break; }
            }
            if (isOutput) {
                if (AdmissionPolicy::extractMaxIterationNumber(rawArgs[a]) >= 1) {
                    hasDeepOutput = true;
                }
            } else if (!isNumberArgument(rawArgs[a])) {
                validArgs = false;
                break;
            }
        }
        if (!validArgs || !hasDeepOutput) continue;
        if (AdmissionPolicy::extractMaxIterationNumber(keyView) + 1
                > parameters.maxIterationNumberVariable) {
            continue;
        }

        DeepPreimagePark p{};
        p.scopeId = sk.validity;
        p.arity = arity;
        p.markerSlot = inputIdx;
        p.pred = phase3AppendSlice(candChars, extractExpressionUniversalSpan(keyView));
        p.keyText = phase3AppendSlice(candChars, keyView);
        parks.push_back(p);
    }
    if (parks.empty()) return;

    const auto hasParkFor = [&](StrSpan pred, int32_t arity) -> bool {
        for (int32_t p = 0; p < parks.size(); ++p) {
            if (parks[p].arity == arity) {
                ScratchScope pkFrame(strArena);
                const ScratchString pkPred = phase3CopySliceToScratch(strArena, candChars, parks[p].pred);
                if (equalSpans(StrSpan(pkPred), pred)) return true;
            }
        }
        return false;
    };

    // Stage 3: Collect visible anchored closed theorem rules whose remaining
    // non-anchor premises are positive flat non-equality atoms.
    constexpr int32_t kKeyCap = ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS;
    struct DeepPreimageRuleSlot {
        NameId ownerScope;
        int32_t keyN;
        int32_t markedIdx;
        int32_t markedArgSlot;
        int32_t markedArity;
        PagedCharSlice markedPred;
        PagedCharSlice premises[kKeyCap];
    };
    struct NeededPred {
        int32_t arity;
        PagedCharSlice pred;
    };
    PagedVector<DeepPreimageRuleSlot> ruleSlots(&gArena, &dirty);
    PagedVector<NeededPred> neededPreds(&gArena, &dirty);
    const auto addNeededPred = [&](StrSpan pred, int32_t arity) {
        for (int32_t i = 0; i < neededPreds.size(); ++i) {
            if (neededPreds[i].arity == arity) {
                ScratchScope npFrame(strArena);
                const ScratchString np = phase3CopySliceToScratch(strArena, candChars, neededPreds[i].pred);
                if (equalSpans(StrSpan(np), pred)) return;
            }
        }
        neededPreds.push_back(NeededPred{ arity, phase3AppendSlice(candChars, pred) });
    };

    {
        const Memory* storeBlock = nullptr;
        int32_t storeEnd = 0;
        if (theoremStoreMode() == 1 && mb.theoremStore != nullptr) {
            storeBlock = mb.theoremStore->storeBlock(*mb.theoremStoreStream);
            storeEnd = mb.theoremStore->chainEndOfSegment(*mb.theoremStoreStream, mb.theoremStoreCursor);
        }
        ColdHashSet<PodKeyStore<int64_t>> seenChainOwner(&gArena, &dirty);
        const auto scanOriginals = [&](const Memory& src, int32_t maxChain, const StoreSide* storeSide) {
            const bool fromStore = (storeSide != nullptr);
            const auto& orig = src.overallHashMemory.originals;
            for (int32_t chainId = 1; chainId <= maxChain; ++chainId) {
                if (storeSide != nullptr && !storeSide->allowsOwners(orig, chainId)) {
                    continue;
                }
                const IdVecKeyView kv = viewIdVecKey(orig.inner().keyAt(chainId));
                const int32_t elemN = kv.count();
                if (elemN < 3 || elemN > kKeyCap + 1) continue;
                const int32_t keyN = elemN - 1;

                ScratchScope ruleStrFrame(strArena);
                StrSpan keySpans[kKeyCap];
                bool anchored = false;
                bool closedTheorem = true;
                bool anyParkMatch = false;
                int32_t nonAnchorFlatN = 0;
                for (int32_t k = 0; k < keyN; ++k) {
                    keySpans[k] = src.ruleInterner.decodeView(kv.idAt(k));
                    if (AdmissionPolicy::isAnchorSpan(keySpans[k])) {
                        anchored = true;
                        continue;
                    }
                    if (keySpans[k].len == 0 || keySpans[k].ptr[0] == '!' || !phase3IsFlatAtom(keySpans[k])) {
                        closedTheorem = false;
                        break;
                    }
                    const StrSpan tmpPred = extractExpressionUniversalSpan(keySpans[k]);
                    if (equalSpans(tmpPred, StrSpan("=", 1))) {
                        closedTheorem = false;
                        break;
                    }
                    StrSpan tmpArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t tmpArity = getArgsSpans(keySpans[k], tmpArgs, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < tmpArity; ++a) {
                        if (startsWithSpan(tmpArgs[a], "u_", 2)) {
                            closedTheorem = false;
                            break;
                        }
                    }
                    if (!closedTheorem) break;
                    ++nonAnchorFlatN;
                    if (hasParkFor(tmpPred, tmpArity)) anyParkMatch = true;
                }
                if (!anchored || !closedTheorem || !anyParkMatch || nonAnchorFlatN < 2) continue;

                const StrSpan headSpan = src.ruleInterner.decodeView(kv.idAt(keyN));
                if (headSpan.len == 0 || headSpan.ptr[0] == '!' || !phase3IsFlatAtom(headSpan)) {
                    continue;
                }
                if (equalSpans(extractExpressionUniversalSpan(headSpan), StrSpan("=", 1))) {
                    continue;
                }
                StrSpan headArgs[ExecutionParameters::MAX_ARITY];
                const int32_t headArity = getArgsSpans(headSpan, headArgs, ExecutionParameters::MAX_ARITY);
                bool closedHead = true;
                for (int32_t ha = 0; ha < headArity; ++ha) {
                    if (startsWithSpan(headArgs[ha], "u_", 2)) {
                        closedHead = false;
                        break;
                    }
                }
                if (!closedHead) continue;

                const auto isAnchorArg = [&](StrSpan tok) -> bool {
                    for (int32_t k = 0; k < keyN; ++k) {
                        if (AdmissionPolicy::isAnchorSpan(keySpans[k])
                            && AdmissionPolicy::elementContainsArg(keySpans[k], tok)) {
                            return true;
                        }
                    }
                    return false;
                };

                const int32_t ownerN = orig.runLen(chainId);
                for (int32_t slotIdx = 0; slotIdx < keyN; ++slotIdx) {
                    if (AdmissionPolicy::isAnchorSpan(keySpans[slotIdx])) continue;
                    const StrSpan slotCore = extractExpressionSpan(keySpans[slotIdx]);
                    if (!admissionPolicy.isConfiguredOperatorCore(slotCore)) continue;
                    const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(slotCore);
                    if (cfg == nullptr || cfg->inputIndices.size() != 1 || cfg->outputIndices.empty()) {
                        continue;
                    }
                    StrSpan slotArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t slotArity = getArgsSpans(keySpans[slotIdx], slotArgs, ExecutionParameters::MAX_ARITY);
                    const StrSpan slotPred = extractExpressionUniversalSpan(keySpans[slotIdx]);
                    if (!hasParkFor(slotPred, slotArity)) continue;
                    const int32_t markedArgSlot = cfg->inputIndices[0];
                    if (markedArgSlot < 0 || markedArgSlot >= slotArity) continue;
                    const StrSpan cand = slotArgs[markedArgSlot];

                    // Confinement: candidate appears in no other premise.
                    if (AdmissionPolicy::occursInOtherElements(keySpans, keyN, slotIdx, cand)) {
                        continue;
                    }

                    // Every other arg of slotIdx is bound by anchor or another premise;
                    // at least one output slot is non-anchor and bound by another non-anchor premise.
                    bool allOtherBound = true;
                    bool hasBoundOutput = false;
                    for (int32_t a = 0; a < slotArity; ++a) {
                        if (a == markedArgSlot) continue;
                        if (equalSpans(slotArgs[a], cand)) {
                            allOtherBound = false;
                            break;
                        }
                        bool inAnchor = false;
                        bool inOtherNonAnchor = false;
                        for (int32_t k = 0; k < keyN; ++k) {
                            if (k == slotIdx || !AdmissionPolicy::elementContainsArg(keySpans[k], slotArgs[a])) {
                                continue;
                            }
                            if (AdmissionPolicy::isAnchorSpan(keySpans[k])) inAnchor = true;
                            else inOtherNonAnchor = true;
                        }
                        if (!inAnchor && !inOtherNonAnchor) {
                            allOtherBound = false;
                            break;
                        }
                        bool isOutput = false;
                        for (const int32_t out : cfg->outputIndices) {
                            if (out == a) { isOutput = true; break; }
                        }
                        if (isOutput && !inAnchor && inOtherNonAnchor) {
                            hasBoundOutput = true;
                        }
                    }
                    if (!allOtherBound || !hasBoundOutput) continue;

                    // Head connection (D-1157): head names cand and at least one
                    // non-anchor variable occurring in another non-anchor premise.
                    bool headHasCand = false;
                    bool headHasKnown = false;
                    for (int32_t ha = 0; ha < headArity; ++ha) {
                        if (equalSpans(headArgs[ha], cand)) {
                            headHasCand = true;
                            continue;
                        }
                        if (headHasKnown || isAnchorArg(headArgs[ha])) continue;
                        for (int32_t k = 0; k < keyN; ++k) {
                            if (k == slotIdx || AdmissionPolicy::isAnchorSpan(keySpans[k])) continue;
                            if (AdmissionPolicy::elementContainsArg(keySpans[k], headArgs[ha])) {
                                headHasKnown = true;
                                break;
                            }
                        }
                    }
                    if (!headHasCand || !headHasKnown) continue;

                    const int32_t emitN = fromStore ? 1 : ownerN;
                    bool addedAny = false;
                    for (int32_t o = 0; o < emitN; ++o) {
                        const NameId ownerScope = fromStore
                            ? NameMap::MAIN_ID
                            : static_cast<NameId>(static_cast<uint64_t>(readRuleOwnerAt(orig, chainId, o)) & 0xffffffffu);
                        if (ownerScope == 0
                            || phase3ScopeClosedOrIgnored(mb, ownerScope)
                            || !visibleToAnyGoal(ownerScope)) {
                            continue;
                        }
                        assert(chainId >= 1 && chainId <= 0xffffff
                            && "demandQuiescentDeepPreimageWitnesses: chainId exceeds 24-bit dedup field");
                        assert(slotIdx >= 0 && slotIdx <= 0x3f
                            && "demandQuiescentDeepPreimageWitnesses: slotIdx exceeds 6-bit dedup field");
                        const uint64_t dedupHi = (uint64_t{fromStore ? 1u : 0u} << 30)
                            | (static_cast<uint64_t>(chainId) << 6)
                            | static_cast<uint64_t>(slotIdx);
                        const int64_t dedupKey = static_cast<int64_t>(
                            (dedupHi << 32) | static_cast<uint64_t>(static_cast<uint32_t>(ownerScope)));
                        const int32_t before = seenChainOwner.count();
                        seenChainOwner.mint(dedupKey);
                        if (seenChainOwner.count() == before) continue;

                        DeepPreimageRuleSlot rs{};
                        rs.ownerScope = ownerScope;
                        rs.keyN = keyN;
                        rs.markedIdx = slotIdx;
                        rs.markedArgSlot = markedArgSlot;
                        rs.markedArity = slotArity;
                        rs.markedPred = phase3AppendSlice(candChars, slotPred);
                        for (int32_t k = 0; k < keyN; ++k) {
                            rs.premises[k] = phase3AppendSlice(candChars, keySpans[k]);
                        }
                        ruleSlots.push_back(rs);
                        addedAny = true;
                    }
                    if (addedAny) {
                        for (int32_t k = 0; k < keyN; ++k) {
                            if (k == slotIdx || AdmissionPolicy::isAnchorSpan(keySpans[k])) continue;
                            StrSpan rArgs[ExecutionParameters::MAX_ARITY];
                            const int32_t rArity = getArgsSpans(keySpans[k], rArgs, ExecutionParameters::MAX_ARITY);
                            addNeededPred(extractExpressionUniversalSpan(keySpans[k]), rArity);
                        }
                    }
                }
            }
        };
        scanOriginals(mb, mb.overallHashMemory.originals.count(), /*storeSide=*/nullptr);
        if (storeBlock != nullptr && storeEnd > 0) {
            const StoreSide storeSide = mb.theoremStore->cumulativeSide(mb);
            scanOriginals(*storeBlock, storeEnd, &storeSide);
        }
    }
    if (ruleSlots.empty() || neededPreds.empty()) return;

    // Stage 4: Build a single scratch sorted table of known positive flat non-anchor rows
    // matching any remaining premise (pred, arity).
    struct KnownRow {
        NameId scopeId;
        int32_t arity;
        StrSpan predName;
        StrSpan scopeName;
        StrSpan text;
        StrSpan args[ExecutionParameters::MAX_ARITY];
    };
    PagedVector<KnownRow> rawKnown(&gArena, &dirty);
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.negation != 0 || row.isAnchor != 0
            || phase3ScopeClosedOrIgnored(mb, row.validityId)) {
            continue;
        }
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) {
            continue;
        }
        const StrSpan raw = mb.nameMap.decodeView(row.originalId);
        if (!phase3IsFlatAtom(raw)) continue;
        const StrSpan predSpan = extractExpressionUniversalSpan(raw);
        bool needed = false;
        for (int32_t n = 0; n < neededPreds.size(); ++n) {
            if (neededPreds[n].arity == row.arity) {
                ScratchScope npFrame(strArena);
                const ScratchString np = phase3CopySliceToScratch(strArena, candChars, neededPreds[n].pred);
                if (equalSpans(StrSpan(np), predSpan)) { needed = true; break; }
            }
        }
        if (!needed) continue;

        const ScratchString copy = ScratchString::copyFrom(strArena, raw.ptr, raw.len);
        const StrSpan span(copy);
        const StrSpan rowScopeView = mb.nameMap.decodeView(row.validityId);
        const ScratchString rowScopeCopy = ScratchString::copyFrom(
            strArena, rowScopeView.ptr, rowScopeView.len);
        KnownRow kr{};
        kr.scopeId = row.validityId;
        kr.arity = row.arity;
        kr.predName = extractExpressionUniversalSpan(span);
        kr.scopeName = StrSpan(rowScopeCopy);
        kr.text = span;
        const int32_t parsedN = getArgsSpans(span, kr.args, ExecutionParameters::MAX_ARITY);
        assert(parsedN == row.arity && "demandQuiescentDeepPreimageWitnesses: known row arity mismatch");
        (void)parsedN;
        rawKnown.push_back(kr);
    }
    if (rawKnown.empty()) return;

    const int32_t knownN = rawKnown.size();
    KnownRow* sortedKnown = allocScratchArray<KnownRow>(gArena, knownN);
    for (int32_t i = 0; i < knownN; ++i) sortedKnown[i] = rawKnown[i];
    std::sort(sortedKnown, sortedKnown + knownN, [](const KnownRow& a, const KnownRow& b) {
        const int pc = compareSpans(a.predName, b.predName);
        if (pc != 0) return pc < 0;
        if (a.arity != b.arity) return a.arity < b.arity;
        const int tc = compareSpans(a.text, b.text);
        if (tc != 0) return tc < 0;
        return compareSpans(a.scopeName, b.scopeName) < 0;
    });

    const auto findRowsRange = [&](StrSpan predName, int32_t arity, int32_t& loOut, int32_t& hiOut) {
        const auto cmpPredArity = [](const KnownRow& a, const KnownRow& b) {
            const int pc = compareSpans(a.predName, b.predName);
            if (pc != 0) return pc < 0;
            return a.arity < b.arity;
        };
        KnownRow targetRow{};
        targetRow.arity = arity;
        targetRow.predName = predName;
        const KnownRow* const knownBegin = sortedKnown;
        const KnownRow* const knownEnd = sortedKnown + knownN;
        const KnownRow* const loPtr = std::lower_bound(knownBegin, knownEnd, targetRow, cmpPredArity);
        const KnownRow* const hiPtr = std::upper_bound(loPtr, knownEnd, targetRow, cmpPredArity);
        loOut = static_cast<int32_t>(loPtr - sortedKnown);
        hiOut = static_cast<int32_t>(hiPtr - sortedKnown);
    };

    struct PremPlan {
        int32_t arity;
        int32_t lo;
        int32_t hi;
        StrSpan args[ExecutionParameters::MAX_ARITY];
    };
    struct SearchFrame {
        int32_t nextRow;
        int32_t savedBindN;
        NameId savedScope;
    };

    PagedVector<Phase3SingleMarkerDemandCandidate> candidates(&gArena, &dirty);
    for (int32_t pIdx = 0; pIdx < parks.size(); ++pIdx) {
        const DeepPreimagePark& park = parks[pIdx];
        ScratchScope parkStrFrame(strArena);
        const ScratchString parkKeyCopy = phase3CopySliceToScratch(strArena, candChars, park.keyText);
        const StrSpan parkKeySpan(parkKeyCopy);
        StrSpan parkArgs[ExecutionParameters::MAX_ARITY];
        const int32_t pArity = getArgsSpans(parkKeySpan, parkArgs, ExecutionParameters::MAX_ARITY);
        assert(pArity == park.arity && "demandQuiescentDeepPreimageWitnesses: park arity mismatch");
        (void)pArity;

        for (int32_t rIdx = 0; rIdx < ruleSlots.size(); ++rIdx) {
            const DeepPreimageRuleSlot& rs = ruleSlots[rIdx];
            if (park.arity != rs.markedArity
                || park.markerSlot != rs.markedArgSlot
                || phase3CompareSlices(candChars, park.pred, rs.markedPred) != 0) {
                continue;
            }

            ScratchScope ruleCopyFrame(strArena);
            StrSpan premSpans[kKeyCap];
            for (int32_t k = 0; k < rs.keyN; ++k) {
                premSpans[k] = StrSpan(phase3CopySliceToScratch(strArena, candChars, rs.premises[k]));
            }
            StrSpan markedRuleArgs[ExecutionParameters::MAX_ARITY];
            const int32_t mRuleArity = getArgsSpans(premSpans[rs.markedIdx], markedRuleArgs, ExecutionParameters::MAX_ARITY);
            assert(mRuleArity == rs.markedArity);
            (void)mRuleArity;

            PremPlan rawOther[kKeyCap];
            int32_t otherN = 0;
            bool possible = true;
            for (int32_t k = 0; k < rs.keyN; ++k) {
                if (k == rs.markedIdx || AdmissionPolicy::isAnchorSpan(premSpans[k])) continue;
                PremPlan& plan = rawOther[otherN];
                plan.arity = getArgsSpans(premSpans[k], plan.args, ExecutionParameters::MAX_ARITY);
                findRowsRange(extractExpressionUniversalSpan(premSpans[k]), plan.arity, plan.lo, plan.hi);
                if (plan.lo >= plan.hi) {
                    possible = false;
                    break;
                }
                ++otherN;
            }
            if (!possible || otherN == 0) continue;

            for (int32_t g = 0; g < goalScopes.size(); ++g) {
                const NameId goalScope = goalScopes[g];
                if (!phase3IsRowVisibleAt(mb, park.scopeId, goalScope)
                    || !phase3IsRowVisibleAt(mb, rs.ownerScope, goalScope)) {
                    continue;
                }

                canonicalizer.initializeCanonicalScope(mb, goalScope);
                StrReplacement binds[kKeyCap * ExecutionParameters::MAX_ARITY];
                int32_t bindN = 0;
                const auto bindArg = [&](StrSpan varTok, StrSpan valTok, NameId sc) -> bool {
                    for (int32_t b = 0; b < bindN; ++b) {
                        if (equalSpans(binds[b].key, varTok)) {
                            return phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                                binds[b].value, valTok, sc);
                        }
                    }
                    assert(bindN < kKeyCap * ExecutionParameters::MAX_ARITY
                        && "demandQuiescentDeepPreimageWitnesses: binding table overflow");
                    binds[bindN++] = StrReplacement{ varTok, valTok };
                    return true;
                };

                bool anchorsOk = true;
                for (int32_t k = 0; k < rs.keyN; ++k) {
                    if (!AdmissionPolicy::isAnchorSpan(premSpans[k])) continue;
                    if (!equivalenceQueries.elementKnownAtOrAbove(premSpans[k], goalScope, mb)) {
                        anchorsOk = false;
                        break;
                    }
                    StrSpan aArgs[ExecutionParameters::MAX_ARITY];
                    const int32_t aArity = getArgsSpans(premSpans[k], aArgs, ExecutionParameters::MAX_ARITY);
                    for (int32_t a = 0; a < aArity; ++a) {
                        if (!bindArg(aArgs[a], aArgs[a], goalScope)) {
                            anchorsOk = false;
                            break;
                        }
                    }
                    if (!anchorsOk) break;
                }
                if (!anchorsOk) continue;

                bool markedOk = true;
                for (int32_t a = 0; a < rs.markedArity; ++a) {
                    if (a == rs.markedArgSlot) continue;
                    if (!bindArg(markedRuleArgs[a], parkArgs[a], goalScope)) {
                        markedOk = false;
                        break;
                    }
                }
                if (!markedOk) continue;

                // Greedy bound-variable-first premise ordering over otherN <= kKeyCap.
                PremPlan ordered[kKeyCap];
                bool used[kKeyCap] = {};
                StrSpan knownVars[kKeyCap * ExecutionParameters::MAX_ARITY];
                int32_t knownVarN = 0;
                for (int32_t b = 0; b < bindN; ++b) knownVars[knownVarN++] = binds[b].key;
                for (int32_t pos = 0; pos < otherN; ++pos) {
                    int32_t bestIdx = -1;
                    int32_t bestBound = -1;
                    int32_t bestSpan = 0;
                    for (int32_t c = 0; c < otherN; ++c) {
                        if (used[c]) continue;
                        int32_t boundCnt = 0;
                        for (int32_t a = 0; a < rawOther[c].arity; ++a) {
                            for (int32_t v = 0; v < knownVarN; ++v) {
                                if (equalSpans(knownVars[v], rawOther[c].args[a])) {
                                    ++boundCnt;
                                    break;
                                }
                            }
                        }
                        const int32_t spanSize = rawOther[c].hi - rawOther[c].lo;
                        if (bestIdx < 0 || boundCnt > bestBound
                            || (boundCnt == bestBound && spanSize < bestSpan)) {
                            bestIdx = c;
                            bestBound = boundCnt;
                            bestSpan = spanSize;
                        }
                    }
                    assert(bestIdx >= 0);
                    used[bestIdx] = true;
                    ordered[pos] = rawOther[bestIdx];
                    for (int32_t a = 0; a < ordered[pos].arity; ++a) {
                        bool present = false;
                        for (int32_t v = 0; v < knownVarN; ++v) {
                            if (equalSpans(knownVars[v], ordered[pos].args[a])) {
                                present = true;
                                break;
                            }
                        }
                        if (!present) {
                            assert(knownVarN < kKeyCap * ExecutionParameters::MAX_ARITY
                                && "demandQuiescentDeepPreimageWitnesses: known-variable table overflow");
                            knownVars[knownVarN++] = ordered[pos].args[a];
                        }
                    }
                }

                // Bounded iterative backtracking (D-1011, explicit stack <= kKeyCap)
                // at goalScope (already initialized above; all ancestors visible to
                // goalScope are active, non-ignored, witness-minting, and comparable).
                constexpr int32_t kMaxBacktrackSteps = 4096;
                const NameId baseJoin = (mb.nameMap.ancLen(park.scopeId) >= mb.nameMap.ancLen(rs.ownerScope))
                    ? park.scopeId : rs.ownerScope;
                SearchFrame frames[kKeyCap];
                int32_t chosenRows[kKeyCap]{};
                int32_t depth = 0;
                int32_t steps = 0;
                frames[0] = SearchFrame{ ordered[0].lo, bindN, baseJoin };
                while (depth >= 0) {
                    SearchFrame& f = frames[depth];
                    if (f.nextRow >= ordered[depth].hi) {
                        --depth;
                        continue;
                    }
                    if (++steps > kMaxBacktrackSteps) break;
                    const int32_t r = f.nextRow++;
                    bindN = f.savedBindN;
                    const KnownRow& row = sortedKnown[r];
                    if (!phase3IsRowVisibleAt(mb, row.scopeId, goalScope)) continue;
                    assert(mb.nameMap.comparable(f.savedScope, row.scopeId)
                        && "demandQuiescentDeepPreimageWitnesses: scopes visible to goalScope must be comparable");
                    const NameId nextScope = mb.nameMap.deeperOf(f.savedScope, row.scopeId);
                    bool ok = true;
                    for (int32_t a = 0; a < ordered[depth].arity; ++a) {
                        if (!bindArg(ordered[depth].args[a], row.args[a], goalScope)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    chosenRows[depth] = r;

                    if (depth + 1 == otherN) {
                        // Find the shallowest scope on [nextScope, goalScope] where all
                        // anchors, marked-slot bindings, and matched premises hold.
                        const int32_t startIdx = mb.nameMap.ancLen(nextScope) - 1;
                        const int32_t goalAncN = mb.nameMap.ancLen(goalScope);
                        assert(startIdx >= 0 && startIdx < goalAncN
                            && mb.nameMap.ancAt(goalScope, startIdx) == nextScope
                            && "demandQuiescentDeepPreimageWitnesses: nextScope must lie on goalScope chain");
                        NameId emitScope = 0;
                        for (int32_t sIdx = startIdx; sIdx < goalAncN; ++sIdx) {
                            const NameId candScope = mb.nameMap.ancAt(goalScope, sIdx);
                            canonicalizer.initializeCanonicalScope(mb, candScope);
                            StrReplacement emitBinds[kKeyCap * ExecutionParameters::MAX_ARITY];
                            int32_t emitBindN = 0;
                            const auto emitBindArg = [&](StrSpan varTok, StrSpan valTok) -> bool {
                                for (int32_t b = 0; b < emitBindN; ++b) {
                                    if (equalSpans(emitBinds[b].key, varTok)) {
                                        return phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates,
                                            emitBinds[b].value, valTok, candScope);
                                    }
                                }
                                assert(emitBindN < kKeyCap * ExecutionParameters::MAX_ARITY
                                    && "demandQuiescentDeepPreimageWitnesses: emit binding table overflow");
                                emitBinds[emitBindN++] = StrReplacement{ varTok, valTok };
                                return true;
                            };

                            bool validAtCand = true;
                            for (int32_t k = 0; k < rs.keyN && validAtCand; ++k) {
                                if (!AdmissionPolicy::isAnchorSpan(premSpans[k])) continue;
                                if (!equivalenceQueries.elementKnownAtOrAbove(premSpans[k], candScope, mb)) {
                                    validAtCand = false;
                                    break;
                                }
                                StrSpan aArgs[ExecutionParameters::MAX_ARITY];
                                const int32_t aArity = getArgsSpans(premSpans[k], aArgs, ExecutionParameters::MAX_ARITY);
                                for (int32_t a = 0; a < aArity; ++a) {
                                    if (!emitBindArg(aArgs[a], aArgs[a])) {
                                        validAtCand = false;
                                        break;
                                    }
                                }
                            }
                            for (int32_t a = 0; a < rs.markedArity && validAtCand; ++a) {
                                if (a == rs.markedArgSlot) continue;
                                if (!emitBindArg(markedRuleArgs[a], parkArgs[a])) {
                                    validAtCand = false;
                                    break;
                                }
                            }
                            for (int32_t d = 0; d < otherN && validAtCand; ++d) {
                                const KnownRow& matchedRow = sortedKnown[chosenRows[d]];
                                for (int32_t a = 0; a < ordered[d].arity; ++a) {
                                    if (!emitBindArg(ordered[d].args[a], matchedRow.args[a])) {
                                        validAtCand = false;
                                        break;
                                    }
                                }
                            }
                            if (validAtCand) {
                                emitScope = candScope;
                                break;
                            }
                        }
                        assert(emitScope != 0
                            && "demandQuiescentDeepPreimageWitnesses: match validated at goalScope must hold on [nextScope, goalScope]");
                        assert(emitScope != NameMap::MAIN_ID
                            && "demandQuiescentDeepPreimageWitnesses: park.scopeId != MAIN_ID keeps emitScope non-main");
                        if (emitScope != goalScope) {
                            canonicalizer.initializeCanonicalScope(mb, goalScope);
                        }

                        ScratchScope canonFrame(strArena);
                        const ScratchString kCanon = canonicalTemplates.canonicalAdmissionText(
                            mb, parkKeySpan, emitScope, strArena);
                        const StrSpan kCanonSpan(kCanon);
                        if (AdmissionPolicy::extractMaxIterationNumber(kCanonSpan) + 1
                                > parameters.maxIterationNumberVariable) {
                            continue;
                        }
                        if (admissionPolicy.countPatternOccurrences(kCanonSpan, mb, emitScope) + 1
                                > parameters.maxNumberSecondaryVariables) {
                            continue;
                        }
                        Phase3SingleMarkerDemandCandidate cand{};
                        cand.scopeId = emitScope;
                        cand.negated = false;
                        cand.arity = park.arity;
                        cand.markerSlot = park.markerSlot;
                        cand.scopeText = phase3AppendSlice(candChars, mb.nameMap.decodeView(emitScope));
                        cand.pred = park.pred;
                        cand.demandText = phase3AppendSlice(candChars, kCanonSpan);
                        candidates.push_back(cand);
                        break;
                    }
                    assert(depth + 1 < kKeyCap);
                    ++depth;
                    frames[depth] = SearchFrame{ ordered[depth].lo, bindN, nextScope };
                }
            }
        }
    }

    admitAndReplaySingleMarkerCandidates(mb, gArena, strArena, candChars,
        candidates, admissionMemory, rejectedSourceReplay, parameters);
}

/// @brief Deposit scope-local variable-copy equalities strictly before a block
///        sleeps unsolved when visible equality-head or equality-premise rules
///        are blocked by `join_distinct_binding` collisions.
///
/// @details
/// Unified end-of-Phase-3 pass run strictly after `GoalBacktrack` quiescence
/// when `!mb.mutatedThisBurst` and the block would otherwise sleep unsolved.
/// Builds a predicate-filtered `Phase3CanonTable` per active open `goalScope`
/// (excluding `NameMap::MAIN_ID` in Pass B when @p allowMainScope is false), then
/// runs:
/// - **Pass B first (Equality-premise collisions, when `!phase3ScopeClosedOrIgnored(main)`):**
///   matches `main`-visible rules carrying a unique positive flat `(=[u, v])`
///   premise (`u != v`, bare variables) with `u` and `v` unified onto `eqVar` to
///   locate singleton non-anchor plain base variables (`isNumberArgument`)
///   producing an unknown non-reflexive positive flat head `H` (allowing uninterned
///   head predicates and constants). Flushes Pass B candidates at `goalScope` and
///   returns immediately if `mb.mutatedThisBurst` is raised (`D-1159`).
/// - **Pass A second (Equality-head collisions, only if Pass B made no mutation):**
///   matches visible positive flat equality-head rules (`=[u, v]`, `u != v`)
///   modulo canonical equivalence classes at `goalScope` while counting only
///   non-weak (`!intWeakVariables`) members against `join_distinct_binding`
///   multiplicities and queuing `<member>_copy` at `goalScope` (`D-1160`).
///
/// Qualifying `(scope, baseName)` pairs are sorted deterministically (`I-84`),
/// deduplicated, and deposited via
/// `DisintegrationProcessor::depositVariableCopyEquality`, respecting `I-327`.
///
/// @param mb             The active block about to sleep unsolved (single-LB Phase 3 seam).
/// @param allowMainScope When true (leaf block with no child logical blocks), allows
///                       Pass B to evaluate and deposit at `NameMap::MAIN_ID`.
/// @return Nothing.
/// @invariant Zero heap (`I-3`); iterative search only (`D-1011`); no-op when
///            `!parameters.join_distinct_binding`, `ban_disintegration`,
///            `compressor_mode`, `skip_eq_classes`, or no open goal exists.
/// @see DisintegrationProcessor::depositVariableCopyEquality,
///      Prover::performElemPhase3.
void IntegrationProcessor::depositQuiescentJoinCollisionCopies(Memory& mb, bool allowMainScope) {
    if (!mb.isActive || mb.contradictionRegistered()
        || !parameters.join_distinct_binding
        || parameters.ban_disintegration
        || parameters.compressor_mode
        || parameters.skip_eq_classes
        || (mb.intToBeProved.empty() && !mb.primedForContradiction)
        || (!mb.primedForContradiction && implicationSubproofs.ownGoalsSettled(mb))) {
        return;
    }

    RT_SCOPE_HERE("PH3_QUIESCENT_JOIN_COLLISION_COPY_BODY");
    ensureOriginalsHeadIndexBuilt(mb);

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> textBuf(&gArena, &dirty);

    // Stage 1: Collect forbidden anchor arguments (I-327) and active open goal scopes.
    ColdHashSet<PodKeyStore<NameId>> forbiddenCopyIds(&gArena, &dirty);
    PagedVector<PagedCharSlice> anchorCopySlices(&gArena, &dirty);
    phase3CollectForbiddenAnchorCopies(mb, textBuf, forbiddenCopyIds, anchorCopySlices);

    PagedVector<NameId> goalScopes(&gArena, &dirty);
    {
        ColdHashSet<PodKeyStore<NameId>> seenGoalScopes(&gArena, &dirty);
        const auto addGoalScope = [&](NameId scopeId) {
            assert(scopeId != 0 && "depositQuiescentJoinCollisionCopies: goal scope must be non-zero");
            if (phase3ScopeClosedOrIgnored(mb, scopeId)) return;
            canonicalizer.initializeCanonicalScope(mb, scopeId);
            const int32_t before = seenGoalScopes.count();
            seenGoalScopes.mint(scopeId);
            if (seenGoalScopes.count() != before) goalScopes.push_back(scopeId);
        };
        const int32_t goalCount = mb.intToBeProved.count();
        for (int32_t gi = 1; gi <= goalCount; ++gi) {
            const StatementKey gk = Codec<StatementKey>::decode(mb.intToBeProved.keyAt(gi));
            assert(gk.orig != 0 && gk.validity != 0
                && "depositQuiescentJoinCollisionCopies: goal key must have non-zero orig and validity");
            if (phase3ScopeClosedOrIgnored(mb, gk.validity)) continue;
            ScratchScope checkFrame(strArena);
            const StrSpan rawGoal = mb.nameMap.decodeView(gk.orig);
            const ScratchString goalCopy = ScratchString::copyFrom(strArena, rawGoal.ptr, rawGoal.len);
            if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(goalCopy), gk.validity, mb)) continue;
            addGoalScope(gk.validity);
        }
        if (mb.primedForContradiction && !phase3ScopeClosedOrIgnored(mb, NameMap::MAIN_ID)) {
            addGoalScope(NameMap::MAIN_ID);
        }
    }
    if (goalScopes.empty()) return;

    // Stage 2: Compile candidate Kind-1 (equality-head) and Kind-2 (equality-premise) rules once.
    struct CompiledEqHeadRule {
        int32_t premStart;
        int32_t premCount;
        int32_t ownerStart;
        int32_t ownerCount;
        int32_t varCount;
        int16_t headVar[2];
        NameId headFixed[2];
    };
    struct CompiledEqPremRule {
        int32_t premStart;
        int32_t premCount;
        int32_t varCount;
        int16_t eqVar;
        bool headIsEq;
        Phase3CompiledAtom headAtom;
    };
    PagedVector<Phase3CompiledAtom> eqHeadPrems(&gArena, &dirty);
    PagedVector<NameId> eqHeadOwners(&gArena, &dirty);
    PagedVector<CompiledEqHeadRule> eqHeadRules(&gArena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> eqHeadWantedPreds(&gArena, &dirty);

    PagedVector<Phase3CompiledAtom> eqPremPrems(&gArena, &dirty);
    PagedVector<CompiledEqPremRule> eqPremRules(&gArena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> eqPremWantedPreds(&gArena, &dirty);

    const Phase3StoreView store = phase3ResolveTheoremStore(mb);
    const auto internFn = [&](StrSpan tok) { return static_cast<int32_t>(mb.nameMap.lookup(tok)); };
    const auto isPosFlatAtom = [](StrSpan s) -> bool {
        return s.len >= 4 && s.ptr[0] == '(' && phase3IsFlatAtom(s);
    };
    const auto hasAnchorCopy = [&](StrSpan baseView) -> bool {
        ScratchScope copyChk(strArena);
        const ScratchString copyBuf = concatScratch(strArena, { baseView, StrSpan("_copy", 5) });
        return phase3SliceListContainsSpan(textBuf, anchorCopySlices, StrSpan(copyBuf));
    };
    const auto lookupClassSize = [](const ColdHashSet<PodKeyStore<NameId>>& keys,
            const PagedVector<int32_t>& sizes, NameId canonId) -> int32_t {
        const int32_t cid = keys.lookup(canonId);
        return (cid != 0) ? sizes[cid - 1] : 1;
    };

    PagedVector<NameId> passBGoalScopes(&gArena, &dirty);
    for (int32_t g = 0; g < goalScopes.size(); ++g) {
        if (allowMainScope || goalScopes[g] != NameMap::MAIN_ID) passBGoalScopes.push_back(goalScopes[g]);
    }

    // Kind 2: Main-visible equality-premise rules (`unique (=[u, v])`, `substN >= 1`).
    if (!passBGoalScopes.empty() && !phase3ScopeClosedOrIgnored(mb, NameMap::MAIN_ID)) {
        phase3ForEachVisibleOriginalChain(mb, store, Phase3OwnerFilter::MainOnly,
            /*filterLocal=*/true,
            [&](const Memory& src, int32_t, bool, IdVecKeyView kv) {
                const int32_t count = kv.count();
                if (count < 3 || count > ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1) return;
                const StrSpan headText = src.ruleInterner.decodeView(kv.idAt(count - 1));
                if (!isPosFlatAtom(headText)) return;

                StrSpan varToks[ExecutionParameters::MAX_KEY_SLOTS];
                int32_t varCount = 0;
                bool hasEq = false;
                bool hasAnc = false;
                int16_t eqV0 = -1;
                int16_t eqV1 = -1;
                Phase3CompiledAtom ancAtom{};
                Phase3CompiledAtom nonEqPrems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t nonEqN = 0;
                int32_t substN = 0;
                int32_t ancIdx = -1;
                for (int32_t p = 0; p < count - 1; ++p) {
                    const StrSpan pText = src.ruleInterner.decodeView(kv.idAt(p));
                    if (!isPosFlatAtom(pText)) return;
                    Phase3CompiledAtom compiled{};
                    if (startsWithSpan(pText, "(=[", 3)) {
                        if (hasEq) return;
                        const auto allowEqPred = [](StrSpan) -> int32_t { return -1; };
                        if (!phase3CompileAtom(pText, false, varToks, varCount,
                                ExecutionParameters::MAX_KEY_SLOTS, allowEqPred, internFn, compiled)
                            || compiled.arity != 2 || compiled.argVar[0] < 0
                            || compiled.argVar[1] < 0 || compiled.argVar[0] == compiled.argVar[1]) {
                            return;
                        }
                        hasEq = true;
                        eqV0 = compiled.argVar[0];
                        eqV1 = compiled.argVar[1];
                        continue;
                    }
                    if (!phase3CompileAtom(pText, false, varToks, varCount,
                            ExecutionParameters::MAX_KEY_SLOTS, internFn, internFn, compiled)) {
                        return;
                    }
                    if (startsWithSpan(pText, "(Anchor", 7)) {
                        if (hasAnc) return;
                        hasAnc = true;
                        ancAtom = compiled;
                        ancIdx = nonEqN;
                        nonEqPrems[nonEqN++] = compiled;
                    } else {
                        nonEqPrems[nonEqN++] = compiled;
                        ++substN;
                    }
                }
                if (!hasEq || substN == 0) return;
                if (hasAnc) {
                    for (int32_t a = 0; a < ancAtom.arity; ++a) {
                        if (ancAtom.argVar[a] == eqV0 || ancAtom.argVar[a] == eqV1) return;
                    }
                }
                const auto varAllowed = [&](int16_t v) -> bool {
                    if (v < 0 || v == eqV0 || v == eqV1) return true;
                    if (hasAnc) {
                        for (int32_t a = 0; a < ancAtom.arity; ++a) {
                            if (ancAtom.argVar[a] == v) return true;
                        }
                    }
                    return false;
                };
                bool substMentionsEqVar = false;
                for (int32_t s = 0; s < nonEqN; ++s) {
                    if (s == ancIdx) continue;
                    for (int32_t a = 0; a < nonEqPrems[s].arity; ++a) {
                        const int16_t v = nonEqPrems[s].argVar[a];
                        if (!varAllowed(v)) return;
                        if (v == eqV0 || v == eqV1) substMentionsEqVar = true;
                    }
                }
                if (!substMentionsEqVar) return;
                const auto allowAbsentIntern = [&](StrSpan tok) -> int32_t {
                    const int32_t id = static_cast<int32_t>(mb.nameMap.lookup(tok));
                    return (id != 0) ? id : -1;
                };
                Phase3CompiledAtom headAtom{};
                if (!phase3CompileAtom(headText, false, varToks, varCount,
                        ExecutionParameters::MAX_KEY_SLOTS, allowAbsentIntern, allowAbsentIntern, headAtom)) {
                    return;
                }
                for (int32_t a = 0; a < headAtom.arity; ++a) {
                    if (!varAllowed(headAtom.argVar[a])) return;
                }
                const auto remapEqVar = [&](Phase3CompiledAtom& atom) {
                    for (int32_t a = 0; a < atom.arity; ++a) {
                        if (atom.argVar[a] == eqV1) atom.argVar[a] = eqV0;
                    }
                };
                CompiledEqPremRule er{};
                er.premStart = eqPremPrems.size();
                er.premCount = nonEqN;
                er.varCount = varCount;
                er.eqVar = eqV0;
                for (int32_t s = 0; s < nonEqN; ++s) {
                    remapEqVar(nonEqPrems[s]);
                    eqPremPrems.push_back(nonEqPrems[s]);
                    eqPremWantedPreds.mint(phase3PackPredKey(nonEqPrems[s].predId, 0, nonEqPrems[s].arity));
                }
                remapEqVar(headAtom);
                er.headIsEq = startsWithSpan(headText, "(=[", 3) && headAtom.arity == 2;
                er.headAtom = headAtom;
                if (headAtom.predId > 0) {
                    eqPremWantedPreds.mint(phase3PackPredKey(headAtom.predId, 0, headAtom.arity));
                }
                eqPremRules.push_back(er);
            });
    }

    // Stage 3A: Run Pass B FIRST (equality-premise collisions, D-1159); return immediately on mutation.
    PagedVector<Phase3VarCopyCandidate> candidates(&gArena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> queuedScopeCanon(&gArena, &dirty);
    if (!eqPremRules.empty()) {
        for (int32_t gIdx = 0; gIdx < passBGoalScopes.size(); ++gIdx) {
            const NameId goalScope = passBGoalScopes[gIdx];
            ScratchScope scFrame(gArena);
            DirtyState scDirty = DirtyState::Clean;
            canonicalizer.initializeCanonicalScope(mb, goalScope);

            Phase3CanonTable table(gArena, &scDirty);
            table.build(mb, canonicalizer, goalScope, gArena, /*includeNeg=*/true,
                /*skipAnchors=*/false, /*excludeContraScopes=*/false,
                /*maxIter=*/-1, &eqPremWantedPreds,
                /*skipClosedOrHypo=*/false, /*keepRawArgs=*/false, /*buildPostings=*/true);
            if (table.rows.empty()) continue;

            ColdHashSet<PodKeyStore<NameId>> totalClassKeys(&gArena, &scDirty);
            PagedVector<int32_t> totalClassSizes(&gArena, &scDirty);
            ColdHashSet<PodKeyStore<NameId>> goalForbiddenCanon(&gArena, &scDirty);
            phase3BuildClassSizeMap(mb, goalScope, forbiddenCopyIds, /*countStrongOnly=*/false, gArena,
                totalClassKeys, totalClassSizes, &goalForbiddenCanon);
            const auto totalClassSizeOf = [&](NameId canonId) -> int32_t {
                return lookupClassSize(totalClassKeys, totalClassSizes, canonId);
            };

            const StrSpan goalScopeView = mb.nameMap.decodeView(goalScope);
            const PagedCharSlice goalScopeSlice = phase3AppendSlice(textBuf, goalScopeView);

            for (int32_t rIdx = 0; rIdx < eqPremRules.size(); ++rIdx) {
                const CompiledEqPremRule& rule = eqPremRules[rIdx];
                const int32_t premN = rule.premCount;
                Phase3CompiledAtom localPrems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t predBuckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                NameId premFixedCanon[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
                for (int32_t p = 0; p < premN; ++p) localPrems[p] = eqPremPrems[rule.premStart + p];
                if (!phase3PrepareRuleAtomsAtScope(mb, canonicalizer, table, goalScope, localPrems, premN,
                        premFixedCanon, predBuckets, gArena, /*requireAllBuckets=*/true)) {
                    continue;
                }

                NameId headFixedCanon[ExecutionParameters::MAX_ARITY]{};
                bool headAllInterned = (rule.headAtom.predId > 0);
                for (int32_t a = 0; a < rule.headAtom.arity; ++a) {
                    if (rule.headAtom.argVar[a] < 0) {
                        if (rule.headAtom.argFixed[a] <= 0) {
                            headAllInterned = false;
                        } else {
                            headFixedCanon[a] = phase3CanonicalIdAt(mb, canonicalizer,
                                static_cast<NameId>(rule.headAtom.argFixed[a]), goalScope, gArena);
                        }
                    }
                }

                NameId boundCanon[ExecutionParameters::MAX_KEY_SLOTS]{};
                phase3MatchAtomsMRV(table, localPrems, premFixedCanon, predBuckets, premN, boundCanon,
                    [&](const NameId* bound, const int32_t*) -> bool {
                        const NameId xId = bound[rule.eqVar];
                        if (xId == 0 || forbiddenCopyIds.contains(xId)
                            || goalForbiddenCanon.contains(xId)
                            || totalClassSizeOf(xId) != 1) {
                            return false;
                        }
                        const int64_t qKey = packInt32Pair(goalScope, xId);
                        if (queuedScopeCanon.contains(qKey)) return false;

                        const StrSpan xView = mb.nameMap.decodeView(xId);
                        if (!isNumberArgument(xView)) return false;

                        if (rule.headIsEq) {
                            const NameId h0 = (rule.headAtom.argVar[0] >= 0) ? bound[rule.headAtom.argVar[0]] : headFixedCanon[0];
                            const NameId h1 = (rule.headAtom.argVar[1] >= 0) ? bound[rule.headAtom.argVar[1]] : headFixedCanon[1];
                            if (h0 != 0 && h0 == h1) return false;
                        }
                        if (headAllInterned) {
                            NameId hArgs[ExecutionParameters::MAX_ARITY];
                            if (!phase3ResolveCompiledArgs(rule.headAtom.arity, rule.headAtom.argVar,
                                    headFixedCanon, bound, hArgs)) {
                                return false;
                            }
                            if (table.hasFact(static_cast<NameId>(rule.headAtom.predId), 0, rule.headAtom.arity, hArgs)) {
                                return false;
                            }
                        }

                        ScratchScope chkFrame(strArena);
                        if (hasAnchorCopy(xView)) return false;
                        const ScratchString eqText = concatScratch(strArena, {
                            StrSpan("(=[", 3), xView, StrSpan(",", 1), xView, StrSpan("_copy])", 7)
                        });
                        const NameId eqId = mb.nameMap.lookup(StrSpan(eqText));
                        if (eqId != 0 && StatementKnowledge::ancestorKnown(mb, eqId, goalScope, true)) return false;

                        queuedScopeCanon.mint(qKey);
                        candidates.push_back(Phase3VarCopyCandidate{
                            goalScope, goalScopeSlice, phase3AppendSlice(textBuf, xView)
                        });
                        return false;
                    });
            }
        }
        phase3DepositVariableCopyCandidates(mb, disintegrationProcessor, gArena, strArena, textBuf, candidates);
        if (mb.mutatedThisBurst) return;
    }

    // Kind 1: Equality-head rules (`=[u, v]`, `u != v`) — run only when Pass B made no mutation.
    {
        PagedVector<Phase3ChainRef> eqChains(&gArena, &dirty);
        ScratchScope sortFrame(gArena);
        phase3GatherHeadChains(mb, store, StrSpan("=", 1), 0, Phase3OwnerFilter::ActiveNonHypo,
            /*filterLocalOwners=*/false, /*filterStoreOwners=*/true, eqChains, gArena);
        for (int32_t i = 0; i < eqChains.size(); ++i) {
            const Phase3ChainRef& cr = eqChains[i];
            const Memory& src = phase3ResolveChainSource(mb, store, cr);
            const auto& orig = src.overallHashMemory.originals;
            const IdVecKeyView kv = viewIdVecKey(orig.inner().keyAt(cr.chainId));
            const int32_t count = kv.count();
            if (count < 2 || count > ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS + 1) continue;
            const StrSpan head = src.ruleInterner.decodeView(kv.idAt(count - 1));
            if (!startsWithSpan(head, "(=[", 3) || !phase3IsFlatAtom(head)) continue;
            StrSpan hArgs[2];
            if (getArgsSpans(head, hArgs, 2) != 2 || equalSpans(hArgs[0], hArgs[1])) continue;
            if (startsWithSpan(hArgs[0], "u_", 2) && startsWithSpan(hArgs[1], "u_", 2)) continue;

            const int32_t ownerStart = eqHeadOwners.size();
            const int32_t ownerCount = phase3CollectVisibleChainOwners(
                mb, src, cr.chainId, cr.fromStore, goalScopes, eqHeadOwners);
            if (ownerCount == 0) continue;

            const int32_t premN = count - 1;
            Phase3CompiledAtom localPrems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            StrSpan varToks[ExecutionParameters::MAX_KEY_SLOTS];
            int32_t varCount = 0;
            bool ok = true;
            for (int32_t p = 0; p < premN; ++p) {
                bool pNeg = false;
                StrSpan pPos;
                if (!phase3IsSignedFlatAtom(src.ruleInterner.decodeView(kv.idAt(p)), pNeg, pPos)
                    || !phase3CompileAtom(pPos, pNeg, varToks, varCount, ExecutionParameters::MAX_KEY_SLOTS,
                            internFn, internFn, localPrems[p])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                eqHeadOwners.truncate(ownerStart);
                continue;
            }
            CompiledEqHeadRule er{};
            er.premStart = eqHeadPrems.size();
            er.premCount = premN;
            er.ownerStart = ownerStart;
            er.ownerCount = ownerCount;
            er.varCount = varCount;
            for (int32_t s = 0; s < 2 && ok; ++s) {
                if (startsWithSpan(hArgs[s], "u_", 2)) {
                    const NameId fid = mb.nameMap.lookup(stripUPrefixSpan(hArgs[s]));
                    if (fid == 0) ok = false;
                    er.headVar[s] = -1;
                    er.headFixed[s] = fid;
                } else {
                    int32_t idx = -1;
                    for (int32_t v = 0; v < varCount; ++v) {
                        if (equalSpans(varToks[v], hArgs[s])) { idx = v; break; }
                    }
                    if (idx < 0) ok = false;
                    er.headVar[s] = static_cast<int16_t>(idx);
                    er.headFixed[s] = 0;
                }
            }
            if (!ok) {
                eqHeadOwners.truncate(ownerStart);
                continue;
            }
            for (int32_t p = 0; p < premN; ++p) {
                eqHeadPrems.push_back(localPrems[p]);
                eqHeadWantedPreds.mint(phase3PackPredKey(localPrems[p].predId, localPrems[p].negated ? 1 : 0, localPrems[p].arity));
            }
            eqHeadRules.push_back(er);
        }
    }
    if (eqHeadRules.empty()) return;

    // Stage 3B: Run Pass A (equality-head collision copies, D-1160) with predicate-filtered table.
    candidates.clear();
    queuedScopeCanon.release();
    PagedVector<NameId> classMembers(&gArena, &dirty);

    for (int32_t gIdx = 0; gIdx < goalScopes.size(); ++gIdx) {
        const NameId goalScope = goalScopes[gIdx];
        ScratchScope scFrame(gArena);
        DirtyState scDirty = DirtyState::Clean;
        canonicalizer.initializeCanonicalScope(mb, goalScope);

        Phase3CanonTable table(gArena, &scDirty);
        table.build(mb, canonicalizer, goalScope, gArena, /*includeNeg=*/true,
            /*skipAnchors=*/false, /*excludeContraScopes=*/false,
            parameters.maxIterationNumberVariable, &eqHeadWantedPreds,
            /*skipClosedOrHypo=*/true, /*keepRawArgs=*/false, /*buildPostings=*/true);
        if (table.rows.empty()) continue;

        ColdHashSet<PodKeyStore<NameId>> goalClassKeys(&gArena, &scDirty);
        PagedVector<int32_t> goalClassSizes(&gArena, &scDirty);
        ColdHashSet<PodKeyStore<NameId>> goalForbiddenCanon(&gArena, &scDirty);
        phase3BuildClassSizeMap(mb, goalScope, forbiddenCopyIds, /*countStrongOnly=*/true, gArena,
            goalClassKeys, goalClassSizes, &goalForbiddenCanon);
        const auto goalClassSizeOf = [&](NameId canonId) -> int32_t {
            return lookupClassSize(goalClassKeys, goalClassSizes, canonId);
        };
        const PagedCharSlice goalScopeSlice = phase3AppendSlice(textBuf, mb.nameMap.decodeView(goalScope));
        const int32_t bucket = mb.canonicalEquivalenceClassesMap.lookup(goalScope);
        const int32_t classRunLen = (bucket != 0) ? mb.canonicalEquivalenceClassesMap.runLen(bucket) : 0;

        for (int32_t rIdx = 0; rIdx < eqHeadRules.size(); ++rIdx) {
            const CompiledEqHeadRule& rule = eqHeadRules[rIdx];
            bool visible = false;
            for (int32_t o = 0; o < rule.ownerCount; ++o) {
                if (phase3IsRowVisibleAt(mb, eqHeadOwners[rule.ownerStart + o], goalScope)) {
                    visible = true;
                    break;
                }
            }
            if (!visible) continue;

            const int32_t premN = rule.premCount;
            Phase3CompiledAtom localPrems[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t predBuckets[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            NameId premFixedCanon[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS][ExecutionParameters::MAX_ARITY];
            NameId ruleFixedIds[ExecutionParameters::MAX_KEY_SLOTS];
            NameId ruleFixedGoalCanon[ExecutionParameters::MAX_KEY_SLOTS];
            int32_t ruleFixedN = 0;
            for (int32_t p = 0; p < premN; ++p) localPrems[p] = eqHeadPrems[rule.premStart + p];
            if (!phase3PrepareRuleAtomsAtScope(mb, canonicalizer, table, goalScope, localPrems, premN,
                    premFixedCanon, predBuckets, gArena, /*requireAllBuckets=*/true,
                    ruleFixedIds, ruleFixedGoalCanon, &ruleFixedN)) {
                continue;
            }

            const NameId headFixedCanon[2] = {
                rule.headVar[0] < 0 ? phase3CanonicalIdAt(mb, canonicalizer, rule.headFixed[0], goalScope, gArena) : NameId{ 0 },
                rule.headVar[1] < 0 ? phase3CanonicalIdAt(mb, canonicalizer, rule.headFixed[1], goalScope, gArena) : NameId{ 0 }
            };
            NameId boundCanon[ExecutionParameters::MAX_KEY_SLOTS]{};
            phase3MatchAtomsMRV(table, localPrems, premFixedCanon, predBuckets, premN, boundCanon,
                [&](const NameId* bound, const int32_t*) -> bool {
                    const NameId gHead0 = (rule.headVar[0] >= 0) ? bound[rule.headVar[0]] : headFixedCanon[0];
                    const NameId gHead1 = (rule.headVar[1] >= 0) ? bound[rule.headVar[1]] : headFixedCanon[1];
                    if (gHead0 == gHead1) return false;
                    if (forbiddenCopyIds.contains(gHead0) && forbiddenCopyIds.contains(gHead1)) {
                        const StrSpan ha = mb.nameMap.decodeView(gHead0);
                        const StrSpan hb = mb.nameMap.decodeView(gHead1);
                        const auto isAliasOf = [](StrSpan x, StrSpan y) {
                            return (x.len == y.len + 1 && x.ptr[0] == 'x'
                                    && std::memcmp(x.ptr + 1, y.ptr, static_cast<std::size_t>(y.len)) == 0)
                                || (x.len == y.len + 5
                                    && std::memcmp(x.ptr + y.len, "_copy", 5) == 0
                                    && std::memcmp(x.ptr, y.ptr, static_cast<std::size_t>(y.len)) == 0);
                        };
                        if (isAliasOf(ha, hb) || isAliasOf(hb, ha)) return false;
                    }

                    constexpr int32_t kMaxDistinctSlots = ExecutionParameters::MAX_KEY_SLOTS * 2;
                    Phase3SlotCount counts[kMaxDistinctSlots];
                    int32_t countN = 0;
                    const bool allBound = phase3CollectDistinctSlotCounts(
                        rule.varCount, bound, ruleFixedGoalCanon, ruleFixedN,
                        counts, countN, kMaxDistinctSlots);
                    assert(allBound
                        && "depositQuiescentJoinCollisionCopies: equality-head variables must all be bound");
                    (void)allBound;

                    for (int32_t ci = 0; ci < countN; ++ci) {
                        const int32_t need = counts[ci].varCount + counts[ci].fixedCount;
                        if (counts[ci].varCount < 1 || need < 2) continue;
                        if (forbiddenCopyIds.contains(counts[ci].canonId)
                            || goalForbiddenCanon.contains(counts[ci].canonId)
                            || goalClassSizeOf(counts[ci].canonId) >= need) {
                            continue;
                        }
                        const int64_t qKey = packInt32Pair(goalScope, counts[ci].canonId);
                        if (queuedScopeCanon.contains(qKey)) continue;

                        classMembers.clear();
                        for (int32_t k = 0; k < classRunLen; ++k) {
                            ScratchScope peekFrame(gArena);
                            int32_t blen = 0;
                            const char* bytes = mb.canonicalEquivalenceClassesMap.peekRecordBytes(bucket, k, blen, gArena);
                            const EquivalenceClassView view{ bytes, blen };
                            if (!classHasMember(view, counts[ci].canonId)) continue;
                            for (int32_t m = 0; m < view.memberCount(); ++m) classMembers.push_back(view.memberId(m));
                            break;
                        }
                        if (classMembers.empty()) classMembers.push_back(counts[ci].canonId);

                        for (int32_t m = 0; m < classMembers.size(); ++m) {
                            if (phase3IsWeakAtOrAbove(mb, classMembers[m], goalScope)) continue;
                            const StrSpan baseView = mb.nameMap.decodeView(classMembers[m]);
                            if (hasAnchorCopy(baseView)) continue;
                            ScratchScope copyCheckFrame(strArena);
                            const ScratchString copyBuf = concatScratch(strArena, { baseView, StrSpan("_copy", 5) });
                            const StrSpan copySpan(copyBuf);
                            bool inClass = false;
                            for (int32_t j = 0; j < classMembers.size(); ++j) {
                                if (equalSpans(mb.nameMap.decodeView(classMembers[j]), copySpan)) {
                                    inClass = true;
                                    break;
                                }
                            }
                            if (inClass) continue;
                            queuedScopeCanon.mint(qKey);
                            candidates.push_back(Phase3VarCopyCandidate{
                                goalScope,
                                goalScopeSlice,
                                phase3AppendSlice(textBuf, baseView)
                            });
                            break;
                        }
                    }
                    return false;
                });
        }
    }

    // Stage 4: Sort deterministically (I-84), deduplicate, and deposit Pass A variable copies.
    phase3DepositVariableCopyCandidates(mb, disintegrationProcessor, gArena, strArena, textBuf, candidates);
}

/// @brief Demand-driven Phase-3 quiescent pass opening one-mismatch rule
///        equality reductios to unblock unresolved OR equality disjuncts or
///        negated-equality goals.
///
/// @details
/// Runs once per Phase-3 quiescence burst (`D-1105`)
/// after `wakeQuiescentParkedAlgebraWitnesses` produces nothing (`!compressor_mode`,
/// `!ban_disintegration`, `!skip_eq_classes`, hash engine only). Collects open
/// non-contradiction goal scopes and direct `!(=[a,b])` open goals in Stage 1,
/// then snapshots visible flat facts whose scope reaches an open goal directly or
/// via `ScopeSyntax::fenceRootOf` (including `_is_` induction scopes and `_if_`
/// firing scopes whose root carries an open goal), `main` anchors, active
/// candidate scopes, and unresolved equality disjuncts
/// from known compiled `or` facts (`CompiledDefinitionRegistry::compiledOr`) whose
/// simple leaves are all currently unsatisfied at the fact's scope in Stage 2
/// (`I-3` copy-before-mint onto worker scratch arenas). Stage 3 assigns dense
/// predicate-signature IDs, compiles chain variables and `u_` constants once per
/// call, classifies second-premise modes (`AllBound`, `PosEq`, `NegEq`,
/// `MultiFree`, `Fallback`) relative to `vars(anc) U vars(missP)`, and walks
/// visible candidate scopes shallowest-depth-first (`targetScope`-outer). Within
/// each scope, it interns canonical terms into 1-based integer IDs, builds
/// `O(1)` canonical fact (`visFactSet`), negative-equality (`negEqPairSet` /
/// `negEqDir`), and pre-resolved anchor binding indexes over
/// deduplicated canonical facts, filters out demand triggers whose perturbed fact
/// is already known at `targetScope`, and resolves `headArgs` and `otherP` via
/// pure integer-ID lookups (`dirArr` binary search / `visFactSet` / `hasNegEqIds`) before
/// verifying `checkUnperturbedIds`. Stage 4 sorts candidates deterministically
/// by `(depth, scope, expr)` (`I-84`), deduplicates ancestor-covered and
/// already-known/prepared symmetric candidates, and opens
/// `contradiction_!(=[min,max])` via
/// `ImplicationSubproofs::prepareNegatedCompoundContradiction`. Sets
/// `mb.mutatedThisBurst = true` only when `mb.integrationPrepared` grows.
///
/// @param mb The active block reaching quiescence (single-LB Phase-3 seam).
/// @return Nothing.
/// @invariant Zero heap allocation; hash engine only; copies all decoded spans
///            before interning (`I-3`); deterministic filing order (`I-84`);
///            idempotent and demand-gated (returns immediately when no open
///            demanded pair exists or no negative equality is visible).
/// @see ImplicationSubproofs::prepareNegatedCompoundContradiction,
///      CompiledDefinitionRegistry::compiledOr,
///      CompiledDefinitionRegistry::coreConfig,
///      Prover::performElemPhase3.
void IntegrationProcessor::prepareQuiescentRuleEqualityReductios(Memory& mb) {
    if (!mb.isActive || mb.contradictionRegistered()
        || parameters.inference_engine != InferenceEngine::hash
        || parameters.ban_disintegration || parameters.compressor_mode
        || parameters.skip_eq_classes
        || mb.intToBeProved.empty()
        || implicationSubproofs.ownGoalsSettled(mb)) {
        return;
    }

    RT_SCOPE_HERE("PH3_QUIESCENT_RULE_EQ_REDUCTIO_BODY");
    ensureOriginalsHeadIndexBuilt(mb);

    ScratchArena& gArena = workerGenScratch();
    ScratchArena& strArena = workerStringScratch();
    ScratchScope gFrame(gArena);
    ScratchScope sFrame(strArena);
    DirtyState dirty = DirtyState::Clean;
    PagedVector<char> textBuf(&gArena, &dirty);
    const StrSpan eqPred("=", 1);
    const NameId eqPredId = mb.nameMap.lookup(eqPred);
    if (eqPredId == 0) return;

    struct DemandedEq {
        NameId scopeId;
        int32_t depth;
        PagedCharSlice scopeSlice;
        PagedCharSlice smallSlice;
        PagedCharSlice largeSlice;
        bool fromGoal;
    };
    PagedVector<DemandedEq> rawDemands(&gArena, &dirty);
    const auto pushDemand = [&](NameId scopeId, StrSpan a, StrSpan b, bool fromGoal) {
        if (compareSpans(a, b) > 0) std::swap(a, b);
        rawDemands.push_back(DemandedEq{
            scopeId, mb.nameMap.ancLen(scopeId),
            phase3AppendSlice(textBuf, mb.nameMap.decodeView(scopeId)),
            phase3AppendSlice(textBuf, a), phase3AppendSlice(textBuf, b), fromGoal
        });
    };

    // Stage 1: Collect active open goal scopes and direct `!(=[a,b])` goal demands.
    PagedVector<NameId> goalScopes(&gArena, &dirty);
    {
        ColdHashSet<PodKeyStore<NameId>> seenGoalScopes(&gArena, &dirty);
        for (int32_t i = 1; i <= mb.intToBeProved.count(); ++i) {
            const StatementKey sk = mb.intToBeProved.decodeKey(i);
            assert(sk.orig != 0 && sk.validity != 0
                && "prepareQuiescentRuleEqualityReductios: intToBeProved entry must be non-zero");
            if (phase3ScopeClosedOrIgnored(mb, sk.validity)
                || phase3IsInsideContradictionScope(mb, sk.validity)) {
                continue;
            }
            const int32_t before = seenGoalScopes.count();
            seenGoalScopes.mint(sk.validity);
            if (seenGoalScopes.count() != before) goalScopes.push_back(sk.validity);

            const StrSpan rawGoal = mb.nameMap.decodeView(sk.orig);
            if (rawGoal.len >= 6 && rawGoal.ptr[0] == '!') {
                ScratchScope gCheckFrame(strArena);
                const ScratchString gCopy = ScratchString::copyFrom(strArena, rawGoal.ptr, rawGoal.len);
                const StrSpan posGoal(gCopy.data() + 1, gCopy.size() - 1);
                StrSpan gArgs[ExecutionParameters::MAX_ARITY];
                if (phase3IsFlatAtom(posGoal) && equalSpans(extractExpressionSpan(posGoal), eqPred)
                    && getArgsSpans(posGoal, gArgs, ExecutionParameters::MAX_ARITY) == 2) {
                    pushDemand(sk.validity, gArgs[0], gArgs[1], true);
                }
            }
        }
    }
    if (goalScopes.empty()) return;

    const auto scopeServesAnyGoal = [&](NameId scope) -> bool {
        const NameId fenceRoot = ScopeSyntax::fenceRootOf(mb.nameMap, scope);
        for (int32_t g = 0; g < goalScopes.size(); ++g) {
            if (phase3IsRowVisibleAt(mb, scope, goalScopes[g]) || fenceRoot == goalScopes[g]) return true;
        }
        return false;
    };
    const auto isNegEqPairKnown = [&](StrSpan a, StrSpan b, NameId scope) -> bool {
        return phase3IsNegEqPairKnown(equivalenceQueries, mb, strArena, a, b, scope);
    };

    // Stage 2: Collect candidate scopes, main anchors, hasAnyNegEq, and compiled-OR equality demands.
    struct CandScope {
        NameId scopeId;
        int32_t depth;
        PagedCharSlice scopeSlice;
    };
    PagedVector<CandScope> rawCandScopes(&gArena, &dirty);
    ColdHashSet<PodKeyStore<NameId>> seenCandScopes(&gArena, &dirty);
    const auto addCandScope = [&](NameId sc) {
        const int32_t before = seenCandScopes.count();
        seenCandScopes.mint(sc);
        if (seenCandScopes.count() != before) {
            rawCandScopes.push_back(CandScope{
                sc, mb.nameMap.ancLen(sc), phase3AppendSlice(textBuf, mb.nameMap.decodeView(sc))
            });
        }
    };
    for (int32_t g = 0; g < goalScopes.size(); ++g) addCandScope(goalScopes[g]);

    PagedVector<Phase3MainAnchorIds> mainAnchors(&gArena, &dirty);
    phase3CollectMainAnchorIds(mb, mainAnchors);
    bool hasAnyNegEq = false;
    for (int32_t i = 0; i < mb.intEncodedStatements.size(); ++i) {
        const IntEncodedExpr& row = mb.intEncodedStatements[i];
        if (row.nameId == 0 || row.arity <= 0 || row.arity > ExecutionParameters::MAX_ARITY) continue;
        if (phase3ScopeClosedOrIgnored(mb, row.validityId)
            || phase3IsInsideContradictionScope(mb, row.validityId)) {
            continue;
        }
        if (mb.intKnownStatements.find(StatementKey{ row.originalId, row.validityId }) == nullptr) continue;
        if (!scopeServesAnyGoal(row.validityId)) continue;
        bool parsedNeg = false;
        StrSpan posRaw;
        if (!phase3IsSignedFlatAtom(mb.nameMap.decodeView(row.originalId), parsedNeg, posRaw)) continue;
        addCandScope(row.validityId);
        if (parsedNeg && row.nameId == eqPredId && row.arity == 2) hasAnyNegEq = true;
        if (!parsedNeg) {
            const StrSpan predName = extractExpressionUniversalSpan(posRaw);
            const StaticCompiledOrEntry* orEntry = definitions.staticImage().compiledOr(predName);
            if (orEntry != nullptr && orEntry->arity == row.arity) {
                ScratchScope rowFrame(strArena);
                const ScratchString posCopy = ScratchString::copyFrom(strArena, posRaw.ptr, posRaw.len);
                StrSpan rowArgs[ExecutionParameters::MAX_ARITY];
                getArgsSpans(StrSpan(posCopy), rowArgs, ExecutionParameters::MAX_ARITY);
                const auto resolveLeafArg = [&](const StaticCompiledOrLeaf& leaf, int32_t k) -> StrSpan {
                    if (leaf.sigSlot[k] >= 0) return rowArgs[leaf.sigSlot[k]];
                    const StrSpan tok = leaf.argTexts[k];
                    return startsWithSpan(tok, "u_", 2) ? stripUPrefixSpan(tok) : tok;
                };
                bool anyLeafKnown = false;
                for (const StaticCompiledOrLeaf& leaf : orEntry->leaves) {
                    if (!leaf.simpleAtom || !leaf.hasBrackets || leaf.arity <= 0) continue;
                    StrSpan lArgs[ExecutionParameters::MAX_ARITY];
                    for (int32_t a = 0; a < leaf.arity; ++a) lArgs[a] = resolveLeafArg(leaf, a);
                    if (leaf.arity == 2 && equalSpans(leaf.headPrefix, StrSpan("(=", 2))) {
                        if (!leaf.negated
                            ? phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, lArgs[0], lArgs[1], row.validityId)
                            : isNegEqPairKnown(lArgs[0], lArgs[1], row.validityId)) {
                            anyLeafKnown = true;
                            break;
                        }
                    } else if (leaf.headPrefix.len > 1 && leaf.headPrefix.ptr[0] == '(') {
                        ScratchScope atomFrame(strArena);
                        const StrSpan pred(leaf.headPrefix.ptr + 1, leaf.headPrefix.len - 1);
                        const ScratchString atom = phase3BuildSignedFlatAtom(strArena, leaf.negated, pred, lArgs, leaf.arity);
                        if (equivalenceQueries.elementKnownAtOrAbove(StrSpan(atom), row.validityId, mb)) {
                            anyLeafKnown = true;
                            break;
                        }
                    }
                }
                if (!anyLeafKnown) {
                    for (const StaticCompiledOrLeaf& leaf : orEntry->leaves) {
                        if (!leaf.simpleAtom || leaf.negated || !leaf.hasBrackets || leaf.arity != 2
                            || !equalSpans(leaf.headPrefix, StrSpan("(=", 2))) {
                            continue;
                        }
                        const StrSpan a = resolveLeafArg(leaf, 0);
                        const StrSpan b = resolveLeafArg(leaf, 1);
                        if (phase3ArgsEquivalent(mb, canonicalizer, canonicalTemplates, a, b, row.validityId)
                            || isNegEqPairKnown(a, b, row.validityId)) {
                            continue;
                        }
                        pushDemand(row.validityId, a, b, false);
                    }
                }
            }
        }
    }
    if (!hasAnyNegEq || rawDemands.empty()) return;

    // Stage 3A: Sort scopes and demands, gather and compile equality-head rules (<= 2 non-anchor premises).
    const int32_t candScopeN = rawCandScopes.size();
    int32_t* candScopeOrder = phase3BuildSortedOrder(gArena, candScopeN, [&](int32_t a, int32_t b) {
        if (rawCandScopes[a].depth != rawCandScopes[b].depth) return rawCandScopes[a].depth < rawCandScopes[b].depth;
        return phase3CompareSlices(textBuf, rawCandScopes[a].scopeSlice, rawCandScopes[b].scopeSlice) < 0;
    });
    const int32_t demandN = rawDemands.size();
    int32_t* demandOrder = phase3BuildSortedOrder(gArena, demandN, [&](int32_t a, int32_t b) {
        if (rawDemands[a].depth != rawDemands[b].depth) return rawDemands[a].depth < rawDemands[b].depth;
        int c = phase3CompareSlices(textBuf, rawDemands[a].scopeSlice, rawDemands[b].scopeSlice);
        if (c != 0) return c < 0;
        c = phase3CompareSlices(textBuf, rawDemands[a].smallSlice, rawDemands[b].smallSlice);
        if (c != 0) return c < 0;
        c = phase3CompareSlices(textBuf, rawDemands[a].largeSlice, rawDemands[b].largeSlice);
        if (c != 0) return c < 0;
        return rawDemands[a].fromGoal && !rawDemands[b].fromGoal;
    });
    const int32_t uniqueDemandN = phase3CompactSortedUnique(demandOrder, demandN,
        [&](int32_t prev, int32_t cur) {
            return rawDemands[prev].scopeId == rawDemands[cur].scopeId
                && phase3CompareSlices(textBuf, rawDemands[prev].smallSlice, rawDemands[cur].smallSlice) == 0
                && phase3CompareSlices(textBuf, rawDemands[prev].largeSlice, rawDemands[cur].largeSlice) == 0;
        });

    const Phase3StoreView store = phase3ResolveTheoremStore(mb);
    PagedVector<Phase3ChainRef> chainRefs(&gArena, &dirty);
    phase3GatherHeadChains(mb, store, eqPred, 0, Phase3OwnerFilter::NotPhase3Ignored,
        /*filterLocalOwners=*/false, /*filterStoreOwners=*/true, chainRefs, gArena);
    if (chainRefs.empty()) return;

    struct CompiledEqRule {
        bool fromStore;
        bool alwaysVisible;
        bool hasAnchor;
        int32_t chainId;
        int32_t nonAncCount;
        int32_t varCount;
        Phase3CompiledAtom ancAtom;
        Phase3CompiledAtom prems[2];
        Phase3CompiledAtom headAtom;
    };
    struct PremiseEntry {
        int64_t predKey;
        int32_t chainIdx;
        int32_t missIdx;
    };

    const auto internFn = [&](StrSpan tok) { return static_cast<int32_t>(mb.nameMap.lookup(tok)); };
    PagedVector<CompiledEqRule> rules(&gArena, &dirty);
    ColdHashSet<PodKeyStore<int64_t>> wantedPreds(&gArena, &dirty);
    wantedPreds.mint(phase3PackPredKey(eqPredId, 1, 2));
    ColdHashSet<PodKeyStore<int64_t>> premEntryKeys(&gArena, &dirty);
    PagedVector<int32_t> premEntryHeads(&gArena, &dirty);
    PagedVector<int32_t> premEntryNext(&gArena, &dirty);
    PagedVector<PremiseEntry> premEntries(&gArena, &dirty);

    for (int32_t ci = 0; ci < chainRefs.size(); ++ci) {
        const Phase3ChainRef& cr = chainRefs[ci];
        const Memory& src = phase3ResolveChainSource(mb, store, cr);
        const IdVecKeyView kv = phase3ChainKeyView(src, cr.chainId);
        const int32_t count = kv.count();
        if (count < 2 || count > ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS) continue;
        const bool storeAlwaysVis = cr.fromStore
            && phase3StoreChainAllowed(mb, store, cr.chainId, /*requireAllowCopyAtMain=*/true);
        if (cr.fromStore && !storeAlwaysVis) continue;

        const StrSpan rawHead = src.ruleInterner.decodeView(kv.idAt(count - 1));
        StrSpan rawHeadArgs[ExecutionParameters::MAX_ARITY];
        if (!phase3IsFlatAtom(rawHead) || rawHead.ptr[0] != '('
            || !equalSpans(extractExpressionSpan(rawHead), eqPred)
            || getArgsSpans(rawHead, rawHeadArgs, ExecutionParameters::MAX_ARITY) != 2) {
            continue;
        }
        ScratchScope chainFrame(strArena);
        StrSpan elems[ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS];
        phase3CopyChainViews(src, kv, strArena, elems, ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS);
        const int32_t anchorIdx = phase3FindSingleAnchorIndex(elems, count - 1);
        if (anchorIdx == -2) continue;
        const int32_t nonAncCount = (count - 1) - (anchorIdx >= 0 ? 1 : 0);
        if (nonAncCount < 1 || nonAncCount > 2) continue;

        StrSpan varNames[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        int32_t varCount = 0;
        CompiledEqRule rule{};
        rule.fromStore = cr.fromStore;
        rule.alwaysVisible = storeAlwaysVis;
        rule.hasAnchor = (anchorIdx >= 0);
        rule.chainId = cr.chainId;
        rule.nonAncCount = nonAncCount;

        if (anchorIdx >= 0) {
            if (!phase3CompileAtom(elems[anchorIdx], false, varNames, varCount,
                    ExecutionParameters::MAX_ADMISSION_REM_ARGS, internFn, internFn, rule.ancAtom)) {
                continue;
            }
            bool anyAnchorMatch = false;
            for (int32_t ai = 0; ai < mainAnchors.size(); ++ai) {
                if (mainAnchors[ai].predId == static_cast<NameId>(rule.ancAtom.predId)
                    && mainAnchors[ai].arity == rule.ancAtom.arity) {
                    anyAnchorMatch = true;
                    break;
                }
            }
            if (!anyAnchorMatch) continue;
        }
        int32_t pOut = 0;
        bool ok = true;
        for (int32_t k = 0; k < count - 1; ++k) {
            if (k == anchorIdx) continue;
            bool neg = false;
            StrSpan pos;
            if (containsSpan(elems[k], StrSpan("marker", 6))
                || !phase3IsSignedFlatAtom(elems[k], neg, pos)
                || !phase3CompileAtom(pos, neg, varNames, varCount,
                    ExecutionParameters::MAX_ADMISSION_REM_ARGS, internFn, internFn, rule.prems[pOut++])) {
                ok = false;
                break;
            }
        }
        if (!ok || !phase3CompileAtom(elems[count - 1], false, varNames, varCount,
                ExecutionParameters::MAX_ADMISSION_REM_ARGS, internFn, internFn, rule.headAtom)) {
            continue;
        }
        rule.varCount = varCount;
        const int32_t ruleIdx = rules.size();
        rules.push_back(rule);

        for (int32_t p = 0; p < nonAncCount; ++p) {
            wantedPreds.mint(phase3PackPredKey(rule.prems[p].predId, rule.prems[p].negated ? 1 : 0, rule.prems[p].arity));
        }
        for (int32_t missIdx = 0; missIdx < nonAncCount; ++missIdx) {
            const Phase3CompiledAtom& missP = rule.prems[missIdx];
            if (static_cast<NameId>(missP.predId) == eqPredId) continue;
            const int64_t mpk = phase3PackPredKey(missP.predId, missP.negated ? 1 : 0, missP.arity);
            const int32_t pid = premEntryKeys.mint(mpk);
            const int32_t prevHead = (pid <= premEntryHeads.size()) ? premEntryHeads[pid - 1] : -1;
            const int32_t eIdx = premEntries.size();
            premEntries.push_back(PremiseEntry{ mpk, ruleIdx, missIdx });
            premEntryNext.push_back(prevHead);
            if (pid > premEntryHeads.size()) premEntryHeads.push_back(eIdx);
            else premEntryHeads.setAt(pid - 1, eIdx);
        }
    }
    if (rules.empty() || premEntries.empty()) return;

    const auto isPreparedAtOrAbove = [&](StrSpan a, StrSpan b, NameId scope) -> bool {
        ScratchScope prepFrame(strArena);
        const StrSpan pairFwd[2] = { a, b };
        const StrSpan pairRev[2] = { b, a };
        const ScratchString eqNegFwd = phase3BuildSignedFlatAtom(strArena, true, eqPred, pairFwd, 2);
        const ScratchString eqNegRev = phase3BuildSignedFlatAtom(strArena, true, eqPred, pairRev, 2);
        const StrSpan prefixSpan(ScopeSyntax::kContradictionScopePrefix,
            static_cast<int32_t>(sizeof(ScopeSyntax::kContradictionScopePrefix) - 1));
        const ScratchString payloadFwd = concatScratch(strArena, { prefixSpan, StrSpan(eqNegFwd) });
        const ScratchString payloadRev = concatScratch(strArena, { prefixSpan, StrSpan(eqNegRev) });
        const int32_t ancN = mb.nameMap.ancLen(scope);
        for (int32_t ak = 0; ak < ancN; ++ak) {
            const NameId ancId = mb.nameMap.ancAt(scope, ak);
            const StrSpan ancView = mb.nameMap.decodeView(ancId);
            const ScratchString ancCopy = ScratchString::copyFrom(strArena, ancView.ptr, ancView.len);
            if (canonicalTemplates.canonicalTemplatePresent(mb, mb.integrationPrepared,
                    mb.lbMemory.canonicalUses.preparedMatches, StrSpan(payloadFwd), StrSpan(ancCopy), ancId)
                || canonicalTemplates.canonicalTemplatePresent(mb, mb.integrationPrepared,
                    mb.lbMemory.canonicalUses.preparedMatches, StrSpan(payloadRev), StrSpan(ancCopy), ancId)) {
                return true;
            }
        }
        return false;
    };

    PagedVector<Phase3ReductioCandidate> rawCands(&gArena, &dirty);
    int32_t* wonUniqueIdxs = allocScratchArray<int32_t>(gArena, uniqueDemandN);
    uint8_t* chainVis = allocScratchArray<uint8_t>(gArena, rules.size());

    // Stage 3B: Per-targetScope Phase3CanonTable (with symmetrized negated equalities) + MRV matching.
    for (int32_t si = 0; si < candScopeN; ++si) {
        const CandScope& cs = rawCandScopes[candScopeOrder[si]];
        const NameId targetScope = cs.scopeId;
        int32_t wonCount = 0;
        {
            ScratchScope scopeStrFrame(strArena);
            ScratchScope scopeGFrame(gArena);
            DirtyState scDirty = DirtyState::Clean;
            Phase3CanonTable table(gArena, &scDirty);
            table.build(mb, canonicalizer, targetScope, gArena, /*includeNeg=*/true,
                /*skipAnchors=*/false, /*excludeContraScopes=*/true, /*maxIter=*/-1,
                &wantedPreds, /*skipClosedOrHypo=*/true, /*keepRawArgs=*/false,
                /*buildPostings=*/true, /*allowContradictionView=*/false, /*symmetrizeNegEq=*/true);
            if (table.rows.empty()) continue;
            const int32_t negEqBucket = table.lookupPredBucket(eqPredId, 1, 2);
            if (negEqBucket == 0) continue;

            const auto hasNegEq = [&](NameId a, NameId b) -> bool {
                if (a == 0 || b == 0) return false;
                const NameId pair[2] = { a, b };
                return table.hasFact(eqPredId, 1, 2, pair);
            };

            struct ActiveDemand {
                int32_t uniqueIdx;
                NameId aCanonId;
                NameId bCanonId;
                bool fromGoal;
                bool hasAnchorTerm;
                bool witnessFound;
            };
            struct DemandTrigger { NameId canonTermId; int32_t adIdx; NameId perturbedCanonId; };

            ActiveDemand* activeDemands = allocScratchArray<ActiveDemand>(gArena, uniqueDemandN);
            DemandTrigger* triggers = allocScratchArray<DemandTrigger>(gArena, uniqueDemandN * 2);
            int32_t activeN = 0;
            int32_t trigN = 0;
            for (int32_t ui = 0; ui < uniqueDemandN; ++ui) {
                const DemandedEq& d = rawDemands[demandOrder[ui]];
                if (!phase3IsRowVisibleAt(mb, d.scopeId, targetScope)) continue;
                ScratchScope demStrFrame(strArena);
                const StrSpan aSpan = StrSpan(phase3CopySliceToScratch(strArena, textBuf, d.smallSlice));
                const StrSpan bSpan = StrSpan(phase3CopySliceToScratch(strArena, textBuf, d.largeSlice));
                const NameId aRaw = mb.nameMap.lookup(aSpan);
                const NameId bRaw = mb.nameMap.lookup(bSpan);
                const NameId aId = (aRaw != 0) ? phase3CanonicalIdAt(mb, canonicalizer, aRaw, targetScope, gArena) : 0;
                const NameId bId = (bRaw != 0) ? phase3CanonicalIdAt(mb, canonicalizer, bRaw, targetScope, gArena) : 0;
                if (aId == 0 || bId == 0 || aId == bId || hasNegEq(aId, bId)
                    || isPreparedAtOrAbove(aSpan, bSpan, targetScope)) {
                    continue;
                }
                const int32_t adIdx = activeN++;
                activeDemands[adIdx] = ActiveDemand{ ui, aId, bId, d.fromGoal, false, false };
                triggers[trigN++] = DemandTrigger{ aId, adIdx, bId };
                triggers[trigN++] = DemandTrigger{ bId, adIdx, aId };
            }
            if (activeN == 0) continue;
            std::sort(triggers, triggers + trigN, [](const DemandTrigger& x, const DemandTrigger& y) {
                return x.canonTermId != y.canonTermId ? x.canonTermId < y.canonTermId : x.adIdx < y.adIdx;
            });

            ColdHashSet<PodKeyStore<NameId>> anchorTermIds(&gArena, &scDirty);
            for (int32_t ai = 0; ai < mainAnchors.size(); ++ai) {
                for (int32_t a = 0; a < mainAnchors[ai].arity; ++a) {
                    anchorTermIds.mint(phase3CanonicalIdAt(mb, canonicalizer, mainAnchors[ai].args[a], targetScope, gArena));
                }
            }
            for (int32_t ai = 0; ai < activeN; ++ai) {
                activeDemands[ai].hasAnchorTerm = anchorTermIds.contains(activeDemands[ai].aCanonId)
                    || anchorTermIds.contains(activeDemands[ai].bCanonId);
            }

            bool anyChainVis = false;
            for (int32_t ci = 0; ci < rules.size(); ++ci) {
                const CompiledEqRule& r = rules[ci];
                const bool vis = r.alwaysVisible
                    || (!r.fromStore && phase3LocalChainVisible(mb, r.chainId, targetScope, Phase3OwnerFilter::NotPhase3Ignored));
                chainVis[ci] = vis ? uint8_t{ 1 } : uint8_t{ 0 };
                anyChainVis = anyChainVis || vis;
            }
            if (!anyChainVis) continue;

            const auto checkUnperturbed = [&](const CompiledEqRule& r,
                    const NameId (*premFixed)[ExecutionParameters::MAX_ARITY],
                    const NameId* headFixed, int32_t missIdx, int32_t otherIdx,
                    const Phase3CanonRow& pf, const NameId* ancBind, NameId hLhs, NameId hRhs) -> bool {
                const int32_t passN = (hLhs != hRhs) ? 2 : 1;
                for (int32_t sw = 0; sw < passN; ++sw) {
                    NameId uBind[ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
                    for (int32_t v = 0; v < r.varCount; ++v) uBind[v] = ancBind[v];
                    const NameId headPair[2] = { sw == 0 ? hLhs : hRhs, sw == 0 ? hRhs : hLhs };
                    int16_t tmpV[ExecutionParameters::MAX_ARITY];
                    int32_t tmpN = 0;
                    if (!phase3MatchAndBindPremise(2, r.headAtom.argVar, headFixed, headPair, uBind, tmpV, &tmpN)) {
                        continue;
                    }
                    if (!phase3MatchAndBindPremise(r.prems[missIdx].arity, r.prems[missIdx].argVar,
                            premFixed[missIdx], pf.args, uBind, tmpV, &tmpN)) {
                        continue;
                    }
                    if (otherIdx < 0 || phase3MatchOtherPremiseWithPosEq(
                            table, eqPredId, r.prems[otherIdx], premFixed[otherIdx], uBind, r.varCount)) {
                        return true;
                    }
                }
                return false;
            };

            const auto verifyWithMissBind = [&](const CompiledEqRule& r,
                    const NameId (*premFixed)[ExecutionParameters::MAX_ARITY],
                    const NameId* headFixed, int32_t missIdx, int32_t otherIdx,
                    const Phase3CanonRow& pf, const NameId* ancBind, const NameId* missBind) -> bool {
                Phase3CompiledAtom negHead = r.headAtom;
                negHead.negated = true;
                NameId mBind[ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
                for (int32_t v = 0; v < r.varCount; ++v) mBind[v] = missBind[v];
                NameId hFixedMat[1][ExecutionParameters::MAX_ARITY]{};
                hFixedMat[0][0] = headFixed[0];
                hFixedMat[0][1] = headFixed[1];
                return phase3MatchAtomsMRV(table, &negHead, hFixedMat, &negEqBucket, 1, mBind,
                    [&](const NameId* bound, const int32_t*) {
                        NameId hArgs[2];
                        const bool ok = phase3ResolveCompiledArgs(2, negHead.argVar, headFixed, bound, hArgs);
                        assert(ok && "prepareQuiescentRuleEqualityReductios: matched negated head must resolve");
                        (void)ok;
                        return (otherIdx < 0 || phase3MatchOtherPremiseWithPosEq(
                                    table, eqPredId, r.prems[otherIdx], premFixed[otherIdx], bound, r.varCount))
                            && !checkUnperturbed(r, premFixed, headFixed, missIdx, otherIdx,
                                    pf, ancBind, hArgs[0], hArgs[1]);
                    });
            };

            int32_t* liveTrigs = allocScratchArray<int32_t>(gArena, trigN);
            int32_t remaining = activeN;
            for (int32_t ri = 0; ri < table.rows.size() && remaining > 0; ++ri) {
                const Phase3CanonRow& pf = table.rows[ri];
                const int64_t pk = phase3PackPredKey(pf.predId, pf.neg, pf.arity);
                const int32_t peSlot = premEntryKeys.lookup(pk);
                if (peSlot == 0) continue;
                uint64_t vMask = 0;
                if (const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(mb.nameMap.decodeView(pf.predId))) {
                    for (int32_t idx : cfg->inputIndices) if (idx >= 0 && idx < pf.arity) vMask |= (uint64_t{ 1 } << idx);
                    for (int32_t idx : cfg->outputIndices) if (idx >= 0 && idx < pf.arity) vMask |= (uint64_t{ 1 } << idx);
                }
                if (vMask == 0) continue;

                for (int32_t missSlot = 0; missSlot < pf.arity && remaining > 0; ++missSlot) {
                    if ((vMask & (uint64_t{ 1 } << missSlot)) == 0) continue;
                    const auto cmpTrig = [](const DemandTrigger& x, const DemandTrigger& y) { return x.canonTermId < y.canonTermId; };
                    const DemandTrigger tKey{ pf.args[missSlot], 0, 0 };
                    const DemandTrigger* const triggersBegin = triggers;
                    const DemandTrigger* const triggersEnd = triggers + trigN;
                    const DemandTrigger* const tLo = std::lower_bound(triggersBegin, triggersEnd, tKey, cmpTrig);
                    const DemandTrigger* const tHi = std::upper_bound(tLo, triggersEnd, tKey, cmpTrig);
                    if (tLo == tHi) continue;

                    int32_t liveTrigN = 0;
                    NameId pertArgs[ExecutionParameters::MAX_ARITY];
                    for (int32_t a = 0; a < pf.arity; ++a) pertArgs[a] = pf.args[a];
                    for (const DemandTrigger* tp = tLo; tp < tHi; ++tp) {
                        if (activeDemands[tp->adIdx].witnessFound) continue;
                        pertArgs[missSlot] = tp->perturbedCanonId;
                        if (table.hasFact(pf.predId, pf.neg, pf.arity, pertArgs)) continue;
                        liveTrigs[liveTrigN++] = static_cast<int32_t>(tp - triggers);
                    }
                    if (liveTrigN == 0) continue;

                    const auto hasLiveUnfound = [&]() -> bool {
                        for (int32_t li = 0; li < liveTrigN; ++li) {
                            if (!activeDemands[triggers[liveTrigs[li]].adIdx].witnessFound) return true;
                        }
                        return false;
                    };
                    for (int32_t ei = premEntryHeads[peSlot - 1]; ei >= 0 && hasLiveUnfound(); ei = premEntryNext[ei]) {
                        const PremiseEntry& pe = premEntries[ei];
                        if (chainVis[pe.chainIdx] == 0) continue;
                        const CompiledEqRule& r = rules[pe.chainIdx];
                        const Phase3CompiledAtom& missP = r.prems[pe.missIdx];
                        const int32_t otherIdx = (r.nonAncCount == 1) ? -1 : (1 - pe.missIdx);
                        NameId premFixed[2][ExecutionParameters::MAX_ARITY]{};
                        for (int32_t p = 0; p < r.nonAncCount; ++p) {
                            phase3CanonicalizeAtomFixed(mb, canonicalizer, targetScope, r.prems[p], premFixed[p], gArena);
                        }
                        NameId headFixed[2]{};
                        phase3CanonicalizeAtomFixed(mb, canonicalizer, targetScope, r.headAtom, headFixed, gArena);
                        bool constMismatch = false;
                        for (int32_t s = 0; s < missP.arity; ++s) {
                            if (s != missSlot && missP.argVar[s] < 0 && premFixed[pe.missIdx][s] != pf.args[s]) {
                                constMismatch = true;
                                break;
                            }
                        }
                        if (constMismatch) continue;

                        const auto runPartialOnTriggers = [&](const NameId* ancBind) {
                            NameId partialBind[ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
                            for (int32_t v = 0; v < r.varCount; ++v) partialBind[v] = ancBind[v];
                            for (int32_t s = 0; s < missP.arity; ++s) {
                                if (s == missSlot) continue;
                                const int16_t vs = missP.argVar[s];
                                if (vs < 0) {
                                    if (premFixed[pe.missIdx][s] != pf.args[s]) return;
                                } else if (partialBind[vs] != 0) {
                                    if (partialBind[vs] != pf.args[s]) return;
                                } else {
                                    partialBind[vs] = pf.args[s];
                                }
                            }
                            const bool missIsConst = missP.argVar[missSlot] < 0;
                            const auto demandEligible = [&](int32_t adIdx, NameId matchedConstId) -> bool {
                                const ActiveDemand& ad = activeDemands[adIdx];
                                return ad.fromGoal || ad.hasAnchorTerm
                                    || (matchedConstId != 0 && (matchedConstId == ad.aCanonId || matchedConstId == ad.bCanonId));
                            };
                            const NameId reqId = missIsConst
                                ? premFixed[pe.missIdx][missSlot] : partialBind[missP.argVar[missSlot]];
                            const NameId matchedConstId = missIsConst ? reqId : NameId{ 0 };
                            if (reqId == 0) {
                                assert(missP.argVar[missSlot] >= 0
                                    && "prepareQuiescentRuleEqualityReductios: unresolved missSlot cannot be u_ constant");
                            }
                            for (int32_t li = 0; li < liveTrigN && remaining > 0; ++li) {
                                const DemandTrigger& tr = triggers[liveTrigs[li]];
                                if (activeDemands[tr.adIdx].witnessFound
                                    || (reqId != 0 && tr.perturbedCanonId != reqId)
                                    || !demandEligible(tr.adIdx, matchedConstId)) {
                                    continue;
                                }
                                if (reqId == 0) partialBind[missP.argVar[missSlot]] = tr.perturbedCanonId;
                                const bool hit = verifyWithMissBind(
                                    r, premFixed, headFixed, pe.missIdx, otherIdx, pf, ancBind, partialBind);
                                if (reqId == 0) partialBind[missP.argVar[missSlot]] = 0;
                                if (hit) {
                                    activeDemands[tr.adIdx].witnessFound = true;
                                    --remaining;
                                    if (reqId != 0) {
                                        for (int32_t lj = li + 1; lj < liveTrigN; ++lj) {
                                            const DemandTrigger& tj = triggers[liveTrigs[lj]];
                                            if (!activeDemands[tj.adIdx].witnessFound
                                                && tj.perturbedCanonId == reqId
                                                && demandEligible(tj.adIdx, matchedConstId)) {
                                                activeDemands[tj.adIdx].witnessFound = true;
                                                --remaining;
                                            }
                                        }
                                        break;
                                    }
                                } else if (reqId != 0) {
                                    break;
                                }
                            }
                        };

                        NameId ancInit[ExecutionParameters::MAX_ADMISSION_REM_ARGS]{};
                        NameId ancFixedRow[1][ExecutionParameters::MAX_ARITY]{};
                        if (r.hasAnchor) {
                            phase3CanonicalizeAtomFixed(mb, canonicalizer, targetScope, r.ancAtom, ancFixedRow[0], gArena);
                        }
                        phase3MatchMainAnchors(mb, canonicalizer, targetScope, mainAnchors,
                            &r.ancAtom, ancFixedRow, r.hasAnchor ? 1 : 0, ancInit, gArena,
                            [&](const NameId* ancBind) {
                                if (hasLiveUnfound()) runPartialOnTriggers(ancBind);
                            });
                    }
                }
            }
            for (int32_t ai = 0; ai < activeN; ++ai) {
                if (activeDemands[ai].witnessFound) wonUniqueIdxs[wonCount++] = activeDemands[ai].uniqueIdx;
            }
        }
        for (int32_t wi = 0; wi < wonCount; ++wi) {
            const int32_t uIdx = wonUniqueIdxs[wi];
            const DemandedEq& d = rawDemands[demandOrder[uIdx]];
            ScratchScope emitStrFrame(strArena);
            const StrSpan aSpan = StrSpan(phase3CopySliceToScratch(strArena, textBuf, d.smallSlice));
            const StrSpan bSpan = StrSpan(phase3CopySliceToScratch(strArena, textBuf, d.largeSlice));
            const StrSpan pairEq[2] = { aSpan, bSpan };
            const ScratchString eqNeg = phase3BuildSignedFlatAtom(strArena, true, eqPred, pairEq, 2);
            rawCands.push_back(Phase3ReductioCandidate{
                targetScope, cs.depth, cs.scopeSlice,
                phase3AppendSlice(textBuf, StrSpan(eqNeg)), d.smallSlice, d.largeSlice
            });
        }
    }
    if (rawCands.empty()) return;

    // Stage 4: Sort deterministically shallowest-depth-first (I-84), deduplicate ancestors, open scopes.
    phase3OpenSortedReductios(mb, implicationSubproofs, gArena, strArena, textBuf,
        rawCands, /*positive=*/false, /*sortByDepth=*/true, /*dedupAncestors=*/true,
        [&](const Phase3ReductioCandidate& c, StrSpan, StrSpan) {
            const ScratchString lhsCopy = phase3CopySliceToScratch(strArena, textBuf, c.auxA);
            const ScratchString rhsCopy = phase3CopySliceToScratch(strArena, textBuf, c.auxB);
            return isNegEqPairKnown(StrSpan(lhsCopy), StrSpan(rhsCopy), c.scopeId)
                || isPreparedAtOrAbove(StrSpan(lhsCopy), StrSpan(rhsCopy), c.scopeId);
        });
}

/// @brief Forwarder draining @p q through `StatementMemory::drainWorkQueue`.
/// @details Exposes work-queue draining on `IntegrationProcessor` so sibling components holding only an `IntegrationProcessor&` (such as `AdmissionMemory`) can drain work queues without depending on `StatementMemory` visibility in their headers.
/// @param q Active work queue bound to the calling worker slot.
/// @return Nothing.
/// @invariant `activeWorkQueueSlot() == &q` on entry and `q.empty()` on return.
/// @see StatementMemory::drainWorkQueue, AdmissionMemory::drainWorkQueue.
void IntegrationProcessor::drainWorkQueue(LogicalBlockWorkQueue& q) {
    statementMemory.drainWorkQueue(q);
}

}
