/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../compiler/compiled_definition_registry.hpp"
#include "../parameters.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "scope_syntax.hpp"
#include "unknown_value.hpp"
namespace gl {
/// @brief Fixed-endpoint two-input operator target unpacked from a positive
///        existence predicate whose body contains one operator and typing
///        constraints on a single existential witness.
///
/// @details
/// `core` slices persistent compiled entity storage (`entity->elements`), while
/// `fixedArg`, `targetOut`, and `op` slice the caller-supplied goal text passed
/// to `AdmissionPolicy::extractExistenceGoalOperatorTarget` and share its
/// lifetime.
///
/// @invariant Plain aggregate; allocates nothing.
/// @see `AdmissionPolicy::extractExistenceGoalOperatorTarget`,
///      `IntegrationProcessor::demandGoalTargetAlgebraOperands`.
struct ExistenceGoalOperatorTarget {
    StrSpan core;
    StrSpan fixedArg;
    StrSpan targetOut;
    StrSpan op;
    int32_t fixedInputPos = -1;
    int32_t in0 = -1;
    int32_t in1 = -1;
    int32_t outIdx = -1;
    int32_t opIdx = -1;
};

/// @brief Classify the existing classic, local, OR and relation admission routes.
/// @details Decisions read definitions and policy parameters without mutating memory.
class AdmissionPolicy {
public:
/// @brief Count the occurrences of unknowns in an expression at a scope of a
        ///        block: the ordinary witness names (`it_<i>_lev_<l>_<n>`) that
        ///        stand for an unknown value there.
        ///
        /// @details
        /// Scans @p inputString for the `it_\d+_lev_\d+_\d+` iteration-variable
        /// lexeme via the regex-free `str_ops::scanItLevOccurrences` lexical
        /// scanner (the proven left-to-right iterator twin of the former
        /// unanchored `it_\d+_lev_\d+_\d+` regex iterator) and counts every
        /// OCCURRENCE that stands for an unknown: the same unknown twice counts
        /// twice. The count feeds the `maxNumberSecondaryVariables` caps of the
        /// statement registration, the class rewrite's products, the
        /// admission, the disintegration and the revival.
        ///
        /// Whether an occurrence stands for an unknown is decided by the one
        /// definition the request gate uses
        /// ([D-1040](../../docs/agentic_swdd/40_decisions.md#d-1040)):
        /// a name the block's name map has not minted (lookup 0) is counted —
        /// it can be no product of recursion, member of a class or named value;
        /// a minted name is counted exactly when `unknownValueOf` at @p scope,
        /// with the named values not counted, returns a value other than 0. So
        /// an occurrence is not counted when the name is a product of
        /// recursion, when its class representative at @p scope is no
        /// ordinary witness (a plain name, a number, an integration or forced
        /// name) or a product of recursion, or when the name or its
        /// representative is a named value
        /// ([D-1038](../../docs/agentic_swdd/40_decisions.md#d-1038)).
        /// On a block without products of recursion, classes and named values
        /// every occurrence counts, without a lookup.
        ///
        /// Each match's bytes are looked up through the non-minting span
        /// `NameMap::lookup` (no per-match `std::string` copy; read discipline
        /// of [I-84](../../docs/agentic_swdd/30_invariants.md#i-84)); the
        /// match's iteration is the encoder's own parse (`argumentIterationOf`).
        ///
        /// The former `const std::string&` overload is retired; its verbatim
        /// regex body is reimplemented in-test as the differential oracle
        /// (`test_memory.cpp::count_pattern_occurrences_matches_regex_oracle`),
        /// which holds on a block without classes and named values.
        ///
        /// @param inputString Expression view to scan.
        /// @param mb          The owning logic block — read for its name map,
        ///                    `productsOfRecursionIds`, the recorded class
        ///                    representatives and the named values; never
        ///                    minted from here.
        /// @param scope       The scope the tested expression lives at (a
        ///                    NameMap id of @p mb, asserted minted).
        /// @return Number of occurrences that stand for an unknown at @p scope.
        /// @invariant Allocates nothing, touches no arena and mints nothing
        ///            (it runs inside statified paths).
        /// @see `str_ops::scanItLevOccurrences` — the lexical scanner;
        ///      `unknownValueOf` — the per-name decision;
        ///      `HashRequestGenerator::secondaryValueOf` — the request gate's
        ///      reader of the same decision.
static inline int countPatternOccurrences(StrSpan inputString, const Memory& mb, NameId scope) {
            assert(scope >= NameMap::MAIN_ID
                && "countPatternOccurrences: the tested expression lives at a minted scope");
            const bool everyOccurrence = mb.overallHashMemory.productsOfRecursionIds.empty()
                && mb.lbMemory.canonicalMemberRepresentatives.empty()
                && mb.lbMemory.namedValueIds.empty();
            int counter = 0;
            scanItLevOccurrences(inputString, [&](int32_t start, int32_t len) {
                if (everyOccurrence) {
                    ++counter;
                    return;
                }
                const StrSpan m(inputString.ptr + start, len);
                const NameId matchId = mb.nameMap.lookup(m);
                if (matchId == 0
                    || unknownValueOf(matchId, argumentIterationOf(m).iteration, scope, mb,
                           NamedValues::NotCounted) != 0) {
                    ++counter;
                }
            });
            return counter;
        }

// Standalone admission criterion: `stmt` is an operator invocation,
        // `var` sits at the operator's single declared input-arg index, AND
        // the same depth/secondary-count bounds used by the map-driven
        // `isAdmitted` gate hold (to prevent uncontrolled fan-out).
        // No admission map consulted. Operator output slots are deliberately
        // excluded — those have a working admission path via `isAdmitted` and
        // must not be double-admitted through this rule.
        /// @brief Pass-B single-input-operator gate.
        ///
        /// @details
        /// Returns true iff the candidate operator's `inputIndices.size() == 1`
        /// — the strict single-input-operator gate. This predicate is
        /// **load-bearing** for the Pass-B disintegration logic per
        /// [I-6](../../docs/agentic_swdd/30_invariants.md#i-6); widening it broke the
        /// Gauss batch on commit `463f402` and was reverted with the
        /// invariant added.
        ///
        /// @warning Per I-6, this gate must NOT be widened. Adding a
        ///          `inputIndices.size() == 2` branch silently admits
        ///          rules that the Gauss-batch-blow-up evidence proves
        ///          unsafe.
        /// @invariant [I-6](../../docs/agentic_swdd/30_invariants.md#i-6).
        /// @see [OPEN-3 in `docs/agentic_swdd/SwDD.md`](../../docs/agentic_swdd/SwDD.md#open-questions)
        ///      — the unresolved theoretical justification.
        /// The secondary count is the caller's (@p metrics) or, for permanent
        /// text, the occurrences of unknowns in @p stmt at @p scope
        /// (`countPatternOccurrences`,
        /// [D-1040](../../docs/agentic_swdd/40_decisions.md#d-1040)).
        /// Output arguments carrying a deep disintegration witness
        /// (`extractMaxIterationNumber(args[out]) >= 1`, i.e. `it_1` or deeper)
        /// are refused (`D-1146`) so standalone
        /// preimage chains stop after one witness hop (`it_0 -> it_1`) unless
        /// demanded explicitly.
        ///
        /// @param mb Owning block, read-only.
        /// @param stmt Candidate defining expression.
        /// @param var Candidate witness token at the input slot.
        /// @param scope The scope @p stmt lives at (a NameMap id of @p mb);
        ///        read for the count when @p metrics is null.
        /// @param metrics Temporary-witness budgets, or null for permanent text.
        /// @return Whether the existing standalone admission rule qualifies.
inline bool isAllowedAsOperatorInput(const Memory& mb,
                                             StrSpan stmt,
                                             StrSpan var,
                                             NameId scope,
                                             const WitnessAdmissionMetrics* metrics = nullptr) {
            const StrSpan coreSpan = extractExpressionSpan(stmt);
            if (!isConfiguredOperatorCore(coreSpan)) return false;
            const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(coreSpan);
            if (cfg == nullptr) return false;
            // Restrict to operators with exactly one input parameter — guardrail
            // against fan-out from multi-input operators (e.g. in3, fold).
            if (cfg->inputIndices.size() != 1 || cfg->outputIndices.empty()) return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(stmt, args,
                                               ExecutionParameters::MAX_ARITY);
            const int idx = cfg->inputIndices[0];
            if (idx < 0 || idx >= argsN) return false;
            if (!equalSpans(args[idx], var)) return false;
            // Preimages only under functions the statement names as numbers
            // (D-471), and never chained off a deep disintegration witness
            // output (`it_<k>_lev_*` with `k >= 1`, D-1146):
            // base, forced, integration (`int_*`), and first-generation (`it_0`)
            // outputs stay allowed while runaway predecessor chains (`it_1 -> it_2 -> it_3`)
            // require an explicit admission demand.
            for (const int out : cfg->outputIndices) {
                if (out < 0 || out >= argsN) return false;
                if (extractMaxIterationNumber(args[out]) >= 1) return false;
            }
            for (int32_t i = 0; i < argsN; ++i) {
                if (i == idx) continue;
                bool output = false;
                for (const int out : cfg->outputIndices)
                    if (out == i) { output = true; break; }
                if (!output && !isNumberArgument(args[i])) return false;
            }

            const int generation = metrics ? metrics->generation : extractMaxIterationNumber(var);
            const int secondaryCount = metrics ? metrics->secondaryCount
                : countPatternOccurrences(stmt, mb, scope);
            if (generation > parameters.maxIterationNumberVariable) return false;
            if (secondaryCount > parameters.maxNumberSecondaryVariables) return false;
            return true;
        }

/// @brief The input slots of an expression's core as a bit mask
        ///        (D-601).
        ///
        /// @details
        /// A core declared in the definition configuration
        /// (`CompiledDefinitionRegistry::configuredNames`) has the input
        /// slots its `inputIndices` name. Any other compiled entity (a
        /// numbered existence, and or implication) takes them from its
        /// elements: its argument at position i, the i-th parameter of its
        /// signature, is an input when some element holds that parameter at
        /// an input slot of the element's own core, read the same way. The
        /// declaration decides, not the presence of a configuration entry:
        /// `StructuralCompiler::extendCoreExpressionMap` gives every compiled
        /// entity it meets an entry with arity and definition sets but no
        /// input slots. The remainder existence `existence[N,+,*,a,d]`
        /// (`remainder[N,+,*,a,d,r]`) has the inputs a and d; the
        /// least-divisor existence `existence[N,+,*,c,n]`
        /// (`divisorSet[N,+,*,c,n,D]`, `hasMinimum[N,+,D]`) only n: the bound
        /// c is no input of `divisorSet`. A core that is neither declared nor
        /// compiled has no input slot (a defined result, not a miss).
        ///
        /// @param core  The core name of the expression.
        /// @param depth Nesting depth through compiled elements; definitions
        ///              are acyclic, asserted below 8.
        /// @return Bit i set iff argument i is an input.
        /// @invariant Reads the registry only; no allocation.
        /// @see inductionInputsAllowed — the strong catch's gate.
inline uint64_t inputSlotMask(StrSpan core, int depth = 0) const {
            assert(depth >= 0 && depth < 8 && "inputSlotMask: compiled definitions nest too deep");
            struct Frame {
                const StaticLogicalEntity* entity;
                StrSpan params[ExecutionParameters::MAX_ARITY];
                int32_t paramN;
                uint64_t mask;
                int32_t elemIdx;
            };
            auto directOrEntity = [&](StrSpan c, const StaticLogicalEntity*& outEntity,
                                      uint64_t& outMask) -> bool {
                if (definitions.staticImage().isConfigured(c)) {
                    const StaticCoreConfig* cfg = definitions.staticImage().coreConfig(c);
                    assert(cfg != nullptr && "inputSlotMask: a declared core has its configuration");
                    uint64_t mask = 0;
                    for (const int32_t index : cfg->inputIndices) {
                        assert(index >= 0 && index < 64 && "inputSlotMask: an input slot outside the mask");
                        mask |= uint64_t(1) << index;
                    }
                    outMask = mask;
                    return false;
                }
                outEntity = definitions.staticImage().compiledEntity(c);
                if (outEntity == nullptr) {
                    outMask = 0;
                    return false;
                }
                return true;
            };

            const StaticLogicalEntity* rootEntity = nullptr;
            uint64_t rootMask = 0;
            if (!directOrEntity(core, rootEntity, rootMask)) return rootMask;

            Frame frames[8];
            auto initFrame = [&](int32_t idx, const StaticLogicalEntity* ent) {
                assert(depth + idx < 8 && "inputSlotMask: compiled definitions nest too deep");
                Frame& f = frames[idx];
                f.entity = ent;
                f.paramN = getArgsSpans(ent->signature, f.params,
                    ExecutionParameters::MAX_ARITY);
                assert(f.paramN <= 64 && "inputSlotMask: a signature wider than the mask");
                f.mask = 0;
                f.elemIdx = 0;
            };
            auto foldChildMask = [&](Frame& parentFrame, StrSpan elementSpan, uint64_t elementInputs) {
                if (elementInputs == 0) return;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t argsN = getArgsSpans(elementSpan, args, ExecutionParameters::MAX_ARITY);
                for (int32_t j = 0; j < argsN; ++j) {
                    if (((elementInputs >> j) & 1u) == 0) continue;
                    for (int32_t i = 0; i < parentFrame.paramN; ++i)
                        if (equalSpans(args[j], parentFrame.params[i]))
                            parentFrame.mask |= uint64_t(1) << i;
                }
            };

            int32_t sp = 0;
            initFrame(0, rootEntity);
            while (sp >= 0) {
                Frame& f = frames[sp];
                const int32_t elemN = f.entity->elements.size();
                bool descended = false;
                while (f.elemIdx < elemN) {
                    const StrSpan elementSpan = f.entity->elements[f.elemIdx++];
                    const StaticLogicalEntity* childEntity = nullptr;
                    uint64_t childMask = 0;
                    assert(depth + sp + 1 < 8 && "inputSlotMask: compiled definitions nest too deep");
                    if (!directOrEntity(extractExpressionUniversalSpan(elementSpan),
                                        childEntity, childMask)) {
                        foldChildMask(f, elementSpan, childMask);
                        continue;
                    }
                    ++sp;
                    initFrame(sp, childEntity);
                    descended = true;
                    break;
                }
                if (!descended) {
                    const uint64_t finishedMask = f.mask;
                    --sp;
                    if (sp < 0) return finishedMask;
                    const StrSpan parentElem(frames[sp].entity->elements[frames[sp].elemIdx - 1]);
                    foldChildMask(frames[sp], parentElem, finishedMask);
                }
            }
            assert(false && "inputSlotMask: unreachable loop exit");
            return 0;
        }

/// @brief Whether every input argument of an original is an induction
        ///        variable of the lemma — the strong catch's selection
        ///        (D-601).
        ///
        /// @details
        /// The strong step block's induction demands (the sum catch
        /// `m + x = n` and the product catch `x*m = n`) admit an original
        /// existence only when the smaller value it supplies is computed from
        /// the lemma's induction variables, as Euclid's remainder of a by n
        /// or a cofactor of n: every argument at an input slot of the
        /// original (`inputSlotMask`), a `u_` prefix stripped, must be a
        /// decimal token among @p variables. Arguments at other slots (sets,
        /// operators, a bound such as the 2 of the least-divisor existence)
        /// are not restricted here; the refused-digit gate
        /// (`hasOnlyInductionDigits`, D-502) still applies beside it. The
        /// remainder of 2 modulo n fails (2 is no induction variable); the
        /// remainder of a modulo b with both induction variables passes.
        ///
        /// @param original      The original expression the demand would
        ///                      admit a witness of.
        /// @param variables     The lemma's induction variables
        ///                      (`Memory::inductionVariableDigits`).
        /// @param variableCount Number of @p variables.
        /// @return True iff every argument at an input slot is one of the
        ///         induction variables.
        /// @invariant Pure read; no allocation.
        /// @see inputSlotMask; DisintegrationProcessor::disintegrateExpr2,
        ///      RejectedSourceReplay::queueParkedExistence — the callers.
inline bool inductionInputsAllowed(StrSpan original, const int32_t* variables, int32_t variableCount) const {
            assert(variableCount >= 0 && (variableCount == 0 || variables != nullptr)
                && "inductionInputsAllowed: variables without storage");
            const uint64_t inputs = inputSlotMask(extractExpressionUniversalSpan(original));
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(original, args, ExecutionParameters::MAX_ARITY);
            for (int32_t i = 0; i < argsN; ++i) {
                if (((inputs >> i) & 1u) == 0) continue;
                StrSpan argument = args[i];
                if (startsWithSpan(argument, "u_", 2))
                    argument = StrSpan(argument.ptr + 2, argument.len - 2);
                int value = 0;
                if (!parseDigitRunToInt(argument.ptr, argument.len, value)) return false;
                bool variable = false;
                for (int32_t k = 0; k < variableCount && !variable; ++k) variable = variables[k] == value;
                if (!variable) return false;
            }
            return true;
        }

/// @brief The largest iteration index `<i>` across the `it_<i>_lev_<l>_`
        ///        prefix-shape lexemes of @p s — the regex-free twin of the
        ///        former unanchored `it_(\d+)_lev_\d+_` regex iterator taking the
        ///        maximum of capture group 1.
        ///
        /// @details
        /// Scans via the `str_ops::scanItLevPrefixOccurrences` lexical scanner
        /// (the proven iterator twin of that UNANCHORED pattern — extent stops at
        /// the `'_'` after the second digit run, NO trailing digit run, so it is
        /// a DIFFERENT extent than the `it_\d+_lev_\d+_\d+` scanner) and takes
        /// the maximum of each match's first digit run, parsed with
        /// `str_ops::parseDigitRunToInt`. The -1 no-match sentinel is preserved.
        ///
        /// CONTRACT DIVERGENCE (documented, on impossible input): the former path
        /// parsed the capture with `std::atoi`, whose over-`INT_MAX` behaviour is
        /// platform-defined (MSVC saturates via strtol; 64-bit-long hosts
        /// truncate) — a latent cross-host divergence. This twin ASSERTS on an
        /// over-`INT_MAX` iteration index (Rule 19: an impossible state stops the
        /// world) rather than replicating platform-defined garbage. Iteration
        /// indices are small by construction, so this is byte-identical on every
        /// PRODUCIBLE input; the oracle test uses sane values only.
        ///
        /// The former `const std::string&` overload is retired; its verbatim
        /// regex body is reimplemented in-test as the differential oracle
        /// (`test_memory.cpp::extract_max_iteration_number_matches_regex_oracle`).
        ///
        /// @param s Expression view to scan.
        /// @return The maximum iteration index, or -1 when no lexeme matches.
        /// @see `str_ops::scanItLevPrefixOccurrences`, `str_ops::parseDigitRunToInt`.
static inline int extractMaxIterationNumber(StrSpan s) {
            int maxVal = -1;
            scanItLevPrefixOccurrences(s, [&](int32_t start, int32_t end,
                                              int32_t d1Start, int32_t d1Len) {
                (void)start; (void)end;
                int v = 0;
                const bool ok = parseDigitRunToInt(s.ptr + d1Start, d1Len, v);
                assert(ok && "extractMaxIterationNumber: iteration index exceeds INT_MAX");
                (void)ok;
                if (v > maxVal) maxVal = v;
            });
            // Returns -1 if no matches (Python's default=None equivalent).
            return maxVal;
        }

/// @brief Decide whether a predicate may key an integration instruction.
        ///
        /// @details Predicates with exactly two inputs and no output cannot demand
        /// instruction replay, except positive equality and positive membership in
        /// a fixed non-anchor set `(in[x, S])` (when block anchor arguments are
        /// supplied). Typing `(in[x, N])` (anchor set), negative `!(in[x, S])`, and
        /// negative equality remain excluded. Other input counts and predicates with
        /// outputs retain their eligibility; excluded predicates remain instruction
        /// constituents.
        ///
        /// @param expression Signed constituent or marker expression.
        /// @param anchorArgs Optional batch anchor argument spans for rejecting
        ///                   typing `in` keys against anchor domain sets.
        /// @param anchorN    Number of spans in @p anchorArgs.
        /// @return True when the configured predicate may provide a marker key.
        /// @invariant Does not mint names, mutate instructions or change facts.
        /// @see prepareIntegrationCore2, isAdmittedIntegration, updateAdmissionMapIntegration.
inline bool isIntegrationInstructionKeyEligible(
            StrSpan expression,
            const StrSpan* anchorArgs = nullptr,
            int32_t anchorN = 0) const {
            const StrSpan core = extractExpressionUniversalSpan(expression);
            if (equalSpans(core, StrSpan("=", 1)))
                return expression.len > 0 && expression.ptr[0] == '(';
            if (equalSpans(core, StrSpan("in", 2))) {
                if (expression.len == 0 || expression.ptr[0] != '('
                    || anchorArgs == nullptr || anchorN <= 0)
                    return false;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                if (getArgsSpans(expression, args, ExecutionParameters::MAX_ARITY) != 2)
                    return false;
                StrSpan setArg = args[1];
                if (startsWithSpan(setArg, "u_", 2))
                    setArg = StrSpan(setArg.ptr + 2, setArg.len - 2);
                if (equalSpans(setArg, StrSpan("marker", 6))
                    || startsWithSpan(setArg, "pi_", 3))
                    return false;
                for (int32_t i = 0; i < anchorN; ++i)
                    if (equalSpans(setArg, anchorArgs[i]))
                        return false;
                return true;
            }
            const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(core);
            return cfg != nullptr
                && !(cfg->inputIndices.size() == 2 && cfg->outputIndices.empty());
        }

/// @brief Decide whether a predicate may key an integration instruction in a block.
        ///
        /// @details Resolves anchor arguments from @p mb only for positive `(in[...])`
        /// keys so non-`in` predicates incur zero anchor-chain overhead.
        ///
        /// @param expression Signed constituent or marker expression.
        /// @param mb         Owning logic block providing the anchor chain.
        /// @param anchorName Batch anchor predicate name.
        /// @return True when the configured predicate may provide a marker key.
        /// @invariant Does not mint names, mutate instructions or change facts.
        /// @see isIntegrationInstructionKeyEligible.
inline bool isIntegrationInstructionKeyEligibleForBlock(
            StrSpan expression, const Memory& mb, StrSpan anchorName) const {
            const StrSpan core = extractExpressionUniversalSpan(expression);
            if (equalSpans(core, StrSpan("in", 2))) {
                if (expression.len == 0 || expression.ptr[0] != '(' || anchorName.len == 0)
                    return false;
                StrSpan anchors[ExecutionParameters::MAX_ARITY];
                const int32_t anchorN = gl::ScopeSyntax::anchorArgumentSpans(
                    mb, anchorName, anchors, ExecutionParameters::MAX_ARITY);
                return isIntegrationInstructionKeyEligible(expression, anchors, anchorN);
            }
            return isIntegrationInstructionKeyEligible(expression);
        }

/// @brief Decide whether a signed expression is eligible for the bounded
        ///        keyless root-existence 2-input relation integration key fallback
        ///        (`D-1149`).
        ///
        /// @details Accepts only positive expressions whose extracted core is non-empty,
        ///          neither `"="` nor `"in"`, present in `definitions.staticImage().isConfigured(core)`,
        ///          compiled to a non-`EntityCategory::Atomic` entity, and configured with exactly two
        ///          input positions and zero output positions.
        ///
        /// @param expression Signed constituent or marker expression.
        /// @return `true` iff @p expression is a positive configured non-atomic
        ///         2-input 0-output relation eligible for the keyless fallback.
        /// @invariant Pure read; allocates and mints nothing (`0%` heap).
        /// @see isIntegrationInstructionKeyEligible, isIntegrationDemandLookupEligibleForBlock.
inline bool isRelationFallbackIntegrationKeyEligible(StrSpan expression) const {
            if (expression.len == 0 || expression.ptr[0] != '(') return false;
            const StrSpan core = extractExpressionUniversalSpan(expression);
            if (core.empty() || equalSpans(core, StrSpan("=", 1)) || equalSpans(core, StrSpan("in", 2))) {
                return false;
            }
            if (!this->definitions.staticImage().isConfigured(core)) return false;
            const StaticLogicalEntity* entity = this->definitions.staticImage().compiledEntity(core);
            if (entity == nullptr || entity->category == EntityCategory::Atomic) return false;
            const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(core);
            return cfg != nullptr
                && cfg->inputIndices.size() == 2
                && cfg->outputIndices.empty();
        }

/// @brief Decide whether an expression may match a filed integration demand
        ///        when probing, admitting, replaying, or filling statements in @p mb
        ///        (`D-1149`).
        ///
        /// @details Preserves `isIntegrationInstructionKeyEligibleForBlock` everywhere
        ///          and admits `isRelationFallbackIntegrationKeyEligible` expressions only
        ///          in blocks that have filed a keyless root-existence relation fallback
        ///          key (`mb.overallHashMemory.hasRelationFallbackIntegrationKey`).
        ///
        /// @param expression Signed constituent, statement, or marker expression.
        /// @param mb         Owning logic block providing anchor and fallback state.
        /// @param anchorName Batch anchor predicate name.
        /// @return `true` iff @p expression may look up an integration demand in @p mb.
        /// @invariant Pure read; allocates and mints nothing (`0%` heap).
        /// @see isIntegrationInstructionKeyEligibleForBlock,
        ///      isRelationFallbackIntegrationKeyEligible.
inline bool isIntegrationDemandLookupEligibleForBlock(
            StrSpan expression, const Memory& mb, StrSpan anchorName) const {
            return isIntegrationInstructionKeyEligibleForBlock(expression, mb, anchorName)
                || (mb.overallHashMemory.hasRelationFallbackIntegrationKey
                    && isRelationFallbackIntegrationKeyEligible(expression));
        }

/// @brief Bind read-only definitions and the existing admission parameters.
/// @details References outlive this policy; construction performs no classification.
/// @param definitions Compiled definition and configuration readers.
/// @param parameters Existing prover policy parameters.
/// @return Constructed admission policy.
AdmissionPolicy(const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters);

//#pragma optimize("", off)

/// @brief Decide whether an expression element is an anchor premise.
        ///
        /// @details Checks whether @p elem begins with the `(Anchor` prefix.
        ///
        /// @param elem Premise or expression span to inspect.
        /// @return `true` iff @p elem is an anchor element.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see countNonAnchorPremises, baselineClassicQualifies.
inline static bool isAnchorSpan(StrSpan elem) {
            return startsWithSpan(elem, "(Anchor", 7);
        }

/// @brief Decide whether an expression names an argument token.
        ///
        /// @details Splits @p expression into its argument spans via
        /// `getArgsSpans` and compares each against @p arg.
        ///
        /// @param expression Expression span whose arguments are scanned.
        /// @param arg Target argument token span.
        /// @return `true` iff @p arg equals one of @p expression's arguments.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see occursInOtherElements, AdmissionPolicy::holdsDanglingTyping.
inline static bool elementContainsArg(StrSpan expression, StrSpan arg) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(expression, args, ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argsN; ++a)
                if (equalSpans(args[a], arg)) return true;
            return false;
        }

/// @brief Decide whether an argument occurs in any element other than a skipped slot.
        ///
        /// @details Scans @p elements `[0, count)`, skipping @p skipIndex (when
        /// non-negative), and tests each element with `elementContainsArg`.
        ///
        /// @param elements Array of expression spans to scan.
        /// @param count Number of entries in @p elements.
        /// @param skipIndex Element index to omit, or `-1` to scan all elements.
        /// @param arg Target argument token span.
        /// @return `true` iff some non-skipped element contains @p arg.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see elementContainsArg, slotArgumentsBoundByOthers.
inline static bool occursInOtherElements(const StrSpan* elements, int32_t count,
            int32_t skipIndex, StrSpan arg) {
            for (int32_t i = 0; i < count; ++i)
                if (i != skipIndex && elementContainsArg(elements[i], arg)) return true;
            return false;
        }

/// @brief Count non-anchor premises in a rule's premise span array.
        ///
        /// @details Sums elements in `key[0..keyN)` for which `isAnchorSpan` is false.
        ///
        /// @param key Rule premise span array.
        /// @param keyN Number of premises in @p key.
        /// @return Number of substantive (non-anchor) premises.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see isAnchorSpan, ordis2DemandSlotQualifies, inputSlotDemandSlotQualifies.
inline static int32_t countNonAnchorPremises(const StrSpan* key, int32_t keyN) {
            int32_t nonAnchorN = 0;
            for (int32_t i = 0; i < keyN; ++i)
                if (!isAnchorSpan(key[i])) ++nonAnchorN;
            return nonAnchorN;
        }

/// @brief Decide whether @p elem has simple positive bracketed atom shape `(core[...])`.
///
/// @details Checks leading `'('`, trailing `')'`, presence of `'['` after index 0,
/// and `']'` at `elem.len - 2` without rejecting nested `'['` brackets inside arguments.
///
/// @param elem Candidate expression span.
/// @return `true` iff @p elem satisfies the simple positive bracket shape.
/// @invariant Pure read; allocates and mints nothing.
/// @see isStrictFlatBracketAtom, resolveTwoInputAtomicOperator, goalBridgeOperatorSlotQualifies.
static GL_FORCEINLINE bool isPositiveSimpleBracketAtom(StrSpan elem) {
            if (elem.len < 3 || elem.ptr[0] != '(' || elem.ptr[elem.len - 1] != ')') return false;
            const int32_t openBracket = findSpanFrom(elem, StrSpan("[", 1), 1);
            return openBracket >= 0
                && findSpanFrom(elem, StrSpan("]", 1), openBracket + 1) == elem.len - 2;
        }

/// @brief Decide whether @p elem is a strict flat bracketed atom with optional leading negation.
///
/// @details Accepts `(pred[...])` and, when @p allowNegative is `true`, `!(pred[...])`,
/// requiring a non-empty predicate head (`openBracket > start`), no second `'['` after
/// @c openBracket, and `']'` immediately before the trailing `')'`.
///
/// @param elem          Candidate expression span.
/// @param allowNegative Whether a leading `'!'` before `'('` is accepted.
/// @return `true` iff @p elem is a strict flat bracketed atom under @p allowNegative.
/// @invariant Pure read; allocates and mints nothing.
/// @see isPositiveSimpleBracketAtom, projectionEliminatedArgMask.
static GL_FORCEINLINE bool isStrictFlatBracketAtom(StrSpan elem, bool allowNegative) {
            if (elem.len < 3 || elem.ptr[elem.len - 1] != ')') return false;
            int32_t start = 1;
            if (elem.ptr[0] == '!') {
                if (!allowNegative || elem.len < 4 || elem.ptr[1] != '(') return false;
                start = 2;
            } else if (elem.ptr[0] != '(') {
                return false;
            }
            const int32_t openBracket = findSpanFrom(elem, StrSpan("[", 1), start);
            if (openBracket <= start) return false;
            if (findSpanFrom(elem, StrSpan("[", 1), openBracket + 1) >= 0) return false;
            return findSpanFrom(elem, StrSpan("]", 1), openBracket + 1) == elem.len - 2;
        }

/// @brief Decide whether @p slot is listed in @p config's `uniquelyDefinableIndices`.
///
/// @details Scans `config.uniquelyDefinableIndices` linearly without heap allocation
/// or STL algorithm overhead.
///
/// @param config Core expression configuration to inspect.
/// @param slot   Zero-based argument slot index.
/// @return `true` iff @p slot appears in `config.uniquelyDefinableIndices`.
/// @invariant Pure read; allocates and mints nothing.
/// @see uniqueOutputCompoundOperator, functionValueShape.
static GL_FORCEINLINE bool isUniquelyDefinableSlot(const StaticCoreConfig& config, int32_t slot) {
            for (const int32_t index : config.uniquelyDefinableIndices)
                if (index == slot) return true;
            return false;
        }

/// @brief Decide whether any argument of @p elem carries a `u_` fixed-argument prefix.
///
/// @details Splits @p elem with `getArgsSpans` and returns `true` when any argument
/// starts with `"u_"`, or is empty when @p rejectEmpty is `true`.
///
/// @param elem        Bracketed expression span to inspect.
/// @param rejectEmpty When `true`, also treat any empty argument span as a hit.
/// @return `true` iff any argument starts with `"u_"` (or is empty when @p rejectEmpty).
/// @invariant Pure read; allocates and mints nothing.
/// @see theoremRelationDemandSlotQualifiesCore, witnessedExistenceSlotQualifies, goalTargetAlgebraSlotQualifies.
static GL_FORCEINLINE bool hasAnyFixedUArg(StrSpan elem, bool rejectEmpty = false) {
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentCount = getArgsSpans(elem, arguments, ExecutionParameters::MAX_ARITY);
            for (int32_t index = 0; index < argumentCount; ++index) {
                if ((rejectEmpty && arguments[index].empty())
                    || startsWithSpan(arguments[index], "u_", 2)) {
                    return true;
                }
            }
            return false;
        }

/// @brief Look up @p key in a linear `StrReplacement` binding table.
///
/// @details Scans `table[0..count)` in order and returns the bound value span for the
/// first matching key, or an empty `StrSpan` when absent.
///
/// @param table Caller-owned binding table (may be null when @p count is 0).
/// @param count Number of populated entries in @p table.
/// @param key   Variable token span to search for.
/// @return Bound value span on hit, or an empty `StrSpan` on miss.
/// @invariant Pure read; allocates and mints nothing.
/// @see bindReplacementConsistent.
static GL_FORCEINLINE StrSpan lookupReplacement(
            const StrReplacement* table, int32_t count, StrSpan key) {
            for (int32_t index = 0; index < count; ++index) {
                if (equalSpans(table[index].key, key)) return table[index].value;
            }
            return StrSpan();
        }

/// @brief Insert or consistency-check a `(key, value)` binding in a `StrReplacement` table.
///
/// @details If @p key is already bound, returns `true` iff the existing value equals
/// @p value. Otherwise asserts `count < capacity` with @p capMsg and appends the pair.
///
/// @param table    Caller-owned binding table of capacity @p capacity.
/// @param count    Current populated entry count; incremented on insertion.
/// @param capacity Maximum number of entries allowed in @p table.
/// @param key      Variable token span to bind.
/// @param value    Value span to associate with @p key.
/// @param capMsg   Assertion message emitted on capacity overflow.
/// @return `true` on fresh insertion or identical repeat; `false` on conflicting value.
/// @invariant Asserts capacity before appending; allocates and mints nothing.
/// @see lookupReplacement.
static GL_FORCEINLINE bool bindReplacementConsistent(
            StrReplacement* table, int32_t& count, int32_t capacity,
            StrSpan key, StrSpan value, const char* capMsg) {
            for (int32_t index = 0; index < count; ++index) {
                if (equalSpans(table[index].key, key)) {
                    return equalSpans(table[index].value, value);
                }
            }
            assert(count < capacity && capMsg);
            (void)capMsg;
            table[count++] = StrReplacement{ key, value };
            return true;
        }

/// @brief Decide whether an expression core name is a configured operator.
        ///
        /// @details Checks membership of non-empty @p core in the read-only
        /// `CompiledDefinitionRegistry::operatorNames` set.
        ///
        /// @param core Unwrapped core name span.
        /// @return `true` iff @p core names a configured operator.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see isAllowedAsOperatorInput, goalShotSlotQualifies, marksCompoundOutput.
bool isConfiguredOperatorCore(StrSpan core) const;

/// @brief Decide whether an expression is a positive non-atomic compound form.
        ///
        /// @details Requires a leading `'('`, rejects `(Anchor...` elements,
        /// and checks that `compiledEntity(core)` exists and is non-`"atomic"`.
        /// Callers needing polarity-transparent checks strip leading `'!'` first.
        ///
        /// @param elem Positive expression span (non-negated).
        /// @return `true` iff @p elem is a non-anchor compiled compound application.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see ordis2KeyEligible, goalNearMissSlotQualifies, compoundOperatorSlotQualifies.
bool isPositiveCompoundCore(StrSpan elem) const;

/// @brief Verify missing single-output slot and specified non-output arguments against a head.
        ///
        /// @details Shared structural check for missing-premise output-marker routes
        /// (`operatorRelationSlotQualifies` and `compoundOperatorSlotQualifies`):
        /// asserts `key[slot]` has a single configured output slot, checks that the
        /// output argument occurs in no other premise and occurs in @p value, and
        /// checks that every non-output argument differs from the output and occurs
        /// in at least one other element of @p key.
        ///
        /// @param key Rule premise span array.
        /// @param keyN Number of premises in @p key.
        /// @param slot Candidate premise slot index in `[0, keyN)`.
        /// @param value Rule head expression span.
        /// @return `true` iff the slot's output is uniquely missing and present in @p value.
        /// @invariant Read-only; asserts single configured output slot in range.
        /// @see operatorRelationSlotQualifies, compoundOperatorSlotQualifies.
bool missingOutputSlotMatchesHead(const StrSpan* key, int32_t keyN,
            int32_t slot, StrSpan value) const;

/// @brief Return `true` iff any element in the span run carries a `u_`-prefixed arg (directly after `[` or `,`).
        ///
        /// @param key  The key elements as a caller-owned `StrSpan` run.
        /// @param keyN The element count.
        /// @return `true` iff any element carries a `u_`-prefixed arg.
inline static bool hasUPrefixInKey(const StrSpan* key, int32_t keyN) {
            for (int32_t k = 0; k < keyN; ++k) {
                const StrSpan el = key[k];
                for (int32_t i = 1; i + 1 < el.len; ++i) {
                    if (el.ptr[i] == 'u' && el.ptr[i + 1] == '_' &&
                        (el.ptr[i - 1] == '[' || el.ptr[i - 1] == ',')) {
                        return true;
                    }
                }
            }
            return false;
        }

/// @brief Span-run predicate checking the local unchangeable-argument admission criterion.
inline bool elementMatchesLocalUCriterion(
            std::size_t index,
            const StrSpan* key, int32_t keyN,
            StrSpan value) const {

            if (index >= static_cast<std::size_t>(keyN)) return false;
            const StrSpan element = key[index];
            const StaticCoreConfig* cfg = this->definitions.staticImage().coreConfig(extractExpressionSpan(element));
            if (cfg == nullptr) return false;
            if (cfg->outputIndices.empty() || cfg->inputIndices.empty()) return false;

            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argsN = getArgsSpans(element, args,
                                               ExecutionParameters::MAX_ARITY);
            int outIdx = cfg->outputIndices[0];
            if (outIdx < 0 || outIdx >= argsN) return false;
            const StrSpan outputArg = args[outIdx];

            // 1. Every input arg of element appears in some OTHER premise.
            for (int inIdx : cfg->inputIndices) {
                if (inIdx < 0 || inIdx >= argsN) continue;
                if (!occursInOtherElements(key, keyN, static_cast<int32_t>(index), args[inIdx]))
                    return false;
            }

            // 2. Output arg NOT in any other premise.
            if (occursInOtherElements(key, keyN, static_cast<int32_t>(index), outputArg))
                return false;

            // 3. Head (value) is an operator using output arg at one of its
            //    input slots.
            const StaticCoreConfig* hCfg = this->definitions.staticImage().coreConfig(extractExpressionSpan(value));
            if (hCfg == nullptr) return false;
            if (hCfg->outputIndices.empty() || hCfg->inputIndices.empty()) return false;
            StrSpan headArgs[ExecutionParameters::MAX_ARITY];
            const int32_t headArgsN = getArgsSpans(value, headArgs,
                                                   ExecutionParameters::MAX_ARITY);
            for (int inIdx : hCfg->inputIndices) {
                if (inIdx < 0 || inIdx >= headArgsN) continue;
                if (equalSpans(headArgs[inIdx], outputArg)) return true;
            }
            return false;
        }

/// @brief Helper testing the baseline (A) classic / (B) long-key
        ///        disintegration-product qualification gates.
        ///
        /// @details Byte-identical verdict: counts `(in3` elements and tests the
        /// `(in3[` head shape / long-key length through spans, so a span-native
        /// caller reaches it 0% heap.
        ///
        /// @param key                The key elements as a `StrSpan` run.
        /// @param keyN               The element count.
        /// @param value              The head expression span.
        /// @param minNumOperatorsKey Threshold for the operator-count gate.
        /// @return True iff the pair matches the baseline classic shape.
inline bool baselineClassicQualifies(const StrSpan* key, int32_t keyN,
                                             StrSpan value,
                                             int minNumOperatorsKey) const {
            int counterKey = 0;
            bool hasAnchor = false;
            for (int32_t i = 0; i < keyN; ++i) {
                const StrSpan el = key[i];
                if (isAnchorSpan(el)) hasAnchor = true;
                if (startsWithSpan(el, "(in3", 4)) counterKey += 1;
            }
            if (counterKey > minNumOperatorsKey && startsWithSpan(value, "(in3[", 5)) return true;
            if (keyN >= parameters.minLenLongKey
                && !hasAnchor && hasUPrefixInKey(key, keyN)) return true;
            return false;
        }

/// @brief Span-run predicate deciding whether the rule qualifies for regular admission
        ///        marker installation across branches (A)-(E).
        ///
        /// @details Evaluates baseline classic/long-key `(A)/(B)`, local-u `(C)`,
        /// operator-relation `(D)`, and compound-operator `(E)` qualification over @p key and @p value.
        ///
        /// @param key                The key elements as a `StrSpan` run.
        /// @param keyN               The element count.
        /// @param value              The head expression span.
        /// @param minNumOperatorsKey Threshold for the operator-count gate.
        /// @return True iff the pair qualifies for regular admission markers.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see baselineClassicQualifies, elementMatchesLocalUCriterion,
        ///      operatorRelationSlotQualifies, compoundOperatorSlotQualifies.
inline bool implicationIsQualified(const StrSpan* key, int32_t keyN,
            StrSpan value, int minNumOperatorsKey) const {
            if (baselineClassicQualifies(key, keyN, value, minNumOperatorsKey)) return true;
            const bool hasU = hasUPrefixInKey(key, keyN);
            for (int32_t i = 0; i < keyN; ++i) {
                if ((hasU && elementMatchesLocalUCriterion(static_cast<std::size_t>(i), key, keyN, value))
                    || operatorRelationSlotQualifies(key, keyN, i, value, minNumOperatorsKey)
                    || compoundOperatorSlotQualifies(key, keyN, i, value)) {
                    return true;
                }
            }
            return false;
        }

/// @brief The ordis2 pair's shared key-language predicate — may this
        ///        expression text be a demand key / park filing key
        ///        (D-267)?
        ///
        /// @details
        /// One predicate for BOTH halves of the pair so the two key
        /// populations can never diverge: the demand slot filter
        /// (`ordis2DemandSlotQualifies`, filters 2+3) and the park-side
        /// disjunct filing in `consumeOrLeavesCohort` both call it. A text
        /// is eligible iff (polarity-stripped — a negated form qualifies on
        /// its core, I-175, while demand and filing keep the `!` verbatim)
        /// its core has a compiled NON-atomic entity, and its argument
        /// count reaches `ExecutionParameters::kOrdis2DemandMinArity`. The
        /// `compiledEntity` fence alone is the operator test — it admits
        /// PREDICATES (preorder / strictOrder, empty output args), which
        /// the input-AND-output `operators` set excludes; consulting
        /// `operators` here was the 3X defect that silently disqualified
        /// the whole order family. Anchors and equality/membership shapes
        /// fail by construction (no compiled entity / arity).
        ///
        /// @param elem The clean expression text (no `u_` prefixes; polarity
        ///             verbatim).
        /// @return `true` iff the text is in the pair's key language.
        /// @invariant Read-only — consults `operators` and the I-137
        ///            `compiledEntity` fence, mints nothing.
        /// @see `consumeOrLeavesCohort` — the park filing;
        ///      `ExecutionParameters::kOrdis2DemandMinArity`.
bool ordis2KeyEligible(StrSpan elem) const;

/// @brief May premise slot @p index of an installing rule mint
        ///        ordis2 demand — the qualifying-slot analysis
        ///        (D-267)?
        ///
        /// @details
        /// Two layers. First the pair's shared key-language predicate
        /// @ref ordis2KeyEligible (compound with a compiled non-atomic
        /// entity, arity ≥ `kOrdis2DemandMinArity`, anchor refuse, polarity
        /// transparent). Then the SUBSET test (@ref slotArgumentsBoundByOthers):
        /// every argument of the slot must be bound by the rule's other
        /// NON-anchor premises, EXCEPT an anchor-slot argument and a
        /// `u_`-prefixed argument, which are ground by construction and count
        /// as bound. An anchor-slot argument names a fixed value of the anchor
        /// context (D-287 — the numeral 1 of `1 ≤ d` names an anchor slot and
        /// no substantive premise can ever bind it); a `u_` argument is a
        /// fixed name of the installing block (D-1225 — a
        /// rule taken from a definition's body has no anchor premise, and its
        /// slot `k ≤ i` holds the fixed names of the order's addition and of
        /// `k`, which no other premise of the rule names). A slot bound by
        /// anchor slots and fixed names alone still mints nothing (the A14
        /// shape): at least one argument must come from a substantive
        /// premise. B5 (two product premises + the 1≤c guard bind all four
        /// slot arguments) qualifies — the load-bearing consumer; B9's `1 ≤ d`
        /// slot qualifies through the anchor-slot exception. The final
        /// minimum-premise gate is justification-split: general rules need
        /// `kOrdis2DemandMinPremises` NON-anchor premises, integration-
        /// justified rules (a goal's flat integration-rule variants and
        /// per-level conjunct rules) need
        /// `kOrdis2DemandMinPremisesIntegration` — the D1 closure rule
        /// (three typings + two matched conjuncts + the one missing ground
        /// compound premise), a floor above the general one. One shape
        /// qualifies below the integration floor: a two-premise existence
        /// integration rule `(in[w, u_S]) (compound[u_..., w])`, whose
        /// positive compound slot holds only fixed names and the witness `w`
        /// that the membership premise binds.
        ///
        /// @param key   The rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @param integrationJustified Whether the installing rule carries
        ///              the `"integration"` justification — selects the
        ///              integration floor in the minimum-premise gate.
        /// @return `true` iff the slot installs a demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see makeNormalizedKeysForAdmission — the third qualification
        ///      pass; `ordis2KeyEligible` — the shared key-language core.
bool ordis2DemandSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index,
            bool integrationJustified = false) const;

/// @brief Are all arguments of premise slot @p index fixed by the rule's
        ///        other premises or by construction — the subset test of the demand routes?
        ///
        /// @details
        /// In an installed rule a bare argument is a rule variable and a
        /// `u_`-prefixed argument is a fixed name of the installing block. An
        /// argument of the slot is fixed in one of three ways. Another
        /// NON-anchor premise names it: it is bound substantively. The anchor
        /// premise names it: it is ground by construction, since it names a
        /// fixed value of the anchor context (the numeral 1 in `1 <= d`, the
        /// carrier set, an operator) that no substantive premise can ever bind
        /// (D-287). It is a `u_` argument: a fixed name of the installing
        /// block, ground by construction whether or not another premise names
        /// it (D-1225; a rule taken from a definition's
        /// body has no anchor premise, and its slot `k ≤ i` holds the fixed
        /// names of the order's addition and of `k`). A slot whose arguments
        /// are fixed only by anchor slots and fixed names does not qualify
        /// (the A14 shape): at least one argument must be bound substantively.
        /// Shared by the ordis2 demand route, the goal near-miss route and the
        /// multi-implication near-miss route.
        ///
        /// @param key   The rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @return `true` iff every argument of `key[index]` is fixed and at
        ///         least one is bound substantively.
        /// @invariant Read-only; mints nothing.
        /// @see ordis2DemandSlotQualifies, goalNearMissSlotQualifies,
        ///      goalMultiImplicationNearMissSlotQualifies.
bool slotArgumentsBoundByOthers(const StrSpan* key, int32_t keyN,
            int32_t index) const;

/// @brief May premise slot @p index of a goal's flat integration rule
        ///        install a near-miss demand variant
        ///        (D-574)?
        ///
        /// @details
        /// The slot is a positive compound premise (a compiled, non-atomic
        /// entity; never the anchor), it passes the subset test
        /// (`slotArgumentsBoundByOthers`: every argument is named by another
        /// premise beside the anchor, named by the anchor premise, or a
        /// `u_`-prefixed fixed name of the installing block, at least one
        /// named by a premise beside the anchor), and at least
        /// `ExecutionParameters::kGoalDemandMinPresentPremises` other
        /// NON-anchor premises sit beside it. A fixed name of the slot that no
        /// other premise names (e.g., `u_6, u_7` in `primeseq` on anchorless
        /// flat goal integration rules) is a name of the goal. When those
        /// others hold and the slot does not, the variant reports the slot's
        /// ground text: the one expression the goal's integration misses. No
        /// arity floor (the missing `ordered[N,+,G]` has three arguments) and
        /// no shared key language with the OR demands: only the goal-driven
        /// rule search reads the report.
        ///
        /// @param key   The flat rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @return `true` iff the slot installs a near-miss demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      near-miss pass; slotArgumentsBoundByOthers.
bool goalNearMissSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index) const;

/// @brief Decide whether @p elem is a named (non-numbered) positive
        ///        compiled implication application.
        ///
        /// @details
        /// Accepts positive non-anchor expressions whose extracted operator
        /// core resolves in `definitions.compiledEntity` with category
        /// `"implication"` and is NOT a generated numbered compilation name
        /// (`!isNumberedCompilationName(core, "implication")`). Negated forms,
        /// anchors, non-implications (atomics, existences, conjunctions), and
        /// compiler-generated numbered `implication<N>` helpers return `false`.
        ///
        /// @param elem Candidate premise expression span.
        /// @return `true` iff @p elem is a positive named implication atom.
        /// @invariant Pure read; allocates and mints nothing (`0%` heap).
        /// @see goalMultiImplicationNearMissSlotQualifies,
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission.
bool isNamedPositiveImplicationCore(StrSpan elem) const;

/// @brief May premise slot @p index of a goal's flat integration rule
        ///        install a simultaneous multi-implication near-miss demand
        ///        variant?
        ///
        /// @details
        /// Supports flat goal integration rules carrying two or more named
        /// positive implication premises (e.g., `primeseq` and `ordered` on
        /// `hasPrimeFactorization`'s expanded rule). Accepts slot @p index iff:
        /// (1) `isNamedPositiveImplicationCore(key[index])` holds,
        /// (2) total NON-anchor premises excluding the slot meet
        /// `ExecutionParameters::kGoalDemandMinPresentPremises`,
        /// (3) omitting all `isNamedPositiveImplicationCore` slots (`>= 2`)
        /// leaves a constructive core holding at least
        /// `ExecutionParameters::kGoalMultiImplicationMinCorePremises` NON-anchor
        /// premises and at least one positive compound premise
        /// (`isPositiveCompoundCore`), and
        /// (4) the slot passes the subset test against the constructive core
        /// (`slotArgumentsBoundByOthers`): every argument of `key[index]` is
        /// named by a core premise beside the anchor, named by the anchor
        /// premise, or a `u_`-prefixed fixed name of the installing block
        /// (a name of the goal, e.g., `u_6, u_7` in `primeseq`), with at least
        /// one named by a core premise beside the anchor.
        ///
        /// @param key   The flat rule's premise run (anchor included).
        /// @param keyN  The premise count (`<= MAX_ADMISSION_KEY_ELEMENTS + 1`).
        /// @param index The candidate premise slot index in `[0, keyN)`.
        /// @return `true` iff the slot qualifies for the simultaneous
        ///         multi-implication near-miss subkey.
        /// @invariant Read-only; allocates and mints nothing (`0%` heap).
        /// @see isNamedPositiveImplicationCore, goalNearMissSlotQualifies,
        ///      slotArgumentsBoundByOthers,
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission.
bool goalMultiImplicationNearMissSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index) const;

/// @brief May premise slot @p index of a goal's flat integration rule be
        ///        shot as a marked goal (D-892)?
        ///
        /// @details
        /// A shot premise names one value the goal's integration still has to
        /// build and nothing else that is open: a positive compound operator
        /// premise (a configured operator whose compiled entity is not atomic;
        /// never the anchor) whose one output slot holds a rule variable that
        /// the configuration lists as uniquely definable, and whose every
        /// other argument is a `u_` name, fixed by the goal. The flat rule's
        /// premises that name no shot premise's output form the key of the
        /// shot's marker variant; the pass, not this predicate, asks the key
        /// for at least `ExecutionParameters::kGoalDemandMinPresentPremises`
        /// non-anchor premises, or for at least one when the key is computed
        /// from the goal (`premisesEvaluate`,
        /// D-1050). In row 1.6's flat rule the three
        /// `placeVal` at k qualify; the `in2` premises (atomic) and `adderEq`
        /// (a relation, no output) do not.
        ///
        /// @param key   The flat rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate slot.
        /// @return `true` iff the slot is a shot premise.
        /// @invariant Read-only; mints nothing.
        /// @see AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      goal-shot pass; goalNearMissSlotQualifies — the one-missing
        ///      sibling.
bool goalShotSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index) const;

/// @brief Which premises of a goal's flat integration rule are chained
        ///        shots, and at which level
        ///        (D-1113)?
        ///
        /// @details
        /// A chained candidate is a premise that has the shape of a shot
        /// (`uniqueOutputCompoundOperator`: a positive compound operator whose
        /// one output slot is uniquely definable; never the anchor) with a rule
        /// variable at its output that stands at none of its inputs (the fired
        /// premise would carry `marker` twice), and that is no shot of
        /// `goalShotSlotQualifies` (one input at least is no `u_` name). It is
        /// a chained shot when every input that is no `u_` name is defined in
        /// the rule: it is the output of another premise that is
        /// - a shot of `goalShotSlotQualifies` (today's shots, depth 0),
        /// - a chained shot (depth its level), or
        /// - an atomic function value (`functionValueShape`, not compound: a
        ///   function application `in2`, an operation `in3`) whose own inputs
        ///   are `u_` names or defined in the same way (depth the deepest of
        ///   its inputs).
        /// A premise that only names the input (a typing, a relation, any
        /// argument that is no output) defines nothing. The level of a chained
        /// shot is one more than the deepest of its inputs: 1 when no input
        /// comes from a chained shot, through any chain of atomic function
        /// values. The depths are the least fixed point of these equations,
        /// found by relaxing them until nothing changes; an input with
        /// several definers takes the shallowest. In row 2.17a's flat rule the
        /// two `placeVal` are shots, `in2[n,a,A]`, `in2[n,b,B]`,
        /// `in2[n,m,s]` and `in2[m,w,W]` define a, b, m and w (w through m),
        /// and the two `mac[+,*,x,b,w,e]` and `mac[+,*,y,a,w,f]` are chained
        /// shots of level 1. The depth of every premise that defines its
        /// output is handed back too: the goal-shot pass reads the effective
        /// depth of a rule variable (the shallowest depth among the premises
        /// that define it) for the keys of the chained shots.
        ///
        /// @param key    The flat rule's premise run (anchor included); at most
        ///               `ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS` + 1
        ///               premises (asserted).
        /// @param keyN   The premise count.
        /// @param level  Caller buffer of @p keyN entries; receives each
        ///               premise's level, 0 for a premise that is no chained
        ///               shot.
        /// @param depth  Caller buffer of @p keyN entries; receives the depth
        ///               at which each premise defines its output (0 for one
        ///               of today's shots, the depth of an atomic function
        ///               value, the level of a chained shot), -1 for a premise
        ///               that defines nothing.
        /// @param output Caller buffer of @p keyN entries; receives the output
        ///               argument of each premise with a depth (a slice of its
        ///               premise), untouched for every other premise.
        /// @return The number of chained shots.
        /// @invariant Read-only; mints nothing; 0% heap (stack arrays bounded
        ///            by the key cap).
        /// @see goalShotSlotQualifies — today's shots, which this never
        ///      changes; AdmissionMarkerBuilder::makeNormalizedKeysForAdmission
        ///      — the goal-shot pass, which keys and installs the chained
        ///      shots.
int32_t chainedGoalShotLevels(const StrSpan* key, int32_t keyN, int32_t* level,
            int32_t* depth, StrSpan* output) const;

/// @brief Is @p expression a compound operator with `marker` at its
        ///        output and nowhere else?
        ///
        /// @details
        /// A positive compound operator expression (a configured operator
        /// whose compiled entity is not atomic; never the anchor) holding
        /// exactly one `marker` argument, at its one output slot; the other
        /// arguments may be anything. Two readers:
        /// - the deferred integration drain: a fired goal shot has this form,
        ///   and the drain runs the goal-driven rule search for such a record
        ///   whose firing rule is a goal's integration rule
        ///   (D-892);
        /// - the route-3 commit: an integration instruction whose marked goal
        ///   has this form is a compound operator's integration, whose inner
        ///   witnesses share the root's integration depth
        ///   (D-886).
        ///
        /// @param expression The marked expression (`u_` prefixes allowed).
        /// @return `true` iff it has the form.
        /// @invariant Read-only; mints nothing.
        /// @see goalShotSlotQualifies — the shot slot it comes from;
        ///      AdmissionMemory::drainDeferredIntegrationPreps,
        ///      AdmissionMemory::isAdmittedIntegration — the callers.
bool marksCompoundOutput(StrSpan expression) const;

/// @brief Is @p elem a positive compound operator whose one output slot the
        ///        configuration lists as uniquely definable, and which?
        ///
        /// @details
        /// The shape test of a value that a compound operator fixes: a
        /// positive compound operator expression (a configured operator whose
        /// compiled entity is not atomic; never the anchor, never negated;
        /// `singleOutputCompoundOperator`) whose output index is in the core's
        /// `uniquelyDefinableIndices`. The arguments are not inspected. Three
        /// readers add their own argument tests on top:
        /// - `goalShotSlotQualifies`: the output a rule variable, every other
        ///   argument a `u_` name (D-892);
        /// - `IntegrationProcessor::markedUniqueCompoundOutput`: `marker` at
        ///   the output, every other argument a block name
        ///   (D-1041);
        /// - `IntegrationProcessor::recordNamedValue`: a statement whose
        ///   output is an ordinary witness and whose other arguments are no
        ///   unknowns (D-1038).
        /// An atomic operator (`in2`, `in3`), a relation, an operator whose
        /// output is not uniquely definable, a negated expression and the
        /// anchor answer `nullptr`.
        ///
        /// @param elem   Candidate expression span.
        /// @param args   Caller buffer of capacity at least
        ///               `ExecutionParameters::MAX_ARITY`; receives the
        ///               arguments when the shape holds.
        /// @param argsN  Receives the argument count when the shape holds.
        /// @param outIdx Receives the output slot index when the shape holds.
        /// @return The operator's configuration when the shape holds, else
        ///         `nullptr` (both answers are results).
        /// @invariant Pure read of the compiled definitions; allocates and
        ///            mints nothing.
        /// @see singleOutputCompoundOperator — the lower core it extends;
        ///      marksCompoundOutput — which keeps the lower core, since it does
        ///      not ask for a uniquely definable output.
const StaticCoreConfig* uniqueOutputCompoundOperator(
            StrSpan elem, StrSpan* args, int32_t& argsN, int& outIdx) const;

/// @brief Do a rule's premises all evaluate as function values at
        ///        determined arguments, in some order (D-893, D-894,
        ///        D-1050,
        ///        D-1045)?
        ///
        /// @details
        /// The one walk of the computing-rule test, read by two callers: the
        /// integration asks whether a bound rule computes its head's output
        /// (`IntegrationProcessor::premisesComputeVariable`), and the goal-shot
        /// pass asks whether a shot's key is computed from the goal.
        /// Determined are the `u_` names, every argument of an anchor premise,
        /// and the outputs the walk adds. A premise evaluates when it is a
        /// function value that is read off (`functionValueIsReadOff`, the
        /// walk itself asking `functionValueShape` and answering a compound's
        /// recipe question on its frame stack, D-1011: a
        /// positive configured expression whose one output slot the
        /// configuration lists as uniquely definable, atomic, such as a
        /// function application `in2` or an operation `in3`, or a compound
        /// whose definition is a recipe, such as `mac`, t = d·w and
        /// e = p + t), its output holds a name that is not determined yet and
        /// its other arguments are determined; its output is then
        /// determined. The walk repeats until no
        /// premise evaluates. A premise that evaluates nothing (a typing, a
        /// relation, a negated premise, an operator whose output is already
        /// determined, a compound whose definition constructs an object)
        /// makes the answer false: such a compound's value is not read off,
        /// it has to be constructed, and a rule over such values cannot stand
        /// in for a definition (ENT2's lemma "powSeq, fold give power" is no
        /// recipe).
        ///
        /// @param premises The premises, in rule order (at most 64); a name
        ///                 the goal or a bound head fixes is spelled `u_`.
        /// @param premiseN Their number.
        /// @param variable A name that must be determined at the end, or an
        ///                 empty span when only the premises' evaluation is
        ///                 asked (the goal-shot key).
        /// @param depth    The nesting depth of recipe definitions this walk
        ///                 reads: 0 for a rule, one more for each definition
        ///                 `compoundDefinitionIsRecipe` opens (asserted below
        ///                 8: a direct caller passes a depth within the
        ///                 bound, and `compoundDefinitionIsRecipe` answers no
        ///                 recipe before it would pass 8).
        /// @return True iff every premise, the anchor aside, evaluated and,
        ///         when @p variable is not empty, @p variable is determined.
        /// @invariant Pure read of the texts and the configuration; mints
        ///            nothing; 0% heap (the definitions are read on the
        ///            worker's string scratch arena, rewound on return).
        /// @see IntegrationProcessor::premisesComputeVariable — the
        ///      integration's reader;
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      goal-shot pass; compoundDefinitionIsRecipe — the compound
        ///      premise.
bool premisesEvaluate(const StrSpan* premises, int32_t premiseN, StrSpan variable,
            int32_t depth = 0) const;

/// @brief Is the definition of a compound operator premise a recipe of
        ///        function values for its output
        ///        (D-1045)?
        ///
        /// @details
        /// @p premise is a positive configured compound operator (its
        /// compiled entity exists and is not atomic; asserted) whose output
        /// slot @p outputSlot is asked for while every other argument is
        /// known. Its definition is a recipe when its compiled entity is an
        /// existence or a conjunction whose elements, read as premises with
        /// the operator's other arguments determined, its output open and the
        /// definition's own bound variables open, all evaluate by the walk of
        /// `premisesEvaluate`, the output determined at the end. An element
        /// that is no definition of the configuration
        /// (`CompiledDefinitionRegistry::configuredNames`) and whose compiled
        /// entity is an existence or a conjunction (a numbered
        /// `existence<N>` or `and<N>`) is followed: its elements take its
        /// place, its parameters replaced by the element's arguments and its
        /// bound variables renamed apart. The compile gives a numbered entity
        /// a configuration entry of its own without output slots
        /// (`StructuralCompiler::extendCoreExpressionMap`), so "configured"
        /// means a name of the configuration, not a configuration entry, as
        /// in `definitionComputesOutput`
        /// (D-1048).
        /// A configured compound element evaluates only when its own
        /// definition is a recipe (the walk answers that question one level
        /// deeper on its own frame stack, D-1011). Any other definition (an implication, a
        /// disjunction) and any element that evaluates nothing (a negated
        /// element, a typing, a relation, a hidden object such as
        /// `placeVal`'s term sequence) make the answer false. `mac[+,*,p,d,w,e]`
        /// (t = d·w, e = p + t) is a recipe for e.
        ///
        /// A recipe is bounded: its definitions nest fewer than 8 levels deep
        /// (this function is asked at @p depth and walks at @p depth + 1,
        /// which must stay below 8), it flattens to at most 64 function
        /// values, read from at most 256 elements, and each entity read names
        /// at most 84 parameters and bound variables (4 × `MAX_ARITY`). A
        /// definition beyond a bound is no recipe.
        ///
        /// The elements are spelled for the walk: the operator's determined
        /// parameters keep their `u_` tokens, the output becomes the open
        /// name `o_`, and a bound variable `x` of the n-th entity read becomes
        /// `v<n>_x`.
        ///
        /// @param premise    The compound premise (positive, configured,
        ///                   compiled entity not atomic; asserted).
        /// @param outputSlot Its configured output slot (asserted within the
        ///                   premise).
        /// @param depth      The walk's depth at the premise; the elements
        ///                   are walked at @p depth + 1.
        /// @return True iff the definition is a recipe for the output, within
        ///         the bounds above.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap (the worker's string
        ///            scratch arena, rewound on return).
        /// @see premisesEvaluate — the walk it asks, which answers the same
        ///      question for nested compounds itself;
        ///      flattenRecipeDefinition — the flattening it walks.
bool compoundDefinitionIsRecipe(StrSpan premise, int32_t outputSlot, int32_t depth) const;

/// @brief The most function-value leaves a recipe flattens to.
static constexpr int32_t kRecipeLeafCap = 64;

/// @brief Flatten the definition of a compound operator premise into the
        ///        function-value leaves the recipe test walks
        ///        (D-1048).
        ///
        /// @details
        /// The flattening of `compoundDefinitionIsRecipe`, shared with the
        /// evaluation of a recipe from known statements
        /// (`IntegrationProcessor::evaluateRecipeFromKnownStatements`).
        /// @p premise is a positive configured compound operator whose
        /// compiled entity exists and is not atomic (asserted). When that
        /// entity is an existence or a conjunction, its elements are spelled
        /// for the walk: the operator's parameters keep their `u_` tokens
        /// (the k-th parameter of the compiled signature stands for the
        /// premise's k-th argument), the parameter at @p outputSlot becomes
        /// the open name `o_`, and a bound variable `x` of the n-th entity
        /// read becomes `v<n>_x`. An element that is no definition of the
        /// configuration (`CompiledDefinitionRegistry::configuredNames`) and
        /// whose compiled entity is an existence or a conjunction (a
        /// numbered `existence<N>` or `and<N>`) is followed: its elements
        /// take its place, its parameters replaced by the element's
        /// arguments. The compile gives such a numbered entity a
        /// configuration entry of its own without output slots
        /// (`StructuralCompiler::extendCoreExpressionMap`), so the test is
        /// the name's membership in the configuration, not the presence of
        /// an entry, as in `definitionComputesOutput`. Every other element is
        /// a leaf, written to @p leaves in queue order.
        ///
        /// The answer is false, with @p leafN unspecified, when the
        /// operator's definition is no existence or conjunction, when the
        /// walk would pass the depth bound (@p depth + 1 reaches 8), when a
        /// queued element is negated, when more than
        /// `kRecipeLeafCap` leaves or `4 * kRecipeLeafCap` queued elements
        /// arise, or when an entity names more than 4 × `MAX_ARITY`
        /// parameters and bound variables: such a definition is no recipe.
        ///
        /// @param premise    The compound premise (positive, configured,
        ///                   compiled entity not atomic; asserted).
        /// @param outputSlot Its configured output slot (asserted within the
        ///                   premise).
        /// @param depth      The walk's depth at the premise.
        /// @param arena      The string scratch arena the spelled leaves are
        ///                   written to; the caller's scope keeps them.
        /// @param leaves     Caller array of `kRecipeLeafCap` spans that
        ///                   receives the leaves.
        /// @param leafN      Receives the number of leaves when the answer is
        ///                   true.
        /// @return True iff the definition flattens within the bounds above.
        /// @invariant Reads the configuration and the compiled entities only;
        ///            mints nothing; 0% heap (writes only to @p arena).
        /// @see compoundDefinitionIsRecipe,
        ///      IntegrationProcessor::evaluateRecipeFromKnownStatements — the
        ///      readers; definitionComputesOutput — the same follow test.
bool flattenRecipeDefinition(StrSpan premise, int32_t outputSlot, int32_t depth, ScratchArena& arena,
        StrSpan* leaves, int32_t& leafN) const;

/// @brief Has a premise the shape of a function value: a positive configured
        ///        expression with one output slot that is uniquely definable
        ///        (D-1045)?
        ///
        /// @details
        /// The shape test of `functionValueIsReadOff`, shared with the walk of
        /// `premisesEvaluate`, which answers the recipe question of a compound
        /// premise itself, without asking `compoundDefinitionIsRecipe` (D-1011:
        /// no call recursion). True when @p premise starts with `(` (positive),
        /// its core has a configuration with exactly one output slot and the
        /// configuration lists that slot as uniquely definable; then
        /// @p outputSlot is that slot and @p compound says whether the core's
        /// compiled entity exists and is not atomic (its value is read off only
        /// when its definition is a recipe). A function application `in2` or an
        /// operation `in3` has the shape and is not compound; a typing, a
        /// relation and a negated premise do not have it.
        ///
        /// @param premise    The premise text.
        /// @param outputSlot Receives the output slot; written only when the
        ///                   answer is true.
        /// @param compound   Receives whether the compiled entity is a
        ///                   compound; written only when the answer is true.
        /// @return True iff @p premise has the shape.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap.
        /// @see functionValueIsReadOff, premisesEvaluate — the readers.
bool functionValueShape(StrSpan premise, int32_t& outputSlot, bool& compound) const;

/// @brief Is a premise a function value that is read off at known arguments
        ///        (D-1045)?
        ///
        /// @details
        /// The one predicate of "a function value" for both floor exceptions
        /// of the marked rule search and for the walk of `premisesEvaluate`:
        /// a positive configured expression with exactly one output slot that
        /// the configuration lists as uniquely definable, which is atomic (its
        /// compiled entity is atomic or absent: a function application `in2`,
        /// an operation `in3`) or a compound whose definition is a recipe of
        /// such values (`compoundDefinitionIsRecipe`, which reads the
        /// operator's other arguments as known by definition, so no argument
        /// of @p premise needs to be determined). Its value is read off, not
        /// constructed. A relation, a typing, a negated premise, an operator
        /// whose output is not uniquely definable and a compound whose
        /// definition constructs an object are not.
        ///
        /// @param premise    The premise text.
        /// @param depth      The depth of the walk that asks (0 for a rule);
        ///                   a compound's definition is read one level
        ///                   deeper.
        /// @param outputSlot Receives the output slot; written only when the
        ///                   answer is true.
        /// @return True iff @p premise is such a function value.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap.
        /// @see premisesEvaluate, presentPremisesNameShotValues — the readers;
        ///      compoundDefinitionIsRecipe.
bool functionValueIsReadOff(StrSpan premise, int32_t depth, int32_t& outputSlot) const;

/// @brief Does the compiled definition of a compound operator compute its
        ///        one output, or does it only describe it
        ///        (D-1046)?
        ///
        /// @details
        /// The question is asked of a configured operator whose compiled
        /// entity is a compound (not atomic) and whose configuration lists
        /// one output slot (`ce::CoreExpressionConfig::outputIndices`). The
        /// answer is true when some operator element of its compiled
        /// definition holds the operator's output variable at one of that
        /// element's own configured output slots: `fold`'s output p stands at
        /// the value slot of `in2[m,p,g]`, `placeVal`'s output at `fold`'s
        /// output slot, `mac`'s output at the result slot of `in3`. Such a
        /// definition computes the output once its hidden objects are known.
        /// The answer is false when the output stands only at slots that are
        /// no output slot of the element holding it: `termSeq`'s output T
        /// stands in the typing `sequence[…,T]`, which has no output slot,
        /// and as the function of `in2[i,t,T]` inside its for-all part, which
        /// is an input of `in2`. Such a definition only describes the output;
        /// opening it can only test known objects as candidates.
        ///
        /// The walk starts at the operator's compiled entity and follows the
        /// output from an entity to the elements that hold it:
        /// - an element that is no definition of the configuration
        ///   (`CompiledDefinitionRegistry::configuredNames`) and whose compiled
        ///   entity is an existence, a conjunction or an implication (a
        ///   numbered `existence<N>`, `and<N>` or `implication<N>`) is
        ///   followed: its parameters take the element's arguments, so the
        ///   output stands at the parameters where the element holds it. An
        ///   implication's elements are its premises and its conclusion, and
        ///   all of them are walked. The compile gives a numbered entity a
        ///   configuration entry of its own without output slots
        ///   (`StructuralCompiler::extendCoreExpressionMap`), so "configured"
        ///   means a name of the configuration, not a configuration entry;
        /// - an element that is a definition of the configuration (an atomic
        ///   operator such as `in2` or `in3`, a relation, a typing, a compound
        ///   operator such as `fold`) counts by its own configured output
        ///   slots and is not descended into;
        /// - a negated element, and a numbered element whose compiled entity
        ///   is a disjunction, counts for nothing and is not followed. Every
        ///   other element of a compiled definition is a definition of the
        ///   configuration or a numbered entity with a compiled entity of
        ///   one of these four categories (asserted).
        /// The operator's own compiled entity is walked in the same way when
        /// it is an existence, a conjunction or an implication; a definition
        /// of another category (a disjunction, such as a gate's truth table)
        /// computes nothing. Only elements that hold the output among their
        /// arguments are looked at: a bound variable of a definition is never
        /// the output.
        ///
        /// The walk reads at most 256 entities (the operator's own included).
        /// A definition that needs more is answered true, "computes": that is
        /// the answer that changes nothing, since the reader holds a
        /// definition only where the answer is false.
        ///
        /// The name must be a configured operator whose compiled entity is a
        /// compound with one configured output slot (asserted): the reader
        /// asks only about a part that `goalShotSlotQualifies` accepted.
        ///
        /// @param operatorName The operator's name (the core of an
        ///                     expression, `extractExpressionSpan`): a
        ///                     configured operator with a compound compiled
        ///                     entity and one output slot (asserted).
        /// @return True iff the operator's definition holds its output at a
        ///         configured output slot of one of its elements, or exceeds
        ///         the walk's bound.
        /// @invariant Pure read of the configuration and the compiled
        ///            entities; mints nothing; 0% heap (a bounded stack
        ///            queue).
        /// @see IntegrationProcessor::holdDefinitionsOfComputedCompounds — the
        ///      reader, which closes such a definition only below an
        ///      open-output compound; compoundDefinitionIsRecipe — the walk it
        ///      mirrors.
bool definitionComputesOutput(StrSpan operatorName) const;

/// @brief Does a rule below the four-premise floor ask a goal shot only for
        ///        a function value at the shot's own names
        ///        (D-1051)?
        ///
        /// @details
        /// The second floor exception of the marked rule search
        /// (`IntegrationProcessor::forEachGoalDemandVariant`, goal shots only;
        /// the first is `premisesEvaluate`, D-894). @p premises are the rule's
        /// premises as the rule states them, before the head binding;
        /// @p carrying is the premise that carries the shot's open value at
        /// its output slot; the search hands only a positive configured
        /// operator premise with one output slot, never the anchor (asserted).
        /// The answer is true when all three hold:
        /// 1. the carrying premise is a function value that is read off
        ///    (`functionValueIsReadOff`, the predicate `premisesEvaluate`
        ///    reads: atomic, or a compound whose definition is a recipe,
        ///    with its output slot listed as uniquely definable): its value
        ///    is read off, not constructed;
        /// 2. at least one present premise is positive and not the anchor;
        /// 3. every present premise other than the anchor names at least one
        ///    of @p headBound, the rule variables the head binding fixed to
        ///    the shot's names (never a `u_` name the rule already had, never
        ///    an argument of the rule's anchor premise: an anchor constant is
        ///    no value of the shot).
        /// A present premise is every premise other than the carrying one that
        /// does not name the carrying premise's output, the anchor included,
        /// exactly the set the search keys its demand with. Such a demand
        /// fires only on facts about the shot's own values, so it names one
        /// value per fact; the floor guards demands that are keyed weakly.
        ///
        /// @param premises   The rule's premises, unbound, in rule order (at
        ///                   most 64).
        /// @param premiseN   Their number.
        /// @param carrying   The index of the premise that carries the open
        ///                   value (asserted in range).
        /// @param headBound  The rule variables the head binding fixed, the
        ///                   anchor premise's arguments aside.
        /// @param headBoundN Their number (at most `MAX_ARITY`).
        /// @return True iff the three conditions hold.
        /// @invariant Pure read of the texts and the configuration; mints
        ///            nothing; 0% heap.
        /// @see premisesEvaluate — the first exception;
        ///      IntegrationProcessor::forEachGoalDemandVariant — the reader.
bool presentPremisesNameShotValues(const StrSpan* premises, int32_t premiseN, int32_t carrying,
            const StrSpan* headBound, int32_t headBoundN) const;

/// @brief May input slot @p inputPos of premise @p index mint an
        ///        UNTAGGED input-slot demand key — the witness-release
        ///        analysis (D-288)?
        ///
        /// @details
        /// The algebra-map sibling of the ordis input-slot candidate loop,
        /// sharing its three structural conditions on the candidate (the
        /// argument at the premise's config input slot @p inputPos):
        /// (1) the candidate also sits at a config input slot of the HEAD,
        /// (2) confinement — the candidate appears in no other key element
        /// (the head is allowed), (3) concreteness — every other argument
        /// of the marked premise appears in some other key element (anchor
        /// included), a repeated candidate failing. A negated or anchor
        /// premise, a non-config core (equality), an operator-less head,
        /// and an out-of-range slot are defined misses. Checked LAST, the
        /// fan-out gate: at least
        /// `ExecutionParameters::kInputSlotDemandMinPremises` NON-anchor
        /// premises (the D-267 RT lesson, mirrored). The qualifying shape
        /// is the C8 difference-transport rule: its `x + z = y` premise
        /// carries the witness `z` at an input slot of both the premise and
        /// the head while the three product/sum premises bind `x` and `y` —
        /// the fired (instantiated) key is byte-identical to the marker
        /// form under which the order-witness product parks in
        /// `rejectedMap`.
        ///
        /// @param key      The rule's premise run (anchor included).
        /// @param keyN     The premise count.
        /// @param index    The candidate premise slot.
        /// @param inputPos The position within the premise operator's
        ///                 `inputIndices` (NOT the raw argument index).
        /// @param value    The head expression text.
        /// @return `true` iff the (premise, input slot) pair installs an
        ///         untagged demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see makeNormalizedKeysForAdmission — the fourth qualification
        ///      pass; `ordis2DemandSlotQualifies` — the compound-slot
        ///      sibling; `isAdmittedIncludingAncestors` — the consumer-side
        ///      probe the route's keys are read through.
bool inputSlotDemandSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value) const;

/// @brief Decide whether one (premise, input slot) pair of a
        ///        RECEIVED THEOREM rule installs an untagged input-slot
        ///        demand variant through the theorem-relation route
        ///        (D-370) — the fifth,
        ///        independent qualification pass of
        ///        `makeNormalizedKeysForAdmission`.
        ///
        /// @details
        /// The route the D2 remainder-uniqueness stall needed: the
        /// difference witness of `q < q'` sits at an INPUT slot of the
        /// two-input `in3`, its only flat consumer (`a<b ∧ a+k=b → k≠0`)
        /// has a negated-equality head and two non-anchor premises, so the
        /// D-288 route (head-input condition, premise floor) never files
        /// the demand and the witness parks forever. This route replaces
        /// the head-input condition and the premise floor with a
        /// STRUCTURAL description of the rule: a received theorem whose
        /// other premises are all compound relations.
        ///
        /// A pair qualifies iff ALL hold: (1) the rule is a received theorem
        /// — its key carries an anchor element, no premise argument is
        /// `u_`-prefixed (so the install's D-32 `productOfDisintegration`
        /// is false) and the justification is not integration; (2) the
        /// marked premise is a positive config-operator application and
        /// `inputPos` names one of its config input slots; (3) every OTHER
        /// non-anchor premise is a positive config-backed compound relation
        /// (`compiledEntity` category non-atomic AND `coreConfig` present —
        /// `strictOrder`, `preorder`, `remainder`, …; atoms such as `in`,
        /// equalities and runtime compacts refuse); (4) confinement — the
        /// candidate appears in no other key element; (5) concreteness —
        /// every other argument of the marked premise appears in some other
        /// key element (anchor included), a repeated candidate failing; (6)
        /// at least `ExecutionParameters::kTheoremRelationDemandMinBoundArgs`
        /// of the marked premise's other arguments are bound by a RELATION
        /// premise (anchor slots do not count) — the fan-out gate that keeps
        /// the successor-witness shapes out; (7) head connection
        /// (`D-1157`): `@p value` names the candidate
        /// witness AND at least one non-anchor variable occurring in another
        /// non-anchor premise (excluding candidate-free heads and unary-anchor
        /// heads such as `0 = w`, `1 <= w`, `w <= 1`); (8) relation
        /// connectedness (`D-1168`): the other
        /// non-anchor relation premises form a single connected component over
        /// non-anchor variables, unless every non-anchor variable in every
        /// relation premise occurs in the marked premise itself (admitting
        /// `a * b = c ∧ 2 ≤ b ∧ 1 ≤ c ⇒ a < c` with no external free variable
        /// while excluding `1 ≤ a ∧ gcd(a,b,d) ∧ d ∣ m ⇒ linSol(m,a,b)`). Output
        /// slots are not this route's business: the regular pass marks them for
        /// the rules its gate qualifies.
        ///
        /// @param key      The rule's premise run (anchor included).
        /// @param keyN     The premise count.
        /// @param index    The candidate premise slot.
        /// @param inputPos The position within the premise operator's
        ///                 `inputIndices` (NOT the raw argument index).
        /// @param value    The rule's head expression text.
        /// @param integrationJustified Whether the install carries the
        ///                 integration justification (refuses).
        /// @return `true` iff the (premise, input slot) pair installs an
        ///         untagged demand variant.
        /// @invariant Read-only; mints nothing.
        /// @see inputSlotDemandSlotQualifies — the D-288 sibling;
        ///      makeNormalizedKeysForAdmission — the fifth qualification
        ///      pass; `isAdmittedIncludingAncestors` — the consumer-side
        ///      probe the route's keys are read through.
bool theoremRelationDemandSlotQualifies(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value, bool integrationJustified) const;

/// @brief Check whether a theorem-relation premise slot satisfies all D-370
        ///        conditions except the head-connection condition (7).
        ///
        /// @details
        /// Delegates to `theoremRelationDemandSlotQualifiesCore` with
        /// `requireHeadConnection = false`, preserving conditions (1)–(6) and
        /// (8) unchanged. Used at Phase-3 local quiescence to wake already-parked
        /// single-marker algebra sources whose other rule premises are all known
        /// without weakening the eager install-time filter (7).
        ///
        /// @param key      Premise spans in rule order.
        /// @param keyN     Number of premises in @p key.
        /// @param index    Index of the candidate marked premise in @p key.
        /// @param inputPos Zero-based position into the operator's `inputIndices`.
        /// @param value    The rule's head expression text.
        /// @param integrationJustified Whether the install carries integration justification.
        /// @return `true` iff conditions (1)–(6) and (8) all hold.
        /// @invariant Read-only; mints and allocates nothing.
        /// @see theoremRelationDemandSlotQualifies,
        ///      IntegrationProcessor::wakeQuiescentParkedAlgebraWitnesses.
bool theoremRelationDemandSlotQualifiesWithoutHeadConnection(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value, bool integrationJustified) const;

/// @brief Does a theorem, installed as a received rule, file an input-slot
        ///        admission demand — is it a demand source the compressor
        ///        keeps (D-689)?
        ///
        /// @details
        /// Disintegrates @p theorem into its premise run (the anchor premise
        /// included, as the theorem store installs it) and its head, then asks
        /// for every (premise, input slot) pair the two predicates that decide
        /// an untagged input-slot demand variant at install time: the fourth
        /// pass's `inputSlotDemandSlotQualifies` (D-288) and the fifth pass's
        /// `theoremRelationDemandSlotQualifies` (D-370), the latter for a
        /// non-integration install. A pair that qualifies either predicate makes
        /// the theorem a demand source: when its subkey matches live facts it
        /// files the instantiated marker key that admits a parked witness. Such
        /// a theorem does more than derive its head, so removing it as
        /// redundant can leave a witness parked in a later batch (the FTA2
        /// stall of row 37: `a + b = c, b < c ⇒ a ≠ 0` filed the demand for the
        /// witness of `0 ≤ 10`). The domain filters (anchor, negated premise,
        /// premise without a configuration) are the passes' own.
        ///
        /// @param theorem The theorem text, premises nested as `(>[…](P)…)`;
        ///                spans alias it for the call only.
        /// @return `true` iff some (premise, input slot) pair qualifies one of
        ///         the two demand predicates.
        /// @invariant Read-only; mints and allocates nothing. Asserts a theorem
        ///            with at least one premise, a head, and no more premises
        ///            than an installed key holds.
        /// @see inputSlotDemandSlotQualifies, theoremRelationDemandSlotQualifies,
        ///      AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      install-time passes; theoremInputSlotDemandSlots — the
        ///      enumeration it reads.
bool theoremFilesInputSlotDemand(StrSpan theorem) const;

/// One (premise, input slot) pair through which a received theorem files an
/// input-slot admission demand: `index` names the marked premise in the
/// theorem's key run, `inputPos` the position within that premise operator's
/// configured `inputIndices`.
struct InputSlotDemandSlot {
    int32_t index = 0;
    int32_t inputPos = 0;
};

/// @brief Enumerate every (premise, input slot) pair through which a theorem,
        ///        installed as a received rule, files an input-slot admission
        ///        demand.
        ///
        /// @details
        /// Disintegrates @p theorem into its premise run (the anchor premise
        /// included, as the theorem store installs it) and its head, and asks
        /// for every (premise, input slot) pair the two install-time predicates
        /// of the untagged input-slot demand variant: the fourth pass's
        /// `inputSlotDemandSlotQualifies` (D-288) and the fifth pass's
        /// `theoremRelationDemandSlotQualifies` (D-370) for a non-integration
        /// install. A pair that qualifies either is written once, in key order
        /// and then input order, exactly the pairs for which
        /// `makeNormalizedKeysForAdmission` installs a marker variant. The
        /// demand of a pair is its marked premise with `marker` at the input
        /// slot, filed whenever the other premises (anchor included) match live
        /// facts; the theorem's head is no part of it.
        ///
        /// @param theorem The theorem text, premises nested as `(>[…](P)…)`;
        ///                the written spans alias it.
        /// @param key     Receives the premise run; capacity
        ///                `ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS`.
        /// @param keyN    Receives the premise count.
        /// @param head    Receives the head.
        /// @param slots   Receives the qualifying pairs.
        /// @param slotCap Capacity of @p slots; asserted never exceeded.
        /// @return The number of pairs written.
        /// @invariant Read-only; mints and allocates nothing. Asserts a theorem
        ///            with at least one premise, a head, and no more premises
        ///            than an installed key holds.
        /// @see theoremFilesInputSlotDemand — the yes/no question;
        ///      gl::theoremDemands — the compressor's reader.
int32_t theoremInputSlotDemandSlots(StrSpan theorem, StrSpan* key, int32_t& keyN,
        StrSpan& head, InputSlotDemandSlot* slots, int32_t slotCap) const;

/// @brief Predicate: is @p elem a positive relation premise for the
        ///        operator-relation admission route?
        ///
        /// @details
        /// A relation premise is a positive application of a compiled
        /// compound definition (`compiledEntity` category non-atomic) whose
        /// configuration has no output slot: a predicate such as `bezEq`,
        /// `preorder` or `strictOrder`. Anchors, negated texts, atoms
        /// (`in`, `in3`, equality), runtime compacts without an entity and
        /// defined operators with an output slot are not relations.
        /// Read-only (D-494).
        ///
        /// @param elem One key element, polarity verbatim.
        /// @return `true` iff @p elem is a positive relation premise.
        /// @invariant Read-only; mints nothing.
        /// @see operatorRelationSlotQualifies — the sole production caller.
bool isRelationPremise(StrSpan elem) const;

/// @brief Decide whether premise slot @p index of a rule is the missing
        ///        premise of the operator-relation admission route.
        ///
        /// @details
        /// Extends the classic missing-premise admission, which needs more
        /// than `minNumOperatorsKey` in3 premises and an in3 head, to rules
        /// that pair the same in3 count with a relation and end in any head
        /// (D-494). The slot qualifies
        /// iff ALL hold: (1) the key carries more than `minNumOperatorsKey`
        /// positive in3 premises, the marked one included, and at least one
        /// relation premise (`isRelationPremise`); (2) the marked premise is
        /// a positive in3; (3) all of its arguments but one are specified:
        /// every argument other than the output appears in some other key
        /// element, anchor included, and a repeated output fails; (4) the
        /// one missing argument, the output, appears in no other key element
        /// and appears among the head's arguments. The regular pass then
        /// installs the slot's output-marker variant: when the other
        /// premises match, the demand asks for the operator's value on the
        /// specified inputs.
        ///
        /// @param key                The rule's premise run (anchor included).
        /// @param keyN               The premise count.
        /// @param index              The candidate premise slot, in range.
        /// @param value              The head expression span.
        /// @param minNumOperatorsKey The classic operator-count threshold.
        /// @return `true` iff the slot installs an output-marker variant.
        /// @invariant Read-only; mints nothing.
        /// @see implicationIsQualified — route (D);
        ///      makeNormalizedKeysForAdmission — the regular pass.
bool operatorRelationSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index, StrSpan value, int minNumOperatorsKey) const;

/// @brief Decide whether premise slot @p index of a rule is the missing
        ///        compound premise of the compound-operator admission route.
        ///
        /// @details
        /// Shared compound-operator route
        /// (D-569, extended by D-1165):
        /// FTA2 row 16 (`k = s(m), Q on [0,m], P = append(x, Q), fold(Q) = p, p·x = w => fold(P) = w`)
        /// has 4 operator premises (`in2`, `appendToSequence`, `fold`, `in3`) with 2
        /// compounds (`appendToSequence` missing), while a rule like `SQ_gcd`
        /// (`1 <= b, a*a = u, b*b = v, k*v = u, gcd(b,a,d) => d = b`) has 4 operator
        /// premises with 1 compound (`gcd` missing) and a positive equality head.
        /// The slot qualifies iff ALL hold: (1) the key carries exactly
        /// `ExecutionParameters::kCompoundOperatorRoutePremises` (4) positive
        /// operator premises (a configuration with an output slot, the anchor
        /// excluded), between `1` and
        /// `ExecutionParameters::kCompoundOperatorRouteCompounds` (2) of them
        /// compound (a compiled non-atomic entity); (2) the marked premise is
        /// one of those compound operators; (3) all of its arguments but its
        /// output are specified: each occurs in another key element, anchor
        /// included, and a repeated output fails; (4) the output occurs in no
        /// other key element and among the head's arguments; (5) the head is
        /// a positive compound expression (`isPositiveCompoundCore`) or a positive
        /// equality `(=[...])`; (6) the marked premise is the rule's only
        /// compound premise meeting (2) to (4). FTA pool row 87 (`in3` head, two
        /// missing fold premises) and atomic operator heads still refuse.
        ///
        /// @param key   The rule's premise run (anchor included).
        /// @param keyN  The premise count.
        /// @param index The candidate premise slot, in range.
        /// @param value The head expression span.
        /// @return `true` iff the slot installs an output-marker variant.
        /// @invariant Read-only; mints nothing.
        /// @see implicationIsQualified, operatorRelationSlotQualifies.
bool compoundOperatorSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index, StrSpan value) const;

/// @brief Whether a derivative key types a value that nothing else in its
        ///        request names: gate C of the regular pass
        ///        (D-747).
        ///
        /// @details
        /// A build request (an admission marker variant the regular pass of
        /// `AdmissionMarkerBuilder::makeNormalizedKeysForAdmission` installs)
        /// is matched element by element against the facts of a scope. A
        /// positive typing `(in[v,s])` of the derivative key whose value v
        /// occurs in no other element of the key and not in the marked premise
        /// constrains v by its type alone: every typed value of the scope
        /// matches it, so the request is filed once per typed value while the
        /// value it asks for never depends on v. Rung 1.8's flattened goal
        /// rules filed 266,712 admission entries this way by burst 5 (run
        /// `t18_dump_01`, two such typings in most keys). A value written
        /// `u_...` is not checked; the anchor is an element like any other, so
        /// a value it names is named.
        ///
        /// @param subkey        The derivative key: the rule's premises without
        ///                      the marked premise and without every premise
        ///                      holding its output, the anchor kept.
        /// @param subCount      Number of elements of @p subkey.
        /// @param markedPremise The premise the request marks, unmarked.
        /// @return `true` iff some element of @p subkey is such a typing.
        /// @invariant Pure; allocates and mints nothing.
        /// @see AdmissionMarkerBuilder::makeNormalizedKeysForAdmission — the
        ///      regular pass, its only caller.
static bool holdsDanglingTyping(const StrSpan* subkey, int32_t subCount,
            StrSpan markedPremise);

        /// @brief Decide whether @p core names a configured existence entity
        ///        whose body consists strictly of positive atomic conjuncts
        ///        joined by a single shared existential witness variable.
        /// @details Requires `definitions.coreConfig(core) != nullptr`, a compiled
        ///          `existence` entity with at least two body elements and at
        ///          least two signature formals, every body element positive (`'('`,
        ///          non-anchor) whose core has `compiledEntity(elemCore) == nullptr`
        ///          or `category == "atomic"`, and exactly one distinct witness
        ///          token outside the entity's `signature` formals appearing in
        ///          at least two body elements.
        /// @param core Unwrapped existence predicate name span.
        /// @return `true` iff @p core qualifies for rule-demanded atomic-bodied
        ///         existence preparation.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see witnessedExistenceSlotQualifies,
        ///      IntegrationProcessor::prepareWitnessedAtomicExistences.
        bool isAtomicBodiedExistenceCore(StrSpan core) const;

        /// @brief Decide whether premise @p index of rule key `key[0..keyN)`
        ///        with head @p head qualifies for rule-demanded witnessed
        ///        atomic-existence preparation, and return its single open slot.
        /// @details Enforces: (a) `key[index]` is a positive non-anchor premise
        ///          satisfying `isAtomicBodiedExistenceCore`, with at least two
        ///          arguments; (b) `key` has at least
        ///          `ExecutionParameters::kWitnessedExistenceMinPremises`
        ///          non-anchor premises, every non-anchor premise is positive, and
        ///          no non-anchor premise or @p head carries a `u_`-prefixed
        ///          argument; (c) `key[index]` has exactly one open argument slot
        ///          `openArgIdxOut` occurring in no other element of `key` and
        ///          occurring once in `key[index]`, while every other argument of
        ///          `key[index]` occurs in at least one other non-anchor premise;
        ///          (d) `elementContainsArg(head, openArg)` holds; (e) `key[index]`
        ///          is no function value that is read off
        ///          (`functionValueIsReadOff`: a compound with one uniquely
        ///          definable output whose definition is a recipe, such as
        ///          `mac[+,*,p,d,w,e]`), whichever of its arguments is open.
        ///          Such a compound hides no object, and the pass would compose
        ///          every instance of it whose parts are known, with nothing
        ///          asking for the rule's conclusion. Where the open argument
        ///          is the output, the route of function values serves a
        ///          demand for it (D-1041, D-1044, D-1048); where it is an
        ///          input, nothing else finds it from the parts
        ///          (D-1123). Asked last.
        /// @param key           Rule premise span array.
        /// @param keyN          Number of elements in @p key.
        /// @param index         Candidate existence premise index in @p key.
        /// @param head          Rule head span.
        /// @param openArgIdxOut Receives the unique open argument index on success.
        /// @return `true` iff the rule slot qualifies for witnessed existence
        ///         preparation.
        /// @invariant 0% heap; mints nothing; test (e) uses the worker's
        ///            string scratch arena, rewound on return.
        /// @see isAtomicBodiedExistenceCore, functionValueIsReadOff,
        ///      IntegrationProcessor::prepareWitnessedAtomicExistences.
        bool witnessedExistenceSlotQualifies(const StrSpan* key, int32_t keyN,
            int32_t index, StrSpan head, int32_t& openArgIdxOut) const;

        /// @brief Decide whether premise @p slot of a goal-owned integration rule
        ///        qualifies for decomposed-operand demand generation.
        ///
        /// @details Requires a positive flat two-input atomic configured operator
        ///          premise (`ce::twoInputOperationSlot`, arity 4) whose operation
        ///          slot and exactly one input slot are `u_`-fixed, whose other input
        ///          slot is open, distinct from the output, and unshared with any
        ///          other non-typing premise, and whose output slot is open and shared
        ///          with at least one other non-typing premise (`(Anchor...)` and
        ///          `(in[...])` excluded as typing/anchor premises).
        ///
        /// @param premises        Rule premise span array (`u_`-prefixed bound form).
        /// @param premiseN        Number of premises in @p premises.
        /// @param slot            Candidate premise index in `[0, premiseN)`.
        /// @param fixedInputPosOut Receives `0` or `1` (the `u_`-fixed input slot) on success; `-1` otherwise.
        /// @param operationSlotOut Receives the configured operation argument index on success; `-1` otherwise.
        /// @return `true` iff the premise slot qualifies for goal decomposed-operand admission.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see IntegrationProcessor::demandGoalDecomposedOperands.
        bool goalOpenOperandOpSlotQualifies(const StrSpan* premises, int32_t premiseN, int32_t slot,
            int32_t& fixedInputPosOut, int32_t& operationSlotOut) const;

        /// @brief Decide whether premise @p slot of a goal-owned integration rule
        ///        links two qualifying open-operand slot outputs via a functional step.
        ///
        /// @details Requires a positive flat two-input atomic configured operator
        ///          premise (`ce::twoInputOperationSlot`, arity 4) whose operation
        ///          slot and exactly one input slot are `u_`-fixed, and whose remaining
        ///          input and output slots connect @p seedOutVar and @p targetOutVar
        ///          (distinct and non-`u_`) in either orientation:
        ///          - forward (`isReverseOut = false`): open input `== seedOutVar`,
        ///            output `== targetOutVar` (`seedOutVar linkOp fixed = targetOutVar`);
        ///          - reverse (`isReverseOut = true`): open input `== targetOutVar`,
        ///            output `== seedOutVar` (`targetOutVar linkOp fixed = seedOutVar`).
        ///
        /// @param premises         Rule premise span array (`u_`-prefixed bound form).
        /// @param premiseN         Number of premises in @p premises.
        /// @param slot             Candidate premise index in `[0, premiseN)`.
        /// @param seedOutVar       Open output variable produced by the seed premise.
        /// @param targetOutVar     Open output variable produced by the target premise.
        /// @param varInputPosOut   Receives `0` or `1` (the open input position matching
        ///                         @p seedOutVar when forward, or @p targetOutVar when
        ///                         reverse) on success; `-1` otherwise.
        /// @param operationSlotOut Receives the configured operation argument index on
        ///                         success; `-1` otherwise.
        /// @param isReverseOut     Receives `true` if @p targetOutVar feeds @p seedOutVar
        ///                         (reverse link), `false` if forward or on failure.
        /// @return `true` iff premise @p slot functionally links @p seedOutVar and
        ///         @p targetOutVar in either forward or reverse orientation.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see `goalOpenOperandOpSlotQualifies`,
        ///      `IntegrationProcessor::demandGoalDecomposedOperands`.
        bool goalFunctionalLinkSlotQualifies(const StrSpan* premises, int32_t premiseN,
            int32_t slot, StrSpan seedOutVar, StrSpan targetOutVar,
            int32_t& varInputPosOut, int32_t& operationSlotOut, bool& isReverseOut) const;

        /// @brief Decide whether premise @p slot of a goal-bound theorem rule
        ///        qualifies as a two-open-variable bridge operator.
        ///
        /// @details
        /// Requires a positive flat two-input atomic configured operator premise
        /// (`ce::twoInputOperationSlot`, arity 4) whose operation slot and exactly
        /// one value slot (`in0`/`in1`/`out`) are `u_`-fixed, whose remaining two
        /// value slots hold distinct open rule variables `varA != varB`, whose
        /// every other non-anchor premise is a positive flat atom introducing no
        /// extra open variable and never naming both `varA` and `varB`, and where
        /// each of `varA` and `varB` occurs in at least one non-typing (`in`)
        /// other premise. On success, `openSlotAOut < openSlotBOut` are the raw
        /// argument indices in `[0, 4)` of the two open value slots.
        ///
        /// @param premises        Rule premise span array (`u_`-prefixed goal-bound form).
        /// @param premiseN        Number of premises in @p premises.
        /// @param slot            Candidate premise index in `[0, premiseN)`.
        /// @param openSlotAOut    Receives the smaller open value slot index on success; `-1` otherwise.
        /// @param openSlotBOut    Receives the larger open value slot index on success; `-1` otherwise.
        /// @param operationSlotOut Receives the configured operation argument index on success; `-1` otherwise.
        /// @return `true` iff premise @p slot is a qualifying bridge operator.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see `IntegrationProcessor::demandGoalBridgeOperands`.
        bool goalBridgeOperatorSlotQualifies(const StrSpan* premises, int32_t premiseN,
            int32_t slot, int32_t& openSlotAOut, int32_t& openSlotBOut,
            int32_t& operationSlotOut) const;

        /// @brief Decide whether a qualifying bridge-operator rule has the
        ///        single-predicate closure-law shape that permits forward
        ///        output-slot demands.
        ///
        /// @details
        /// Accepts @p premises (already accepted by
        /// `goalBridgeOperatorSlotQualifies` at @p slot with open value slots
        /// @p openSlotA < @p openSlotB) iff, ignoring anchor premises and
        /// typing atoms (`core == "in"`), there are zero fixed premises and
        /// exactly one premise `idxA` naming `varA` and one premise `idxB`
        /// naming `varB`, both positive flat atoms matching @p goalCore and
        /// @p goalArgN. Across argument positions `0 .. goalArgN - 1`, exactly
        /// one subject slot must hold `varA` in `idxA`, `varB` in `idxB`, and
        /// match the stripped fixed value argument of `premises[slot]` against
        /// `goalArgs[i]`; every other slot in both premises must be `u_`-prefixed
        /// and match `goalArgs[i]` after stripping `u_`.
        ///
        /// @param goalCore   Active open goal predicate core span (non-empty).
        /// @param goalArgs   Active open goal argument spans (`goalArgN` entries).
        /// @param goalArgN   Number of goal arguments in `[1, MAX_ARITY]`.
        /// @param premises   Rule premise span array (`u_`-prefixed goal-bound form).
        /// @param premiseN   Number of premises in @p premises (`> 0`).
        /// @param slot       Qualifying bridge premise index in `[0, premiseN)`.
        /// @param openSlotA  Smaller open value slot index in `[0, 4)`.
        /// @param openSlotB  Larger open value slot index in `[0, 4)`, `> openSlotA`.
        /// @return `true` iff the bound rule matches the closure-law bridge shape.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see `goalBridgeOperatorSlotQualifies`,
        ///      `IntegrationProcessor::demandGoalBridgeOperands`.
        bool goalBridgeIsClosureLaw(StrSpan goalCore, const StrSpan* goalArgs, int32_t goalArgN,
            const StrSpan* premises, int32_t premiseN, int32_t slot,
            int32_t openSlotA, int32_t openSlotB) const;

        /// @brief Unpack a positive flat atomic existence goal whose compiled
        ///        body defines one two-input operator target alongside witness
        ///        typings.
        ///
        /// @details
        /// Accepts a positive flat bracketed non-anchor application `goalText`
        /// with non-empty `u_`-free arguments whose compiled entity has category
        /// `"existence"` and non-empty body elements matching the goal's signature
        /// arity. The body must hold exactly one flat atomic configured two-input
        /// operator element (`resolveTwoInputAtomicOperator`) whose non-empty
        /// operation, output, and one input token match signature formals while
        /// the other input is a non-empty `u_`-free non-formal existential witness,
        /// and every other body element is a positive typing `(in[openWitness, formalSet])`.
        ///
        /// @param goalText  Caller-stable positive flat goal expression span.
        /// @param targetOut Receives the unpacked operator target on success, or
        ///                  default-initialized fields on failure.
        /// @return `true` iff @p goalText unpacks a qualifying operator target.
        /// @invariant Pure read; allocates and mints nothing. Output spans in
        ///            @p targetOut alias compiled definition storage (`core`) and
        ///            @p goalText (`fixedArg`, `targetOut`, `op`).
        /// @see `ExistenceGoalOperatorTarget`, `goalTargetAlgebraSlotQualifies`,
        ///      `IntegrationProcessor::demandGoalTargetAlgebraOperands`.
        bool extractExistenceGoalOperatorTarget(StrSpan goalText,
            ExistenceGoalOperatorTarget& targetOut) const;

        /// @brief Decide whether premise @p missSlot of a flat positive rule
        ///        qualifies for rule-driven goal-target algebra admission.
        ///
        /// @details
        /// Requires at least `ExecutionParameters::kWitnessedExistenceMinPremises`
        /// non-anchor premises, positive flat bracketed `u_`-free syntax on all
        /// premises and @p head, a two-input atomic configured operator at @p head
        /// and at the non-anchor slot @p missSlot (`resolveTwoInputAtomicOperator`),
        /// satisfied `missingOutputSlotMatchesHead`, and the missing output token
        /// occurring exactly once in @p head at a non-operation value slot.
        ///
        /// @param premises          Rule premise span array (`u_`-free form).
        /// @param premiseN          Number of premises in @p premises.
        /// @param head              Rule head expression span.
        /// @param missSlot          Candidate premise index in `[0, premiseN)`.
        /// @param headTargetSlotOut Receives the unique head value slot index matching
        ///                          the missing output on success; `-1` otherwise.
        /// @param missOpSlotOut     Receives @p missSlot's configured operation slot
        ///                          index on success; `-1` otherwise.
        /// @param headOpSlotOut     Receives @p head's configured operation slot
        ///                          index on success; `-1` otherwise.
        /// @return `true` iff `(premises, head, missSlot)` qualifies.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see `extractExistenceGoalOperatorTarget`,
        ///      `IntegrationProcessor::demandGoalTargetAlgebraOperands`.
        bool goalTargetAlgebraSlotQualifies(const StrSpan* premises, int32_t premiseN,
            StrSpan head, int32_t missSlot, int32_t& headTargetSlotOut,
            int32_t& missOpSlotOut, int32_t& headOpSlotOut) const;

        /// @brief Identify every eliminable bound-variable argument slot of a
        ///        single-premise projection implication rule as a bitmask.
        ///
        /// @details
        /// Inspects a one-premise candidate implication `premise => head`.
        /// Returns a non-zero bitmask with bit `p` set iff:
        ///   - both @p premise and @p head are signed flat bracket atoms
        ///     (`(pred[...])` or `!(pred[...])`, without nested brackets);
        ///   - @p premise's predicate resolves in `definitions.compiledEntity`
        ///     with category `"atomic"`;
        ///   - @p head binds at least one non-`u_` variable, and every bound
        ///     variable in @p head occurs as a bound variable in @p premise;
        ///   - slot `p` of @p premise holds a bound (non-`u_`) variable absent
        ///     from @p head's bound variable set that occurs exactly once in
        ///     @p premise (so a single `marker` at slot `p` eliminates that
        ///     variable while all other slots bind concretely from the parked
        ///     key, covering both binary projections like `(in2[1,2,u_f]) =>
        ///     (in[1,u_d])` and multi-argument atomic typing projections like
        ///     `(in3[1,2,3,u_4]) => (in[1,u_1])`).
        ///
        /// @param premise Rule premise span (`(pred[...])` or `!(pred[...])`).
        /// @param head    Rule conclusion span (`(pred[...])` or `!(pred[...])`).
        /// @return Bitmask of zero-based eliminable argument slot indices in
        ///         @p premise, or `0` when @p premise => @p head is not a valid
        ///         atomic projection rule.
        /// @invariant Pure read; allocates and mints nothing; asserts premise
        ///            arity fits in a 32-bit mask.
        /// @see `IntegrationProcessor::wakeQuiescentParkedAlgebraWitnesses`.
        uint32_t projectionEliminatedArgMask(StrSpan premise, StrSpan head) const;

        /// @brief Validate and unpack a positive flat atomic two-input operator premise of arity 4.
        ///
        /// @details Checks that @p elem has flat bracket syntax `(core[...])`, is a configured
        ///          operator (`isConfiguredOperatorCore`) whose compiled entity (if present) is
        ///          `"atomic"`, satisfies `ce::twoInputOperationSlot` with `cfg->arity == 4`,
        ///          and splits its 4 arguments into @p args with valid `in0`/`in1`/`out`/`op` slots.
        ///
        /// @param elem      Candidate premise expression span.
        /// @param args      Caller buffer of capacity `4`.
        /// @param opSlotOut Receives the resolved operation argument index (`[0, 4)`) on success.
        /// @return Pointer to the operator's `StaticCoreConfig` on success, or `nullptr` otherwise.
        /// @invariant Pure read; allocates and mints nothing.
        /// @see `goalOpenOperandOpSlotQualifies`, `goalFunctionalLinkSlotQualifies`,
        ///      `IntegrationProcessor::demandGoalTargetAlgebraOperands`.
        const StaticCoreConfig* resolveTwoInputAtomicOperator(
            StrSpan elem, StrSpan args[4], int& opSlotOut) const;
private:
/// @brief Validate and unpack a positive compound configured operator with one output slot.
///
/// @details Checks that @p elem is a positive compound expression whose core is a configured
/// operator with exactly one configured output index, splits its arguments into @p args,
/// asserts the output index is in range, and stores @p outIdx.
///
/// @param elem Candidate expression span.
/// @param args Caller buffer of capacity at least `ExecutionParameters::MAX_ARITY`.
/// @param argsN Receives the parsed argument count.
/// @param outIdx Receives the single output slot index.
/// @return Pointer to the operator's `CoreExpressionConfig`, or `nullptr` if not a compound operator.
/// @invariant Pure read; allocates and mints nothing.
/// @see goalShotSlotQualifies, marksCompoundOutput.
const StaticCoreConfig* singleOutputCompoundOperator(
            StrSpan elem, StrSpan* args, int32_t& argsN, int& outIdx) const;

/// @brief Validate a positive configured core expression premise and resolve its @p inputPos argument slot.
///
/// @details Rejects anchor and negated elements, looks up `coreConfig`, verifies @p inputPos
/// bounds, splits arguments into @p args, and checks that `cfg->inputIndices[inputPos]` is in range.
///
/// @param elem Candidate premise expression span.
/// @param inputPos Zero-based position into the core expression's `inputIndices`.
/// @param args Caller buffer of capacity at least `ExecutionParameters::MAX_ARITY`.
/// @param argsN Receives the parsed argument count.
/// @param idx Receives the raw argument index of the candidate input slot.
/// @return `true` iff @p elem is a positive configured core expression with valid @p inputPos and resolved `idx` in `[0, argsN)`.
/// @invariant Pure read; allocates and mints nothing.
/// @see inputSlotDemandSlotQualifies, theoremRelationDemandSlotQualifies.
bool resolveInputSlotCandidate(StrSpan elem, int32_t inputPos,
            StrSpan* args, int32_t& argsN, int& idx) const;

/// @brief Shared implementation for theorem-relation demand qualification with
///        selectable head-connection check (condition 7).
///
/// @details
/// Evaluates D-370 conditions (1)–(6), optionally condition (7) when
/// @p requireHeadConnection is `true`, and condition (8) relation connectedness.
///
/// @param key      Premise spans in rule order.
/// @param keyN     Number of premises in @p key.
/// @param index    Index of the candidate marked premise in @p key.
/// @param inputPos Zero-based position into the operator's `inputIndices`.
/// @param value    The rule's head expression text.
/// @param integrationJustified Whether the install carries integration justification.
/// @param requireHeadConnection Whether to enforce condition (7).
/// @return `true` iff all enabled conditions hold.
/// @invariant Read-only; mints and allocates nothing.
/// @see theoremRelationDemandSlotQualifies,
///      theoremRelationDemandSlotQualifiesWithoutHeadConnection.
bool theoremRelationDemandSlotQualifiesCore(const StrSpan* key,
            int32_t keyN, int32_t index, int32_t inputPos,
            StrSpan value, bool integrationJustified,
            bool requireHeadConnection) const;

const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
};
} // namespace gl
