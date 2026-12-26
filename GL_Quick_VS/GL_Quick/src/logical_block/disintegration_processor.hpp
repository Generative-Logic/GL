/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../inference/hash_rule_classifier.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/discovery_templates.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../compiler/existence_rule_compiler.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "../memory_infra/witness_names.hpp"
#include "../compiler/definition_expansion.hpp"
#include <algorithm>
namespace gl {
class AdmissionMemory;
class CaseLedger;
class CaseProcessor;
class RejectedSourceReplay;
class StatementMemory;
namespace tests { struct DisintegrationProcessorFixture; }

/// @brief Disintegration Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class DisintegrationProcessor {
friend struct tests::DisintegrationProcessorFixture;
public:
/// @brief Bind inputs for disintegration processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param existenceRuleCompiler Borrowed ExistenceRuleCompiler interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier interface or state; must outlive this component.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param rejectedSources Borrowed RejectedSourceMemory interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param scopeTypes Borrowed ScopeTypeResolver interface or state; must outlive this component. It types an unnamed predicate through its parts for the dry run's definition-set search (I-267).
/// @return None; construction binds the supplied references.
DisintegrationProcessor(AdmissionPolicy& admissionPolicy, CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, ExistenceRuleCompiler& existenceRuleCompiler, HashRuleClassifier& hashRuleClassifier, IntegrationInstructionBuilder& integrationBuilder, const ProverParameters& parameters, RejectedSourceMemory& rejectedSources, AdmissionMemory& admissionMemory, CaseLedger& caseLedger, CaseProcessor& caseProcessor, RejectedSourceReplay& rejectedSourceReplay, StatementMemory& statementMemory, const ScopeTypeResolver& scopeTypes)
    : admissionPolicy(admissionPolicy), canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), definitions(definitions), existenceRuleCompiler(existenceRuleCompiler), hashRuleClassifier(hashRuleClassifier), integrationBuilder(integrationBuilder), parameters(parameters), rejectedSources(rejectedSources), admissionMemory(admissionMemory), caseLedger(caseLedger), caseProcessor(caseProcessor), rejectedSourceReplay(rejectedSourceReplay), statementMemory(statementMemory), scopeTypes(scopeTypes) {}

/// @brief Bind formal signature arguments to concrete instance arguments into @p outPairs.
/// @details Parses @p signature and @p instance via `getArgsSpans`, asserts matching arity, and populates `(formal[i], actual[i])` replacement pairs in argument order. Mints and allocates nothing.
/// @param signature Formal entity signature span (e.g. `(P[u_1,u_2])`).
/// @param instance Concrete instance span matching @p signature's arity.
/// @param outPairs Caller-provided array of capacity at least `ExecutionParameters::MAX_ARITY`.
/// @return Number of bound argument pairs written to @p outPairs.
static int32_t bindSignatureArgs(StrSpan signature, StrSpan instance, StrReplacement* outPairs) {
    StrSpan formal[ExecutionParameters::MAX_ARITY], actual[ExecutionParameters::MAX_ARITY];
    const int32_t sigN = getArgsSpans(signature, formal, ExecutionParameters::MAX_ARITY);
    const int32_t instN = getArgsSpans(instance, actual, ExecutionParameters::MAX_ARITY);
    assert(sigN == instN
        && "DisintegrationProcessor::bindSignatureArgs: signature and instance arities differ");
    assert(sigN == 0 || outPairs != nullptr);
    for (int32_t i = 0; i < sigN; ++i) outPairs[i] = { formal[i], actual[i] };
    return sigN;
}

/// @brief Format `u_<bare>` onto a string-tier scratch arena.
/// @details Asserts that @p bare is valid and not already `u_`-prefixed, then delegates to `gl::uPrefixScratch` without touching cold interners or heap.
/// @param arena String-tier scratch arena receiving the prefixed bytes.
/// @param bare Input argument or variable span without the leading `u_`.
/// @return Span pointing to the newly built `u_<bare>` string in @p arena.
static StrSpan uPrefixScratch(ScratchArena& arena, StrSpan bare) {
    assert(bare.len >= 0 && (bare.len == 0 || bare.ptr != nullptr)
        && !startsWithSpan(bare, "u_", 2)
        && "DisintegrationProcessor::uPrefixScratch: invalid or already u_-prefixed span");
    return StrSpan(gl::uPrefixScratch(arena, bare));
}

private:
/// @brief Copy a borrowed span onto a string-tier scratch arena.
/// @details Delegates directly to `ScratchString::copyFrom` without touching cold interners or heap memory so `decodeView` bytes remain stable across subsequent interner mutations (I-3).
/// @param arena String-tier scratch arena owning the copied bytes.
/// @param view  Source span to copy; empty spans return an empty `ScratchString`.
/// @return Scratch-owned copy of @p view.
/// @invariant Heap-free; preserves `view.len == 0` as empty without bumping @p arena.
static GL_FORCEINLINE ScratchString copySpanScratch(ScratchArena& arena, StrSpan view) {
    return ScratchString::copyFrom(arena, view.ptr, view.len);
}

/// @brief Sort an `OriginDep` range deterministically by expression then validity.
/// @details Orders `[begin, end)` in ascending lexicographical order using `compareSpans` on `original`, breaking ties on `validity`, matching the citation order used across disintegration history records.
/// @param begin Inclusive start pointer of the `OriginDep` range (may equal @p end).
/// @param end   Exclusive end pointer of the `OriginDep` range.
/// @return Nothing.
/// @invariant Heap-free; deterministic strict weak ordering.
static GL_FORCEINLINE void sortOriginDeps(OriginDep* begin, OriginDep* end) {
    assert(begin == end || (begin != nullptr && end != nullptr && begin < end));
    std::sort(begin, end, [](const OriginDep& a, const OriginDep& b) {
        const int expression = compareSpans(a.original, b.original);
        return expression != 0 ? expression < 0 : compareSpans(a.validity, b.validity) < 0;
    });
}

/// @brief Parse a flat ground atom `(core[a1,...,an])` (or negated when permitted).
/// @details Accepts a single outer `(...)` (with optional leading `!` when @p allowNegative is true), one `[` closed by `]` at the penultimate byte, no nested brackets or parentheses, no ASCII whitespace, no empty argument tokens, and no `u_`-prefixed argument tokens.
/// @param expr          Input expression span to inspect.
/// @param allowNegative When true, accept a leading `!` before `(` and report it in @p outNegative.
/// @param outNegative   Receives whether a leading `!` was parsed.
/// @param outCore       Receives the core predicate/entity span inside the outer delimiter.
/// @param outArgCount   Receives the comma-separated argument count (zero for empty `[]`).
/// @return True when @p expr matches the flat ground atom syntax and outputs are filled.
/// @invariant Pure read; zero heap or arena allocation.
static GL_FORCEINLINE bool parseFlatGroundAtom(StrSpan expr, bool allowNegative,
    bool& outNegative, StrSpan& outCore, int32_t& outArgCount) {
    if (expr.len < 4) return false;
    const bool negative = allowNegative && expr.ptr[0] == '!';
    const int32_t openPos = negative ? 1 : 0;
    if (expr.len < openPos + 4 || expr.ptr[openPos] != '('
        || expr.ptr[expr.len - 2] != ']' || expr.ptr[expr.len - 1] != ')') {
        return false;
    }
    int32_t leftBracket = -1;
    for (int32_t scanIndex = openPos + 1; scanIndex < expr.len - 2; ++scanIndex) {
        const char currentChar = expr.ptr[scanIndex];
        if (currentChar == '[') {
            if (leftBracket >= 0) return false;
            leftBracket = scanIndex;
        } else if (currentChar == ']' || currentChar == '(' || currentChar == ')') {
            return false;
        }
    }
    if (leftBracket <= openPos + 1) return false;
    const int32_t argsStart = leftBracket + 1;
    const int32_t argsEnd = expr.len - 2;
    int32_t argumentCount = 0;
    if (argsStart < argsEnd) {
        argumentCount = 1;
        int32_t tokenStart = argsStart;
        for (int32_t scanIndex = argsStart; scanIndex < argsEnd; ++scanIndex) {
            const char currentChar = expr.ptr[scanIndex];
            if (currentChar == ',') {
                if (scanIndex == tokenStart) return false;
                ++argumentCount;
                tokenStart = scanIndex + 1;
            } else if (currentChar == ' ' || currentChar == '\t'
                || currentChar == '\r' || currentChar == '\n') {
                return false;
            } else if (currentChar == 'u' && scanIndex == tokenStart
                && scanIndex + 1 < argsEnd && expr.ptr[scanIndex + 1] == '_') {
                return false;
            }
        }
        if (tokenStart >= argsEnd) return false;
    }
    outNegative = negative;
    outCore = StrSpan(expr.ptr + openPos + 1, leftBracket - (openPos + 1));
    outArgCount = argumentCount;
    return true;
}

/// @brief Strip `u_` prefixes and substitute every materialized witness token in @p raw.
/// @details Removes leading `u_` prefixes onto @p strings, scans arguments via `getArgsSpans`, collects unique `(token, permanentName)` pairs for arguments whose witness slot has `permanentId != 0`, and returns `replaceKeysScratch`.
/// @param strings   String-tier scratch arena owning the returned text.
/// @param witnesses Witness store providing token lookup and permanent names.
/// @param raw       Source expression span to normalize and substitute.
/// @return Scratch-owned expression with materialized witness tokens replaced by permanent names.
/// @invariant Heap-free; caller owns the active `ScratchScope` on @p strings.
static GL_FORCEINLINE ScratchString substitutePermanentWitnesses(
    ScratchArena& strings, const WitnessMetaStore& witnesses, StrSpan raw) {
    const ScratchString clean = gl::DefinitionExpansion::removeUPrefixScratch(strings, raw);
    StrSpan arguments[ExecutionParameters::MAX_ARITY];
    const int32_t argumentCount = getArgsSpans(StrSpan(clean), arguments, ExecutionParameters::MAX_ARITY);
    StrReplacement replacements[ExecutionParameters::MAX_ARITY];
    int32_t replacementCount = 0;
    for (int32_t argumentIndex = 0; argumentIndex < argumentCount; ++argumentIndex) {
        const int32_t slotId = witnesses.lookup(arguments[argumentIndex]);
        if (slotId == 0 || witnesses.slot(slotId).permanentId == 0) continue;
        if (!replacementPairsContainKey(replacements, replacementCount, arguments[argumentIndex]))
            replacements[replacementCount++] = { arguments[argumentIndex], witnesses.permanent(slotId) };
    }
    return replaceKeysScratch(strings, StrSpan(clean), replacements, replacementCount);
}

/// @brief Map each 1-based witness slot id to its variable id in @p definitions.
/// @details Writes `0` at index `0`, then resolves `definitions.lookupVar(witnesses.token(id))` for `id` in `1..count`, asserting every slot is present in @p definitions.
/// @param witnesses       Witness store holding slot tokens.
/// @param definitions     Variable definition store containing every discovered witness token.
/// @param count           Number of witness slots (`>= 0`).
/// @param outVarIdOfSlot  Caller buffer of length at least `count + 1` (non-null, asserted).
/// @return Nothing.
/// @invariant Heap-free; asserts `outVarIdOfSlot != nullptr` and non-zero variable id for every slot.
static GL_FORCEINLINE void populateVarIdOfSlot(const WitnessMetaStore& witnesses,
    const NewVarStore& definitions, int32_t count, int32_t* outVarIdOfSlot) {
    assert(outVarIdOfSlot != nullptr && count >= 0);
    outVarIdOfSlot[0] = 0;
    for (int32_t slotId = 1; slotId <= count; ++slotId) {
        outVarIdOfSlot[slotId] = definitions.lookupVar(witnesses.token(slotId));
        assert(outVarIdOfSlot[slotId] != 0);
    }
}

/// @brief Return the nearest ancestor slot (including @p slotId) flagged in @p ownScopeSlots.
/// @details Walks `slotId -> parent -> ...` while non-zero and returns the first slot with `ownScopeSlots[s] != 0`, or `0` when @p ownScopeSlots is null or no slot on the path is flagged.
/// @param witnesses     Witness store supplying parent pointers.
/// @param ownScopeSlots Optional byte array indexed by slot id (nullable).
/// @param slotId        Starting witness slot id.
/// @return Flagged slot id, or `0` if none lies on the enclosing path.
/// @invariant Pure read; zero allocation.
static GL_FORCEINLINE int32_t ownScopeAncestorSlot(const WitnessMetaStore& witnesses,
    const uint8_t* ownScopeSlots, int32_t slotId) {
    if (ownScopeSlots == nullptr) return 0;
    for (int32_t currentSlot = slotId; currentSlot != 0; currentSlot = witnesses.slot(currentSlot).parent)
        if (ownScopeSlots[currentSlot] != 0) return currentSlot;
    return 0;
}

/// @brief Return whether @p instruction holds any `existence` or `counterexample` entity.
/// @details Linearly scans entity categories in @p instruction and returns true on the first `existence` or `counterexample` entry so witness-free expressions can take the single-pass fast path.
/// @param instruction Prepared working instruction graph.
/// @return True iff at least one entity requires witness discovery.
/// @invariant Pure read; zero allocation.
static GL_FORCEINLINE bool instructionHasExistenceEntity(const WorkInstruction& instruction) {
    for (int32_t entityIndex = 0; entityIndex < instruction.entityCount(); ++entityIndex) {
        const StrSpan category = instruction.category(entityIndex);
        if (equalSpans(category, StrSpan("existence", 9))
            || equalSpans(category, StrSpan("counterexample", 14))) {
            return true;
        }
    }
    return false;
}

/// @brief Return whether any argument token in @p text appears in @p nameSet.
/// @details Short-circuits to false when @p nameSet is null or empty; otherwise scans bracket argument tokens via `collectExprTokens` and reports membership in `*nameSet`.
/// @param text    Expression span to inspect.
/// @param nameSet Optional cold hash set of forbidden witness names (nullable).
/// @return True iff at least one argument token of @p text is stored in @p nameSet.
/// @invariant Pure read; zero allocation.
static GL_FORCEINLINE bool textNamesAnyTokenInSet(StrSpan text,
    const ColdHashSet<BytesKeyStore>* nameSet) {
    if (nameSet == nullptr || nameSet->empty()) return false;
    bool named = false;
    collectExprTokens(text, [&](const StrSpan& token) {
        if (!named && nameSet->lookup(token) != 0) named = true;
    });
    return named;
}

/// @brief Emit published disintegration statements, OR flags, and rules into @p out with filters.
/// @details Walks every key of @p publishedArena, invoking @p onAllKey unconditionally, skipping keys present in @p skipProducts or naming any token in @p namedValueNames, asserting no temporary witness marker leaks in any emitted statement or rule (nor any named-value token in any emitted rule), and invoking @p onEmittedStmt and @p onEmittedRule.
/// @tparam OnAllKey      Callable taking `StrSpan` invoked for every key prior to filtering.
/// @tparam OnEmittedStmt Callable taking `StrSpan` invoked for each emitted statement key.
/// @tparam OnEmittedRule Callable taking `StrSpan` invoked for each emitted implication rule.
/// @param publishedArena       Scratch publication store populated by `disintegrateExprCore2`.
/// @param targetValidity       Validity scope attached to emitted rows.
/// @param out                  Output disintegration product channels.
/// @param includeUnconditional Whether to forward `isUnconditionalOrdis` flags.
/// @param skipProducts         Optional set of statement texts already emitted at parent scope (nullable).
/// @param namedValueNames      Optional set of named-value permanent names kept in history only (nullable).
/// @param onAllKey             Callback run for every collected key.
/// @param onEmittedStmt        Callback run for every emitted statement.
/// @param onEmittedRule        Callback run for every emitted implication rule.
/// @return Nothing.
/// @invariant Zero heap; asserts no `__gl_temporary_witness_` substring survives in emitted products.
template <class OnAllKey, class OnEmittedStmt, class OnEmittedRule>
static GL_FORCEINLINE void emitDisintPublishedFiltered(
    CollectedArena& publishedArena, StrSpan targetValidity, DisintProducts& out,
    bool includeUnconditional, const ColdHashSet<BytesKeyStore>* skipProducts,
    const ColdHashSet<BytesKeyStore>* namedValueNames,
    OnAllKey&& onAllKey, OnEmittedStmt&& onEmittedStmt, OnEmittedRule&& onEmittedRule) {
    publishedArena.forEachKey([&](StrSpan statementText) {
        onAllKey(statementText);
        if (skipProducts != nullptr && skipProducts->lookup(statementText) != 0) return;
        if (textNamesAnyTokenInSet(statementText, namedValueNames)) return;
        assert(!containsSpan(statementText, StrSpan("__gl_temporary_witness_", 23)));
        out.statements.append(statementText, targetValidity);
        if (publishedArena.isOrSource(statementText)) out.orSources.append(statementText, targetValidity);
        if (includeUnconditional && publishedArena.isUnconditionalOrdis(statementText))
            out.unconditionalOrdis.append(statementText, targetValidity);
        onEmittedStmt(statementText);
        publishedArena.forImpls(statementText, [&](StrSpan implicationRule, StrSpan ruleValidity) {
            assert(!containsSpan(implicationRule, StrSpan("__gl_temporary_witness_", 23)));
            assert(!textNamesAnyTokenInSet(implicationRule, namedValueNames)
                && "disintegrateExpr2: a rule of a published statement that names no named value's witness names none");
            out.implications.append(implicationRule, ruleValidity, statementText);
            onEmittedRule(implicationRule);
        });
    });
}

/// @brief Collect an ancestor witness chain upward while @p shouldInclude holds, then visit top-down.
/// @details Pushes slot ids onto a `PagedVector<int32_t>` backed by @p arena from @p startSlot up through parent links until `0` or `!shouldInclude(cur)`, then invokes @p onSelect from the root-most collected slot down to @p startSlot so parents are marked or materialized before descendants.
/// @tparam ShouldInclude Predicate taking `int32_t` slot id and returning `bool`.
/// @tparam OnSelect      Callback taking `int32_t` slot id invoked in top-down order.
/// @param witnesses     Witness store supplying parent pointers.
/// @param arena         General-tier scratch arena holding the transient chain buffer.
/// @param startSlot     Starting descendant witness slot id.
/// @param shouldInclude Predicate controlling upward inclusion (may assert preconditions).
/// @param onSelect      Action executed top-down for every collected slot.
/// @return Nothing.
/// @invariant Heap-free; preserves exact parent-before-child ordering.
template <class ShouldInclude, class OnSelect>
static GL_FORCEINLINE void walkUnadmittedAncestorChain(
    const WitnessMetaStore& witnesses, ScratchArena& arena, int32_t startSlot,
    ShouldInclude&& shouldInclude, OnSelect&& onSelect) {
    DirtyState chainDirty = DirtyState::Clean;
    PagedVector<int32_t> ancestorChain(&arena, &chainDirty);
    for (int32_t currentSlot = startSlot; currentSlot != 0 && shouldInclude(currentSlot);
         currentSlot = witnesses.slot(currentSlot).parent) {
        ancestorChain.push_back(currentSlot);
    }
    for (int32_t chainIndex = ancestorChain.size() - 1; chainIndex >= 0; --chainIndex) {
        onSelect(ancestorChain[chainIndex]);
    }
}

/// @brief Shared explicit-stack depth-first walk for contraposition auxiliary compacts.
/// @details Unifies `collectContrapositionProducts` (`leanKeys == false`, non-null @p memoryBlock) and `collectContrapositionKeys` (`leanKeys == true`, null @p memoryBlock) using a trivially destructible `StrSpan`-based frame arena-rewound on pop. In lean mode, emits only child and ensure records with positional `pairN = min(formalN, actualN)` matching and stops when `prepared != addMissingUScratch(compact)`. In full mode, records full compilation, grouping, contraposition, supporting-helper, OR-introduction, and expansion origins and full-bind implication rules.
/// @param instance          Fixed-argument source-family instance.
/// @param ownerKey          Current collected statement key.
/// @param memoryBlock       Target logic block in full mode, or null in lean mode (asserted to match @p leanKeys).
/// @param collected         Scratch products of this disintegration traversal.
/// @param validityName      Exact source scope (unused in lean mode).
/// @param trackHistoryLocal Whether publication history is enabled (false in lean mode).
/// @param leanKeys          True for lean discover-pass key collection; false for full publication.
/// @return Nothing.
/// @invariant Heap-free; zero recursion; nesting depth at most 64 (asserted); `ContraFrame` is trivially destructible with no upfront array zero-initialization.
/// @see collectContrapositionProducts, collectContrapositionKeys, emitOrIntroductionRules.
void collectContrapositionWalk(StrSpan instance, StrSpan ownerKey, Memory* memoryBlock,
    CollectedArena& collected, StrSpan validityName, bool trackHistoryLocal, bool leanKeys) const;

/// @brief Emit OR-introduction implication rules and optional expansion origins for @p premises.
/// @details Calls `forEachOrIntroductionRule` for each premise in `[0, premiseCount)`, inserts every emitted rule into @p collected under @p ownerKey, and when history tracking is enabled records `OriginTag::expansion` referencing @p historyDepExpr (stripping `u_` lazily at most once when @p historyDepAlreadyClean is false).
/// @param memoryBlock            Owning logic block.
/// @param collected              Target collection receiving implication rules.
/// @param ownerKey               Collected statement key owning the rules.
/// @param premises               Premise spans scanned for disjunction shapes.
/// @param premiseCount           Number of entries in @p premises.
/// @param validityName           Validity scope attached to emitted rules and origins.
/// @param historyDepExpr         Antecedent expression for origin recording (raw or clean per @p historyDepAlreadyClean).
/// @param historyDepAlreadyClean True when @p historyDepExpr already has `u_` stripped.
/// @param trackHistoryLocal      Caller-local history gate.
/// @param arena                  String-tier scratch arena for lazy stripping and intro cleanup.
/// @return Nothing.
/// @invariant Heap-free; leaves `historyDepExpr` untouched when `historyDepAlreadyClean` is true.
/// @see collectContrapositionWalk, disintegrateExprCoreView.
void emitOrIntroductionRules(Memory& memoryBlock, CollectedArena& collected,
    StrSpan ownerKey, const StrSpan* premises, int32_t premiseCount, StrSpan validityName,
    StrSpan historyDepExpr, bool historyDepAlreadyClean, bool trackHistoryLocal,
    ScratchArena& arena) const;

/// @brief Record an `OriginTag::expansion` origin from a raw source expression to @p derivedExpr.
/// @details No-ops when global or local history tracking is off; otherwise strips `u_` from @p rawSourceExpr onto @p arena and forwards to `emitDisintOrigin` with `recordCapture = false` and `toMailOut = true`.
/// @param memoryBlock       Owning logic block.
/// @param rawSourceExpr     Source expression prior to `u_` stripping.
/// @param derivedExpr       Clean derived expression receiving the expansion origin.
/// @param validityName      Validity scope name.
/// @param trackHistoryLocal Caller-local history gate.
/// @param arena             String-tier scratch arena for the stripped dependency span.
/// @return Nothing.
/// @invariant Heap-free; no-ops cleanly without bumping @p arena when history is disabled.
/// @see emitDisintOrigin, disintegrateExprCoreView.
void emitDisintExpansionOrigin(Memory& memoryBlock, StrSpan rawSourceExpr, StrSpan derivedExpr,
    StrSpan validityName, bool trackHistoryLocal, ScratchArena& arena) const;

/// @brief Check symmetric-OR equivalence suppression and record @p cleanOr when novel.
/// @details When @p allowOrProbe holds and @p orEntity represents a symmetric OR compact (`isOrCompactSpan(cleanOr)` and `symmetricDigitSlots[0] != 0`), encodes @p cleanOr and @p validityName, queries `caseLedger.canonicalOrIdAtScope` and `caseLedger.orEquiRepresentativeRecorded`, and returns true to suppress if already recorded; otherwise records @p cleanOr via `caseLedger.recordProcessedOr` and returns false.
/// @param memoryBlock  Owning logic block.
/// @param cleanOr      Clean (non-`u_`) OR expression span.
/// @param orEntity     Compiled entity for @p cleanOr (may be null).
/// @param validityName Validity scope name.
/// @param allowOrProbe Whether symmetric-OR probing is enabled.
/// @return True iff @p cleanOr is suppressed as an already-recorded symmetric representative.
/// @invariant Zero heap; zero recursion.
/// @see disintegrateExprCoreView, tryFastPathNonOpeningOr.
bool checkAndRecordSymmetricOr(Memory& memoryBlock, StrSpan cleanOr,
    const StaticLogicalEntity* orEntity, StrSpan validityName, bool allowOrProbe);

/// @brief Initialize scope canonical classes and try inert (Fast Path A) and non-opening OR (Fast Path C) exits.
/// @details Encodes @p validityName to initialize its canonical scope, returns true after appending @p expr for inert ground atoms or negated compounds (`isInertForDisintegration`), and otherwise tries `tryFastPathNonOpeningOr`.
/// @param expr                   Source expression span.
/// @param memoryBlock            Owning logic block.
/// @param forceDeep              Whether forced-deep mode is active.
/// @param validityName           Validity scope name.
/// @param out                    Output disintegration channels.
/// @param allowOrDisintegration  Whether OR branch opening is allowed.
/// @param allowOrProbe           Whether OR equivalence probing is enabled.
/// @param replayKinds            Replay construction bitmask.
/// @param replayIntegrationDepth Replay integration depth (`-1` when inactive).
/// @param integrationPremise     Whether @p expr is an integration premise.
/// @param conjecturePremise      Whether @p expr is a conjecture premise.
/// @return True if and only if handled via Fast Path A or Fast Path C.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay` so forced-deep paths stay cycle-free.
/// @see disintegrateExpr2NoDrain.
GL_FORCEINLINE bool tryFastPathDisint(StrSpan expr, Memory& memoryBlock, bool forceDeep, StrSpan validityName,
    DisintProducts& out, bool allowOrDisintegration, bool allowOrProbe,
    int32_t replayKinds, int32_t replayIntegrationDepth,
    bool integrationPremise, bool conjecturePremise) {
    canonicalizer.initializeCanonicalScope(memoryBlock, memoryBlock.nameMap.encode(validityName));
    if ((replayIntegrationDepth < 0 || (replayKinds & 2) == 0)
        && isInertForDisintegration(expr, integrationPremise)) {
        out.statements.append(expr, validityName);
        return true;
    }
    return tryFastPathNonOpeningOr(expr, memoryBlock, forceDeep, validityName, out,
        allowOrDisintegration, allowOrProbe, replayKinds, replayIntegrationDepth,
        integrationPremise, conjecturePremise);
}

/// @brief Run the single-pass publication step for witness-free or zero-witness expressions.
/// @details Executes `disintegrateExprCore2` into a fresh `CollectedArena` on @p arena, asserts `memoryBlock.startInt == savedStartInt` and zero witness slots (`defs.varCount() == 0` when @p meta is null, else `meta->nextSlot == 1`), emits published products via `emitDisintPublishedToOut`, and returns true.
/// @param prefixed              `u_`-prefixed source expression.
/// @param instruction           Prepared working instruction.
/// @param memoryBlock           Owning logic block.
/// @param iteration             Firing generation.
/// @param savedStartInt         Block `startInt` captured at entry.
/// @param validityName          Target validity scope name.
/// @param out                   Output disintegration product channels.
/// @param trackHistoryLocal     Whether publication emits history.
/// @param allowOrDisintegration Whether OR branches may open.
/// @param orSeedLevels          Optional source level run.
/// @param orSeedLevelCount      Length of @p orSeedLevels.
/// @param allowOrProbe          Whether OR equivalence probing is enabled.
/// @param defs                  Definition store for the publication pass.
/// @param meta                  Optional witness metadata store (nullable).
/// @param integrationPremise    Integration premise flag.
/// @param conjecturePremise     Conjecture premise flag.
/// @param recursionHead         Recursion head flag.
/// @param arena                 General-tier scratch arena for `CollectedArena`.
/// @return Always true.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay`.
/// @see disintegrateExpr2NoDrain.
bool publishWitnessFreeDisint(StrSpan prefixed, WorkInstruction& instruction, Memory& memoryBlock,
    int iteration, int savedStartInt, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
    NewVarStore& defs, WitnessMetaStore* meta,
    bool integrationPremise, bool conjecturePremise, bool recursionHead, ScratchArena& arena);

/// @brief Execute the `DISINT_DISCOVER` pass (template dispatch or `disintegrateExprCore2` walk).
/// @details Dispatches to `discoverThroughTemplates` when discovery templates are active, otherwise walks `disintegrateExprCore2`. Asserts `memoryBlock.startInt == savedStartInt` and `witnesses.count() == definitions.varCount()` on exit.
/// @param expr             Original source expression span.
/// @param prefixed         `u_`-prefixed source expression span.
/// @param instruction      Prepared working instruction.
/// @param memoryBlock      Owning logic block.
/// @param iteration        Firing generation.
/// @param savedStartInt    Block `startInt` captured at entry.
/// @param validityName     Target validity scope name.
/// @param integrationDepth Assigned integration depth (`0` for forced-deep).
/// @param forceDeep        Whether forced-deep mode is active.
/// @param piBeforePrepare  Block `startIntPi` before `prepareIntegrationCore`.
/// @param discovered       Output discovery collection.
/// @param definitions      Output discovery variable definitions.
/// @param witnesses        Output discovery witness metadata store.
/// @param arena            Unused general-tier scratch arena parameter.
/// @return Nothing.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay`.
/// @see disintegrateExpr2NoDrain, discoverThroughTemplates.
void runDisintDiscoverPass(StrSpan expr, StrSpan prefixed, WorkInstruction& instruction,
    Memory& memoryBlock, int iteration, int savedStartInt, StrSpan validityName,
    int32_t integrationDepth, bool forceDeep, int piBeforePrepare,
    CollectedArena& discovered, NewVarStore& definitions, WitnessMetaStore& witnesses,
    ScratchArena& arena);

/// @brief Record `witnessOriginScope` for published witnesses not routed to an own subscope.
/// @details Asserts that non-`main` @p validityName is already interned (`scopeId != 0`), encodes @p validityName if needed, and invokes `recordWitnessOriginScope` for each materialized slot in `1..count` whose enclosing path carries no flag in @p ownScopeSlots.
/// @param memoryBlock   Owning logic block.
/// @param validityName  Publication validity scope name.
/// @param scopeId       Pre-looked-up `NameId` for @p validityName (may be `0` only for `"main"`).
/// @param witnesses     Witness metadata store containing published permanent names.
/// @param count         Number of discovered witness slots.
/// @param ownScopeSlots Optional byte array flagging slots published in trial or induction subscopes (nullable).
/// @return Nothing.
/// @invariant Never calls `AdmissionMemory::isAdmitted*` or `RejectedSourceReplay`.
/// @see recordWitnessOriginScope, disintegrateExpr2NoDrain.
void recordPublishedWitnessOriginScopes(Memory& memoryBlock, StrSpan validityName,
    NameId scopeId, const WitnessMetaStore& witnesses, int32_t count,
    const uint8_t* ownScopeSlots) const;

/// @brief Return the active per-expression origin history cap.
/// @details Uses `compressor_max_origins_per_expr` when `parameters.compressor_mode` is set, and `max_origin_per_expr` otherwise.
/// @return Maximum retained origin rows per `(expression, validity)` key.
int maxOriginsCap() const {
    return parameters.compressor_mode ? parameters.compressor_max_origins_per_expr
                                      : parameters.max_origin_per_expr;
}

/// @brief Record a disintegration-produced origin row into block history, arrival capture, and mailOut.
/// @details No-ops when global `parameters.trackHistory` or caller `trackHistoryLocal` is false (suppressing orphan origins on speculative passes). When `recordCapture && mb.theoremStoreBlock` and an arrival capture is active, forwards to `StoreArrivalCapture::recordDisintOrigin` with @p toMailOut. Always records into `mb.exprOriginMap` capped by `maxOriginsCap()`, and mirrors into `mb.mailOut` when @p toMailOut is true (I-26 / D-274).
/// @param mb Target logic block receiving origin history and optional `mailOut`.
/// @param expression Canonical expression span naming the target fact.
/// @param validityName Validity scope name for the target fact.
/// @param tag Origin derivation tag.
/// @param dependencies Antecedent dependency array (may be null when @p dependencyCount is 0).
/// @param dependencyCount Number of entries in @p dependencies.
/// @param trackHistoryLocal Caller-local history gate; false suppresses recording.
/// @param recordCapture Whether to notify an active `StoreArrivalCapture` when @p mb is the theorem-store block.
/// @param toMailOut Whether to mirror the origin row to `mb.mailOut` and flag arrival capture `toMailOut`.
/// @return Nothing.
void emitDisintOrigin(Memory& mb, StrSpan expression, StrSpan validityName,
    OriginTag tag, const OriginDep* dependencies, int32_t dependencyCount,
    bool trackHistoryLocal, bool recordCapture = false, bool toMailOut = true) const;

/// @brief Publish prepared auxiliary compacts through ordinary disintegration.
/// @details Only template substitution and checked provenance occur here. Each
/// contrapositive is a registered compact whose normal expansion installs its
/// own rule. Each guarded supporting helper is recorded as a `helper
/// formulation` without dependency: it holds by the definition of the
/// conjunction it refutes (D-648). Collected
/// traversal markers break reciprocal activation cycles.
/// @param instance Fixed-argument source-family instance.
/// @param ownerKey Current collected statement key.
/// @param memoryBlock Resident target logic block.
/// @param collected Scratch products of this disintegration traversal.
/// @param validityName Exact source scope.
/// @param trackHistoryLocal Whether publication history is enabled.
/// @param iteration Source disintegration generation.
/// @return Void.
/// @invariant No registry mint, grouping or contraposition construction occurs here.
void collectContrapositionProducts(StrSpan instance, StrSpan ownerKey,
            Memory& memoryBlock, CollectedArena& collected, StrSpan validityName,
            bool trackHistoryLocal, int iteration = 0);

/// @brief Record the keys and children the contraposition compacts of one
///        owner leave in a discover pass, without their rules and history.
///
/// @details
/// The lean twin of `collectContrapositionProducts` for the discover pass of
/// `disintegrateExpr2` (temporary witnesses, history off), where only the
/// keys in first-seen order, the child records and the ensure records of the
/// collection are read. For every compact the full routine publishes, in the
/// same order and behind the same `started` checks (`CollectedArena::isEnsured`),
/// it appends the child record owner to carrier and the ensure record of the
/// compact's key `removeU(addMissingU(compact))` that the compact's own walk
/// writes, and continues into the compact entity's own compacts exactly when
/// that walk would find the compact's prepared entity (its prepared signature
/// equals `addMissingU(compact)`). The owners nest depth first on explicit
/// frames, in the order a recursive walk visits them (D-1011). It leaves out
/// the history texts, the compact's working instruction and preparation, the
/// rule text and the OR introduction rules: implication records that nothing
/// reads in a discover pass. Every compact is a positive implication compact
/// (asserted).
///
/// @param instance  Fixed-argument instance of the owner entity.
/// @param ownerKey  The owner's collected statement key.
/// @param collected The discover pass's collection.
/// @return Void.
/// @invariant Writes no block state and mints into no interner; heap-free;
///            the nesting depth is at most `kMaxContraDepth` (asserted).
/// @see collectContrapositionProducts, disintegrateExprCoreView.
void collectContrapositionKeys(StrSpan instance, StrSpan ownerKey, CollectedArena& collected) const;

/// @brief Compare two working instructions field by field for structural equality.
///
/// @details
/// Compares the entity count, marked goal, goal, path variables, forbidden
/// variable/level/premise-level sets, and every entity's category, signature,
/// defining set, arity, element count, and element spans in order. Used by
/// `buildDiscoveryTemplate` to check whether a generic discover pass left the
/// root instruction unchanged.
///
/// @param left  First working instruction.
/// @param right Second working instruction.
/// @return True if and only if every compared field is equal.
/// @invariant Pure read; allocates nothing.
/// @see buildDiscoveryTemplate, copyInstruction.
static bool instructionsEqual(const WorkInstruction& left, const WorkInstruction& right);

/// @brief Copy a working instruction into an empty one.
///
/// @details
/// Appends every entity of @p source with its category, signature, defining
/// set, arity and elements in order, then sets the marked goal, the goal, the
/// path list and the forbidden sets, so that the copy reads field for field
/// like the source. `buildDiscoveryTemplate` snapshots the prepared root
/// instruction before running its generic discover pass.
///
/// @param source The instruction to copy.
/// @param target An empty instruction (asserted) on a live scratch arena.
/// @return Void.
/// @invariant Heap-free; @p source is unchanged.
/// @see instructionsEqual, disintegrateExpr2.
static void copyInstruction(const WorkInstruction& source, WorkInstruction& target);

/// @brief The shape key of a positive flat instance, for the discover
///        templates.
///
/// @details
/// An instance `(core[a1,...,an])` qualifies when its core and every argument
/// are plain tokens (no bracket, parenthesis, comma or `!`) and no argument
/// begins with `u_`, `pi_lev_` or `__gl_` (the spellings the discover pass
/// itself writes). Its key is the core, the index of each position's argument
/// among the distinct arguments in order of first occurrence (the pattern of
/// equal arguments), the integration depth, the forced flag and the block's
/// level class (`0` for level `0`, `1` for every level `>= 1`, because
/// disintegration packages hold `u_pi_lev_0_<n>` placeholders while all
/// `level >= 1` passes differ only in the `<level>` prefix patched by
/// `kPiName`): every input of the discover pass but the arguments' spelling,
/// the block's level within `>= 1`, the `pi_lev_` counter and the firing
/// generation, which a template patches.
/// Any other expression has no key (the answer false is the predicate's).
///
/// @param expr             The instance.
/// @param integrationDepth Its assigned integration depth.
/// @param forceDeep        Whether it is force-disintegrated.
/// @param level            The block's level (non-negative, asserted).
/// @param key              Caller buffer receiving the key bytes.
/// @param cap              Capacity of @p key (asserted).
/// @param keyLength        Receives the key's length.
/// @param arguments        Caller array (`MAX_ARITY`) receiving the distinct
///                         arguments, spans into @p expr.
/// @param argumentCount    Receives their number.
/// @param argumentOf       Caller array (`MAX_ARITY`) receiving, per position,
///                         the index of its argument among the distinct ones.
/// @param positionCount    Receives the number of positions.
/// @return True when the instance qualifies and the outputs are filled.
/// @invariant Pure; allocates nothing.
/// @see discoverThroughTemplates, DiscoveryTemplateMemo.
static bool discoveryTemplateKey(StrSpan expr, int32_t integrationDepth, bool forceDeep, int level,
            char* key, int32_t cap, int32_t& keyLength, StrSpan* arguments, int32_t& argumentCount,
            int32_t* argumentOf, int32_t& positionCount);

/// @brief Compile one generic text of a template into steps and record its
///        literal tokens.
///
/// @details
/// Splits @p text into tokens at brackets, parentheses, commas and `!`. A
/// token `__gl_template_argument_<j>` (optionally after `u_`) becomes the step
/// writing distinct argument `j`. A token that is exactly
/// `pi_lev_<level>_<n>`, with @p level the block's level, both numbers
/// decimal without a leading zero and `n` in `[piBase, piBase + piCount)`,
/// names one of the names the root preparation and the pass minted from the
/// block's counter: it flushes the literal through `"pi_lev_"` and emits a
/// `kPiName` step that writes `<instLevel>_<n - piBase + piBaseInst>`. Every
/// other byte is copied. Every other token is a literal of the template,
/// `u_pi_lev_0_<n>` at `level >= 1` included: it and, for a token beginning
/// with `u_`, its rest are recorded in `literals` under @p templateIndex, so
/// that no instance whose argument equals one of them uses the template. The
/// text is unusable when it holds a placeholder with an index at or above
/// @p argumentCount or a malformed placeholder, a name `pi_lev_<level>_<n>` of
/// the block's level outside the range or after `u_`, or (when `level >= 1`) a
/// canonical `pi_lev_<otherLevel>_<n>` with `otherLevel >= 1 && otherLevel !=
/// level` (which could collide when the shared `level >= 1` template is
/// instantiated at `otherLevel`).
///
/// @param memo          The memo receiving the steps and literals.
/// @param text          The generic text (a key of `memo.texts`).
/// @param templateIndex The index the template will have.
/// @param argumentCount The template's number of distinct arguments.
/// @param level         The block's level, the level of the names the pass mints.
/// @param piBase        The counter the generic pass's root preparation started from.
/// @param piCount       The names the generic preparation and pass minted.
/// @return True when the text is usable.
/// @invariant Heap-free; appends to the memo's columns only.
/// @see buildDiscoveryTemplate, instantiateDiscoveryTemplate.
static bool compileDiscoveryTemplateText(DiscoveryTemplateMemo& memo, StrSpan text, int32_t templateIndex,
            int32_t argumentCount, int level, int32_t piBase, int32_t piCount);

/// @brief Whether an instance's arguments may use a template.
///
/// @details
/// True when the template is usable and no argument equals one of its
/// literal tokens; then substituting the arguments for the placeholders maps
/// distinct generic texts to distinct texts and the template's result is the
/// walk's (`discoverThroughTemplates`).
///
/// @param memo          The memo.
/// @param templateIndex The template's index.
/// @param arguments     The instance's distinct arguments.
/// @param argumentCount Their number (the template's, asserted).
/// @return True when the template stands for the instance's walk.
/// @invariant Pure read.
/// @see compileDiscoveryTemplateText.
static bool discoveryTemplateFits(const DiscoveryTemplateMemo& memo, int32_t templateIndex,
            const StrSpan* arguments, int32_t argumentCount);

/// @brief Probe the bound discovery template batch store and slot memo for a usable, fitting template.
///
/// @details Checks whether discovery templates are active, computes the expression's shape key
/// via `discoveryTemplateKey`, and searches `mb.discoveryTemplateBatch` then
/// `mb.discoveryTemplates` for a usable entry whose literal tokens do
/// not collide with the instance's arguments (`discoveryTemplateFits`).
///
/// @param expr             Concrete expression to disintegrate.
/// @param integrationDepth Assigned integration depth for the expression.
/// @param forceDeep        Whether forced-deep disintegration is active.
/// @param mb               Owning block with optional bound discovery template stores.
/// @param outIndex         Receives the matched template index in the returned memo.
/// @param outArguments     Caller buffer (`MAX_ARITY`) receiving distinct argument spans into @p expr.
/// @param outArgCount      Receives the distinct argument count.
/// @return Pointer to the memo holding the usable template, or `nullptr` on any miss.
/// @invariant Pure read; allocates and mints nothing.
/// @see discoveryTemplateKey, discoveryTemplateFits, instantiateDiscoveryTemplate.
const DiscoveryTemplateMemo* lookupUsableDiscoveryTemplate(StrSpan expr, int32_t integrationDepth,
            bool forceDeep, const Memory& mb, int32_t& outIndex,
            StrSpan* outArguments, int32_t& outArgCount) const;

/// @brief Compare two witness-slot admission ordering keys identically to `"int_<tier>_lev_<L>_<num>"` vs `"it_<tier>_lev_<L>_<num>"` without `snprintf`.
///
/// @details Preserves the exact byte-lexicographical order of the former
/// `snprintf`-formatted witness names: non-Algebra (`"int_"`) strictly precedes
/// Algebra (`"it_"`), then unsigned decimal spellings of @p tierA vs @p tierB
/// are compared lexicographically, and ties break on unsigned decimal spellings
/// of @p numA vs @p numB (since `"_lev_<level>_"` is identical across both slots).
///
/// @param kindA Witness kind of slot A.
/// @param tierA Generation (for Algebra) or integration depth (otherwise) of slot A (nonnegative, asserted).
/// @param numA  Permanent-counter index (`savedStartInt + slotIndex`) of slot A (nonnegative, asserted).
/// @param kindB Witness kind of slot B.
/// @param tierB Generation (for Algebra) or integration depth (otherwise) of slot B (nonnegative, asserted).
/// @param numB  Permanent-counter index (`savedStartInt + slotIndex`) of slot B (nonnegative, asserted).
/// @return True iff slot A's formatted name is strictly lexicographically less than slot B's.
/// @invariant Pure; allocates nothing and never invokes `snprintf`.
/// @see disintegrateExpr2NoDrain.
static bool admissionWitnessNameLess(TemporaryWitnessKind kindA, int32_t tierA, int32_t numA,
            TemporaryWitnessKind kindB, int32_t tierB, int32_t numB);

/// @brief Fill a discover pass's collection, definitions and witness slots
///        from a template.
///
/// @details
/// Instantiates every text of the template once (arguments for placeholders,
/// `<level>_<piBase + offset>` for each `pi_lev_` step) into one buffer on the
/// string scratch, then replays the records through the collection door of
/// their kind, appends the witness slots in order with @p generation and
/// closes each at its recorded subtree end, and adds the definition elements
/// in order. The stores' interners mint in the walk's order, so they read
/// like the walk's.
///
/// @param memo          The memo.
/// @param templateIndex The template's index (usable).
/// @param arguments     The instance's distinct arguments.
/// @param level         The instantiating block's level (non-negative, asserted).
/// @param piBase        The block's `pi_lev_` counter before the instance's root preparation.
/// @param generation    The instance's firing generation (0 for -1).
/// @param collected     An empty collection receiving the records.
/// @param definitions   An empty definition store.
/// @param witnesses     An empty witness store of the instance's depth and forced flag.
/// @return Void.
/// @invariant Heap-free; writes no block state.
/// @see discoverThroughTemplates, buildDiscoveryTemplate.
static void instantiateDiscoveryTemplate(const DiscoveryTemplateMemo& memo, int32_t templateIndex,
            const StrSpan* arguments, int level, int32_t piBase, int32_t generation, CollectedArena& collected,
            NewVarStore& definitions, WitnessMetaStore& witnesses);

/// @brief Build the template of a shape from a discover pass over its
///        generic instance.
///
/// @details
/// The generic instance writes every distinct argument as
/// `__gl_template_argument_<j>`. Its root preparation and lean discover pass
/// run with the block's `pi_lev_` counter set to @p piBase plus
/// `kDiscoveryTemplateCounterShift` (restored after): the names they mint are
/// the instance's own names at a counter with another number of digits.
/// The template keeps the pass's records, slots and definitions with
/// template-local texts and the names the preparation and the pass minted.
/// It is unusable when the pass changed the root
/// instruction, wrote a record other than a child, an ensured key or a
/// deferred OR, marked an OR source, left the witness store's traversal state
/// changed, or left an unusable text. The preparation and the pass write no
/// block state but the counter (asserted).
///
/// @param memo          The worker's slot memo (the batch store lacks the key).
/// @param key           The shape key.
/// @param core          The instance's core.
/// @param argumentOf    Per position, the index of its distinct argument.
/// @param positionCount The number of positions.
/// @param argumentCount The number of distinct arguments.
/// @param mb            The block (its counter is read and restored).
/// @param iteration     The firing generation passed to the walk.
/// @param validityName  The scope of the disintegration.
/// @param integrationDepth The assigned integration depth.
/// @param forceDeep     Whether the instance is force-disintegrated.
/// @param piBase        The block's counter before the instance's root preparation.
/// @return The new template's index.
/// @invariant Leaves `mb.startIntPi` as it found it; writes no other block state.
/// @see discoverThroughTemplates.
int32_t buildDiscoveryTemplate(DiscoveryTemplateMemo& memo, StrSpan key, StrSpan core,
            const int32_t* argumentOf, int32_t positionCount, int32_t argumentCount, Memory& mb,
            int iteration, StrSpan validityName, int32_t integrationDepth, bool forceDeep, int piBase);

/// @brief The discover pass of `disintegrateExpr2` through the bound
///        discover templates.
///
/// @details
/// The block has the batch store and the worker's slot memo bound
/// (`ScopedDiscoveryTemplates`, D-1110). An
/// instance without a shape key (`discoveryTemplateKey`) runs the walk. The
/// batch store is asked first: an
/// instance runs the walk when the template is unusable or does not fit its
/// arguments (`discoveryTemplateFits`) and takes it otherwise. On a miss the
/// slot memo serves: the first instance of a shape builds its template there
/// (`buildDiscoveryTemplate`); an
/// instance whose template is unusable or does not fit runs the walk. An instance
/// that takes a usable template, from the batch store or the slot memo, gets
/// its collection, definitions and witness slots from it
/// (`instantiateDiscoveryTemplate`) and advances the block's `pi_lev_` counter
/// by the names the pass mints. Every walk run here writes no block state but the
/// `pi_lev_` counter (asserted).
///
/// @param expr             The instance.
/// @param prefixed         The instance with `u_` arguments.
/// @param instruction      Its root instruction.
/// @param mb               The block with the batch store and a slot memo bound.
/// @param iteration        The firing generation.
/// @param validityName     The scope of the disintegration.
/// @param integrationDepth The assigned integration depth.
/// @param forceDeep        Whether the instance is force-disintegrated.
/// @param piBase           The block's counter before the instance's root preparation.
/// @param collected        The pass's empty collection.
/// @param definitions      The pass's empty definition store.
/// @param witnesses        The pass's empty witness store.
/// @return Void.
/// @invariant The result and the block's counter are the walk's. The batch
///            store is only read.
/// @see disintegrateExpr2, DiscoveryTemplateStore::adopt.
void discoverThroughTemplates(StrSpan expr, StrSpan prefixed, WorkInstruction& instruction, Memory& mb,
            int iteration, StrSpan validityName, int32_t integrationDepth, bool forceDeep, int piBase,
            CollectedArena& collected, NewVarStore& definitions, WitnessMetaStore& witnesses);

public:
// In GL_Quick_VS/GL_Quick/src/analyze_expressions.cpp

/// @brief Flatten one compiled OR entity into its ordered atomic leaves in the
///        current working instruction.
///
/// @details
/// The instantiated `WorkInstruction` already contains the outer OR and every
/// recursively prepared child entity. This function walks that read-only graph
/// without re-parsing or re-substituting strings: a child whose exact signature
/// resolves to another `or` entity is expanded immediately in the same call;
/// any non-OR child is appended as one leaf. Element order is preserved across
/// both left- and right-nested shapes. Duplicate entity records must be
/// structurally identical, traversal-path cycles assert, and capacity overflow
/// asserts before a write. The explicit traversal stack is stack-only and the
/// function mints and allocates nothing.
///
/// @param instructions The instantiated, read-only instruction graph.
/// @param rootEntity The entity index of the outer OR.
/// @param out Caller array receiving ordered leaf spans.
/// @param cap Capacity of @p out.
/// @return Number of leaves written; always at least two.
/// @invariant Every returned span aliases `instructions`; the outer entity and
///            every nested entity are category `or` with at least
///            two elements.
/// @see DisintegrationProcessor::disintegrateExprCore2.
int32_t flattenOrLeaves(
            const WorkInstruction& instructions,
            int32_t rootEntity,
            StrSpan* out,
            int32_t cap) const;

private:

/// @brief Expand an expression through a root working instruction by wrapping it in a substitution view.
/// @details Creates a `DisintInstructionView` over @p instructions and forwards every parameter directly to `disintegrateExprCoreView`.
/// @param expr Expression at the traversal root.
/// @param instructions Mutable root working instruction.
/// @param memoryBlock Owning logic block.
/// @param iteration Firing generation.
/// @param collected Expansion products and history carriers.
/// @param newVarMap Temporary witnesses and their defining elements.
/// @param validityName Current validity scope.
/// @param trackHistoryLocal Whether history may be emitted.
/// @param allowOrDisintegration Existing unconditional OR signal.
/// @param orSeedLevels Caller-owned source levels.
/// @param orSeedLevelCount Number of source levels.
/// @param allowOrProbe Whether demand-based OR processing is enabled.
/// @param parentWitness Enclosing witness token, or the root empty token.
/// @param witnessMeta Current discovery or publication metadata.
/// @param integrationPremise Whether the expression is the deposited premise of an integrated implication.
/// @param conjecturePremise Whether the expression comes from a conjecture non-anchor premise seeded into its block.
/// @param recursionHead Whether the expression is, or is reached from, a fired induction hypothesis (D-356).
/// @return Void.
/// @see disintegrateExprCoreView.
void disintegrateExprCore2(StrSpan expr,
            WorkInstruction& instructions,
            Memory& memoryBlock,
            int iteration,
            CollectedArena& collected,
            NewVarStore& newVarMap,
            StrSpan validityName,
            bool trackHistoryLocal = true,
            bool allowOrDisintegration = false,
            const int* orSeedLevels = nullptr,
            int32_t orSeedLevelCount = 0,
            bool allowOrProbe = false,
            StrSpan parentWitness = StrSpan(),
            WitnessMetaStore* witnessMeta = nullptr,
            bool integrationPremise = false,
            bool conjecturePremise = false,
            bool recursionHead = false) {
    DisintInstructionView view(instructions);
    disintegrateExprCoreView(expr, view, memoryBlock, iteration, collected, newVarMap,
        validityName, trackHistoryLocal, allowOrDisintegration, orSeedLevels, orSeedLevelCount,
        allowOrProbe, parentWitness, witnessMeta, integrationPremise, conjecturePremise,
        recursionHead);
}

private:
/// @brief Expand one expression through an instruction substitution view iteratively.
/// @details The traversal, witness order, history and OR decisions are unchanged.
/// Witness unfolding creates a read-only substitution view; instruction extension
/// and concrete OR consumers materialize only their current view.
/// @param expr Expression at this traversal node.
/// @param instructions Current instruction view.
/// @param memoryBlock Owning logic block.
/// @param iteration Firing generation.
/// @param collected Expansion products and history carriers.
/// @param newVarMap Temporary witnesses and their defining elements.
/// @param validityName Current validity scope.
/// @param trackHistoryLocal Whether history may be emitted.
/// @param allowOrDisintegration Existing unconditional OR signal.
/// @param orSeedLevels Caller-owned source levels.
/// @param orSeedLevelCount Number of source levels.
/// @param allowOrProbe Whether demand-based OR processing is enabled.
/// @param parentWitness Enclosing witness token, or the root empty token.
/// @param witnessMeta Current discovery or publication metadata.
/// @param integrationPremise The expression is the deposited premise of an
///        implication being integrated; child frames keep the default false,
///        so only the root reacts (D-460).
/// @param conjecturePremise The expression is, or is reached by existence
///        unfolding from, a conjecture's non-anchor premise seeded into its
///        block; an OR reached this way opens with the rule-product permission
///        where the block has proof work (D-495) and is marked for the flag-6
///        unconditional-ordis mail (D-528).
///        Existence unfolding keeps it; conjunction and implication unfolding
///        drop it.
/// @param recursionHead The expression is, or is reached by existence or
///        one-element-alias unfolding from, a fired induction hypothesis
///        (D-356), so an OR reached this way opens unconditionally where the
///        block has proof work and records its cohort in
///        `LbMemory::forcedOrCohorts` (D-527), without marking
///        `unconditionalOrdis` for flag-6 child mail; existence and
///        one-element-alias unfolding keep it, while conjunction, implication,
///        and shot-head unfolding drop it.
/// @return Void.
/// @invariant Child substitution views cannot mutate their parent instruction.
/// @see DisintInstructionView, disintegrateExprCore2.
void disintegrateExprCoreView(StrSpan expr,
            DisintInstructionView& instructions, Memory& memoryBlock, int iteration,
            CollectedArena& collected, NewVarStore& newVarMap, StrSpan validityName,
            bool trackHistoryLocal, bool allowOrDisintegration,
            const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
            StrSpan parentWitness, WitnessMetaStore* witnessMeta,
            bool integrationPremise = false,
            bool conjecturePremise = false,
            bool recursionHead = false);

public:
/// @brief Expand a source temporarily and publish only admitted constructions.
/// @details Admission preserves its ordinary routes and commits successful updates
/// after permanent substitution. Ordinary integration requires an eligible depth
/// and a source without algebra-witness inputs. Unresolved eligible sources park
/// for ordinary mail replay, except in a batch that admits no witness
/// (`compressor_mode` or `ban_disintegration`), which stores no park and only
/// offers the park keys at the rendezvous; no temporary name or speculative
/// witness history enters persistent state.
/// @param expr Concrete source expression.
/// @param memoryBlock Owning logic block.
/// @param iteration Firing generation; -1 retains the ordinary zero-generation normalization.
/// @param forceDeep Select integration constructions on integration-only enclosing paths.
/// @param validityName Target scope.
/// @param out Accepted statements, rules, OR sources and relay carriers.
/// @param trackHistoryLocal Whether this call materializes history.
/// @param allowOrDisintegration Original unconditional OR-opening signal.
/// @param orSeedLevels Caller-owned source level run.
/// @param orSeedLevelCount Number of source levels.
/// @param allowOrProbe Whether ordinary OR demand processing is enabled.
/// @param replayKinds Explicit queued construction bits and inherited-carrier bit.
/// @param replayIntegrationDepth Original assigned depth for replay, or -1 for a new expansion.
/// @param inheritedSource Preserve a relay carrier's no-cascade status in source parks.
/// @param recursionHead The source was fired by the installed induction implication
/// (I-229); requires @p forceDeep. ORs unfolded from a fired induction
/// hypothesis also force their released cases via `LbMemory::forcedOrCohorts` (D-527).
/// @param integrationPremise The source is the deposited premise of an
/// implication being integrated (D-460).
/// @param conjecturePremise The source is a conjecture's non-anchor premise
/// seeded into its block; the publication walk opens the ORs reached through
/// existence unfolding where the block has proof work (D-495) and reports
/// those published at the deposit scope in `out.unconditionalOrdis`
/// (D-528).
/// @return Whether every relevant existence source is covered.
/// @invariant An inner witness's admission carries an enclosing witness along only
/// when that witness fills a level of the matched integration instruction at or
/// above the key, or the bound variable of an existence beside it; otherwise the
/// inner witness waits for its enclosing witnesses (D-482).
/// @see TemporaryWitnessStore, queueParkedExistence, I-252.
bool
            disintegrateExpr2(StrSpan expr,
                Memory& memoryBlock,
                int iteration,
                bool forceDeep,
                StrSpan validityName,
                DisintProducts& out,
                bool trackHistoryLocal = true,
                bool allowOrDisintegration = false,
                const int* orSeedLevels = nullptr,
                int32_t orSeedLevelCount = 0,
                bool allowOrProbe = false,
                int32_t replayKinds = 0,
                bool inheritedSource = false, int32_t replayIntegrationDepth = -1,
                bool recursionHead = false,
                bool integrationPremise = false,
                bool conjecturePremise = false);

/// @brief Tier-2 inner twin of @ref disintegrateExpr2 sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Performs structural disintegration and handles both `forceDeep == true` (forced witnesses only, never touching `AdmissionMemory` or `RejectedSourceReplay`) and ordinary admission routes (`AdmissionMemory::isAdmittedIncludingAncestorsNoDrain` and `AdmissionMemory::isAdmittedIntegrationNoDrain`) without creating a top-level work queue.
/// @param expr                   Source expression text.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Current iteration or `-1`.
/// @param forceDeep              Force full recursive unfolding without early admission skip.
/// @param validityName           Validity scope name.
/// @param out                    Output disintegration channels.
/// @param trackHistoryLocal      Whether to emit history lines locally.
/// @param allowOrDisintegration  Whether OR branches may open.
/// @param orSeedLevels           Level array for OR branching.
/// @param orSeedLevelCount       Length of @p orSeedLevels.
/// @param allowOrProbe           Whether OR equivalence probing is active.
/// @param replayKinds            Replay mode mask.
/// @param inheritedSource        Whether source is inherited/relay.
/// @param replayIntegrationDepth Integration replay depth or `-1`.
/// @param recursionHead          Recursion head flag.
/// @param integrationPremise     Integration premise flag.
/// @param conjecturePremise      Conjecture premise flag.
/// @return True iff all relevant existence sources are covered.
/// @invariant Never creates or drains a nested `LogicalBlockWorkQueue`.
/// @see disintegrateExpr2, StatementMemory::drainWorkQueue.
bool
            disintegrateExpr2NoDrain(StrSpan expr,
                Memory& memoryBlock,
                int iteration,
                bool forceDeep,
                StrSpan validityName,
                DisintProducts& out,
                bool trackHistoryLocal = true,
                bool allowOrDisintegration = false,
                const int* orSeedLevels = nullptr,
                int32_t orSeedLevelCount = 0,
                bool allowOrProbe = false,
                int32_t replayKinds = 0,
                bool inheritedSource = false, int32_t replayIntegrationDepth = -1,
                bool recursionHead = false,
                bool integrationPremise = false,
                bool conjecturePremise = false);

/// @brief Preparation and discovery state shared across `disintegrateExpr2NoDrain` phases.
struct DisintDiscoveryState {
    bool instructionPrepared = false;
    int piBeforePrepare = 0;
    int32_t integrationDepth = 0;
    int32_t hitTemplateIndex = -1;
    StrSpan hitArguments[ExecutionParameters::MAX_ARITY];
    int32_t hitArgCount = 0;
    const DiscoveryTemplateMemo* hitMemo = nullptr;
};

/// @brief Lazily run `prepareIntegrationCore` when a usable discovery template hit deferred preparation.
/// @details Asserts a usable template hit exists and that the `pi_lev_` delta matches the template.
/// @param expr        Source expression span.
/// @param memoryBlock Owning logic block.
/// @param forceDeep   True for forced-deep disintegration; false for ordinary disintegration.
/// @param instruction Destination `WorkInstruction` receiving prepared entities.
/// @param prefixed    Destination scratch string receiving `u_`-prefixed expression text.
/// @param strings     Worker string scratch arena owning @p prefixed.
/// @param state       In-out discovery state tracking preparation and template hit metadata.
/// @return Nothing.
/// @invariant Zero heap allocation; never calls `AdmissionMemory`.
void ensureDisintInstructionPrepared(StrSpan expr, Memory& memoryBlock, bool forceDeep,
    WorkInstruction& instruction, ScratchString& prefixed, ScratchArena& strings,
    DisintDiscoveryState& state);

/// @brief Run shared preparation, witness-free publication, and discovery for `ForceDeep` and `NoDrain`.
/// @details Executes `prepareIntegrationCore` (on template miss), handles witness-free expressions
///          via `disintegrateExprCore2`, runs `DISINT_DISCOVER` (template instantiation,
///          `discoverThroughTemplates`, or direct core walk), and handles zero-witness fallback via
///          `publishWitnessFreeDisint`. Returns `true` when @p out is already finalized (witness-free
///          or zero-witness) and the caller must return `true`.
/// @param expr                  Source expression text.
/// @param memoryBlock           Owning logic block.
/// @param iteration             Current iteration or `-1`.
/// @param savedStartInt         `memoryBlock.startInt` captured on caller entry.
/// @param forceDeep             True for forced-deep disintegration; false for ordinary disintegration.
/// @param validityName          Validity scope name.
/// @param out                   Output disintegration channels.
/// @param trackHistoryLocal     Whether to emit history lines locally.
/// @param allowOrDisintegration Whether OR branches may open.
/// @param orSeedLevels          Level array for OR branching.
/// @param orSeedLevelCount      Length of @p orSeedLevels.
/// @param allowOrProbe          Whether OR equivalence probing is active.
/// @param replayIntegrationDepth Replay integration depth or `-1`.
/// @param replayKinds           Replay mode mask.
/// @param recursionHead         Recursion head flag.
/// @param integrationPremise    Integration premise flag.
/// @param conjecturePremise     Conjecture premise flag.
/// @param arena                 Worker general scratch arena.
/// @param strings               Worker string scratch arena.
/// @param instruction           Caller-owned `WorkInstruction`.
/// @param prefixed              Caller-owned `ScratchString` holding `u_`-prefixed text.
/// @param discovered            Caller-owned discovery output arena.
/// @param definitions           Caller-owned temporary witness definitions.
/// @param witnesses             Caller-owned witness metadata store matching @p forceDeep / depth.
/// @param state                 In-out discovery state carrying template-hit metadata.
/// @return True iff publication completed early (witness-free or zero-witness); false when discovery found `>= 1` witness.
/// @invariant Zero heap allocation; never calls `AdmissionMemory::isAdmitted*`.
bool runDisintDiscoveryPhase(StrSpan expr, Memory& memoryBlock, int iteration, int savedStartInt,
    bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, bool allowOrDisintegration,
    const int* orSeedLevels, int32_t orSeedLevelCount, bool allowOrProbe,
    int32_t replayIntegrationDepth, int32_t replayKinds,
    bool recursionHead, bool integrationPremise, bool conjecturePremise,
    ScratchArena& arena, ScratchArena& strings,
    WorkInstruction& instruction, ScratchString& prefixed,
    CollectedArena& discovered, NewVarStore& definitions, WitnessMetaStore& witnesses,
    DisintDiscoveryState& state);

/// @brief Append published statements, OR metadata, and rule implications from @p publishedArena into @p out.
/// @details Walks @p publishedArena keys and rules without exclusion filtering, asserting that no temporary witness tokens leak past publication.
/// @param publishedArena Scratch publication store populated by `disintegrateExprCore2`.
/// @param targetValidity Target validity scope name attached to emitted rows.
/// @param out            Output disintegration product channels.
/// @return Nothing.
/// @invariant Asserts no temporary witness marker survives in emitted statements or implications; 0% heap.
/// @see disintegrateExpr2NoDrain.
static void emitDisintPublishedToOut(CollectedArena& publishedArena, StrSpan targetValidity, DisintProducts& out);

/// @brief Record `out.successorDemands` for forced number witnesses indexing forced structure witnesses.
/// @details Scans materialized forced witnesses in @p witnesses (asserting they publish at the expansion's scope when @p ownScopeSlots is provided) and appends each indexing number witness to @p out.successorDemands when `memoryBlock.inductionDoubleKey != 0`.
/// @param memoryBlock   Owning logic block.
/// @param validityName  Target validity scope name.
/// @param witnesses     Discovery/materialization store for this expansion.
/// @param definitions   Temporary variable element definitions from discovery.
/// @param varIdOfSlot   1-based mapping from witness slot id to @p definitions variable id.
/// @param count         Number of discovered witness slots (`witnesses.count()`).
/// @param ownScopeSlots Optional byte array flagging slots publishing in trial/induction subscopes (nullable).
/// @param arena         Worker general-tier scratch arena.
/// @param strings       Worker string-tier scratch arena.
/// @param out           Output disintegration channels receiving `successorDemands`.
/// @return Nothing.
/// @invariant 0% heap; allocates only transient frames on @p strings.
/// @see disintegrateExpr2NoDrain.
void recordForcedSuccessorDemands(Memory& memoryBlock, StrSpan validityName,
    const WitnessMetaStore& witnesses, const NewVarStore& definitions,
    const int32_t* varIdOfSlot, int32_t count, const uint8_t* ownScopeSlots,
    ScratchArena& arena, ScratchArena& strings, DisintProducts& out) const;

/// @brief Populate `hiddenArgumentWitnesses` and `builtOnListedWitnesses` on recursion blocks.
/// @details When `memoryBlock.isPartOfRecursion` holds, records materialized witnesses from sources naming non-number arguments in `hiddenArgumentWitnesses` and propagates `builtOnListedWitnesses` from each published witness whose source names any hidden-argument witness. A witness that is a named value (D-1151) has a permanent name for its history only and is passed over.
/// @param memoryBlock     Owning logic block.
/// @param witnesses       Discovery/materialization store for this expansion.
/// @param count           Number of discovered witness slots (`witnesses.count()`).
/// @param namedValueSlots One byte per slot (index 1..count), nonzero for a witness that is a named value; null for none.
/// @return Nothing.
/// @invariant Allocates no heap memory.
/// @see disintegrateExpr2NoDrain.
void recordRecursionHiddenWitnesses(Memory& memoryBlock, const WitnessMetaStore& witnesses, int32_t count,
    const uint8_t* namedValueSlots = nullptr) const;

/// @brief Record the shallowest introducing validity scope of a published witness variable.
///
/// @details Encodes @p witnessName in `memoryBlock.nameMap` and updates
/// `memoryBlock.witnessOriginScope` monotonically upward: when no entry exists
/// yet, records `(wid -> scopeId)` only if @p scopeId is not `NameMap::MAIN_ID`;
/// when an entry already exists at a strict descendant of @p scopeId (such as
/// promotion of a passed integration trial via `materializeAs` to `main` or a
/// shallower branch), widens the recorded scope to @p scopeId. Deeper
/// re-publications leave the shallower scope intact.
/// @param memoryBlock Owning resident logic block.
/// @param witnessName Permanent name of the published witness (non-empty, asserted).
/// @param scopeId     Validity scope `NameId` where the witness is published (non-zero, asserted).
/// @return Nothing.
/// @invariant Mints at most @p witnessName in `memoryBlock.nameMap`; allocates no heap memory.
/// @see CaseProcessor::expressionWitnessesVisibleAt, CaseProcessor::ordisMerge.
void recordWitnessOriginScope(Memory& memoryBlock, StrSpan witnessName, NameId scopeId) const;

/// @brief Return whether @p expr is structurally inert for disintegration (Fast Path A).
///
/// @details Identifies ground-argument atomic statements and inert negated compounds
/// (`!(existence<N>[...])` without usable body implications, or `!(and<N>[...])` not acting
/// as an integration premise) whose expansion through `disintegrateExpr2` only emits the
/// original expression into `out.statements`, without witness discovery, admission,
/// parking, OR handling, or `u_`-prefix stripping.
/// @param expr Input expression span to inspect.
/// @param integrationPremise Whether the deposit is the premise of an integrated implication.
/// @return `true` iff `disintegrateExpr2` produces only `(expr, validityName)` with no side effects.
/// @invariant Pure read of `definitions`; zero heap or arena allocation.
/// @see disintegrateExpr2.
bool isInertForDisintegration(StrSpan expr, bool integrationPremise) const;

/// @brief Attempt Fast Path C for positive flat compiled `or` deposits that
///        neither open a case split, park in `rejectedMapOrdis2`, nor emit history.
///
/// @details Mirrors `disintegrateExprCore2`'s `entCategory == "or"` symmetric-OR
/// bookkeeping and output channels when `!forceDeep && !parameters.trackHistory`,
/// `twinExperiment == none`, no forcing flag (`allowOrDisintegration`,
/// `integrationPremise`, `conjecturePremise`) is set, and the batch admits no
/// `ordis2` witnesses (`(compressor_mode || markersLost(parameters))` with empty
/// `admissionMapOrdis2`). Caller must have initialized canonical classes for
/// @p validityName before calling (`initializeCanonicalScope`).
/// @param expr                   Input expression span to classify and fast-path.
/// @param memoryBlock            Owning logic block.
/// @param forceDeep              Whether deep disintegration is forced.
/// @param validityName           Target validity scope name.
/// @param out                    Caller-owned disintegration product buffers.
/// @param allowOrDisintegration  Whether OR branch opening is permitted.
/// @param allowOrProbe           Whether OR-branch equivalence probing is enabled.
/// @param replayKinds            Bitmask of forced replay disintegration modes.
/// @param replayIntegrationDepth Integration replay depth (`< 0` if inactive).
/// @param integrationPremise     Whether @p expr is an integration premise.
/// @param conjecturePremise      Whether @p expr is a conjecture premise.
/// @return True when handled in one pass; false to use the full instruction path.
bool tryFastPathNonOpeningOr(StrSpan expr, Memory& memoryBlock,
    bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool allowOrDisintegration, bool allowOrProbe,
    int32_t replayKinds, int32_t replayIntegrationDepth,
    bool integrationPremise, bool conjecturePremise);

/// @brief Attempt Fast Path D for flat positive compiled `"implication"` compacts.
///
/// @details Bypasses `WorkInstruction`, `IntegrationInstructionBuilder::prepareIntegrationCore`,
/// `NewVarStore`, and `CoreFrame` for flat positive `(core[a1,...,ak])` expressions
/// whose compiled entity has `category == "implication"` and `elements.size() >= 2`
/// (with `argCount == le->arity` and no `u_`-prefixed argument tokens). Reconstructs
/// the full implication once via `ImplicationBuilder::reconstructImplicationFullBindScratch`
/// and reuses that exact span for `OriginTag::expansion` history, skipping `CollectedArena`
/// entirely when the entity has neither contrapositives nor supporting implications.
///
/// @param expr                   Input expression span.
/// @param memoryBlock            Owning logic block.
/// @param iteration              Current iteration or `-1`.
/// @param forceDeep              Whether forced-deep disintegration is active.
/// @param validityName           Target validity scope name.
/// @param out                    Caller-owned disintegration product channels.
/// @param trackHistoryLocal      Whether publication history is enabled.
/// @param replayKinds            Bitmask of replay disintegration modes.
/// @param replayIntegrationDepth Integration replay depth (`< 0` if inactive).
/// @return True when handled directly; false to fall through to the full instruction path.
/// @invariant Preserves exact `DisintProducts`, `exprOriginMap`, `mailOut`, and `StoreArrivalCapture`
///            output of `disintegrateExpr2NoDrain`; heap-free.
/// @see disintegrateExpr2NoDrain, tryFastPathNonOpeningOr.
bool tryFastPathPositiveImplication(StrSpan expr, Memory& memoryBlock,
    int iteration, bool forceDeep, StrSpan validityName, DisintProducts& out,
    bool trackHistoryLocal, int32_t replayKinds, int32_t replayIntegrationDepth);

public:
/// @brief Return whether @p bareVariable belongs to an equivalence class with more than one member at @p validityName.
        /// @details Initializes the canonical scope on @p memoryBlock when @p validityName is registered, then walks peeked `EquivalenceClassView` records for @p validityName. When @p assertMultiMember is true and a class contains @p bareVariable, asserts `memberCount() > 1` before returning true.
        /// @param memoryBlock       Owning resident block.
        /// @param bareVariable      Bare variable name without `u_` prefix.
        /// @param validityName      Target scope name.
        /// @param assertMultiMember When true, assert that any matching class has more than one member.
        /// @return True iff a multi-member equivalence class at @p validityName contains @p bareVariable.
        /// @invariant Mints nothing into `memoryBlock.nameMap`.
        bool variableHasMultiMemberClass(Memory& memoryBlock, StrSpan bareVariable, StrSpan validityName,
            bool assertMultiMember) const;

/// @brief Deposit `(=[<variable>,<variable>_copy])` (with `u_` stripped) as a `variableCopy` equality statement.
        /// @details Formats the variable-copy equality onto string scratch, strips leading `u_` prefixes, and records the statement through `StatementMemory::addExprToMemoryBlock` with `OriginTag::variableCopy`.
        /// @param memoryBlock  Owning resident block.
        /// @param variable     Copied variable token (with or without `u_` prefix).
        /// @param validityName Target validity scope name.
        /// @param levels       Sorted non-empty supporting level run.
        /// @param levelCount   Number of entries in @p levels (positive).
        /// @return Nothing.
        /// @see IntegrationProcessor::checkNecessityForEquality.
        void depositVariableCopyEquality(Memory& memoryBlock, StrSpan variable, StrSpan validityName,
            const int* levels, int32_t levelCount) const;

/// @brief Tier-2 inner twin of @ref depositVariableCopyEquality that queues the equality deposit onto `*activeWorkQueueSlot()`.
/// @details Formats `(=[<variable>,<variable>_copy])` (with `u_` stripped) and enqueues an `AddExpr` item into the active `LogicalBlockWorkQueue` rather than synchronously re-entering `StatementMemory::addExprToMemoryBlockNoDrain`.
/// @param memoryBlock  Owning resident block.
/// @param variable     Copied variable token (with or without `u_` prefix).
/// @param validityName Target validity scope name.
/// @param levels       Sorted non-empty supporting level run.
/// @param levelCount   Number of entries in @p levels (positive).
/// @return Nothing.
/// @invariant Requires non-null `activeWorkQueueSlot()` (asserted).
/// @see depositVariableCopyEquality, StatementMemory::drainWorkQueue.
        void depositVariableCopyEqualityNoDrain(Memory& memoryBlock, StrSpan variable, StrSpan validityName,
            const int* levels, int32_t levelCount) const;
private:

AdmissionPolicy& admissionPolicy;
CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
ExistenceRuleCompiler& existenceRuleCompiler;
HashRuleClassifier& hashRuleClassifier;
IntegrationInstructionBuilder& integrationBuilder;
const ProverParameters& parameters;
RejectedSourceMemory& rejectedSources;
AdmissionMemory& admissionMemory;
CaseLedger& caseLedger;
CaseProcessor& caseProcessor;
RejectedSourceReplay& rejectedSourceReplay;
StatementMemory& statementMemory;
const ScopeTypeResolver& scopeTypes;
};
}
#include "../logical_block/admission_memory.hpp"
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/case_processor.hpp"
#include "../logical_block/rejected_source_replay.hpp"
#include "../logical_block/statement_memory.hpp"
