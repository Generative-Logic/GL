/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "canonical_template_matcher.hpp"
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/equivalence_queries.hpp"
#include "../memory_infra/witness_names.hpp"
#include <cstring>
namespace gl {

/// @brief How one and of an integration instruction ties a candidate to a
///        part (`ImplicationSubproofs::candidateTieOf`).
enum class CandidateTie {
    /// The and's signature does not hold the candidate.
    None,
    /// The and holds the candidate and its value at the candidate's
    /// position is open (not served there, or served by a version
    /// class-equal to the candidate).
    Open,
    /// The and holds the candidate at a uniquely definable position whose
    /// value is known at the scope and not class-equal to the candidate.
    Superseded,
};

class AdmissionMemory;
class RejectedSourceReplay;
class StatementMemory;
namespace tests { struct ImplicationSubproofsFixture; }
/// @brief Implication Subproofs operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class ImplicationSubproofs {
friend struct tests::ImplicationSubproofsFixture;
public:
/// @brief Bind inputs for implication subproofs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Shared canonical matcher used by parked-subproof maintenance.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Read-only compiled implication templates and their formal inputs.
/// @param integrationBuilder Borrowed IntegrationInstructionBuilder interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param equivalenceQueries Borrowed EquivalenceQueries interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface (the replay of a promoted trial's source); must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface (the served test of a candidate's part); must outlive this component.
/// @return None; construction binds the supplied references.
ImplicationSubproofs(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, IntegrationInstructionBuilder& integrationBuilder, const ProverParameters& parameters, EquivalenceQueries& equivalenceQueries, StatementMemory& statementMemory, RejectedSourceReplay& rejectedSourceReplay, AdmissionMemory& admissionMemory);

/// @brief Whether @p scope or any ancestor is already wiped or queued for wiping.
/// @details Walks `nameMap.parentOf` upward testing `intValidityNamesToFilter` and `pendingWipeScopes`.
/// @param body  Owning logic block holding the validity forest and wipe sets.
/// @param scope Scope identifier to inspect (`0` returns `false`).
/// @return True iff @p scope or an ancestor appears in either closed set.
/// @invariant Pure read; allocates and mints nothing.
/// @see forEachPreparedImplicationSubproof, retireAliasInductionScopes.
static inline bool scopeClosedOrQueued(const Memory& body, NameId scope) {
    return gl::scopeClosedOrQueued(body, scope);
}

/// @brief Visit prepared implication subproofs in `integrationPrepared` insertion order matching open/closed state.
/// @details Scans `1..body.integrationPrepared.count()`, strips any `_subproof_` goal prefix, filters for `(implication...` (or configured implication definitions when @p configuredDefinitions is supplied; unprefixed-only when @p bareOnly holds), looks up `<parent>_boundary_<payload>` inside a tight temporary `ScratchScope` on @p strings (popped before invoking @p sink so caller allocations on @p strings survive across iterations), filters by @p wantOpen via `scopeClosedOrQueued`, and stops early if @p sink returns `false`.
/// @tparam Sink Callable `bool(NameId scope, NameId parent, StrSpan bareView, StrSpan payloadView, StrSpan parentView)`.
/// @param body                  Owning logic block holding `integrationPrepared` and interners.
/// @param strings               String-tier scratch arena used briefly per lookup (caller-safe across yields).
/// @param wantOpen              Pass `true` to visit open subproofs, `false` to visit closed or queued ones.
/// @param bareOnly              Pass `true` to skip goal-qualified `<goal>_subproof_<payload>` templates.
/// @param sink                  Callback invoked for each matching subproof; return `false` to stop scanning.
/// @param configuredDefinitions Optional compiled registry to also match configured single-implication predicates (`subset`, `primeseq`, `ordered`).
/// @return Nothing.
/// @invariant Reads prepared keys and name map without minting; rewinds lookup temporaries before invoking @p sink.
/// @see scopeClosedOrQueued, UnaryIntegrationProcessor::publishSubproofCompact,
///      retireEqualInputImplicationSubproofs, retireSettledImplicationSubproofs, retireSubproofReductios.
template <typename Sink>
static inline void forEachPreparedImplicationSubproof(const Memory& body, ScratchArena& strings,
        bool wantOpen, bool bareOnly, Sink&& sink,
        const CompiledDefinitionRegistry* configuredDefinitions = nullptr) {
    const int32_t keyN = body.integrationPrepared.count();
    if (keyN == 0) return;
    for (int32_t id = 1; id <= keyN; ++id) {
        const int64_t key = body.integrationPrepared.decode(id);
        StrSpan payloadView, parentView;
        decodeTemplateKeyView(key, body.templateInterner, body.nameMap, payloadView, parentView);
        const StrSpan bareView = gl::ScopeSyntax::stripSubproofPrefixView(payloadView);
        const bool isImpl = startsWithSpan(bareView, "(implication", 12)
            || (configuredDefinitions != nullptr && configuredDefinitions->staticImage().isConfiguredImplication(bareView));
        if (!isImpl) continue;
        if (bareOnly && bareView.len != payloadView.len) continue;
        NameId scope = 0;
        {
            ScratchScope lookupScope(strings);
            const ScratchString scopeName = concatScratch(strings, {
                parentView,
                StrSpan(NameMap::BOUNDARY_STR, static_cast<int32_t>(NameMap::BOUNDARY_LEN)),
                payloadView
            });
            scope = body.nameMap.lookup(StrSpan(scopeName));
        }
        // scopeClosedOrQueued == wantOpen rejects open scopes when closed ones are requested, and vice versa.
        if (scope == 0 || scopeClosedOrQueued(body, scope) == wantOpen) continue;
        const NameId parent = Codec<StatementKey>::decode(key).validity;
        if (!sink(scope, parent, bareView, payloadView, parentView)) break;
    }
}

/// @brief Check whether @p payload is already prepared at @p validityName (or an ancestor when @p continuation holds).
/// @details Routes continuation replays through `canonicalTemplatePresentAtOrAbove` and fresh preparations through `canonicalTemplatePresent`.
/// @param canonicalTemplates Canonical template matcher owning the prepared index.
/// @param mb                 Owning logic block.
/// @param payload            Template payload text to probe.
/// @param validityName       Preparation scope spelling.
/// @param continuation       True for instruction continuations (ancestor preparations count).
/// @return True iff an equivalent prepared template is already registered.
/// @invariant Mints nothing beyond canonical-index maintenance inside @p canonicalTemplates.
/// @see openImplicationSubproof, IntegrationProcessor::prepareIntegrationCore2.
static inline bool templatePreparedAtScope(CanonicalTemplateMatcher& canonicalTemplates, Memory& mb,
        StrSpan payload, StrSpan validityName, bool continuation) {
    return continuation
        ? canonicalTemplates.canonicalTemplatePresentAtOrAbove(mb, mb.integrationPrepared,
            mb.lbMemory.canonicalUses.preparedMatches, payload, validityName)
        : canonicalTemplates.canonicalTemplatePresent(mb, mb.integrationPrepared,
            mb.lbMemory.canonicalUses.preparedMatches, payload, validityName, mb.nameMap.lookup(validityName));
}

/// @brief Copy one entity from @p src into @p dst with all its element spans preserved in order.
/// @details Appends every element of entity @p entity from @p src and commits the entity to @p dst with matching category, signature, defined set, and arity.
/// @param src    Source work instruction; read only.
/// @param entity Zero-based entity index in @p src.
/// @param dst    Destination work instruction receiving the appended entity.
/// @return Nothing.
/// @invariant Preserves element order and metadata; allocates only on @p dst's arena.
/// @see parkImplicationSubproof, parkUnprovedOutput, IntegrationProcessor::reviveUnprovedOutputParks.
static inline void appendInstructionEntity(const WorkInstruction& src, int32_t entity, WorkInstruction& dst) {
    const int32_t mark = dst.elemMark();
    for (int32_t j = 0; j < src.elemCount(entity); ++j) dst.addElement(src.elemAt(entity, j));
    dst.commitEntity(src.category(entity), src.signature(entity), src.definedSet(entity), src.arity(entity), mark);
}

/// @brief Merge `count` instructions from @p source into cold map @p targetMap at @p targetKey.
/// @details Loads any existing run at @p targetKey, emplacing each record from @p source (indexed via @p order when non-null) into the temporary `ArenaIntegrationMap`, and writes back when @p count is positive.
/// @tparam ColdMap Cold integration map type supporting `buildFromCold` and `writeToCold`.
/// @param targetMap     Cold map receiving merged entries.
/// @param targetKey     Destination packed key in @p targetMap.
/// @param source        Temporary `ArenaIntegrationMap` containing entries to merge.
/// @param order         Optional index permutation into @p source (`nullptr` uses identity `0..count-1`).
/// @param count         Number of source entries to merge (zero is a no-op).
/// @param arena         Gen-scratch arena hosting the temporary merge map and records.
/// @param valueInterner Block `valueInterner` backing entry deduplication.
/// @return Nothing.
/// @invariant Deduplicates equivalent instructions via `findOrEmplaceWork` in caller-supplied order.
/// @see rekeySubproofPark, revisitRejectedSubproof.
template <typename ColdMap>
static inline void mergeIntegrationMapEntries(ColdMap& targetMap, int64_t targetKey,
        const ArenaIntegrationMap& source, const int32_t* order, int32_t count,
        ScratchArena& arena, ValueInterner& valueInterner) {
    if (count == 0) return;
    ArenaIntegrationMap merged(&arena, &valueInterner);
    merged.buildFromCold(targetMap, targetKey);
    for (int32_t i = 0; i < count; ++i) {
        WorkInstruction record(&arena);
        source.loadInstructionInto(order != nullptr ? order[i] : i, record, valueInterner);
        merged.findOrEmplaceWork(record, valueInterner);
    }
    merged.writeToCold(targetMap, targetKey);
}

/// @brief Read-modify-write one cold integration-map key, dropping records rejected by @p keepRecord.
/// @details Snapshots @p map at @p pk, iterates entries in `sortedIndexArray` order, keeps records approved by @p keepRecord (preserving value stacks when @p preserveValues holds), checks @p shouldCommit if any record was dropped, erases @p pk, and rewrites remaining entries if non-empty.
/// @tparam ColdMap        Cold integration map type (`rejectedMapSubproof` or `admissionMapIntegration`).
/// @tparam KeepFn         Callable `bool(const ArenaIntegrationMap& snapshot, int32_t entryIdx, const WorkInstruction& record)`.
/// @tparam ShouldCommitFn Callable `bool(int32_t dropped)`.
/// @param map            Cold integration map to read and conditionally update.
/// @param pk             Packed key in @p map.
/// @param arena          Gen-scratch arena hosting temporary snapshot/kept maps and loaded records.
/// @param valueInterner  Block `valueInterner`.
/// @param preserveValues Copy stored value-stack nodes for kept records when true.
/// @param keepRecord     Filter predicate invoked per sorted snapshot entry.
/// @param shouldCommit   Final gate invoked iff `dropped > 0`; returning false aborts mutation.
/// @param keptCountOut   Optional output receiving kept entry count before commit.
/// @return Number of dropped records actually committed to @p map (`0` when unchanged or aborted).
/// @invariant Asserts stored runs contain no duplicate records; leaves @p map untouched when `0` returned.
/// @see eraseGoalSubproofParks, IntegrationProcessor::reviveJointParkedPremises,
///      IntegrationProcessor::reviveUnprovedOutputParks, IntegrationProcessor::retireInstructionsInsideComputedCompounds.
template <typename ColdMap, typename KeepFn, typename ShouldCommitFn>
static inline int32_t rewriteIntegrationMapKey(ColdMap& map, int64_t pk, ScratchArena& arena,
        ValueInterner& valueInterner, bool preserveValues, KeepFn&& keepRecord,
        ShouldCommitFn&& shouldCommit, int32_t* keptCountOut = nullptr) {
    ScratchScope scope(arena);
    ArenaIntegrationMap snapshot(&arena, &valueInterner);
    snapshot.buildFromCold(map, pk);
    int32_t n = 0;
    const int32_t* order = snapshot.sortedIndexArray(n);
    ArenaIntegrationMap kept(&arena, &valueInterner);
    int32_t dropped = 0;
    for (int32_t r = 0; r < n; ++r) {
        const int32_t entryIdx = order[r];
        WorkInstruction record(&arena);
        snapshot.loadInstructionInto(entryIdx, record, valueInterner);
        if (!keepRecord(snapshot, entryIdx, record)) {
            ++dropped;
            continue;
        }
        const int32_t before = kept.entries.size();
        const int32_t keptEntry = kept.findOrEmplaceWork(record, valueInterner);
        assert(kept.entries.size() != before
            && "rewriteIntegrationMapKey: a stored run holds a duplicate record");
        if (preserveValues) {
            for (int32_t node = snapshot.entries[entryIdx].valHead; node != -1;
                    node = snapshot.valNodes[node].prev)
                kept.pushValue(keptEntry, snapshot.valNodes[node].valueId);
        }
    }
    if (keptCountOut != nullptr) *keptCountOut = kept.entries.size();
    if (dropped == 0 || !shouldCommit(dropped)) return 0;
    map.eraseBlobIf([pk](int64_t k) { return k == pk; });
    if (kept.entries.size() > 0) kept.writeToCold(map, pk);
    return dropped;
}

/// @brief Format `<base>_integration_goal` onto @p arena.
/// @details Allocates on @p arena through `concatScratch` and returns a span over the result.
/// @param arena String-tier scratch arena receiving the formatted span.
/// @param base  Base statement or signature span.
/// @return Span pointing to `<base>_integration_goal` on @p arena.
/// @invariant Zero heap; mints nothing.
/// @see recordExpansionForIntegrationOrigin, recordOriginWithMail.
static inline StrSpan integrationGoalSpan(ScratchArena& arena, StrSpan base) {
    const ScratchString combined = concatScratch(arena, { base, StrSpan("_integration_goal", 17) });
    return StrSpan(combined);
}

/// @brief Record one provenance edge into both `mb.exprOriginMap` and `mb.addMailOutOrigin`.
/// @details Applies the active max-origins cap (`compressor_max_origins_per_expr` or `max_origin_per_expr`) identically across subproof and integration origin emissions.
/// @param mb         Owning logic block receiving local and mail-out origins.
/// @param parameters Prover configuration supplying origin caps.
/// @param key        Derived expression or `_integration_goal` key span.
/// @param scope      Scope name where the derivation lives.
/// @param tag        Provenance origin tag.
/// @param deps       Array of antecedent dependency entries (may be `nullptr` when @p depCount is zero).
/// @param depCount   Number of antecedent dependencies in @p deps.
/// @return Nothing.
/// @invariant Mints only into `mb.originInterner` and origin tables.
/// @see recordExpansionForIntegrationOrigin, openImplicationSubproof, prepareNegatedCompoundContradiction.
static inline void recordOriginWithMail(Memory& mb, const ProverParameters& parameters, StrSpan key,
        StrSpan scope, OriginTag tag, const OriginDep* deps, int32_t depCount) {
    const int cap = parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr;
    addOriginEncoded(mb.exprOriginMap, mb.originInterner, key, scope, tag, deps, depCount, cap);
    mb.addMailOutOrigin(key, scope, tag, deps, depCount, cap);
}

/// @brief Record an `expansionForIntegration` edge from `<cleanSignature>_integration_goal` to `<expanded>_integration_goal`.
/// @details Allocates both `_integration_goal` keys on @p arena and records the edge in both local history and mail-out history via `recordOriginWithMail`.
/// @param mb             Owning logic block.
/// @param parameters     Prover configuration supplying origin caps.
/// @param arena          String-tier scratch arena hosting the two temporary goal keys across the write.
/// @param expanded       Expanded signature or sub-implication span.
/// @param cleanSignature Unprefixed signature of the source entity.
/// @param scope          Scope name owning the integration step.
/// @return Span pointing to `<expanded>_integration_goal` on @p arena.
/// @invariant Caller must keep @p arena frame alive if it inspects the returned span.
/// @see integrationGoalSpan, recordOriginWithMail, IntegrationProcessor::prepareIntegrationCore2.
static inline StrSpan recordExpansionForIntegrationOrigin(Memory& mb, const ProverParameters& parameters,
        ScratchArena& arena, StrSpan expanded, StrSpan cleanSignature, StrSpan scope) {
    const StrSpan keySpan = integrationGoalSpan(arena, expanded);
    const OriginDep deps[1] = { { integrationGoalSpan(arena, cleanSignature), scope } };
    recordOriginWithMail(mb, parameters, keySpan, scope, OriginTag::expansionForIntegration, deps, 1);
    return keySpan;
}

private:
/// @brief Whether one element of an and gates the and's implication
        ///        subproofs (D-406).
        ///
        /// @details
        /// A gate element is a non-implication element of the and — atomic,
        /// negated or compound — whose every argument is fixed (`u_`-prefixed
        /// in the rewritten instruction), so that after the `u_` strip it is a
        /// ground statement that can become known. An implication element — a
        /// numbered `(implication<N>[…])` or a configured definition whose
        /// whole body is one implication (`subset`, `primeseq`; D-467) — is
        /// integrated through its own subproof and never gates. An element
        /// with a bound variable or a `pi_` / `marker` pattern argument is not
        /// a ground statement and never gates here; one whose only non-fixed
        /// arguments are open variables may gate as an open element
        /// (`isOpenGateElement`, D-641).
        ///
        /// @param element     One element of an and entity of a rewritten
        ///                    integration instruction (flat MPL, at least one
        ///                    argument).
        /// @param definitions The compiled registry naming the configured
        ///                    implication definitions.
        /// @return True iff @p element gates the and's implication subproofs.
        /// @invariant Pure; allocates nothing.
        /// @see openImplicationSubproof, parkImplicationSubproof,
        ///      StaticDefinitionImage::isConfiguredImplication.
static bool isSubproofGateElement(StrSpan element,
            const CompiledDefinitionRegistry& definitions) {
            if (startsWithSpan(element, "(implication", 12)
                || definitions.staticImage().isConfiguredImplication(element))
                return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
            assert(argN > 0 && "isSubproofGateElement: an and element carries arguments");
            for (int32_t a = 0; a < argN; ++a)
                if (!(args[a].len >= 2 && args[a].ptr[0] == 'u' && args[a].ptr[1] == '_'))
                    return false;
            return true;
        }

/// @brief Whether a flat text carries an open variable of its integration
        ///        instruction as one of its arguments: the `marker` or a
        ///        `pi_` variable bound by one of the instruction's existences.
        ///
        /// @details
        /// The token test that tells an open gate from a ground one, on the
        /// rewritten instruction element and on its clean park text alike:
        /// some argument of @p text is exactly `marker` or starts with `pi_`.
        /// A longer name that merely contains the letters `marker` is no open
        /// variable; known rows never carry a `pi_` name.
        ///
        /// @param text Flat MPL text with at least one argument.
        /// @return True iff an argument of @p text is an open variable.
        /// @invariant Pure; allocates nothing.
        /// @see isOpenGateElement, gateElementKnownAtOrAbove,
        ///      drainSubproofArrivals.
static bool hasOpenVariable(StrSpan text) {
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(text, args, ExecutionParameters::MAX_ARITY);
            assert(argN > 0 && "hasOpenVariable: the text carries arguments");
            for (int32_t a = 0; a < argN; ++a)
                if (equalSpans(args[a], StrSpan("marker", 6)) || startsWithSpan(args[a], "pi_", 3)) return true;
            return false;
        }

/// @brief Whether one element of an and gates the and's implication
        ///        subproofs through the instruction's open variables
        ///        (D-641).
        ///
        /// @details
        /// An open gate element is a non-implication element of the and,
        /// other than an equality, whose every argument is fixed
        /// (`u_`-prefixed) or an open variable of the instruction (its
        /// `marker` or a `pi_` variable bound by one of its existences), with
        /// at least one open variable. It is known when some values of its
        /// open variables make it a known row (`openElementKnownAtOrAbove`):
        /// an implication whose and also needs such a part waits until the
        /// part holds for some values, since without them the instance cannot
        /// be completed. An implication element never gates, as in
        /// `isSubproofGateElement`; an element with any other non-fixed
        /// argument (a variable bound by an implication) never gates; an
        /// equality with an open variable never gates, because the value it
        /// names satisfies it.
        ///
        /// @param element     One element of an and entity of a rewritten
        ///                    integration instruction (flat MPL, at least one
        ///                    argument).
        /// @param definitions The compiled registry naming the configured
        ///                    implication definitions.
        /// @return True iff @p element gates the and's implication subproofs
        ///         as an open element.
        /// @invariant Pure; allocates nothing.
        /// @see isSubproofGateElement, gateElementKnownAtOrAbove,
        ///      openImplicationSubproof.
static bool isOpenGateElement(StrSpan element,
            const CompiledDefinitionRegistry& definitions) {
            if (startsWithSpan(element, "(implication", 12)
                || startsWithSpan(element, "(=[", 3) || startsWithSpan(element, "!(=[", 4)
                || definitions.staticImage().isConfiguredImplication(element))
                return false;
            StrSpan args[ExecutionParameters::MAX_ARITY];
            const int32_t argN = getArgsSpans(element, args, ExecutionParameters::MAX_ARITY);
            assert(argN > 0 && "isOpenGateElement: an and element carries arguments");
            bool open = false;
            for (int32_t a = 0; a < argN; ++a) {
                if (equalSpans(args[a], StrSpan("marker", 6)) || startsWithSpan(args[a], "pi_", 3)) {
                    open = true;
                    continue;
                }
                if (!(args[a].len >= 2 && args[a].ptr[0] == 'u' && args[a].ptr[1] == '_'))
                    return false;
            }
            return open;
        }

/// @brief Whether a clean gate text is known at a scope or an ancestor:
        ///        a ground gate literally or up to the scope's classes, an
        ///        open gate for some values of its open variables
        ///        (D-406, D-641).
        ///
        /// @details
        /// The one known test of the implication gate, used where a gate
        /// first decides and where a parked gate is revisited. A gate whose
        /// text carries an open variable (`hasOpenVariable`) is asked through
        /// `EquivalenceQueries::openElementKnownAtOrAbove`; every other gate
        /// through `EquivalenceQueries::elementKnownAtOrAbove`.
        ///
        /// @param gate    Clean (u_-stripped) gate text on caller-owned
        ///                storage.
        /// @param scopeId Minted scope where the gate is needed.
        /// @param mb      Owning block.
        /// @return True iff the gate is known at @p scopeId or an ancestor.
        /// @invariant Creates no proof row.
        /// @see openImplicationSubproof, revisitRejectedSubproof.
bool gateElementKnownAtOrAbove(StrSpan gate, NameId scopeId, Memory& mb) {
            return hasOpenVariable(gate)
                ? equivalenceQueries.openElementKnownAtOrAbove(gate, scopeId, mb)
                : equivalenceQueries.elementKnownAtOrAbove(gate, scopeId, mb);
        }

/// @brief Whether entity @p p of @p wi is an and that lists
        ///        @p signature as one of its elements.
        ///
        /// @details
        /// The parent relation of an integration instruction: an entity
        /// carries no parent link, and an and's element text equals the
        /// signature of the child entity it names. The implication gate reads
        /// its parent ands through this test, in instruction order.
        ///
        /// @param wi        Integration instruction; read only.
        /// @param p         Entity index in @p wi.
        /// @param signature Signature text of the candidate child entity.
        /// @return True iff entity @p p has category `and` and an element
        ///         byte-equal to @p signature.
        /// @invariant Pure; allocates nothing.
        /// @see openImplicationSubproof, parkImplicationSubproof.
static bool isParentAndOf(const WorkInstruction& wi, int32_t p, StrSpan signature) {
            assert(p >= 0 && p < wi.entityCount() && "isParentAndOf: entity index out of range");
            if (!equalSpans(wi.category(p), StrSpan("and", 3))) return false;
            for (int32_t j = 0; j < wi.elemCount(p); ++j)
                if (equalSpans(wi.elemAt(p, j), signature)) return true;
            return false;
        }

/// @brief Classify how one and of an integration instruction ties a
///        candidate to the part it was tried for.
///
/// @details
/// A candidate is tried for a part: an and of an integration instruction
/// whose signature holds the candidate. @p candidateToken is the
/// candidate's spelling in @p andSignature: `marker` in a stored, marked
/// instruction, `u_<candidate>` in a rewritten one. Without the token the
/// and is no tie. Otherwise the tie is superseded when the signature with
/// the token as `marker` is served at @p scopeId
/// (`AdmissionMemory::instructionGoalServed`: one open position, uniquely
/// definable, a version known at the scope or an ancestor) and the
/// signature with the candidate is not known there up to the scope's
/// classes (`EquivalenceQueries::elementKnownAtOrAbove`): the part already
/// has a value, and it is not the candidate. A token at two positions, or
/// at a position that is not uniquely definable, is never served, so the
/// tie stays open. Nothing is recorded or derived.
///
/// @param andSignature   The and's signature, `u_` prefixed.
/// @param candidateToken The candidate's spelling in @p andSignature.
/// @param candidate      The candidate's name (no `u_`).
/// @param scopeId        The scope of the candidate's subproof (registered).
/// @param body           The owning block.
/// @return `None`, `Open` or `Superseded`.
/// @invariant Mints nothing into the name map; the texts ride the string
///            scratch tier, rewound on return.
/// @see candidateSupersededAtOpening, findSupersededCandidates,
///      AdmissionMemory::instructionGoalServed,
///      EquivalenceQueries::elementKnownAtOrAbove.
CandidateTie candidateTieOf(StrSpan andSignature, StrSpan candidateToken, StrSpan candidate,
            NameId scopeId, Memory& body);

/// @brief Whether a continuation's candidate is superseded for an
///        implication about to be opened.
///
/// @details
/// The ands of @p wi that list the implication entity @p entity
/// (`isParentAndOf`) and hold the candidate as `u_<candidate>` are its ties
/// (`candidateTieOf`). The candidate is superseded when it has a tie and
/// every tie is superseded; one open tie keeps it.
///
/// @param wi        The rewritten instruction (the fill's `marker` written
///                  `u_<candidate>`); read only.
/// @param entity    Index of the implication entity in @p wi.
/// @param candidate The name the fill wrote for the marker (no `u_`).
/// @param scopeId   The opening scope (registered).
/// @param body      The owning block.
/// @return True iff the candidate has a tie and every tie is superseded.
/// @invariant Mints nothing into the name map.
/// @see openImplicationSubproof, candidateTieOf.
bool candidateSupersededAtOpening(const WorkInstruction& wi, int32_t entity, StrSpan candidate,
            NameId scopeId, Memory& body);

/// @brief Find, among open bare implication subproofs, the candidates whose
///        parts already have another value.
///
/// @details
/// A subproof's tie to its candidate lives in the stored integration
/// instruction the candidate filled: the fill wrote the candidate into that
/// record's payload (`AdmissionMemory::continueIntegrationInstruction`).
/// The argument names of the payloads @p payloads that are fill values
/// (`ValueInterner::lookup`, non-minting) are looked for in the value run of
/// every record of `admissionMapIntegration` owned at a subproof's parent or
/// at an ancestor of it (`ArenaIntegrationMap::peekColdEntryHeaderAndHasValue`).
/// A record holding one is loaded. Only an implication entity that holds
/// `marker` can tie: its signature, with `marker` read as that name and
/// `u_` stripped, is compared with the payloads of the subproofs that hold
/// the name. Equal to a payload, it ties that subproof to each and listing
/// the entity (`isParentAndOf`, classified by `candidateTieOf` with the
/// token `marker` at the subproof's parent). Not equal, but with the
/// payload's core (the same text once every argument is dropped: the
/// payload in another spelling), it counts as an open tie, so the subproof
/// is kept. A subproof is superseded when it has a tie and every tie is
/// superseded.
///
/// @param body       The owning block (resident).
/// @param payloads   The subproofs' bare payloads, on storage stable across
///                   the call.
/// @param parents    The subproofs' parent scopes.
/// @param count      Number of subproofs.
/// @param superseded Receives, per subproof, whether it is superseded.
/// @return Nothing.
/// @invariant Mints nothing into the name map; heap-free: the records and
///            texts ride the scratch tiers, rewound on return.
/// @see retireSettledImplicationSubproofs, candidateTieOf.
void findSupersededCandidates(Memory& body, const StrSpan* payloads, const NameId* parents,
            int32_t count, bool* superseded);


/// @brief Park one implication subproof in `rejectedMapSubproof`
        ///        under an unknown gate element of its and
        ///        (D-406).
        ///
        /// @details
        /// Builds the park record in the `admissionMapIntegration` value
        /// family: entity 0 is the implication entity of @p wi verbatim
        /// (category, signature, defined set, arity, elements with the head
        /// last); entities 1..k are the ands of @p wi that list the
        /// implication's signature, verbatim and in instruction order; the
        /// marked goal is @p rootGoal and the original goal is the one @p wi
        /// serves (D-777). The record keeps the instruction's own
        /// text — the text the and's integration rule was installed with —
        /// while the key is canonical: the clean gate text normalized through
        /// the complete classes of @p validityName, so class-equal gates share
        /// one key. The record is filed through the canonical
        /// read-modify-write (`ArenaIntegrationMap`), which deduplicates a
        /// repeated park.
        ///
        /// @param wi           Rewritten integration instruction; read only.
        /// @param entity       Index of the implication entity in @p wi.
        /// @param gate         Clean (u_-stripped) text of the unknown gate
        ///                     element.
        /// @param mb           Owning block; receives the park.
        /// @param validityName Registered preparing scope (the park scope).
        /// @param rootGoal     Goal embedded by a main-level opening, else
        ///                     empty.
        /// @invariant Mints the key into templateInterner / nameMap and the
        ///            record into valueInterner; opens no scope.
        /// @see openImplicationSubproof, revisitRejectedSubproof,
        ///      canonicalAdmissionText.
void parkImplicationSubproof(const WorkInstruction& wi, int32_t entity,
            StrSpan gate, Memory& mb, StrSpan validityName, StrSpan rootGoal) {
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0 && "parkImplicationSubproof: expected a registered scope");
            const ScratchString canonicalGate =
                canonicalTemplates.canonicalAdmissionText(mb, gate, scopeId, strings, true);
            WorkInstruction record(&arena);
            appendInstructionEntity(wi, entity, record);
            const StrSpan signature = wi.signature(entity);
            for (int32_t p = 0; p < wi.entityCount(); ++p)
                if (isParentAndOf(wi, p, signature)) appendInstructionEntity(wi, p, record);
            assert(record.entityCount() > 1 && "parkImplicationSubproof: a park needs a parent and");
            record.setMarkedGoal(rootGoal);
            // The park keeps the goal its instruction serves
            // (D-777).
            record.setGoal(wi.goal());
            parkSubproofInstruction(mb, arena, StrSpan(canonicalGate), validityName, record);
        }

public:
/// @brief Park a whole integration instruction in `rejectedMapSubproof`
///        until the operator output it waits for is known
///        (D-784).
///
/// @details
/// `IntegrationProcessor::prepareIntegrationCore2` holds the consumers of
/// an existence variable while the element that has the variable as its
/// configured output is not known; when that producer is ground, the
/// instruction is parked here under it. The record is entity 0 of category
/// `kOutputParkCategory`, whose signature and one element are @p gate,
/// followed by every entity of @p wi verbatim, with @p wi's marked goal,
/// path list and forbidden sets. The key is the clean gate normalized
/// through the complete classes of @p validityName, as for every park of
/// this map, and the record is filed through the canonical
/// read-modify-write, which deduplicates a repeated park.
/// `IntegrationProcessor::reviveUnprovedOutputParks` prepares the stored
/// instruction again once the gate is known; `revisitRejectedSubproof`
/// keeps such records.
///
/// @param wi           The rewritten instruction (fills and canonical texts
///                     applied); read only.
/// @param gate         Clean (u_-stripped) text of the ground producer that
///                     is not known.
/// @param mb           Owning block; receives the park.
/// @param validityName Registered preparing scope (the park scope).
/// @return Nothing.
/// @invariant Mints the key into templateInterner / nameMap and the record
///            into valueInterner; opens no scope.
/// @see IntegrationProcessor::holdConsumersOfUnprovedOutputs,
///      IntegrationProcessor::reviveUnprovedOutputParks,
///      revisitRejectedSubproof.
void parkUnprovedOutput(const WorkInstruction& wi, StrSpan gate, Memory& mb,
            StrSpan validityName) {
            assert(wi.entityCount() > 0 && "parkUnprovedOutput: an instruction without entities");
            assert(gate.len > 0 && "parkUnprovedOutput: an empty gate");
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0 && "parkUnprovedOutput: expected a registered scope");
            const ScratchString canonicalGate =
                canonicalTemplates.canonicalAdmissionText(mb, gate, scopeId, strings, true);
            WorkInstruction record(&arena);
            {
                const int32_t mark = record.elemMark();
                record.addElement(gate);
                record.commitEntity(StrSpan(kOutputParkCategory, static_cast<int32_t>(std::strlen(kOutputParkCategory))),
                                    gate, StrSpan("", 0), 0, mark);
            }
            for (int32_t e = 0; e < wi.entityCount(); ++e) appendInstructionEntity(wi, e, record);
            record.setMarkedGoal(wi.markedGoal());
            record.setGoal(wi.goal());
            record.setPathVariables(wi.pathVariables());
            record.forbidden = wi.forbidden;
            parkSubproofInstruction(mb, arena, StrSpan(canonicalGate), validityName, record);
        }

/// @brief Open the boundary subproof of one implication entity of an
        ///        integration instruction — Case A of `prepareIntegrationCore2`.
        ///
        /// @details
        /// The one opening path of an implication element. In order:
        /// 0. Settled goals: in a block whose own goals are all proved
        ///    (`ownGoalsSettled`) nothing is opened, prepared or parked:
        ///    `Refused` (D-792).
        /// 1. Known part: the clean (u_-stripped) signature that is already a
        ///    known statement at the preparing scope, up to the scope's
        ///    complete classes (I-254), needs no subproof under any goal.
        ///    Outside goal-carrying openings (`!embedGoal`) and primed
        ///    contradiction blocks (`!primedForContradiction`), also refuses a
        ///    bare implication whose negation is already known at or above the
        ///    preparing scope (`elementKnownAtOrAbove`) and skips opening a bare
        ///    `main_boundary_<payload>` scope (returning `Prepared` without
        ///    minting a prepared key) while the matching self-goal subproof
        ///    `main_boundary_<payload>_subproof_<payload>` is already open.
        /// 2. Prepared gate: the scope payload — `<rootGoal>_subproof_<clean>`
        ///    on main when a root goal drives the integration, the bare clean
        ///    signature otherwise — that is already prepared at the scope
        ///    (canonically, through the prepared-template index) is not
        ///    opened again. For a @p continuation a preparation at a
        ///    strict ancestor counts too (`canonicalTemplatePresentAtOrAbove`,
        ///    D-572).
        /// Superseded candidate: with @p candidate set, the implication is
        /// not opened (`Refused`, nothing minted) when every and of @p wi
        /// listing it that holds the candidate has, at the candidate's
        /// position, a value known at the scope that is not class-equal to
        /// the candidate (`candidateSupersededAtOpening`).
        /// Equal-input refusal applies only when the owning block has its
        /// induction-step hypothesis installed (recursionAuxyImplId != 0).
        /// A direct positive equality premise permits its exact input pair.
        /// Built-on-listed witness refusal (I-293) and ancestor self-nesting
        /// refusal (`ScopeSyntax::insideProofOfImplication`, refusing re-opening
        /// inside a subproof or positive-product `contradiction_<cleanSignature>`
        /// scope for the same signature) also precede the gate.
        /// 3. Gate (D-406): for every and of @p wi
        ///    that lists the implication, each gate element
        ///    (`isSubproofGateElement`) must be known at the scope or an
        ///    ancestor (`elementKnownAtOrAbove`), and each open gate
        ///    element (`isOpenGateElement`) for some values of its open
        ///    variables (`openElementKnownAtOrAbove`,
        ///    D-641). The first unknown one, in
        ///    instruction order, parks the implication in
        ///    `rejectedMapSubproof` (`parkImplicationSubproof`); the drain of
        ///    known-row arrivals reopens it through this function.
        /// 4. Opening: mint the prepared key, push the scope
        ///    `<validityName>_boundary_<payload>`, record the
        ///    expansion-for-integration origin, then add every renamed premise
        ///    at the new scope as status 0 with its premise-element origin and
        ///    the renamed head as status 2.
        /// 5. Reductio: a bare numbered implication (no embedded goal)
        ///    outside a primed contradiction block also gets its reductio
        ///    beside the subproof, `contradiction_!(<compact>)` at the same
        ///    scope (`prepareNegatedCompoundContradiction`); its discharge
        ///    writes the negated compact there, and
        ///    `retireSettledImplicationSubproofs` retires the subproof
        ///    (D-532).
        ///
        /// A goal embedded in the payload lets a later disproof of that goal
        /// enumerate and wipe the scope (`splitSubproofPayload`); deeper
        /// scopes need no embedding because they ride their main-level
        /// ancestor's subtree wipe.
        ///
        /// @param wi            Rewritten integration instruction (replacement
        ///                      map and canonical admission text already
        ///                      applied); read only.
        /// @param entity        Index of the implication entity in @p wi:
        ///                      category `implication`, every signature
        ///                      argument `u_`-prefixed.
        /// @param mb            Owning block; receives the prepared key, the
        ///                      scope and its seeded statements.
        /// @param validityName  Registered preparing scope.
        /// @param rootGoal      The goal whose integration drives this call
        ///                      (verbatim), or empty for statement-driven
        ///                      preparation.
        /// @param continuation  Whether the call replays a stored instruction
        ///                      after a marker fill
        ///                      (`IntegrationProcessor::prepareIntegrationCore2`).
        /// @param primeReductio Whether a non-embedded numbered `(implication...)`
        ///                      subproof also primes a companion
        ///                      `contradiction_!(<compact>)` reductio beside it
        ///                      (pass `false` for goal-driven subproofs inside
        ///                      non-`main` scopes such as `_if_` scopes).
        /// @param candidate     The name the continuation's fill wrote for the
        ///                      marker (`u_` stripped), or empty: the
        ///                      superseded check is then off; it is off in
        ///                      a block primed for contradiction too.
        /// @return `Known`, `Prepared`, `Refused`, `Parked` or `Opened` (see
        ///         `ImplicationSubproofOutcome`).
        /// @invariant Asserts the entity contract of @p entity; every string
        ///            it builds rides its own string-scratch scope, rewound on
        ///            return.
        /// @see prepareIntegrationCore2 and revisitRejectedSubproof (the
        ///      callers), compactKnownUpToEquality,
        ///      canonicalTemplatePresent, renamingChain2Scratch,
        ///      expandSignatureForIntegrationScratch,
        ///      prepareNegatedCompoundContradiction.
ImplicationSubproofOutcome openImplicationSubproof(const WorkInstruction& wi,
            int32_t entity, Memory& mb, StrSpan validityName, StrSpan rootGoal,
            bool continuation = false, bool primeReductio = true, StrSpan candidate = StrSpan());

/// @brief Tier-2 inner twin of @ref openImplicationSubproof sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Opens the subproof scope and pushes premise/goal seed deposits plus any reductio priming onto `*activeWorkQueueSlot()` without creating a top-level work queue. Also applies bare-refuted opening refusal (`elementKnownAtOrAbove`) and open self-goal duplicate suppression (`main_boundary_<payload>` skipped as `Prepared` while `main_boundary_<payload>_subproof_<payload>` is open) outside goal-carrying openings and primed contradiction blocks.
/// @param wi            Work instruction holding compiled entity specs.
/// @param entity        Index of the `implication` entity in @p wi.
/// @param mb            Owning logic block.
/// @param validityName  Parent scope spelling.
/// @param rootGoal      Goal spelling associated with the subproof, or empty.
/// @param continuation  Continuation flag from prior admission steps.
/// @param primeReductio Whether to prime a sibling reductio contradiction scope on `main`.
/// @param candidate     The name the continuation's fill wrote for the marker (`u_` stripped), or empty: the superseded check is then off.
/// @return Outcome indicating whether the subproof was opened, already present, or refused.
/// @invariant Zero heap allocation; pushes seed deposits onto active work queue.
/// @see openImplicationSubproof, prepareNegatedCompoundContradictionNoDrain, StatementMemory::drainWorkQueue.
ImplicationSubproofOutcome openImplicationSubproofNoDrain(const WorkInstruction& wi,
            int32_t entity, Memory& mb, StrSpan validityName, StrSpan rootGoal,
            bool continuation = false, bool primeReductio = true, StrSpan candidate = StrSpan());

/// @brief Contradiction-based integration of a negated compound
        ///        compact — mint a `contradiction_`-marked child scope and seed
        ///        it with the positive compact.
        ///
        /// @details
        /// The GL-native proof of a negated compound is reductio: assume the
        /// positive compact `(X[args])` as a status-0 statement in a
        /// dedicated child scope whose payload is `contradiction_!(X[args])`,
        /// pushed on @p validityName. The standard consumption machinery
        /// decomposes the seed (existence-bodied → witness facts, AND-bodied
        /// → conjuncts, implication-bodied → installed rule) and derives
        /// forward; when a contradiction fires at the scope,
        /// `dischargeContradictionScopes` emits the negated compact at the
        /// scope's parent and wipes the scope. No template is instantiated
        /// for the negated form — the polarity travels with the expression.
        /// Or-bodied compacts are never passed (all-branch refutation
        /// semantics; see the intercept comment).
        ///
        /// Three callers: the revival of a parked negated-premise reductio
        /// (`revisitRejectedSubproof`); the negated-compound intercept of
        /// `IntegrationProcessor::prepareIntegration` (a negated compound
        /// to be proved; one that holds a demand marker is a demand text
        /// and is not passed,
        /// D-1115); and
        /// `openImplicationSubproof`, which primes the
        /// reductio of every bare numbered implication subproof it opens
        /// outside a primed contradiction block: a counterexample at the
        /// parent then writes the negated compact there, and
        /// `retireSettledImplicationSubproofs` retires the subproof
        /// (D-532).
        ///
        /// Idempotence gates, in order: the product already `registered` at
        /// @p validityName or at `"main"` (nothing to prove); the scope
        /// payload already minted in `integrationPrepared` at
        /// @p validityName (the scope exists or was already discharged).
        /// The scope is minted and seeded by the shared core
        /// `mintContradictionScope`, which the step-head reductio
        /// (`prepareStepHeadContradiction`) uses too.
        ///
        /// Never reached in compressor mode (asserted): a compressor node
        /// proves its head directly and opens no reductio
        /// (D-695).
        ///
        /// The seed's history row is `task formulation` (empty antecedents)
        /// at the contradiction scope — the primed-`__contradiction__` seed
        /// contract. The mail-side origin mirror rides `addMailOutOrigin`
        /// (origins are all-scopes per I-26); the statement itself is NOT
        /// mailed (statements are main-only per I-26).
        ///
        /// @param expression   The negated compact `!(X[args])` (span over a
        ///                     caller-stable buffer).
        /// @param mb           The owning LB.
        /// @param validityName The parent scope for the contradiction scope.
        /// @invariant Heap-free; interner mints only behind the non-minting
        ///            probes; single-threaded call context (admission seeding
        ///            seams).
        /// @see IntegrationProcessor::prepareIntegration and
        ///      openImplicationSubproof — the callers;
        ///      dischargeContradictionScopes — the discharge half;
        ///      contradictionScopeProductView — the payload parser;
        ///      retireSubproofReductios — the reductio's end with its
        ///      subproof.
void prepareNegatedCompoundContradiction(StrSpan expression,
            Memory& mb,
            StrSpan validityName);

/// @brief Tier-2 inner twin of @ref prepareNegatedCompoundContradiction sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Mints the `contradiction_` scope and queues the positive-compact seed deposit onto `*activeWorkQueueSlot()` without creating a top-level work queue.
/// @param expression   The negated compact `!(X[args])`.
/// @param mb           The owning logic block.
/// @param validityName Parent scope for the contradiction scope.
/// @return Nothing.
/// @invariant Heap-free; requires an active work queue on the worker slot when opening a scope.
/// @see prepareNegatedCompoundContradiction, openImplicationSubproofNoDrain, StatementMemory::drainWorkQueue.
void prepareNegatedCompoundContradictionNoDrain(StrSpan expression,
            Memory& mb,
            StrSpan validityName);

/// @brief Contradiction-based integration of a positive compound compact —
        ///        mint a `contradiction_(<expr>)`-marked child scope and seed it
        ///        with `!(<expr>)` as a forced conjecture premise.
        ///
        /// @details
        /// Symmetric twin of `prepareNegatedCompoundContradiction` for a
        /// positive implication-defined compound `(X[args])` missed as a goal
        /// near-miss: assumes its negation `!(X[args])` as a status-0 premise
        /// (`conjecturePremise = true`) inside a dedicated child scope whose
        /// payload is `contradiction_(X[args])`, pushed on @p validityName. When
        /// a contradiction fires inside that scope, `dischargeContradictionScopes`
        /// emits `(X[args])` at @p validityName and wipes the scope.
        ///
        /// Idempotence gates: no-op when `elementKnownAtOrAbove(expression)` already
        /// holds at @p validityName, or when `contradiction_(X[args])` is already
        /// minted in `integrationPrepared` at @p validityName. Never reached in
        /// compressor mode or under restricted scopes (asserted), and never
        /// with a demand text: @p expression holds no demand marker
        /// (`exprHoldsMarker`, asserted,
        /// D-1115).
        ///
        /// @param expression   The positive compound `(X[args])` (span over a
        ///                     caller-stable buffer).
        /// @param mb           The owning LB.
        /// @param validityName The parent scope for the contradiction scope.
        /// @return Nothing.
        /// @invariant Heap-free; interner mints only behind the non-minting
        ///            probes; copies spans across NameMap mints (`I-3`).
        /// @see prepareNegatedCompoundContradiction,
        ///      IntegrationProcessor::prepareGoalNearMissImplicationReductios,
        ///      GoalProcessor::dischargeContradictionScopes.
void preparePositiveCompoundContradiction(StrSpan expression,
            Memory& mb,
            StrSpan validityName);

/// @brief Park the reductio of a negated hypothesis premise under its first
///        positive premise not yet known, or report that every positive
///        premise is known.
///
/// @details
/// The gates are the hypothesis's fully bound positive premises
/// (`IntegrationProcessor::prepareHypothesisPremise` selects them). The
/// first gate not known at @p validityName or an ancestor
/// (`elementKnownAtOrAbove`, up to the scope's classes) keys the park: the
/// key is that gate's text normalized through the scope's complete classes
/// (`canonicalAdmissionText`), as for an implication park, and the record
/// is one entity of category `reductio` whose signature is @p negated and
/// whose elements are all gates. The record is filed in
/// `rejectedMapSubproof` through the canonical read-modify-write, which
/// deduplicates a repeated park; the arrival drain revives it
/// (`revisitRejectedSubproof`), which re-runs this check and opens the
/// reductio once every gate is known
/// (I-326).
///
/// @param negated      The negated premise `!(X[args])` (span over a
///                     caller-stable buffer).
/// @param gates        The positive gates (spans over caller-stable
///                     buffers).
/// @param gateN        Their number; zero means nothing to wait for.
/// @param mb           Owning block.
/// @param validityName Registered preparing scope (the park scope).
/// @return True when the reductio parked; false when every gate is known.
/// @invariant Opens no scope; mints only the park key and its record.
/// @see prepareNegatedCompoundContradiction, revisitRejectedSubproof,
///      IntegrationProcessor::prepareHypothesisPremise.
bool deferPremiseReductio(StrSpan negated, const StrSpan* gates,
            int32_t gateN, Memory& mb, StrSpan validityName) {
            assert(negated.len >= 2 && negated.ptr[0] == '!' && negated.ptr[1] == '('
                && "deferPremiseReductio: input must be a negated compact");
            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0 && "deferPremiseReductio: expected a registered scope");
            int32_t unknown = 0;
            while (unknown < gateN
                && equivalenceQueries.elementKnownAtOrAbove(gates[unknown], scopeId, mb))
                ++unknown;
            if (unknown == gateN) return false;

            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const ScratchString canonicalGate =
                canonicalTemplates.canonicalAdmissionText(mb, gates[unknown], scopeId, strings, true);
            parkSingleEntitySubproof(mb, arena, StrSpan(canonicalGate), validityName,
                                     kReductioParkCategory, negated, gates, gateN);
            return true;
        }

/// @brief Step-head reductio of an induction step block: mint the scope
///        `main_boundary_contradiction_<head>` and assume the negated head
///        there.
///
/// @details
/// A weak or strong step block whose head is a positive existence
/// (`IntegrationProcessor::stepHeadTakesReductio`) also tries to prove its
/// head by contradiction. The scope with payload `contradiction_<head>`,
/// pushed on `main`, assumes `!<head>` as a status-0 statement with a
/// `task formulation` row (the shared core `mintContradictionScope`, the
/// same steps as the reductio of a negated compound). When a contradiction
/// fires there, `GoalProcessor::dischargeContradictionScopes` writes the
/// head at `main` with a `contradiction` row, and the block's goal closes
/// the normal way. The scope is registered for the contradiction-scope
/// demand like every reductio (D-560), and its id is recorded in
/// `Memory::stepHeadContradictionScope`: from then on
/// `IntegrationProcessor::prepareHypothesisPremise` prepares every negated
/// compound premise of the hypothesis at this scope as well as at `main`.
/// Called once per step block, from the block's setup task in
/// `ProofGridBuilder::recordTheoremSeeding`, before the hypothesis install,
/// whose premise preparation must find the scope
/// (D-1014).
///
/// @param head The block's head `(X[args])` exactly as its goal is seeded
///             (span over a caller-stable buffer).
/// @param mb   The step block.
/// @return Nothing.
/// @invariant The block is a weak or strong step block, @p head is a
///            positive compact, the block has no step-head scope yet, the
///            batch is no compressor batch, and the scope is new (all
///            asserted). Heap-free; single-threaded block setup.
/// @see IntegrationProcessor::stepHeadTakesReductio, mintContradictionScope,
///      prepareNegatedCompoundContradiction,
///      GoalProcessor::dischargeContradictionScopes.
void prepareStepHeadContradiction(StrSpan head, Memory& mb);

private:
/// @brief Mint a contradiction scope for a product under a parent scope and
///        assume the product's negation there — the shared core of the
///        negated-compound reductio and the step-head reductio.
///
/// @details
/// The scope's payload is `contradiction_<product>`, pushed on
/// @p parentScope; the scope proves @p product and assumes its negation
/// (D-1014). Once per payload at a scope: when
/// `integrationPrepared` already holds the payload at @p parentScope (up to
/// the scope's classes, `canonicalTemplatePresent`), the scope exists or was
/// already discharged, and the call is a defined no-op returning 0.
/// Otherwise the payload is recorded in `integrationPrepared`, the scope is
/// minted and its canonical classes initialized, the scope is registered for
/// the contradiction-scope demand (`LbMemory::contradictionScopes`, D-560),
/// and the assumption — @p product with a leading `!` stripped, otherwise
/// with `!` prefixed — is queued on the caller's active work queue
/// (`activeWorkQueueSlot`, asserted) as a deposit at the scope with status 0,
/// the block's level and a `task formulation` row (empty antecedents), the
/// primed-`__contradiction__` seed contract; the caller drains the queue. Under `trackHistory` the row is
/// written to the block's history and mirrored to the outgoing mail's
/// history (origins are all-scopes, I-26); the statement itself is not
/// mailed.
///
/// @param product     The scope's product, `!(X[args])` or `(X[args])`
///                    (span over a caller-stable buffer).
/// @param mb          The owning block.
/// @param parentScope The scope the contradiction scope is pushed on (span
///                    over a caller-stable buffer).
/// @return The id of the minted scope; 0 when the payload was already
///         prepared at @p parentScope.
/// @invariant @p product is a compact or a negated compact (asserted) and
///            holds no demand marker (`exprHoldsMarker`, asserted): a
///            reductio assumes a statement, never a demand text
///            (D-1115).
///            Heap-free; interner mints only behind the non-minting probes;
///            single-threaded call context.
/// @see prepareNegatedCompoundContradiction, prepareStepHeadContradiction,
///      GoalProcessor::contradictionScopeProductView.
NameId mintContradictionScope(StrSpan product, Memory& mb, StrSpan parentScope);

public:
/// @brief Category of a parked negated-premise reductio record in
///        `rejectedMapSubproof`.
static constexpr const char* kReductioParkCategory = "reductio";

/// @brief Category of a parked contradiction-scope demand candidate in
///        `rejectedMapSubproof` (D-560).
static constexpr const char* kContradictionDemandParkCategory = "contradiction_demand";

/// @brief Category of a premise parked until its partner premises hold: a
///        positive induction-hypothesis premise waiting for a joint instance
///        of the hypothesis's other premises (D-730), or a
///        determined compound premise of a goal's matched chain waiting for
///        the chain's determined atomic premises (D-731).
static constexpr const char* kJointParkCategory = "hypothesis_joint";

/// @brief Category of an integration instruction parked until the operator
///        output its consumers wait for is known
///        (D-784).
static constexpr const char* kOutputParkCategory = "operator_output";

/// @brief File a prepared work-instruction record in `rejectedMapSubproof`
///        under `(canonicalGate, validityName)` via deduplicating read-modify-write.
/// @details Mints the template/scope key `(canonicalGate, validityName)` into
///          `mb.templateInterner` and `mb.nameMap`, loads the existing run of
///          `mb.overallHashMemory.rejectedMapSubproof` into an `ArenaIntegrationMap`,
///          emplaces @p record into `mb.valueInterner`, and writes back to cold
///          storage only when a new entry was added.
/// @param mb            Owning memory block holding interners and `rejectedMapSubproof`.
/// @param arena         Scratch arena hosting the temporary `ArenaIntegrationMap`.
/// @param canonicalGate Canonicalized clean gate text keying the park run.
/// @param validityName  Registered preparing scope spelling.
/// @param record        Fully populated `WorkInstruction` record to park.
/// @return True when @p record was newly inserted; false when already present.
/// @invariant Mints key into `templateInterner`/`nameMap` and new records into
///            `valueInterner`; preserves existing entries in insertion order.
/// @see parkSingleEntitySubproof, parkImplicationSubproof, parkUnprovedOutput.
static bool parkSubproofInstruction(Memory& mb, ScratchArena& arena, StrSpan canonicalGate,
            StrSpan validityName, const WorkInstruction& record) {
            const int64_t pk = mintTemplateKey(mb.templateInterner, mb.nameMap, canonicalGate, validityName);
            ArenaIntegrationMap parks(&arena, &mb.valueInterner);
            parks.buildFromCold(mb.overallHashMemory.rejectedMapSubproof, pk);
            const int32_t before = parks.entries.size();
            parks.findOrEmplaceWork(record, mb.valueInterner);
            if (parks.entries.size() != before) {
                parks.writeToCold(mb.overallHashMemory.rejectedMapSubproof, pk);
                return true;
            }
            return false;
        }

/// @brief Build a single-entity `WorkInstruction` record and park it in
///        `rejectedMapSubproof` under `(canonicalGate, validityName)`.
/// @details Constructs a `WorkInstruction` on @p arena with one committed entity
///          having @p category, @p signature, zero defined set and arity, and all
///          @p elementCount spans from @p elements, sets @p markedGoal and @p goal,
///          and delegates storage deduplication to `parkSubproofInstruction`.
/// @param mb            Owning memory block holding interners and `rejectedMapSubproof`.
/// @param arena         Scratch arena hosting the temporary `WorkInstruction` and map.
/// @param canonicalGate Canonicalized clean gate text keying the park run.
/// @param validityName  Registered preparing scope spelling.
/// @param category      Non-null null-terminated entity category tag.
/// @param signature     Entity signature span (may be empty).
/// @param elements      Gate or premise element spans (length >= @p elementCount).
/// @param elementCount  Positive count of elements to attach to the entity.
/// @param markedGoal    Optional marked goal span stored on the record.
/// @param goal          Optional un-marked goal span stored on the record.
/// @return True when the constructed record was newly inserted; false if already present.
/// @invariant Asserts @p category != nullptr and @p elementCount > 0; preserves existing
///            entries under `(canonicalGate, validityName)` in insertion order.
/// @see parkSubproofInstruction, deferPremiseReductio, deferContradictionDemand,
///      IntegrationProcessor::deferHypothesisPremiseForJointMatch,
///      IntegrationProcessor::deferNecessityPremise.
static bool parkSingleEntitySubproof(Memory& mb, ScratchArena& arena, StrSpan canonicalGate,
            StrSpan validityName, const char* category, StrSpan signature,
            const StrSpan* elements, int32_t elementCount,
            StrSpan markedGoal = StrSpan("", 0), StrSpan goal = StrSpan("", 0)) {
            assert(category != nullptr && elementCount > 0);
            WorkInstruction record(&arena);
            const int32_t mark = record.elemMark();
            for (int32_t i = 0; i < elementCount; ++i) record.addElement(elements[i]);
            record.commitEntity(StrSpan(category, static_cast<int32_t>(std::strlen(category))),
                                signature, StrSpan("", 0), 0, mark);
            record.setMarkedGoal(markedGoal);
            record.setGoal(goal);
            return parkSubproofInstruction(mb, arena, canonicalGate, validityName, record);
        }

/// @brief The verdict on one contradiction-scope demand candidate
///        (D-560).
enum class ContradictionDemandVerdict {
    /// The candidate's one unknown compound is to be integrated at the scope.
    Ready,
    /// The candidate waits in `rejectedMapSubproof` for a statement.
    Parked,
    /// The candidate can never become the scope's contradiction, or its rule
    /// fires without help.
    Dropped
};

/// @brief Whether a premise is a positive registry compound of category
///        `and` — the only premise a contradiction-scope demand integrates
///        (D-560).
///
/// @details
/// A negated premise, an operator the registry does not compile and an
/// entity of any other category (atomic, existence, or, implication) is not
/// demandable: only an and carries the integration rules and gate elements
/// the demand relies on.
///
/// @param premise Premise text, clean or `u_`-prefixed; only the sign and the
///                operator name are read.
/// @return True iff @p premise is positive and its operator compiles to an
///         entity of category `and`.
/// @invariant Pure; allocates nothing.
/// @see deferContradictionDemand, compoundGateElements.
bool isDemandableCompound(StrSpan premise) const {
            if (premise.len == 0 || premise.ptr[0] != '(') return false;
            const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(premise));
            return entity != nullptr && entity->category == EntityCategory::And;
        }

/// @brief The gate elements of an and compound instance, as the clean
///        statements they wait for (D-560).
///
/// @details
/// The compiled entity's elements name its signature tokens. Each token is
/// replaced by `u_` and the instance's argument at the same position; an
/// element that then passes `isSubproofGateElement` is a gate, and its clean
/// form (the `u_` prefixes removed) is the statement it waits for — the gate
/// elements the and's integration instruction carries (D-406).
///
/// @param compound Clean instance `(X[args])` of an and entity
///                 (`isDemandableCompound`, asserted).
/// @param strings  String-scratch arena receiving the texts; the caller's
///                 frame keeps them.
/// @param gates    Receives the gate statements.
/// @param cap      Capacity of @p gates; more gates assert.
/// @return The number of gate elements.
/// @invariant Zero heap; mints nothing.
/// @see isSubproofGateElement, deferContradictionDemand.
int32_t compoundGateElements(StrSpan compound, ScratchArena& strings,
            StrSpan* gates, int32_t cap) const {
            assert(isDemandableCompound(compound)
                && "compoundGateElements: expected an instance of an and entity");
            const StaticLogicalEntity* entity = definitions.staticImage().compiledEntity(extractExpressionUniversalSpan(compound));
            StrSpan signatureArgs[ExecutionParameters::MAX_ARITY];
            const int32_t signatureN = getArgsSpans(entity->signature, signatureArgs,
                ExecutionParameters::MAX_ARITY);
            StrSpan instanceArgs[ExecutionParameters::MAX_ARITY];
            const int32_t instanceN = getArgsSpans(compound, instanceArgs, ExecutionParameters::MAX_ARITY);
            assert(signatureN == instanceN
                && "compoundGateElements: the instance's arity differs from its definition");
            // Each signature token becomes the instance's argument, `u_`-prefixed
            // as in the rewritten integration instruction.
            StrReplacement rename[ExecutionParameters::MAX_ARITY];
            for (int32_t a = 0; a < signatureN; ++a)
                rename[a] = { signatureArgs[a], StrSpan(concatScratch(strings, { StrSpan("u_", 2), instanceArgs[a] })) };
            int32_t gateN = 0;
            for (const StrSpan element : entity->elements) {
                const ScratchString renamed = replaceKeysScratch(strings, element, rename, signatureN);
                if (!isSubproofGateElement(StrSpan(renamed), definitions)) continue;
                assert(gateN < cap && "compoundGateElements: more gate elements than the caller's capacity");
                gates[gateN++] = StrSpan(gl::DefinitionExpansion::removeUPrefixScratch(strings, StrSpan(renamed)));
            }
            return gateN;
        }

/// @brief Decide one contradiction-scope demand candidate: demand its one
///        unknown compound, park it under what it waits for, or drop it
///        (D-560).
///
/// @details
/// The candidate is a rule whose head negates a fact visible at the
/// contradiction scope @p scopeId, every premise fully bound by that match
/// (@p premises, clean, in chain order). In order:
/// 1. Every premise known at the scope or an ancestor
///    (`elementKnownAtOrAbove`, up to the scope's classes): dropped, since the
///    rule fires without help.
/// 2. Exactly one premise unknown and it is a demandable compound
///    (`isDemandableCompound`): the gate. The first gate element
///    (`compoundGateElements`) not known at the scope or an ancestor parks
///    the candidate. With every gate element known, at least one must be
///    known at the scope itself (`compactKnownUpToEquality`, through the
///    scope's classes); otherwise, and for a compound without gate elements,
///    the candidate is dropped: a compound whose gate holds only above the
///    scope cannot become this scope's contradiction. Otherwise the candidate
///    is ready and @p readyIndex names the compound.
/// 3. Otherwise the candidate parks under its first unknown premise that is
///    not a demandable compound, the premise ordinary derivation must supply,
///    or under the first unknown premise when every unknown one is a
///    compound.
/// A park files one record of category `contradiction_demand` whose elements
/// are the premises, keyed by the awaited statement normalized through the
/// scope's complete classes (`canonicalAdmissionText`), through the canonical
/// read-modify-write that deduplicates a repeated park; the arrival drain's
/// revival (`revisitRejectedSubproof`) calls this function again.
///
/// @param premises   Clean fully bound premises (spans over caller-stable
///                   buffers).
/// @param premiseN   Their number, at least one.
/// @param mb         Owning block.
/// @param scopeId    The contradiction scope.
/// @param readyIndex Receives the compound's index on a ready verdict, else
///                   `-1`.
/// @return The verdict.
/// @invariant Opens no scope; a park mints only its key and its record.
/// @see isDemandableCompound, compoundGateElements, revisitRejectedSubproof,
///      ContradictionDemand::drainContradictionDemands.
ContradictionDemandVerdict deferContradictionDemand(const StrSpan* premises, int32_t premiseN, Memory& mb, NameId scopeId, int32_t& readyIndex) {
            assert(premiseN >= 1 && premiseN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                && "deferContradictionDemand: a candidate has one to MAX_ADMISSION_KEY_ELEMENTS premises");
            assert(scopeId != 0 && scopeId != NameMap::MAIN_ID
                && "deferContradictionDemand: expected a contradiction scope");
            readyIndex = -1;
            int32_t unknown[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
            int32_t unknownN = 0;
            for (int32_t p = 0; p < premiseN; ++p)
                if (!equivalenceQueries.elementKnownAtOrAbove(premises[p], scopeId, mb)) unknown[unknownN++] = p;
            if (unknownN == 0) return ContradictionDemandVerdict::Dropped;

            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            // copyFrom (I-3): the park below mints, and the scope text is read
            // across it.
            const StrSpan scopeView = mb.nameMap.decodeView(scopeId);
            const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            StrSpan awaited;
            if (unknownN == 1 && isDemandableCompound(premises[unknown[0]])) {
                StrSpan gates[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                const int32_t gateN = compoundGateElements(premises[unknown[0]], strings, gates,
                    ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
                if (gateN == 0) return ContradictionDemandVerdict::Dropped;
                int32_t missing = 0;
                while (missing < gateN
                    && equivalenceQueries.elementKnownAtOrAbove(gates[missing], scopeId, mb))
                    ++missing;
                if (missing == gateN) {
                    bool atScope = false;
                    for (int32_t g = 0; g < gateN && !atScope; ++g)
                        atScope = equivalenceQueries.compactKnownUpToEquality(gates[g], StrSpan(scope), mb);
                    if (!atScope) return ContradictionDemandVerdict::Dropped;
                    readyIndex = unknown[0];
                    return ContradictionDemandVerdict::Ready;
                }
                awaited = gates[missing];
            } else {
                int32_t wait = unknown[0];
                for (int32_t u = 0; u < unknownN; ++u) {
                    if (isDemandableCompound(premises[unknown[u]])) continue;
                    wait = unknown[u];
                    break;
                }
                awaited = premises[wait];
            }

            const ScratchString canonical =
                canonicalTemplates.canonicalAdmissionText(mb, awaited, scopeId, strings, true);
            parkSingleEntitySubproof(mb, arena, StrSpan(canonical), StrSpan(scope),
                                     kContradictionDemandParkCategory, StrSpan("", 0), premises, premiseN);
            return ContradictionDemandVerdict::Parked;
        }

/// @brief Stage a ready contradiction-scope demand for the demand drain
///        (D-560).
///
/// @details
/// The compound is interned in the block's template interner, the id space of
/// admission and park templates, so no statement id is minted for it; the
/// drain integrates it at the scope.
///
/// @param mb       Owning block.
/// @param compound Clean compound text.
/// @param scopeId  The contradiction scope.
/// @return Nothing.
/// @invariant Appends to `pendingContradictionDemands` only.
/// @see deferContradictionDemand, ContradictionDemand::drainContradictionDemands.
static void stageContradictionDemand(Memory& mb, StrSpan compound, NameId scopeId) {
            assert(scopeId != 0 && scopeId != NameMap::MAIN_ID
                && "stageContradictionDemand: expected a contradiction scope");
            mb.pendingContradictionDemands.push_back(
                packStatementKey(mb.templateInterner.encode(compound), scopeId));
        }


private:
/// @brief Move one park to its canonical gate key
        ///        (D-406).
        ///
        /// @details
        /// The key's clean gate text is normalized through the complete
        /// classes of its park scope; an unchanged text keeps the key.
        /// Otherwise the key's records move, verbatim, to the canonical key:
        /// they are read in decoded order, the old key is erased, and each
        /// record is merged into the canonical key's run through the
        /// read-modify-write, which deduplicates records already parked
        /// there. Only the key moves; a record keeps the instruction's own
        /// text, which the and's integration rule expects.
        ///
        /// @param key Packed `(gate template, park scope)` key with records.
        /// @param mb  Owning block.
        /// @return The key that now holds the records (== @p key when it was
        ///         already canonical).
        /// @invariant Records are never rewritten.
        /// @see parkImplicationSubproof, drainSubproofArrivals.
int64_t rekeySubproofPark(int64_t key, Memory& mb) {
            auto& parks = mb.overallHashMemory.rejectedMapSubproof;
            assert(parks.lookup(key) != 0 && "rekeySubproofPark: key carries no park");
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), textFrame(strings);
            const StatementKey owner = Codec<StatementKey>::decode(key);
            const StrSpan gateView = mb.templateInterner.decodeView(owner.orig);
            const ScratchString gate = ScratchString::copyFrom(strings, gateView.ptr, gateView.len);
            const ScratchString canonical =
                canonicalTemplates.canonicalAdmissionText(mb, StrSpan(gate), owner.validity, strings, true);
            if (equalSpans(StrSpan(canonical), StrSpan(gate))) return key;
            const StrSpan scopeView = mb.nameMap.decodeView(owner.validity);
            const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            ArenaIntegrationMap moved(&arena, &mb.valueInterner);
            moved.buildFromCold(parks, key);
            int32_t n = 0;
            const int32_t* order = moved.sortedIndexArray(n);
            parks.eraseBlobIf([key](int64_t k) { return k == key; });
            const int64_t target = mintTemplateKey(mb.templateInterner, mb.nameMap,
                StrSpan(canonical), StrSpan(scope));
            mergeIntegrationMapEntries(parks, target, moved, order, n, arena, mb.valueInterner);
            return target;
        }

public:
/// @brief Erase the parks a disproved main goal owns
        ///        (D-406).
        ///
        /// @details
        /// A main-level park records the goal whose integration parked it.
        /// When that goal is disproved its machinery is dead: every record at
        /// a main key whose marked goal is @p goal is removed, a key left
        /// without records is erased, and the other keys are rewritten with
        /// their surviving records. Keys are visited in decoded order.
        ///
        /// @param mb   Owning block.
        /// @param goal Verbatim text of the disproved main goal.
        /// @invariant Touches only main-scope keys; other goals' records stay.
        /// @see drainDisprovedGoals, revisitRejectedSubproof.
void eraseGoalSubproofParks(Memory& mb, StrSpan goal) {
            auto& parks = mb.overallHashMemory.rejectedMapSubproof;
            if (parks.empty()) return;
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> keys(&arena, &dirty);
            for (int32_t id = 1; id <= parks.count(); ++id) {
                const int64_t key = parks.keyAt(id);
                if (parks.lookup(key) == 0) continue;
                if (Codec<StatementKey>::decode(key).validity == NameMap::MAIN_ID) keys.push_back(key);
            }
            PagedVector<int64_t> ordered(&arena, &dirty);
            gl::sortTemplateKeysDecoded(mb, arena, keys, ordered);
            for (int32_t i = 0; i < ordered.size(); ++i) {
                rewriteIntegrationMapKey(parks, ordered[i], arena, mb.valueInterner, /*preserveValues=*/false,
                    [&](const ArenaIntegrationMap& snapshot, int32_t entryIdx, const WorkInstruction&) {
                        return !equalSpans(mb.valueInterner.decodeView(snapshot.entries[entryIdx].markedGoalId), goal);
                    },
                    [](int32_t) { return true; });
            }
        }

/// @brief Erase the parks a retired induction hypothesis owns.
        ///
        /// @details
        /// When the usefulness test finds that a weak step block's hypothesis
        /// can never fire (`InductionUsefulness::retireDeadHypothesis`), the
        /// parks made only for it go:
        /// - the hypothesis's joint premise parks (D-730): the records of
        ///   category `kJointParkCategory` without a goal. The hypothesis
        ///   route (`IntegrationProcessor::deferHypothesisPremiseForJointMatch`)
        ///   parks without one; the goal-necessity check (D-731,
        ///   `IntegrationProcessor::deferNecessityPremise`) parks the block's
        ///   own goal-chain premises under the same category with their goal
        ///   (asserted there), and those stay;
        /// - its negated-premise reductio parks (category
        ///   `kReductioParkCategory`, I-326): only `deferPremiseReductio`
        ///   writes the category, called by
        ///   `IntegrationProcessor::prepareHypothesisPremise` and by the
        ///   revisit that re-parks such a record; none carries a goal
        ///   (asserted);
        /// - every record whose original goal is one of the hypothesis's own
        ///   goals (`CanonicalTemplateMatcher::retiredHypothesisGoal`, the
        ///   subproof parks of its premises' integration).
        ///
        /// A key left without records is erased, the other keys keep their
        /// surviving records. Keys of every scope are visited in decoded
        /// order.
        ///
        /// @param mb Owning block, whose hypothesis is retired (asserted).
        /// @return The number of records erased.
        /// @invariant Touches no record with a live goal and no record of
        ///            another category without a goal; heap-free.
        /// @see eraseGoalSubproofParks, revisitRejectedSubproof.
int32_t eraseRetiredHypothesisParks(Memory& mb) {
            assert(mb.hypothesisRetired && "eraseRetiredHypothesisParks: the block's hypothesis is retired");
            auto& parks = mb.overallHashMemory.rejectedMapSubproof;
            if (parks.empty()) return 0;
            ScratchArena& arena = workerGenScratch();
            ScratchScope frame(arena);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> keys(&arena, &dirty);
            for (int32_t id = 1; id <= parks.count(); ++id) {
                const int64_t key = parks.keyAt(id);
                if (parks.lookup(key) != 0) keys.push_back(key);
            }
            PagedVector<int64_t> ordered(&arena, &dirty);
            gl::sortTemplateKeysDecoded(mb, arena, keys, ordered);
            const StrSpan joint(kJointParkCategory, static_cast<int32_t>(std::strlen(kJointParkCategory)));
            const StrSpan reductio(kReductioParkCategory, static_cast<int32_t>(std::strlen(kReductioParkCategory)));
            int32_t erased = 0;
            for (int32_t i = 0; i < ordered.size(); ++i) {
                const NameId scope = Codec<StatementKey>::decode(ordered[i]).validity;
                erased += rewriteIntegrationMapKey(parks, ordered[i], arena, mb.valueInterner, /*preserveValues=*/false,
                    [&](const ArenaIntegrationMap&, int32_t, const WorkInstruction& record) {
                        if (equalSpans(record.category(0), reductio)) {
                            assert(record.goal().len == 0
                                && "eraseRetiredHypothesisParks: a premise-reductio park names no goal");
                            return false;
                        }
                        if (record.goal().len == 0) return !equalSpans(record.category(0), joint);
                        return !canonicalTemplates.retiredHypothesisGoal(mb, record.goal(), scope);
                    },
                    [](int32_t) { return true; });
            }
            return erased;
        }

private:
/// @brief Reopen the implications parked under one gate key once the
        ///        gate element is known (D-406).
        ///
        /// @details
        /// The revival of `rejectedMapSubproof`. A key without records (erased
        /// earlier in the same drain, or wiped with its scope) and a gate that
        /// is still not known at the park scope or an ancestor
        /// (`gateElementKnownAtOrAbove`: an open gate for some values of its
        /// open variables) are defined no-ops; the park stands.
        /// Otherwise the records are snapshotted in decoded order and the key
        /// is erased. A parked negated-premise reductio (category `reductio`)
        /// opens its `contradiction_` scope once every positive premise it
        /// waits for is known, else parks under the next unknown one
        /// (`deferPremiseReductio`). A parked contradiction-scope demand
        /// candidate (category `contradiction_demand`) is decided again
        /// (`deferContradictionDemand`), and a ready one is staged for the
        /// demand drain (`stageContradictionDemand`). A parked instruction
        /// waiting for an operator output (category `operator_output`)
        /// stays under the key for `IntegrationProcessor::reviveUnprovedOutputParks`
        /// (D-784). Each other record is
        /// then dropped when its original goal is one of a retired
        /// hypothesis's own goals (`CanonicalTemplateMatcher::retiredHypothesisGoal`),
        /// when its root goal is no
        /// longer a main-level goal or when one of its parent ands is itself
        /// known; every other record is handed to `openImplicationSubproof`
        /// exactly as stored, which opens it or parks it again under its next
        /// unknown gate element. The record keeps the instruction's own text
        /// (the text the and's integration rule was installed with), so the
        /// opened subproof proves the implication the and waits for; the
        /// checks inside the opening compare through the current classes.
        ///
        /// @param parkKey Packed `(gate template, park scope)` key.
        /// @param mb      Owning block.
        /// @invariant Never re-entered for the same key (asserted through
        ///            `subproofRevisitInProgress`); every walk follows the
        ///            decoded record order (I-84).
        /// @see drainSubproofArrivals, openImplicationSubproof,
        ///      parkImplicationSubproof, deferPremiseReductio.
void revisitRejectedSubproof(int64_t parkKey, Memory& mb) {
            auto& parks = mb.overallHashMemory.rejectedMapSubproof;
            if (parks.lookup(parkKey) == 0) return;
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), stringFrame(strings);
            const StatementKey key = Codec<StatementKey>::decode(parkKey);
            const StrSpan gateView = mb.templateInterner.decodeView(key.orig);
            const ScratchString gate = ScratchString::copyFrom(strings, gateView.ptr, gateView.len);
            if (!gateElementKnownAtOrAbove(StrSpan(gate), key.validity, mb)) return;

            auto& guard = mb.overallHashMemory.subproofRevisitInProgress;
            assert(!guard.contains(parkKey) && "revisitRejectedSubproof: re-entered for one key");
            guard.mint(parkKey);
            const StrSpan scopeView = mb.nameMap.decodeView(key.validity);
            const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
            ArenaIntegrationMap snapshot(&arena, &mb.valueInterner);
            snapshot.buildFromCold(parks, parkKey);
            int32_t n = 0;
            const int32_t* order = snapshot.sortedIndexArray(n);
            parks.eraseBlobIf([parkKey](int64_t k) { return k == parkKey; });

            // Instructions waiting for an operator output stay parked under
            // this key: `IntegrationProcessor::reviveUnprovedOutputParks`
            // prepares them again in phase 3
            // (D-784).
            ArenaIntegrationMap keptOutput(&arena, &mb.valueInterner);
            for (int32_t i = 0; i < n; ++i) {
                ScratchScope recordFrame(strings);
                WorkInstruction record(&arena);
                snapshot.loadInstructionInto(order[i], record, mb.valueInterner);
                if (equalSpans(record.category(0), StrSpan(kOutputParkCategory,
                        static_cast<int32_t>(std::strlen(kOutputParkCategory))))) {
                    keptOutput.findOrEmplaceWork(record, mb.valueInterner);
                    continue;
                }
                if (equalSpans(record.category(0), StrSpan(kReductioParkCategory,
                        static_cast<int32_t>(std::strlen(kReductioParkCategory))))) {
                    // A parked negated-premise reductio: it opens once every
                    // positive premise is known, else parks under the next
                    // unknown one.
                    StrSpan gates[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    const int32_t gateN = record.elemCount(0);
                    assert(gateN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "revisitRejectedSubproof: a reductio park with more gates than chain elements");
                    for (int32_t g = 0; g < gateN; ++g) gates[g] = record.elemAt(0, g);
                    if (!deferPremiseReductio(record.signature(0), gates, gateN, mb, StrSpan(scope)))
                        prepareNegatedCompoundContradiction(record.signature(0), mb, StrSpan(scope));
                    continue;
                }
                // A parked hypothesis premise whose own text arrived: it is
                // known and needs no preparation (D-730).
                if (equalSpans(record.category(0), StrSpan(kJointParkCategory,
                        static_cast<int32_t>(std::strlen(kJointParkCategory)))))
                    continue;
                if (equalSpans(record.category(0), StrSpan(kContradictionDemandParkCategory,
                        static_cast<int32_t>(std::strlen(kContradictionDemandParkCategory))))) {
                    // A parked contradiction-scope demand candidate: decided
                    // again now that what it awaited is known; a ready one is
                    // staged for the demand drain
                    // (D-560).
                    StrSpan premises[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    const int32_t premiseN = record.elemCount(0);
                    assert(premiseN <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                        && "revisitRejectedSubproof: a demand park with more premises than chain elements");
                    for (int32_t p = 0; p < premiseN; ++p) premises[p] = record.elemAt(0, p);
                    int32_t ready = -1;
                    if (deferContradictionDemand(premises, premiseN, mb, key.validity, ready)
                            == ContradictionDemandVerdict::Ready)
                        stageContradictionDemand(mb, premises[ready], key.validity);
                    continue;
                }
                // A park serving a retired hypothesis's own goal is dropped.
                if (record.goal().len > 0
                        && canonicalTemplates.retiredHypothesisGoal(mb, record.goal(), key.validity))
                    continue;
                const StrSpan rootGoal = record.markedGoal();
                if (rootGoal.len > 0) {
                    const NameId goalId = mb.nameMap.lookup(rootGoal);
                    if (goalId == 0 || mb.intToBeProved.lookup(
                            packStatementKey(goalId, NameMap::MAIN_ID)) == 0)
                        continue;
                }
                bool parentKnown = false;
                for (int32_t p = 1; p < record.entityCount() && !parentKnown; ++p) {
                    const ScratchString parent = gl::DefinitionExpansion::removeUPrefixScratch(strings, record.signature(p));
                    parentKnown = equivalenceQueries.elementKnownAtOrAbove(StrSpan(parent), key.validity, mb);
                }
                if (parentKnown) continue;
                (void)openImplicationSubproof(record, 0, mb, StrSpan(scope), rootGoal);
            }
            mergeIntegrationMapEntries(parks, parkKey, keptOutput, nullptr, keptOutput.entries.size(),
                arena, mb.valueInterner);
            guard.erase(parkKey);
        }

public:
/// @brief Match the staged known-row arrivals and class changes against
        ///        the parked gate keys and reopen every park whose gate became
        ///        known (D-406).
        ///
        /// @details
        /// Runs first in step 4b of `standardProcessing`. First the class
        /// changes: every park at or below a scope staged by
        /// `stageSubproofRecheck` moves to its canonical key
        /// (`rekeySubproofPark`, decoded order) and is rechecked, since a
        /// merge can make a gate known without a new row. Then the arrivals:
        /// a row known at scope A is known at A and every descendant, so each
        /// arrival visits the park scopes of its shape (`scopesByShape` of
        /// the park index) that are A or below A and collects, through the
        /// canonical template index, the park keys that equal the row
        /// literally or up to that park scope's classes, and the park keys
        /// of its shape there whose gate carries an open variable and that the
        /// row fills (`EquivalenceQueries::openElementMatches`,
        /// D-641). Both queues are
        /// detached before the revisits, which run in decoded
        /// key-then-scope order; work caused by a reopened subproof waits for
        /// the next drain. Parks under a Phase-3-ignored scope are skipped.
        ///
        /// @param mb Owning block.
        /// @invariant Consumes `pendingSubproofArrivals` and
        ///            `pendingSubproofRechecks` completely; opens scopes only
        ///            through `revisitRejectedSubproof`.
        /// @see stageSubproofArrival, stageSubproofRecheck,
        ///      rekeySubproofPark, revisitRejectedSubproof,
        ///      matchingCanonicalTemplates.
void drainSubproofArrivals(Memory& mb) {
            auto& arrivals = mb.pendingSubproofArrivals;
            auto& rechecks = mb.pendingSubproofRechecks;
            if (arrivals.size() == 0 && rechecks.size() == 0) return;
            auto& parks = mb.overallHashMemory.rejectedMapSubproof;
            auto& index = mb.lbMemory.canonicalUses.subproofParkMatches;
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), stringFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            TypedColdSet<int64_t> selected(&arena, &dirty);
            if (!parks.empty() && rechecks.size() > 0) {
                // Class changes: every park at or below a changed scope moves
                // to its canonical key and is rechecked.
                TypedColdSet<int64_t> changed(&arena, &dirty);
                for (int32_t i = 0; i < rechecks.size(); ++i) changed.mint(rechecks[i]);
                PagedVector<int64_t> stale(&arena, &dirty);
                for (int32_t id = 1; id <= parks.count(); ++id) {
                    const int64_t key = parks.keyAt(id);
                    if (parks.lookup(key) == 0) continue;
                    const NameId parkScope = Codec<StatementKey>::decode(key).validity;
                    if (mb.phase3IgnoresScope(parkScope)) continue;
                    bool hit = false;
                    for (NameId s = parkScope; s != 0 && !hit; s = mb.nameMap.parentOf(s))
                        hit = changed.contains(s);
                    if (hit) stale.push_back(key);
                }
                PagedVector<int64_t> staleOrdered(&arena, &dirty);
                gl::sortTemplateKeysDecoded(mb, arena, stale, staleOrdered);
                for (int32_t i = 0; i < staleOrdered.size(); ++i)
                    selected.mint(rekeySubproofPark(staleOrdered[i], mb));
            }
            rechecks.clear();
            if (!parks.empty()) {
                canonicalTemplates.ensureCanonicalTemplateIndex(mb, parks, index, arena);
                for (int32_t i = 0; i < arrivals.size(); ++i) {
                    ScratchScope textFrame(strings);
                    const StatementKey arrival = Codec<StatementKey>::decode(arrivals[i]);
                    const StrSpan view = mb.nameMap.decodeView(arrival.orig);
                    const ScratchString text = ScratchString::copyFrom(strings, view.ptr, view.len);
                    const StrSpan query(text);
                    int32_t length = 0;
                    while (length < query.len && query[length] != '[') ++length;
                    const int32_t label = index.labels.lookup(StrSpan(query.ptr, length));
                    if (label == 0) continue;
                    PagedVector<NameId> scopes(&arena, &dirty);
                    index.scopesByShape.forEach(label, [&](int64_t s) { scopes.push_back(static_cast<NameId>(s)); });
                    for (int32_t j = 0; j < scopes.size(); ++j) {
                        const NameId parkScope = scopes[j];
                        if (parkScope != arrival.validity
                            && !mb.nameMap.isStrictAncestor(arrival.validity, parkScope)) continue;
                        if (mb.phase3IgnoresScope(parkScope)) continue;
                        PagedVector<int64_t> found(&arena, &dirty);
                        canonicalTemplates.matchingCanonicalTemplates(mb, parks, index, query, parkScope, parkScope, found, arena);
                        for (int32_t k = 0; k < found.size(); ++k) selected.mint(found[k]);
                        // A park under an open gate holds the gate text with its
                        // open variables; a row that fills it, with one value
                        // per open variable, reopens it (D-641).
                        index.keysByShape.forEach(packInt32Pair(label, parkScope), [&](int64_t parkKey) {
                            if (parks.lookup(parkKey) == 0) return;
                            const StrSpan gate = mb.templateInterner.decodeView(
                                Codec<StatementKey>::decode(parkKey).orig);
                            if (hasOpenVariable(gate)
                                    && equivalenceQueries.openElementMatches(gate, query, parkScope, mb))
                                selected.mint(parkKey);
                        });
                    }
                }
            }
            arrivals.clear();
            PagedVector<int64_t> ordered(&arena, &dirty);
            gl::sortTemplateKeysDecoded(mb, arena, selected.count(),
                [&](int32_t i) { return selected.keyAt(i + 1); }, ordered);
            for (int32_t i = 0; i < ordered.size(); ++i) revisitRejectedSubproof(ordered[i], mb);
        }

/// @brief Promote every open integration trial whose gate became known
        ///        (D-481).
        ///
        /// @details
        /// Runs right after `drainSubproofArrivals` in step 4b of
        /// `standardProcessing`. An open trial passes when every gate element
        /// of one of its groups is known at its trial scope
        /// (`elementKnownAtOrAbove`, through the trial scope's classes). The
        /// trials are checked in record order first and promoted afterwards:
        /// a passed record becomes the parent's receipt, its source is
        /// replayed at the parent (`RejectedSourceReplay::replayTrialSource`),
        /// where its recorded witnesses are admitted under the names the trial
        /// minted, with the recorded expressions, and the
        /// trial scope joins the pending wipe and the validity filter, so the
        /// wipe drain of the same call removes the candidate's trial facts.
        ///
        /// @param mb Owning block.
        /// @return Void.
        /// @invariant Mints no scope; passed records are kept, open ones are
        ///            only read.
        /// @see DisintegrationProcessor::disintegrateExpr2 (trial opening),
        ///      RejectedSourceReplay::replayTrialSource, Memory::wipeSubtrees.
void drainIntegrationTrials(Memory& mb);

/// @brief End-of-burst retirement of settled implication subproofs —
///        a subproof whose implication is already known or refuted at
///        its parent is wiped, and of two subproofs whose implications
///        became class-equal the one with more statements survives.
///
/// @details
/// Candidates are the OPEN implication subproofs — both numbered
/// `(implication...` payloads and configured single-implication definitions
/// (`CompiledDefinitionRegistry::isConfiguredImplication`: `subset`,
/// `primeseq`, `ordered`) — those with a bare payload (`prepareIntegrationCore2`
/// Case A scopes opened by an arriving statement or nested below another scope)
/// and the goal-driven ones (`<goal>_subproof_` payloads, whose implication
/// follows the prefix). The prepared key at the parent names the payload; the
/// scope is `<parent>_boundary_<payload>`, found by a non-minting lookup. A
/// scope in `intValidityNamesToFilter` (already wiped) or queued on
/// `pendingWipeScopes`, itself or through an ancestor, is not open.
///
/// Five retirements, all queued on `pendingWipeScopes` so this
/// burst's wipe drain removes them:
/// 0. Settled goals: in a block whose own goals are all proved
///    (`ownGoalsSettled`), every open candidate, bare or goal-driven —
///    the block stays alive only for its descendants, which receive
///    `main` facts alone (D-792).
/// 1. Known part: the implication is a known statement at the parent
///    scope, exactly or through the parent's complete classes
///    (`compactKnownUpToEquality`) — the subproof can add nothing.
///    This is the one retirement of a goal-driven subproof: a composed
///    implication publishes its compact
///    (`UnaryIntegrationProcessor::publishSubproofCompact`), and the
///    goal uses the compact directly. Otherwise a goal-driven subproof
///    follows its goal's lifecycle: disproof cleanup relies on each
///    goal owning its own copy, so steps 2 to 4 skip it.
/// 2. Refuted: outside a primed contradiction block, the negated
///    payload is known at the parent scope or an ancestor, literally
///    or through the parent's complete classes
///    (`elementKnownAtOrAbove`) — written there by the subproof's
///    reductio (`prepareNegatedCompoundContradiction`, primed at
///    opening) or derived otherwise. The implication is false at the
///    parent, so the subproof can never close. A refutation at a scope
///    retires the implication's subproofs at that scope and below it,
///    never above it (D-532). A primed
///    block keeps its subproofs: its parent is meant to be
///    inconsistent.
/// 3. Superseded candidate: outside the goal-driven ones and outside a
///    primed contradiction block, a subproof opened for a candidate whose
///    part already has another value (`findSupersededCandidates`): every
///    and of the stored instruction the candidate filled that lists the
///    implication and holds the candidate has, at the candidate's
///    uniquely definable position, a value known at the parent that is
///    not class-equal to the candidate.
/// 4. Collapse: open candidates under one parent whose payloads have
///    the same canonical form at the parent (`canonicalFormAtScope`)
///    are one case; the KEEPER is the one with the most statements in
///    its scope and nested scopes (`scopeSubtreeStatementCount`),
///    ties to the byte-lex smaller payload — deterministic. Every
///    other one is wiped.
/// The prepared key of a wiped subproof stays, so admission never
/// reopens it, and the wipe adds the scope to
/// `intValidityNamesToFilter`, so it is never queued again. Wipes
/// never touch proof history (I-44). The remaining work runs under
/// the survivor, whose result every equal compact matches through the
/// classes (I-254).
///
/// Runs in `standardProcessing` after the OR freeze and release
/// drains, immediately before the `pendingWipeScopes` drain, so no
/// other sweep sees a queued subproof. Heap-free (Rule 28): the
/// candidate runs ride the gen-scratch tier and the payload, scope
/// name and canonical texts ride the string tier, reclaimed at exit.
/// Mints nothing into the NameMap or the template interner.
///
/// @param body The LB whose open subproofs are swept (containers
///             resident — the drain runs inside the LB's own burst).
/// @return (void)
/// @invariant Candidates process in `integrationPrepared` insertion
///            order; the keeper of a collapse group is a pure function
///            of container content.
/// @invariant A scope is queued at most once over the LB's lifetime.
/// @see retireDuplicateOrCohorts — the OR-cohort twin;
///      compactKnownUpToEquality; elementKnownAtOrAbove;
///      scopeSubtreeStatementCount; findSupersededCandidates;
///      retireSubproofReductios — the reductio scopes of the retired
///      subproofs.
void retireSettledImplicationSubproofs(Memory& body);

/// @brief Whether a block's own goals are all proved: a goal was once
///        registered at its `main` scope and none is left there.
///
/// @details
/// Such a block stays alive only as the ancestor of active blocks, and
/// its descendants receive its `main` facts alone (I-26). An implication
/// subproof there serves no goal of the block: `openImplicationSubproof`
/// refuses to open one, and `retireSettledImplicationSubproofs` retires
/// the open ones (D-792). A block whose `main`
/// never held a goal (a premise block, the anchor block) is never
/// settled, and neither is a primed contradiction block, whose goal is
/// the contradiction itself. The survey counts `main` goals with
/// `ScopeLifecycle::mainGoalCount` (the I-48 survey); the goal registry
/// lives in the persistent pool, so no residency door is needed (I-108).
///
/// @param body The block to examine.
/// @return True when `body.hadMainGoal` is set, `body` is not primed for
///         contradiction and no goal is left at its `main` scope.
/// @see Memory::hadMainGoal — set by the goal door;
///      ScopeLifecycle::mainGoalCount; retireSettledImplicationSubproofs;
///      openImplicationSubproof.
static bool ownGoalsSettled(const Memory& body);

/// @brief Queue the reductio scope of every closed or queued bare implication
///        subproof for the wipe drain.
///
/// @details
/// A bare numbered implication subproof opened outside a primed contradiction
/// block has its reductio beside it: `contradiction_!(<payload>)` pushed on
/// the same parent (`openImplicationSubproof`, step 5). The reductio serves
/// only the subproof's retirement, so it ends with the subproof
/// (D-532): once the subproof scope is closed
/// (in `intValidityNamesToFilter` — proved, retired or wiped with an
/// ancestor) or queued on `pendingWipeScopes` in this burst, its reductio
/// scope, when it exists and is still open, is queued too. A reductio that
/// discharged its refutation already queued itself, and one below a closed or
/// queued ancestor goes with that ancestor.
///
/// Candidates come from `integrationPrepared` in insertion order: bare
/// payloads starting `(implication`, whose subproof scope
/// `<parent>_boundary_<payload>` exists. Both scope names are found by
/// non-minting lookups. A primed contradiction block is skipped: its subproofs
/// get no reductio.
///
/// Runs in `standardProcessing` after every other retirement of the burst and
/// immediately before the `pendingWipeScopes` drain, so it sees every scope
/// queued in this burst. Heap-free (Rule 28): the scope names ride the string
/// tier, reclaimed per key. Mints nothing into the NameMap or the template
/// interner; reads no proof history.
///
/// @param body The LB whose reductio scopes are swept (containers resident —
///             the drain runs inside the LB's own burst).
/// @return (void)
/// @invariant A reductio scope is queued at most once: the wipe adds it to
///            `intValidityNamesToFilter`.
/// @see openImplicationSubproof; prepareNegatedCompoundContradiction;
///      retireSettledImplicationSubproofs;
///      GoalProcessor::dischargeContradictionScopes.
void retireSubproofReductios(Memory& body);

private:
/// @brief Count runtime statements in one scope and every scope nested below
///        it.
///
/// @details The collapse census of `retireSettledImplicationSubproofs`: one
/// pass over `intEncodedStatements`, counting each row whose validity is the
/// scope itself or a strict descendant in the validity forest. Reads no proof
/// history and mints nothing.
///
/// @param body  Owning resident block.
/// @param scope Minted validity id of the subtree root.
/// @return Number of runtime statements in the subtree.
/// @see retireSettledImplicationSubproofs; orCohortStatementCount.
int32_t scopeSubtreeStatementCount(const Memory& body, NameId scope) const;
public:
/// @brief Test whether distinct implication inputs coincide without an equality premise.
///
/// @details The compiled signature defines the input positions independently of
/// their actual names. Only a direct positive equality premise between the same
/// two formal inputs permits their identification, in either orientation. The
/// conclusion, nested compounds and bound premise variables grant no permission.
/// Complete equality classes at the supplied scope include ancestors but never
/// sibling or descendant facts; weak representatives do not affect membership.
///
/// @param signature Clean numbered implication instance whose inputs are fixed.
/// @param scope Registered scope at which to compare the actual input objects.
/// @param body Resident logic block supplying the complete equality view.
/// @return True exactly when an unlicensed pair of distinct input positions is equal.
/// @invariant This search predicate derives no statement and reads no proof history.
/// @see retireEqualInputImplicationSubproofs; openImplicationSubproof.
bool hasForbiddenEqualInputs(StrSpan signature, NameId scope, Memory& body);

/// @brief Test whether an implication instance names a built-on-listed object.
///
/// @details An argument names a built-on-listed object (I-293) when it is in
/// `Memory::builtOnListedWitnesses` and every member of its complete equality
/// class at the scope is in the registry too. A class member outside the
/// registry names the same object without the listed construction, so the
/// verdict does not depend on which member the class-canonical choice
/// (`compareWitnessNames`, I-88) puts into the instance (I-217). An argument
/// in no class stands for itself. Complete equality classes at the supplied
/// scope include ancestors but never sibling or descendant facts.
///
/// @param signature Clean numbered implication instance whose inputs are fixed.
/// @param scope Registered scope at which to compare the actual input objects.
/// @param body Resident logic block supplying the registry and the complete equality view.
/// @return True exactly when some argument's whole class is built-on-listed.
/// @invariant This search predicate derives no statement and reads no proof history.
/// @see openImplicationSubproof; hasForbiddenEqualInputs.
bool hasBuiltOnListedArgument(StrSpan signature, NameId scope, Memory& body);

/// @brief Retire implication subproofs whose distinct inputs become equal without permission.
///
/// @details Only induction-step blocks (recursionAuxyImplId != 0) are checked;
/// ordinary, contradiction, typing and induction-zero blocks are unchanged.
/// Both bare and goal-qualified numbered implication subproofs are selected
/// through their prepared scope identities. The input predicate reads
/// each subproof's own complete equality view. A hit queues that scope and its
/// descendants for the ordinary deferred wipe; history and the prepared key
/// survive, so the same candidate cannot reopen. This abandons search and never
/// records a contradiction, a proved implication or a parent goal closure.
///
/// @param body Resident logic block whose open implication subproofs are checked.
/// @return Nothing; offending scope roots are added to pendingWipeScopes.
/// @invariant Closed scopes and descendants of an already queued root are skipped.
/// @see hasForbiddenEqualInputs; retireSettledImplicationSubproofs.
void retireEqualInputImplicationSubproofs(Memory& body);

/// @brief Retire the open induction scopes whose admitted names all equal
///        names their root holds.
///
/// @details An induction scope carries no assumption (D-519): its admission's
/// facts hold at its root, and a hypothesis instance on names the root
/// already holds is the root's in-place advance. A scope whose admitted
/// names, the one or two names its scope name carries after the chain
/// (`ScopeSyntax::inductionScopeNames`), each share a class of the scope's
/// complete equality view with a root name adds nothing the root does not
/// hold, so it joins the wipe drain (D-545). A
/// root name is an ordinary name (a number, `rec`, a copy) or a witness of an
/// ancestor block (its level below the block's). A scope of a settled tree,
/// and a scope that is wiped or queued itself or through an ancestor, is no
/// candidate, and so is an in-place scope, a one-name scope named by a root
/// name (D-546): it carries the path its aliases
/// duplicate. Nothing keeps a later admission from opening the scope again.
/// Only a block whose hypothesis ate (`LbMemory::inductionEats` non-empty)
/// scans its NameMap; candidates come in NameMap id order. Heap-free (Rule
/// 28): the payload names and the strong chain are copied onto the string
/// tier, the class views ride the gen-scratch tier.
///
/// @param body Resident logic block whose induction scopes are swept.
/// @return Nothing; retired scopes are added to pendingWipeScopes.
/// @invariant Deterministic: NameMap id order, one pass.
/// @see ScopeSyntax::inductionScopeNames; retireEqualInputImplicationSubproofs;
///      Memory::settleInductionTrees.
void retireAliasInductionScopes(Memory& body);

private:

CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
IntegrationInstructionBuilder& integrationBuilder;
const ProverParameters& parameters;
EquivalenceQueries& equivalenceQueries;
StatementMemory& statementMemory;
RejectedSourceReplay& rejectedSourceReplay;
AdmissionMemory& admissionMemory;
};
}
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/rejected_source_replay.hpp"
namespace gl {

/// @brief Open the boundary subproof of one implication entity of an
        ///        integration instruction — Case A of `prepareIntegrationCore2`.
        ///
        /// @details
        /// The one opening path of an implication element. In order:
        /// 0. Settled goals: in a block whose own goals are all proved
        ///    (`ownGoalsSettled`) nothing is opened, prepared or parked:
        ///    `Refused` (D-792).
        /// 1. Known part: the clean (u_-stripped) signature that is already a
        ///    known statement at the preparing scope, up to the scope's
        ///    complete classes (I-254), needs no subproof under any goal.
        ///    Outside goal-carrying openings (`!embedGoal`) and primed
        ///    contradiction blocks (`!primedForContradiction`), also refuses a
        ///    bare implication whose negation is already known at or above the
        ///    preparing scope (`elementKnownAtOrAbove`) and skips opening a bare
        ///    `main_boundary_<payload>` scope (returning `Prepared` without
        ///    minting a prepared key) while the matching self-goal subproof
        ///    `main_boundary_<payload>_subproof_<payload>` is already open.
        /// 2. Prepared gate: the scope payload — `<rootGoal>_subproof_<clean>`
        ///    on main when a root goal drives the integration, the bare clean
        ///    signature otherwise — that is already prepared at the scope
        ///    (canonically, through the prepared-template index) is not
        ///    opened again. For a @p continuation a preparation at a
        ///    strict ancestor counts too (`canonicalTemplatePresentAtOrAbove`,
        ///    D-572).
        /// Superseded candidate: with @p candidate set, the implication is
        /// not opened (`Refused`, nothing minted) when every and of @p wi
        /// listing it that holds the candidate has, at the candidate's
        /// position, a value known at the scope that is not class-equal to
        /// the candidate (`candidateSupersededAtOpening`).
        /// Equal-input refusal applies only when the owning block has its
        /// induction-step hypothesis installed (recursionAuxyImplId != 0).
        /// A direct positive equality premise permits its exact input pair.
        /// Built-on-listed witness refusal (I-293) and ancestor self-nesting
        /// refusal (`ScopeSyntax::insideProofOfImplication`, refusing re-opening
        /// inside a subproof or positive-product `contradiction_<cleanSignature>`
        /// scope for the same signature) also precede the gate.
        /// 3. Gate (D-406): for every and of @p wi
        ///    that lists the implication, each gate element
        ///    (`isSubproofGateElement`) must be known at the scope or an
        ///    ancestor (`elementKnownAtOrAbove`), and each open gate
        ///    element (`isOpenGateElement`) for some values of its open
        ///    variables (`openElementKnownAtOrAbove`,
        ///    D-641). The first unknown one, in
        ///    instruction order, parks the implication in
        ///    `rejectedMapSubproof` (`parkImplicationSubproof`); the drain of
        ///    known-row arrivals reopens it through this function.
        /// 4. Opening: mint the prepared key, push the scope
        ///    `<validityName>_boundary_<payload>`, record the
        ///    expansion-for-integration origin, then add every renamed premise
        ///    at the new scope as status 0 with its premise-element origin and
        ///    the renamed head as status 2.
        /// 5. Reductio: a bare numbered implication (no embedded goal)
        ///    outside a primed contradiction block also gets its reductio
        ///    beside the subproof, `contradiction_!(<compact>)` at the same
        ///    scope (`prepareNegatedCompoundContradiction`); its discharge
        ///    writes the negated compact there, and
        ///    `retireSettledImplicationSubproofs` retires the subproof
        ///    (D-532).
        ///
        /// A goal embedded in the payload lets a later disproof of that goal
        /// enumerate and wipe the scope (`splitSubproofPayload`); deeper
        /// scopes need no embedding because they ride their main-level
        /// ancestor's subtree wipe.
        ///
        /// @param wi            Rewritten integration instruction (replacement
        ///                      map and canonical admission text already
        ///                      applied); read only.
        /// @param entity        Index of the implication entity in @p wi:
        ///                      category `implication`, every signature
        ///                      argument `u_`-prefixed.
        /// @param mb            Owning block; receives the prepared key, the
        ///                      scope and its seeded statements.
        /// @param validityName  Registered preparing scope.
        /// @param rootGoal      The goal whose integration drives this call
        ///                      (verbatim), or empty for statement-driven
        ///                      preparation.
        /// @param continuation  Whether the call replays a stored instruction
        ///                      after a marker fill
        ///                      (`IntegrationProcessor::prepareIntegrationCore2`).
        /// @param primeReductio Whether a non-embedded numbered `(implication...)`
        ///                      subproof also primes a companion
        ///                      `contradiction_!(<compact>)` reductio beside it
        ///                      (pass `false` for goal-driven subproofs inside
        ///                      non-`main` scopes such as `_if_` scopes).
        /// @param candidate     The name the continuation's fill wrote for the
        ///                      marker (`u_` stripped), or empty: the
        ///                      superseded check is then off; it is off in
        ///                      a block primed for contradiction too.
        /// @return `Known`, `Prepared`, `Refused`, `Parked` or `Opened` (see
        ///         `ImplicationSubproofOutcome`).
        /// @invariant Asserts the entity contract of @p entity; every string
        ///            it builds rides its own string-scratch scope, rewound on
        ///            return.
        /// @see prepareIntegrationCore2 and revisitRejectedSubproof (the
        ///      callers), compactKnownUpToEquality,
        ///      canonicalTemplatePresent, renamingChain2Scratch,
        ///      expandSignatureForIntegrationScratch,
        ///      prepareNegatedCompoundContradiction.
inline ImplicationSubproofOutcome ImplicationSubproofs::openImplicationSubproof(const WorkInstruction& wi,
            int32_t entity, Memory& mb, StrSpan validityName, StrSpan rootGoal, bool continuation,
            bool primeReductio, StrSpan candidate) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            const ImplicationSubproofOutcome outcome = openImplicationSubproofNoDrain(
                wi, entity, mb, validityName, rootGoal, continuation, primeReductio, candidate);
            statementMemory.drainWorkQueue(workQueue);
            return outcome;
        }

/// @brief Tier-2 inner twin of @ref openImplicationSubproof sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Opens the subproof scope and pushes premise/goal seed deposits plus any reductio priming onto `*activeWorkQueueSlot()` without creating a top-level work queue. Also applies bare-refuted opening refusal (`elementKnownAtOrAbove`) and open self-goal duplicate suppression (`main_boundary_<payload>` skipped as `Prepared` while `main_boundary_<payload>_subproof_<payload>` is open) outside goal-carrying openings and primed contradiction blocks.
/// @param wi            Work instruction holding compiled entity specs.
/// @param entity        Index of the `implication` entity in @p wi.
/// @param mb            Owning logic block.
/// @param validityName  Parent scope spelling.
/// @param rootGoal      Goal spelling associated with the subproof, or empty.
/// @param continuation  Continuation flag from prior admission steps.
/// @param primeReductio Whether to prime a sibling reductio contradiction scope on `main`.
/// @param candidate     The name the continuation's fill wrote for the marker (`u_` stripped), or empty: the superseded check is then off.
/// @return Outcome indicating whether the subproof was opened, already present, or refused.
/// @invariant Zero heap allocation; pushes seed deposits onto active work queue.
/// @see openImplicationSubproof, prepareNegatedCompoundContradictionNoDrain, StatementMemory::drainWorkQueue.
inline ImplicationSubproofOutcome ImplicationSubproofs::openImplicationSubproofNoDrain(const WorkInstruction& wi,
            int32_t entity, Memory& mb, StrSpan validityName, StrSpan rootGoal, bool continuation,
            bool primeReductio, StrSpan candidate) {
            assert(entity >= 0 && entity < wi.entityCount()
                && "openImplicationSubproof: entity index out of range");
            assert(equalSpans(wi.category(entity), StrSpan("implication", 11))
                && "openImplicationSubproof: entity is not an implication");
            assert(!gl::ScopeSyntax::atOrBelowRestrictedScope(mb.nameMap, mb.nameMap.lookup(validityName))
                && "openImplicationSubproof: no subproof opens inside a restricted scope");
            // A block whose own goals are all proved opens no subproof
            // (D-792).
            if (ownGoalsSettled(mb)) {
                RT_SCOPE_HERE("REFUSE_SETTLED_GOALS_SUBPROOF");
                return ImplicationSubproofOutcome::Refused;
            }
            const StrSpan leSignatureSpan = wi.signature(entity);
            {
                StrSpan sigArgs[ExecutionParameters::MAX_ARITY];
                const int32_t sigArgN = getArgsSpans(leSignatureSpan, sigArgs,
                                                     ExecutionParameters::MAX_ARITY);
                for (int32_t a = 0; a < sigArgN; ++a)
                    assert(sigArgs[a].len >= 2 && sigArgs[a].ptr[0] == 'u' && sigArgs[a].ptr[1] == '_'
                        && "openImplicationSubproof: every signature argument must be u_-prefixed");
            }
            StrSpan leElements[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t leElemN = 0;
            {
                const int32_t ec = wi.elemCount(entity);
                assert(ec <= ExecutionParameters::MAX_INSTRUCTION_ELEMENTS
                    && "openImplicationSubproof: element count exceeds MAX_INSTRUCTION_ELEMENTS");
                for (int32_t j = 0; j < ec; ++j)
                    leElements[leElemN++] = wi.elemAt(entity, j);
            }
            const bool embedGoal =
                equalSpans(validityName, StrSpan("main", 4)) && rootGoal.len > 0;
            ScratchArena& coreArena = workerStringScratch();
            ScratchScope openScope(coreArena);

            const ScratchString cleanSignatureS =
                gl::DefinitionExpansion::removeUPrefixScratch(coreArena, leSignatureSpan);
            // Goal-carrying payload on MAIN: the scope payload AND the
            // prep-gate template are `<rootGoal>_subproof_<compact>`, so
            // (a) a disproof of rootGoal can enumerate this scope by
            // payload (splitSubproofPayload) and (b) a second goal
            // needing the same compact still preps its own subproof
            // after this goal's wipe (per-goal duplication; gates
            // goal-qualified in step). The known-part check below stays
            // on the BARE compact — a compact already known as a
            // statement at this scope, up to the scope's complete classes
            // (I-254), needs no subproof under ANY goal.
            const ScratchString scopePayloadS = embedGoal
                ? concatScratch(coreArena, { rootGoal, StrSpan("_subproof_", 10), StrSpan(cleanSignatureS) })
                : ScratchString();
            const StrSpan scopePayload = embedGoal
                ? StrSpan(scopePayloadS) : StrSpan(cleanSignatureS);

            if (equivalenceQueries.compactKnownUpToEquality(StrSpan(cleanSignatureS), StrSpan(validityName), mb))
                return ImplicationSubproofOutcome::Known;

            if (templatePreparedAtScope(canonicalTemplates, mb, scopePayload, StrSpan(validityName), continuation)) {
                return ImplicationSubproofOutcome::Prepared;
            }

            if (!embedGoal && !mb.primedForContradiction) {
                const NameId parentScopeId = mb.nameMap.lookup(validityName);
                assert(parentScopeId != 0 && "openImplicationSubproofNoDrain: expected registered validityName");
                {
                    ScratchScope negScope(coreArena);
                    const StrSpan negated = gl::DefinitionExpansion::negateScratch(coreArena, StrSpan(cleanSignatureS));
                    if (equivalenceQueries.elementKnownAtOrAbove(negated, parentScopeId, mb)) {
                        RT_SCOPE_HERE("REFUSE_REFUTED_IMPLICATION_SUBPROOF");
                        return ImplicationSubproofOutcome::Refused;
                    }
                }
                if (equalSpans(validityName, StrSpan("main", 4))) {
                    ScratchScope dupScope(coreArena);
                    const ScratchString selfGoalScopeName = concatScratch(coreArena, {
                        validityName,
                        StrSpan(NameMap::BOUNDARY_STR, static_cast<int32_t>(NameMap::BOUNDARY_LEN)),
                        StrSpan(cleanSignatureS),
                        StrSpan("_subproof_", 10),
                        StrSpan(cleanSignatureS)
                    });
                    const NameId selfGoalScope = mb.nameMap.lookup(StrSpan(selfGoalScopeName));
                    if (selfGoalScope != 0 && !scopeClosedOrQueued(mb, selfGoalScope)) {
                        RT_SCOPE_HERE("REFUSE_DUPLICATE_BARE_OPEN_SELF_SUBPROOF");
                        return ImplicationSubproofOutcome::Prepared;
                    }
                }
            }

            if (gl::ScopeSyntax::insideProofOfImplication(
                    mb.nameMap, mb.nameMap.lookup(validityName), StrSpan(cleanSignatureS))) {
                return ImplicationSubproofOutcome::Refused;
            }

            // A candidate whose part already has another value at the
            // candidate's uniquely definable position gets no subproof,
            // outside a primed contradiction block: there two different
            // objects satisfying one uniquely defined part is a route to the
            // contradiction the block is primed for.
            if (!candidate.empty()) {
                const NameId scopeId = mb.nameMap.lookup(validityName);
                assert(scopeId != 0 && "openImplicationSubproof: expected a registered scope");
                if (mb.primedForContradiction) {
#if RT_MEASUREMENT
                    if (candidateSupersededAtOpening(wi, entity, candidate, scopeId, mb)) {
                        RT_SCOPE_HERE("REFUSE_SUPERSEDED_PRIMED_EXEMPT");
                    }
#endif
                } else if (candidateSupersededAtOpening(wi, entity, candidate, scopeId, mb)) {
                    RT_SCOPE_HERE("REFUSE_SUPERSEDED_CANDIDATE_SUBPROOF");
                    return ImplicationSubproofOutcome::Refused;
                }
            }

            // Distinct formal inputs may coincide only through a direct equality
            // premise of this implication (I-325).
            if (mb.recursionAuxyImplId != 0
                && startsWithSpan(StrSpan(cleanSignatureS), "(implication", 12)
                && hasForbiddenEqualInputs(StrSpan(cleanSignatureS), mb.nameMap.encode(validityName), mb)) {
                RT_SCOPE_HERE("REFUSE_EQUAL_INPUT_SUBPROOF");
                return ImplicationSubproofOutcome::Refused;
            }

            // Built-on-listed refusal (I-293): an
            // implication naming a construction this recursion block built
            // over a witness of the hypothesis' conclusion or over
            // constructed objects is never opened, prepared or parked. An
            // argument whose complete class holds an unlisted member names
            // that member's object and refuses nothing.
            if (hasBuiltOnListedArgument(StrSpan(cleanSignatureS), mb.nameMap.lookup(validityName), mb))
                return ImplicationSubproofOutcome::Refused;

            // Gate (D-406, D-641): an implication listed by an
            // and waits until every gate element of that and is known at the
            // scope or an ancestor, an open one for some values of its open
            // variables. The first unknown one, in instruction order, keys the
            // park; nothing is prepared or opened.
            {
                const NameId scopeId = mb.nameMap.lookup(validityName);
                assert(scopeId != 0 && "openImplicationSubproof: expected a registered scope");
                for (int32_t p = 0; p < wi.entityCount(); ++p) {
                    if (!isParentAndOf(wi, p, leSignatureSpan)) continue;
                    for (int32_t j = 0; j < wi.elemCount(p); ++j) {
                        const StrSpan element = wi.elemAt(p, j);
                        if (!isSubproofGateElement(element, definitions)
                                && !isOpenGateElement(element, definitions))
                            continue;
                        const ScratchString gateS = gl::DefinitionExpansion::removeUPrefixScratch(coreArena, element);
                        if (gateElementKnownAtOrAbove(StrSpan(gateS), scopeId, mb)) continue;
                        parkImplicationSubproof(wi, entity, StrSpan(gateS), mb, validityName,
                                                embedGoal ? rootGoal : StrSpan());
                        return ImplicationSubproofOutcome::Parked;
                    }
                }
            }

            const int64_t gateKey = mintTemplateKey(
                mb.templateInterner, mb.nameMap, scopePayload, StrSpan(validityName));
            mb.integrationPrepared.mint(gateKey);

            NameId parentValId = mb.nameMap.encode(validityName);
            NameId scopeValId  = mb.nameMap.encodePush(parentValId, scopePayload);
            canonicalizer.initializeCanonicalScope(mb, scopeValId);
            // copyFrom onto coreArena (a DIFFERENT arena than NameMap):
            // nested addExprToMemoryBlock calls below mint NameMap, so a raw
            // decodeView span would dangle (I-3); the copy survives every
            // mint and rides below every nested scope's mark (09c pitfall 4).
            const ScratchString scopeValidity = ScratchString::copyFrom(
                coreArena, mb.nameMap.decodeView(scopeValId).ptr,
                mb.nameMap.decodeView(scopeValId).len);

            StrSpan renamedChain[ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            const int32_t renamedChainN = integrationBuilder.renamingChain2Scratch(
                coreArena, leElements, leElemN, mb,
                renamedChain, ExecutionParameters::MAX_INSTRUCTION_ELEMENTS);

            const ScratchString expandedImplicationS = integrationBuilder.expandSignatureForIntegrationScratch(
                coreArena, StrSpan("implication", 11), renamedChain, renamedChainN,
                StrSpan(cleanSignatureS));
            const StrSpan expandedImplication(expandedImplicationS);
            if (parameters.trackHistory)
            {
                // L3 span-record doors. Both keys carry `_integration_goal` on
                // the per-slot string-scratch arena, rewound right after the
                // write (the doors mint into originInterner, I-3).
                ScratchArena& gArena = workerStringScratch();
                ScratchScope gScope(gArena);
                recordExpansionForIntegrationOrigin(mb, parameters, gArena, expandedImplication,
                    StrSpan(cleanSignatureS), StrSpan(validityName));
            }

            for (int32_t i = 0; i < renamedChainN - 1; ++i) {
                const StrSpan elem = renamedChain[i];
                ScratchArena& peArena = workerStringScratch();
                ScratchScope peScope(peArena);

                OriginDep peDeps[1];
                TransientOrigin originPremiseElement{};
                if (parameters.trackHistory)
                {
                    peDeps[0] = { integrationGoalSpan(peArena, expandedImplication), StrSpan(validityName) };
                    originPremiseElement =
                        TransientOrigin{ true, OriginTag::premiseElement, peDeps, 1 };
                    recordOriginWithMail(mb, parameters, elem, StrSpan(scopeValidity),
                        OriginTag::premiseElement, peDeps, 1);
                }

                // An integration premise: an OR compact opens its case split,
                // a negated conjunction splits into its complemented
                // conjuncts (D-460).
                LogicalBlockWorkQueue* wq = activeWorkQueueSlot();
                assert(wq != nullptr
                    && "openImplicationSubproofNoDrain: active work queue required");
                wq->pushAddExpr(&mb, elem, -1, 0, nullptr, 0, originPremiseElement, -1, -1,
                    StrSpan(scopeValidity), false,
                    /*allowOrDisintegration=*/false, /*integrationPremise=*/true);
            }

            {
                LogicalBlockWorkQueue* wq = activeWorkQueueSlot();
                assert(wq != nullptr
                    && "openImplicationSubproofNoDrain: active work queue required");
                wq->pushAddExpr(&mb, renamedChain[renamedChainN - 1], -1, 2, nullptr, 0,
                    TransientOrigin{}, -1, -1, StrSpan(scopeValidity), false);
            }
            // The subproof's own goal, as inserted (a goal is never respelled
            // on insertion): a later class rewrite of its toBeProved entry
            // closes the subproof in another spelling, and the closure cites
            // this one (D-557).
            // History only: the closure's citation is its single reader.
            if (parameters.trackHistory)
                mb.subproofGoals.upsert(static_cast<int64_t>(scopeValId),
                    static_cast<int64_t>(mb.nameMap.encode(renamedChain[renamedChainN - 1])));

            // Reductio beside a bare numbered subproof: the implication,
            // assumed in a contradiction scope, fires on the parent's facts;
            // a counterexample writes its negation at the parent, which
            // retires the subproof (D-532). A
            // primed contradiction block is meant to be inconsistent there.
            if (primeReductio && !embedGoal && !mb.primedForContradiction
                && startsWithSpan(StrSpan(cleanSignatureS), "(implication", 12)) {
                RT_SCOPE_HERE("PRIME_SUBPROOF_REDUCTIO");
                const ScratchString negated = concatScratch(coreArena, { StrSpan("!", 1), StrSpan(cleanSignatureS) });
                prepareNegatedCompoundContradictionNoDrain(StrSpan(negated), mb, validityName);
            }
            return ImplicationSubproofOutcome::Opened;
        }

/// @brief Contradiction-based integration of a negated compound
        ///        compact — mint a `contradiction_`-marked child scope and seed
        ///        it with the positive compact.
        ///
        /// @details
        /// The GL-native proof of a negated compound is reductio: assume the
        /// positive compact `(X[args])` as a status-0 statement in a
        /// dedicated child scope whose payload is `contradiction_!(X[args])`,
        /// pushed on @p validityName. The standard consumption machinery
        /// decomposes the seed (existence-bodied → witness facts, AND-bodied
        /// → conjuncts, implication-bodied → installed rule) and derives
        /// forward; when a contradiction fires at the scope,
        /// `dischargeContradictionScopes` emits the negated compact at the
        /// scope's parent and wipes the scope. No template is instantiated
        /// for the negated form — the polarity travels with the expression.
        /// Or-bodied compacts are never passed (all-branch refutation
        /// semantics; see the intercept comment).
        ///
        /// Three callers: the revival of a parked negated-premise reductio
        /// (`revisitRejectedSubproof`); the negated-compound intercept of
        /// `IntegrationProcessor::prepareIntegration` (a negated compound
        /// to be proved; one that holds a demand marker is a demand text
        /// and is not passed,
        /// D-1115); and
        /// `openImplicationSubproof`, which primes the
        /// reductio of every bare numbered implication subproof it opens
        /// outside a primed contradiction block: a counterexample at the
        /// parent then writes the negated compact there, and
        /// `retireSettledImplicationSubproofs` retires the subproof
        /// (D-532).
        ///
        /// Idempotence gates, in order: the product already `registered` at
        /// @p validityName or at `"main"` (nothing to prove); the scope
        /// payload already minted in `integrationPrepared` at
        /// @p validityName (the scope exists or was already discharged).
        /// The scope is minted and seeded by the shared core
        /// `mintContradictionScope`, which the step-head reductio
        /// (`prepareStepHeadContradiction`) uses too.
        ///
        /// Never reached in compressor mode (asserted): a compressor node
        /// proves its head directly and opens no reductio
        /// (D-695).
        ///
        /// The seed's history row is `task formulation` (empty antecedents)
        /// at the contradiction scope — the primed-`__contradiction__` seed
        /// contract. The mail-side origin mirror rides `addMailOutOrigin`
        /// (origins are all-scopes per I-26); the statement itself is NOT
        /// mailed (statements are main-only per I-26).
        ///
        /// @param expression   The negated compact `!(X[args])` (span over a
        ///                     caller-stable buffer).
        /// @param mb           The owning LB.
        /// @param validityName The parent scope for the contradiction scope.
        /// @invariant Heap-free; interner mints only behind the non-minting
        ///            probes; single-threaded call context (admission seeding
        ///            seams).
        /// @see IntegrationProcessor::prepareIntegration and
        ///      openImplicationSubproof — the callers;
        ///      dischargeContradictionScopes — the discharge half;
        ///      contradictionScopeProductView — the payload parser;
        ///      retireSubproofReductios — the reductio's end with its
        ///      subproof.
inline void ImplicationSubproofs::prepareNegatedCompoundContradiction(StrSpan expression,
            Memory& mb,
            StrSpan validityName) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            prepareNegatedCompoundContradictionNoDrain(expression, mb, validityName);
            statementMemory.drainWorkQueue(workQueue);
        }

/// @brief Tier-2 inner twin of @ref prepareNegatedCompoundContradiction sharing the caller's active `LogicalBlockWorkQueue`.
/// @details Mints the `contradiction_` scope and queues the positive-compact seed deposit onto `*activeWorkQueueSlot()` without creating a top-level work queue.
/// @param expression   The negated compact `!(X[args])`.
/// @param mb           The owning logic block.
/// @param validityName Parent scope for the contradiction scope.
/// @return Nothing.
/// @invariant Heap-free; requires an active work queue on the worker slot when opening a scope.
/// @see prepareNegatedCompoundContradiction, openImplicationSubproofNoDrain, StatementMemory::drainWorkQueue.
inline void ImplicationSubproofs::prepareNegatedCompoundContradictionNoDrain(StrSpan expression,
            Memory& mb,
            StrSpan validityName) {
            assert(expression.len >= 2 && expression.ptr[0] == '!'
                && expression.ptr[1] == '('
                && "prepareNegatedCompoundContradiction: input must be a negated compact");
            assert(!parameters.compressor_mode
                && "prepareNegatedCompoundContradiction: a compressor node proves directly, no reductio (D-695)");

            // Product already proven — at this scope or at main.
            {
                const StatementFlags* row = lookupStatementFlags(
                    mb.intKnownStatements, mb.nameMap, expression, validityName);
                if (row != nullptr) return;
                const StatementFlags* rowMain = lookupStatementFlags(
                    mb.intKnownStatements, mb.nameMap, expression,
                    StrSpan("main", 4));
                if (rowMain != nullptr) return;
            }

            // The scope assumes the positive compact; standard existence
            // consumption decomposes it into witness facts inside the scope.
            mintContradictionScope(expression, mb, validityName);
        }

/// @brief Step-head reductio of an induction step block: mint the scope
///        `main_boundary_contradiction_<head>` and assume the negated head
///        there.
///
/// @details
/// A weak or strong step block whose head is a positive existence
/// (`IntegrationProcessor::stepHeadTakesReductio`) also tries to prove its
/// head by contradiction. The scope with payload `contradiction_<head>`,
/// pushed on `main`, assumes `!<head>` as a status-0 statement with a
/// `task formulation` row (the shared core `mintContradictionScope`, the
/// same steps as the reductio of a negated compound). When a contradiction
/// fires there, `GoalProcessor::dischargeContradictionScopes` writes the
/// head at `main` with a `contradiction` row, and the block's goal closes
/// the normal way. The scope is registered for the contradiction-scope
/// demand like every reductio (D-560), and its id is recorded in
/// `Memory::stepHeadContradictionScope`: from then on
/// `IntegrationProcessor::prepareHypothesisPremise` prepares every negated
/// compound premise of the hypothesis at this scope as well as at `main`.
/// Called once per step block, from the block's setup task in
/// `ProofGridBuilder::recordTheoremSeeding`, before the hypothesis install,
/// whose premise preparation must find the scope
/// (D-1014).
///
/// @param head The block's head `(X[args])` exactly as its goal is seeded
///             (span over a caller-stable buffer).
/// @param mb   The step block.
/// @return Nothing.
/// @invariant The block is a weak or strong step block, @p head is a
///            positive compact, the block has no step-head scope yet, the
///            batch is no compressor batch, and the scope is new (all
///            asserted). Heap-free; single-threaded block setup.
/// @see IntegrationProcessor::stepHeadTakesReductio, mintContradictionScope,
///      prepareNegatedCompoundContradiction,
///      GoalProcessor::dischargeContradictionScopes.
inline void ImplicationSubproofs::prepareStepHeadContradiction(StrSpan head, Memory& mb) {
            assert((mb.weakStepBlock || mb.strongStepBlock)
                && "prepareStepHeadContradiction: only a step block assumes its negated head");
            assert(head.len >= 2 && head.ptr[0] == '('
                && "prepareStepHeadContradiction: the head must be a positive compact");
            assert(mb.stepHeadContradictionScope == 0
                && "prepareStepHeadContradiction: a step block holds at most one step-head scope");
            assert(!parameters.compressor_mode
                && "prepareStepHeadContradiction: a compressor node proves directly, no reductio (D-695)");
            // The seed deposit is queued by the shared core and drained here,
            // before the scope is recorded as the block's step-head scope.
            LogicalBlockWorkQueue workQueue;
            NameId scope = 0;
            {
                ActiveWorkQueueGuard workGuard(workQueue);
                scope = mintContradictionScope(head, mb, StrSpan("main", 4));
                statementMemory.drainWorkQueue(workQueue);
            }
            assert(scope != 0
                && "prepareStepHeadContradiction: the step-head scope is minted once per block");
            mb.stepHeadContradictionScope = scope;
        }

/// @brief Mint a contradiction scope for a product under a parent scope and
///        assume the product's negation there — the shared core of the
///        negated-compound reductio and the step-head reductio.
///
/// @details
/// The scope's payload is `contradiction_<product>`, pushed on
/// @p parentScope; the scope proves @p product and assumes its negation
/// (D-1014). Once per payload at a scope: when
/// `integrationPrepared` already holds the payload at @p parentScope (up to
/// the scope's classes, `canonicalTemplatePresent`), the scope exists or was
/// already discharged, and the call is a defined no-op returning 0.
/// Otherwise the payload is recorded in `integrationPrepared`, the scope is
/// minted and its canonical classes initialized, the scope is registered for
/// the contradiction-scope demand (`LbMemory::contradictionScopes`, D-560),
/// and the assumption — @p product with a leading `!` stripped, otherwise
/// with `!` prefixed — is queued on the caller's active work queue
/// (`activeWorkQueueSlot`, asserted) as a deposit at the scope with status 0,
/// the block's level and a `task formulation` row (empty antecedents), the
/// primed-`__contradiction__` seed contract; the caller drains the queue. Under `trackHistory` the row is
/// written to the block's history and mirrored to the outgoing mail's
/// history (origins are all-scopes, I-26); the statement itself is not
/// mailed.
///
/// @param product     The scope's product, `!(X[args])` or `(X[args])`
///                    (span over a caller-stable buffer).
/// @param mb          The owning block.
/// @param parentScope The scope the contradiction scope is pushed on (span
///                    over a caller-stable buffer).
/// @return The id of the minted scope; 0 when the payload was already
///         prepared at @p parentScope.
/// @invariant @p product is a compact or a negated compact (asserted) and
///            holds no demand marker (`exprHoldsMarker`, asserted): a
///            reductio assumes a statement, never a demand text
///            (D-1115).
///            Heap-free; interner mints only behind the non-minting probes;
///            single-threaded call context.
/// @see prepareNegatedCompoundContradiction, prepareStepHeadContradiction,
///      GoalProcessor::contradictionScopeProductView.
inline NameId ImplicationSubproofs::mintContradictionScope(StrSpan product, Memory& mb,
            StrSpan parentScope) {
            assert(product.len >= 2
                && (product.ptr[0] == '(' || (product.ptr[0] == '!' && product.ptr[1] == '('))
                && "mintContradictionScope: the product must be a compact or a negated compact");
            assert(!exprHoldsMarker(product)
                && "mintContradictionScope: a reductio assumes a statement, never a demand text");
            ScratchArena& sArena = workerStringScratch();
            ScratchScope frame(sArena);

            // payload = "contradiction_" + product (fresh bytes).
            const ScratchString payloadS = concatScratch(sArena, {
                StrSpan(gl::ScopeSyntax::kContradictionScopePrefix,
                        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kContradictionScopePrefix) - 1)),
                product
            });
            const StrSpan payload(payloadS);

            // Once per payload@scope.
            if (canonicalTemplates.canonicalTemplatePresent(mb, mb.integrationPrepared, mb.lbMemory.canonicalUses.preparedMatches,
                payload, parentScope, mb.nameMap.lookup(parentScope))) {
                return 0;
            }
            const int64_t gateKey = mintTemplateKey(
                mb.templateInterner, mb.nameMap, payload, parentScope);
            mb.integrationPrepared.mint(gateKey);

            const NameId parentValId = mb.nameMap.encode(parentScope);
            const NameId scopeValId = mb.nameMap.encodePush(parentValId, payload);
            canonicalizer.initializeCanonicalScope(mb, scopeValId);
            // The scope looks for its own contradiction: the demand drain
            // matches the facts visible here against the rule heads that
            // negate them (D-560).
            mb.lbMemory.contradictionScopes.insert(static_cast<int64_t>(scopeValId), 0);
            // copyFrom (I-3): the seed deposit below mints NameMap, so a raw
            // decodeView span would dangle.
            const ScratchString scopeValidity = ScratchString::copyFrom(
                sArena, mb.nameMap.decodeView(scopeValId).ptr,
                mb.nameMap.decodeView(scopeValId).len);

            // The assumption is the product's negation (status 0).
            StrSpan assumption;
            if (product.ptr[0] == '!') {
                assumption = StrSpan(product.ptr + 1, product.len - 1);
            } else {
                char* ab = sArena.allocBytes(product.len + 1);
                ab[0] = '!';
                std::memcpy(ab + 1, product.ptr, static_cast<size_t>(product.len));
                assumption = StrSpan(ab, product.len + 1);
            }
            if (parameters.trackHistory) {
                recordOriginWithMail(mb, parameters, assumption, StrSpan(scopeValidity),
                    OriginTag::taskFormulation, nullptr, 0);
            }
            const int seedLevels[1] = { mb.level };
            LogicalBlockWorkQueue* wq = activeWorkQueueSlot();
            assert(wq != nullptr
                && "mintContradictionScope: active work queue required");
            wq->pushAddExpr(&mb, assumption, -1, 0, seedLevels, 1,
                TransientOrigin{ true, OriginTag::taskFormulation, nullptr, 0 },
                -1, -1, StrSpan(scopeValidity), false);
            return scopeValId;
        }

/// @brief Contradiction-based integration of a positive compound compact —
        ///        mint a `contradiction_(<expr>)`-marked child scope and seed it
        ///        with `!(<expr>)` as a forced conjecture premise.
        ///
        /// @details
        /// Symmetric twin of `prepareNegatedCompoundContradiction` for a
        /// positive implication-defined compound `(X[args])` missed as a goal
        /// near-miss: assumes its negation `!(X[args])` as a status-0 premise
        /// (`conjecturePremise = true`) inside a dedicated child scope whose
        /// payload is `contradiction_(X[args])`, pushed on @p validityName. When
        /// a contradiction fires inside that scope, `dischargeContradictionScopes`
        /// emits `(X[args])` at @p validityName and wipes the scope.
        ///
        /// Idempotence gates: no-op when `elementKnownAtOrAbove(expression)` already
        /// holds at @p validityName, or when `contradiction_(X[args])` is already
        /// minted in `integrationPrepared` at @p validityName. Never reached in
        /// compressor mode or under restricted scopes (asserted), and never
        /// with a demand text: @p expression holds no demand marker
        /// (`exprHoldsMarker`, asserted,
        /// D-1115).
        ///
        /// @param expression   The positive compound `(X[args])` (span over a
        ///                     caller-stable buffer).
        /// @param mb           The owning LB.
        /// @param validityName The parent scope for the contradiction scope.
        /// @return Nothing.
        /// @invariant Heap-free; interner mints only behind the non-minting
        ///            probes; copies spans across NameMap mints (`I-3`).
        /// @see prepareNegatedCompoundContradiction,
        ///      IntegrationProcessor::prepareGoalNearMissImplicationReductios,
        ///      GoalProcessor::dischargeContradictionScopes.
inline void ImplicationSubproofs::preparePositiveCompoundContradiction(StrSpan expression,
            Memory& mb,
            StrSpan validityName) {
            assert(expression.len >= 2 && expression.ptr[0] == '('
                && "preparePositiveCompoundContradiction: input must be a positive compound");
            assert(!exprHoldsMarker(expression)
                && "preparePositiveCompoundContradiction: a reductio assumes a statement, never a demand text");
            assert(!parameters.compressor_mode
                && "preparePositiveCompoundContradiction: a compressor node proves directly, no reductio (D-695)");

            const NameId scopeId = mb.nameMap.lookup(validityName);
            assert(scopeId != 0
                && "preparePositiveCompoundContradiction: expected a registered parent scope");
            assert(!gl::ScopeSyntax::atOrBelowRestrictedScope(mb.nameMap, scopeId)
                && "preparePositiveCompoundContradiction: cannot open inside a restricted scope");

            if (equivalenceQueries.elementKnownAtOrAbove(expression, scopeId, mb)) return;

            ScratchArena& sArena = workerStringScratch();
            ScratchScope ppcScope(sArena);

            const ScratchString payloadS = concatScratch(sArena, {
                StrSpan(gl::ScopeSyntax::kContradictionScopePrefix,
                        static_cast<int32_t>(sizeof(gl::ScopeSyntax::kContradictionScopePrefix) - 1)),
                expression
            });
            const StrSpan payload(payloadS);

            if (canonicalTemplates.canonicalTemplatePresent(mb, mb.integrationPrepared,
                    mb.lbMemory.canonicalUses.preparedMatches, payload, validityName, scopeId)) {
                return;
            }
            const int64_t gateKey = mintTemplateKey(
                mb.templateInterner, mb.nameMap, payload, validityName);
            mb.integrationPrepared.mint(gateKey);

            NameId scopeValId = mb.nameMap.encodePush(scopeId, payload);
            canonicalizer.initializeCanonicalScope(mb, scopeValId);
            mb.lbMemory.contradictionScopes.insert(static_cast<int64_t>(scopeValId), 0);
            // Copy across NameMap and originInterner mutations (I-3).
            const ScratchString scopeValidity = ScratchString::copyFrom(
                sArena, mb.nameMap.decodeView(scopeValId).ptr,
                mb.nameMap.decodeView(scopeValId).len);
            const StrSpan negated = gl::DefinitionExpansion::negateScratch(sArena, expression);

            if (parameters.trackHistory) {
                recordOriginWithMail(mb, parameters, negated, StrSpan(scopeValidity),
                    OriginTag::taskFormulation, nullptr, 0);
            }
            const int seedLevels[1] = { mb.level };
            statementMemory.addExprToMemoryBlock(negated, mb, -1, 0, seedLevels, 1,
                TransientOrigin{ true, OriginTag::taskFormulation, nullptr, 0 },
                -1, -1, StrSpan(scopeValidity), false,
                /*allowOrDisintegration=*/false, /*registeredOut=*/nullptr,
                /*recursionHead=*/false, /*convergenceMailOut=*/nullptr,
                /*replayKinds=*/0, /*replayIntegrationDepth=*/-1,
                /*integrationPremise=*/false, /*conjecturePremise=*/true);
        }

/// @brief Promote every open integration trial whose gate became known
        ///        (D-481).
        ///
        /// @details
        /// Runs right after `drainSubproofArrivals` in step 4b of
        /// `standardProcessing`. An open trial passes when every gate element
        /// of one of its groups is known at its trial scope
        /// (`elementKnownAtOrAbove`, through the trial scope's classes). The
        /// trials are checked in record order first and promoted afterwards:
        /// a passed record becomes the parent's receipt, its source is
        /// replayed at the parent (`RejectedSourceReplay::replayTrialSource`),
        /// where its recorded witnesses are admitted under the names the trial
        /// minted, with the recorded expressions, and the
        /// trial scope joins the pending wipe and the validity filter, so the
        /// wipe drain of the same call removes the candidate's trial facts.
        ///
        /// @param mb Owning block.
        /// @return Void.
        /// @invariant Mints no scope; passed records are kept, open ones are
        ///            only read.
        /// @see DisintegrationProcessor::disintegrateExpr2 (trial opening),
        ///      RejectedSourceReplay::replayTrialSource, Memory::wipeSubtrees.
inline void ImplicationSubproofs::drainIntegrationTrials(Memory& mb) {
            auto& trials = mb.lbMemory.integrationTrials;
            if (trials.count() == 0) return;
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), stringFrame(strings);
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int32_t> passed(&arena, &dirty);
            for (int32_t id = 1; id <= trials.count(); ++id) {
                const IntegrationTrialRec trial = trials.valueAt(id);
                if (trial.status != IntegrationTrialRec::kOpen) continue;
                bool known = false;
                for (int32_t g = 0; g < trial.groupCount && !known; ++g) {
                    known = true;
                    for (int32_t i = g == 0 ? 0 : trial.groupEnd[g - 1]; i < trial.groupEnd[g] && known; ++i) {
                        ScratchScope gateFrame(strings);
                        const StrSpan view = mb.nameMap.decodeView(trial.gates[i]);
                        const ScratchString gate = ScratchString::copyFrom(strings, view.ptr, view.len);
                        known = equivalenceQueries.elementKnownAtOrAbove(StrSpan(gate), trial.trialScope, mb);
                    }
                }
                if (known) passed.push_back(id);
            }
            for (int32_t i = 0; i < passed.size(); ++i) {
                IntegrationTrialRec trial = trials.valueAt(passed[i]);
                trial.status = IntegrationTrialRec::kPassed;
                trials.setValueAt(passed[i], trial);
                rejectedSourceReplay.replayTrialSource(mb, trial);
                mb.pendingWipeScopes.mint(trial.trialScope);
                mb.intValidityNamesToFilter.mint(trial.trialScope);
            }
        }
}
