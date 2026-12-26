/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "canonical_template_matcher.hpp"
#include "canonicalizer.hpp"
#include "unary_rule_memory.hpp"
namespace gl {
class IntegrationProcessor;
class HashRuleInstaller;
class RejectedSourceReplay;
namespace tests { struct UnaryIntegrationProcessorFixture; }
/// @brief Unary Integration Processor operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class UnaryIntegrationProcessor {
friend struct tests::UnaryIntegrationProcessorFixture;
public:
/// @brief Bind inputs for unary integration processor.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param unaryMemory Borrowed UnaryRuleMemory interface or state; must outlive this component.
/// @param hashRuleInstaller Borrowed HashRuleInstaller interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay interface or state; must outlive this component.
/// @param integrationProcessor Existing shared state or operation interface, borrowed for this component lifetime.
/// @param definitions Borrowed compiled-definition registry; must outlive this component.
/// @return None; construction binds the supplied references.
UnaryIntegrationProcessor(CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const ProverParameters& parameters, UnaryRuleMemory& unaryMemory, HashRuleInstaller& hashRuleInstaller, RejectedSourceReplay& rejectedSourceReplay, IntegrationProcessor& integrationProcessor, const CompiledDefinitionRegistry& definitions);

public:
/// @brief Compose producer chains with demanded unary consumers.
    /// @details New rules and newly observed demands enqueue both join roles;
    /// only eligible consumers enter the premise index. New
    /// results enter normal hash-rule installation, then participate in further
    /// joins. Removed roots invalidate the derived closure as a whole; rebuilding
    /// from live independent roots prevents cyclic support from becoming an axiom.
    /// Closure installs share one rule-index staging window. The independent
    /// composition indexes expose each new rule immediately; hash indexes are
    /// flushed once before returning to admission transfer or inference.
    /// A composed implication that is the compact of an open implication
    /// subproof also becomes that compact statement (`publishSubproofCompact`).
    /// @param mb Resident claimed block with flushed rule indexes.
    /// @param output The processing call's internal-mail output channel; a
    ///        published compact statement and its history travel there.
    /// @return Nothing.
void drainUnaryComposition(Memory& mb, ColdMail& output);

/// @brief Publish the compact statement of an open implication subproof that a
///        composed implication proves.
    /// @details
    /// A composed implication lives as hash-memory rules only, and a goal
    /// closes only from a statement. When the composed implication is, byte
    /// for byte, the rule-form expansion of the compact `(implication<N>[...])`
    /// of an open implication subproof (a bare payload or the bare part of a
    /// goal-driven `<goal>_subproof_<bare>` payload) whose parent scope is the
    /// composition's scope or lies inside it, that compact is published at the
    /// composition's scope: a `compilation` history row citing the composed
    /// implication, the composition's levels, the statement on the internal
    /// output channel. The absorb registers it; the subproof's known-part
    /// retirement then wipes the subproof (`retireSettledImplicationSubproofs`),
    /// and the compact's consumers cite the compilation. One compact is
    /// published per composed implication; without a matching open subproof
    /// nothing is published. Heap-free: the scope and compact copies and the
    /// expansion ride the string tier, reclaimed at return.
    /// @param mb Resident claimed block that installed the composed implication.
    /// @param output The processing call's internal-mail output channel.
    /// @param composed The composed implication in rule form (`u_`-prefixed fixed
    ///        arguments, every other variable bound at its first premise).
    /// @param scopeId The composition's scope.
    /// @param levels Ascending supporting levels of the composition.
    /// @param levelCount Number of supporting levels.
    /// @return Nothing.
    /// @invariant Every prepared implication payload has its compiled entity of
    ///            category `implication` (asserted).
void publishSubproofCompact(Memory& mb, ColdMail& output, StrSpan composed, NameId scopeId,
    const int* levels, int32_t levelCount);

public:
/// @brief Transfer unary witness demands and request demanded equality copies.
    /// @details The marked head argument becomes u_marker for matching; exactly
    /// one other non-u_ digit argument remains. A successful substitution must
    /// determine every premise argument and preserve the same marked witness.
    /// Complete producer chains additionally request an existing fixed argument's
    /// alias when a positive equality connects it to the demanded marker. Other
    /// premises remain firing obligations. Copies use the deepest compatible
    /// scope and the ordinary variable-copy mail and provenance contract.
    /// In a join batch no alias is requested: the join
    /// binds two variables to one name (D-863).
    /// Receipts process each rule/demand pair once and are cleared with closure
    /// invalidation. The original integration instruction is never modified.
    /// Every effect follows a receipt mint, and a walk mints a receipt for each
    /// pair it can match. A walk is therefore skipped while the demand key set
    /// and the rule registry (whose reset also clears the receipts) have gained
    /// no key since the previous walk started: it would visit receipted pairs
    /// only. Erased demands only shrink that pair set.
    /// @param mb Owning block with current rule and instruction registries.
    /// @return Nothing.
void transferUnaryIntegrationDemands(Memory& mb);
private:
/// @brief Emit demanded variable-copy equalities for positive equality premises in a matching rule.
/// @details Scans every `\n`-delimited premise atom of @p premise under Hash mode, substitutes @p mapping, and for each positive `(=[marker, u_term])` or `(=[u_term, marker])` lacking an existing non-singleton class at @p scopeId (skipping anchor arguments on shared premise blocks at `main`) mails `(=[term, term_copy])` into `mb.sameIterationInternalMail` with `OriginTag::variableCopy` history when tracked.
/// @param mb                   Owning reader block.
/// @param strings              String scratch arena owned by the caller.
/// @param pages                Page scratch arena owned by the caller.
/// @param premise              Normalized `\n`-separated premise chain.
/// @param expectedPremiseCount Asserted premise count matching `rule.premiseCount`.
/// @param scopeId              Target deepest compatible validity scope id.
/// @param scope                Copied spelling of @p scopeId on @p strings.
/// @param mapping              Substitution bindings produced by `matchUnaryAdmissionHead`.
/// @param mappingCount         Number of entries in @p mapping.
/// @return Nothing.
/// @invariant Zero heap allocation; @p scope must stay alive across NameMap mints.
/// @see transferUnaryIntegrationDemands, UnaryRuleInfo::kHasPositiveEqPremise.
void requestEqualityAliasesForDemand(Memory& mb, ScratchArena& strings, ScratchArena& pages,
    StrSpan premise, int32_t expectedPremiseCount, NameId scopeId, StrSpan scope,
    const StrReplacement* mapping, int32_t mappingCount);

IntegrationProcessor& integrationProcessor;
const CompiledDefinitionRegistry& definitions;

CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const ProverParameters& parameters;
UnaryRuleMemory& unaryMemory;
HashRuleInstaller& hashRuleInstaller;
RejectedSourceReplay& rejectedSourceReplay;
};
}
#include "../inference/hash_rule_installer.hpp"
#include "../logical_block/rejected_source_replay.hpp"
#include "integration_processor.hpp"
