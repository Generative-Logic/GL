/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "logic_block_operations.hpp"
namespace gl {
/// @brief Bind inputs for logic block operations.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param blockIdentity Borrowed LogicBlockIdentity interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param rejectedSources Borrowed RejectedSourceMemory interface or state; must outlive this component.
/// @param blockMailProcessor Borrowed BlockMailProcessor interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param equalityPropagation Borrowed EqualityPropagation interface or state; must outlive this component.
/// @param equivalenceProcessor Borrowed EquivalenceProcessor interface or state; must outlive this component.
/// @param goalProcessor Borrowed GoalProcessor interface or state; must outlive this component.
/// @param implicationSubproofs Borrowed ImplicationSubproofs interface or state; must outlive this component.
/// @param orImplicationProcessor Borrowed OrImplicationProcessor interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param unaryIntegrationProcessor Borrowed UnaryIntegrationProcessor interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @param rejectedSourceReplay Borrowed RejectedSourceReplay (the demand-built OR event drain); must outlive this component.
/// @param integrationProcessor Borrowed IntegrationProcessor interface or state; must outlive this component.
/// @param discoveryTemplateStore Borrowed batch store of discover templates and the worker slot memos; must outlive this component.
/// @param phase13TimingRows Borrowed per-worker timing storage, available when detailed phase timing is enabled.
/// @param phase13TimingWorkers Borrowed unsigned interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
LogicBlockOperations::LogicBlockOperations(LogicBlockIdentity& blockIdentity, const ProverParameters& parameters, RejectedSourceMemory& rejectedSources, BlockMailProcessor& blockMailProcessor, CaseProcessor& caseProcessor, EqualityPropagation& equalityPropagation, EquivalenceProcessor& equivalenceProcessor, GoalProcessor& goalProcessor, ImplicationSubproofs& implicationSubproofs, InductionUsefulness& inductionUsefulness, OrImplicationProcessor& orImplicationProcessor, StatementMemory& statementMemory, UnaryIntegrationProcessor& unaryIntegrationProcessor, WatchProcessor& watchProcessor, ContradictionDemand& contradictionDemand, RejectedSourceReplay& rejectedSourceReplay, const IfScopeIdentity& ifScopeIdentity, IntegrationProcessor& integrationProcessor, DiscoveryTemplateStore& discoveryTemplateStore
#if PHASE13_DEEP_TIMING
, int64_t*& phase13TimingRows
#endif

#if PHASE13_DEEP_TIMING
, unsigned& phase13TimingWorkers
#endif
) : blockIdentity(blockIdentity), parameters(parameters), rejectedSources(rejectedSources), blockMailProcessor(blockMailProcessor), caseProcessor(caseProcessor), equalityPropagation(equalityPropagation), equivalenceProcessor(equivalenceProcessor), goalProcessor(goalProcessor), implicationSubproofs(implicationSubproofs), inductionUsefulness(inductionUsefulness), orImplicationProcessor(orImplicationProcessor), statementMemory(statementMemory), unaryIntegrationProcessor(unaryIntegrationProcessor), watchProcessor(watchProcessor), contradictionDemand(contradictionDemand), rejectedSourceReplay(rejectedSourceReplay), ifScopeIdentity(ifScopeIdentity), integrationProcessor(integrationProcessor), discoveryTemplateStore(discoveryTemplateStore)
#if PHASE13_DEEP_TIMING
, phase13TimingRows(phase13TimingRows)
#endif

#if PHASE13_DEEP_TIMING
, phase13TimingWorkers(phase13TimingWorkers)
#endif
 {}

// Turn optimizations OFF for just this section
//#pragma optimize("", off)

// The hash-engine bodies live in memory.cpp: addToHashMemory(),
// makeNormalizedKeysForAdmission(), lessByName() and lessByOriginal().

// ========================================================================
// Static pipeline: IntEncodedExpr-based, zero-alloc request generation
// ========================================================================

}
