/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
namespace gl { namespace tests {
inline constexpr const char* expectedHashburstDumpParts[] = {
R"GL_DUMP(
=== HASHBURST ENTRY #1 | stmts=1 | origins=0 | hashMem=0 | toBeProved=1 ===
-- LB chain (innermost -> root):
  [0] (fixture[u_1])
  [1] 
-- encodedStatements:
  [0] (p[a]) | v=main
-- toBeProved (1):
  (q[a]) | v=main | auxies={0} | tags={}
-- exprOriginMap:
-- overallHashMemory.originals (0):
-- overallHashMemory.admissionMap (0):
-- mailIn.statements (0):
-- mailIn.exprOriginMap (0):
-- compiledExpressions (3):
  orFixture | sig=(orFixture[u_1])
  p | sig=(p[u_1])
  q | sig=(q[u_1])
-- counters: startInt=7 startIntRepl=0 startIntPi=0 level=0 isActive=1 isPartOfRecursion=0 deltaNumberStatements=0 recursionCounter=0 contradictionIndex=-1 primedForContradiction=0
-- nameMap.idToName (6 entries; nextId=6):
  [0] 
  [1] main
  [2] p
  [3] (p[a])
  [4] a
  [5] (q[a])
-- nameMap.idToSub (1 entries; nextSubId=1):
  [0] 
-- nameMap.stackOfValidity (6):
  [0] {}
  [1] {}
  [2] {}
  [3] {}
  [4] {}
  [5] {}
-- nameMap.ancestorsOf (6):
  [0] {}
  [1] {1}
  [2] {2}
  [3] {3}
  [4] {4}
  [5] {5}
-- nameMap.pairMap (0 entries; size only)
-- statementLevelsMap (0):
-- localEncodedStatements (0):
-- localEncodedStatementsDelta (0):
-- intKnownStatements (0 packed (origId,validityId) keys):
-- equivalenceClassesMap (0):
-- integrationPrepared (0):
-- integrationPreparedMarker (0):
-- integrationStartIntMap (0):
-- expandedImplications (0):
-- weakVariables (0):
-- orAdmissionSet (0):
-- orBookkeeping (0):
-- orDisjunctCount (0):
-- orPendingBranches (0):
-- intValidityNamesToFilter (0):
-- pendingWipeScopes (0):
-- axedVariables (0):
-- intAxedVariables (0):
-- mailOut.statements (0):
-- mailOut.exprOriginMap (0):
-- sameIterationInternalMail.statements (0):
-- sameIterationInternalMail.exprOriginMap (0):
-- overallHashMemory.admissionMap (0):
-- overallHashMemory.admissionMapIntegration (0):
-- overallHashMemory.admissionSetIntegration (0):
-- overallHashMemory.admissionMapIntegrationDouble (0):
-- overallHashMemory.triggersForAdmissionSetIntegration (0):
-- overallHashMemory.rejectedMap (0):
-- overallHashMemory.rejectedMapIntegration (0):
-- overallHashMemory.rejectedMapOrdis (0):
-- overallHashMemory.rejectedMapOrdis2 (0):
-- overallHashMemory.admissionMapOrdis2 (0):
-- overallHashMemory.rejectedMapSubproof (0):
-- overallHashMemory.varsInAdmissionMapKeys (0):
-- overallHashMemory.varsInAdmissionMapIntegrationKeys (0):
-- overallHashMemory.admissionStatusMap (0):
-- overallHashMemory.productsOfRecursion (0):
-- overallHashMemory.productsOfRecursionIds (0):
)GL_DUMP",
R"GL_DUMP(-- externalStatements (0):
-- intExternalStatements (0 — lockstep int mirror of externalStatements)

=== HASHBURST EXIT #1 | stmts=1 | origins=0 | hashMem=0 | toBeProved=1 ===
-- LB chain (innermost -> root):
  [0] (fixture[u_1])
  [1] 
-- encodedStatements:
  [0] (p[a]) | v=main
-- toBeProved (1):
  (q[a]) | v=main | auxies={0} | tags={}
-- exprOriginMap:
-- overallHashMemory.originals (0):
-- overallHashMemory.admissionMap (0):
-- mailIn.statements (0):
-- mailIn.exprOriginMap (0):
-- counters: startInt=7 startIntRepl=0 startIntPi=0 level=0 isActive=1 isPartOfRecursion=0 deltaNumberStatements=0 recursionCounter=0 contradictionIndex=-1 primedForContradiction=0
-- nameMap.idToName (6 entries; nextId=6):
  [0] 
  [1] main
  [2] p
  [3] (p[a])
  [4] a
  [5] (q[a])
-- nameMap.idToSub (1 entries; nextSubId=1):
  [0] 
-- nameMap.stackOfValidity (6):
  [0] {}
  [1] {}
  [2] {}
  [3] {}
  [4] {}
  [5] {}
-- nameMap.ancestorsOf (6):
  [0] {}
  [1] {1}
  [2] {2}
  [3] {3}
  [4] {4}
  [5] {5}
-- nameMap.pairMap (0 entries; size only)
-- statementLevelsMap (0):
-- localEncodedStatements (0):
-- localEncodedStatementsDelta (0):
-- intKnownStatements (0 packed (origId,validityId) keys):
-- equivalenceClassesMap (0):
-- integrationPrepared (0):
-- integrationPreparedMarker (0):
-- integrationStartIntMap (0):
-- expandedImplications (0):
-- weakVariables (0):
-- orAdmissionSet (0):
-- orBookkeeping (0):
-- orDisjunctCount (0):
-- orPendingBranches (0):
-- intValidityNamesToFilter (0):
-- pendingWipeScopes (0):
-- axedVariables (0):
-- intAxedVariables (0):
-- mailOut.statements (0):
-- mailOut.exprOriginMap (0):
-- sameIterationInternalMail.statements (0):
-- sameIterationInternalMail.exprOriginMap (0):
)GL_DUMP",
R"GL_DUMP(-- overallHashMemory.admissionMap (0):
-- overallHashMemory.admissionMapIntegration (0):
-- overallHashMemory.admissionSetIntegration (0):
-- overallHashMemory.admissionMapIntegrationDouble (0):
-- overallHashMemory.triggersForAdmissionSetIntegration (0):
-- overallHashMemory.rejectedMap (0):
-- overallHashMemory.rejectedMapIntegration (0):
-- overallHashMemory.rejectedMapOrdis (0):
-- overallHashMemory.rejectedMapOrdis2 (0):
-- overallHashMemory.admissionMapOrdis2 (0):
-- overallHashMemory.rejectedMapSubproof (0):
-- overallHashMemory.varsInAdmissionMapKeys (0):
-- overallHashMemory.varsInAdmissionMapIntegrationKeys (0):
-- overallHashMemory.admissionStatusMap (0):
-- overallHashMemory.productsOfRecursion (0):
-- overallHashMemory.productsOfRecursionIds (0):
)GL_DUMP",
R"GL_DUMP(-- externalStatements (0):
-- intExternalStatements (0 — lockstep int mirror of externalStatements)
-- phase2.statementUpload (0 uploads, 0 sent, 0 withheld by the premise patterns):

=== HASHBURST ENTRY #2 | stmts=2 | origins=0 | hashMem=0 | toBeProved=1 ===
-- LB chain (innermost -> root):
  [0] (fixture[u_1])
  [1] 
-- encodedStatements:
  [0] (p[a]) | v=main
  [1] !(q[a]) | v=main
-- toBeProved (1):
  (q[a]) | v=main | auxies={0} | tags={}
-- exprOriginMap:
-- overallHashMemory.originals (0):
-- overallHashMemory.admissionMap (0):
-- mailIn.statements (0):
-- mailIn.exprOriginMap (0):
-- counters: startInt=9 startIntRepl=0 startIntPi=0 level=0 isActive=1 isPartOfRecursion=0 deltaNumberStatements=0 recursionCounter=0 contradictionIndex=-1 primedForContradiction=0
-- nameMap.idToName (8 entries; nextId=8):
  [0] 
  [1] main
  [2] p
  [3] (p[a])
  [4] a
  [5] (q[a])
  [6] q
  [7] !(q[a])
-- nameMap.idToSub (1 entries; nextSubId=1):
  [0] 
-- nameMap.stackOfValidity (8):
  [0] {}
  [1] {}
  [2] {}
  [3] {}
  [4] {}
  [5] {}
  [6] {}
  [7] {}
-- nameMap.ancestorsOf (8):
  [0] {}
  [1] {1}
  [2] {2}
  [3] {3}
  [4] {4}
  [5] {5}
  [6] {6}
  [7] {7}
-- nameMap.pairMap (0 entries; size only)
-- statementLevelsMap (0):
-- localEncodedStatements (0):
-- localEncodedStatementsDelta (0):
-- intKnownStatements (0 packed (origId,validityId) keys):
-- equivalenceClassesMap (0):
-- integrationPrepared (0):
-- integrationPreparedMarker (0):
-- integrationStartIntMap (0):
-- expandedImplications (0):
-- weakVariables (0):
-- orAdmissionSet (0):
-- orBookkeeping (0):
-- orDisjunctCount (0):
-- orPendingBranches (0):
-- intValidityNamesToFilter (0):
-- pendingWipeScopes (0):
-- axedVariables (0):
-- intAxedVariables (0):
-- mailOut.statements (0):
-- mailOut.exprOriginMap (0):
-- sameIterationInternalMail.statements (0):
-- sameIterationInternalMail.exprOriginMap (0):
-- overallHashMemory.admissionMap (0):
-- overallHashMemory.admissionMapIntegration (0):
-- overallHashMemory.admissionSetIntegration (0):
-- overallHashMemory.admissionMapIntegrationDouble (0):
-- overallHashMemory.triggersForAdmissionSetIntegration (0):
-- overallHashMemory.rejectedMap (0):
-- overallHashMemory.rejectedMapIntegration (0):
-- overallHashMemory.rejectedMapOrdis (0):
-- overallHashMemory.rejectedMapOrdis2 (0):
-- overallHashMemory.admissionMapOrdis2 (0):
-- overallHashMemory.rejectedMapSubproof (0):
-- overallHashMemory.varsInAdmissionMapKeys (0):
-- overallHashMemory.varsInAdmissionMapIntegrationKeys (0):
-- overallHashMemory.admissionStatusMap (0):
-- overallHashMemory.productsOfRecursion (0):
-- overallHashMemory.productsOfRecursionIds (0):
)GL_DUMP",
R"GL_DUMP(-- externalStatements (0):
-- intExternalStatements (0 — lockstep int mirror of externalStatements)

=== HASHBURST EXIT #2 | stmts=2 | origins=0 | hashMem=0 | toBeProved=1 ===
-- LB chain (innermost -> root):
  [0] (fixture[u_1])
  [1] 
-- encodedStatements:
  [0] (p[a]) | v=main
  [1] !(q[a]) | v=main
-- toBeProved (1):
  (q[a]) | v=main | auxies={0} | tags={}
-- exprOriginMap:
-- overallHashMemory.originals (0):
-- overallHashMemory.admissionMap (0):
-- mailIn.statements (0):
-- mailIn.exprOriginMap (0):
-- counters: startInt=9 startIntRepl=0 startIntPi=0 level=0 isActive=1 isPartOfRecursion=0 deltaNumberStatements=0 recursionCounter=0 contradictionIndex=-1 primedForContradiction=0
-- nameMap.idToName (8 entries; nextId=8):
  [0] 
  [1] main
  [2] p
  [3] (p[a])
  [4] a
  [5] (q[a])
  [6] q
  [7] !(q[a])
-- nameMap.idToSub (1 entries; nextSubId=1):
  [0] 
-- nameMap.stackOfValidity (8):
  [0] {}
  [1] {}
  [2] {}
  [3] {}
  [4] {}
  [5] {}
  [6] {}
  [7] {}
-- nameMap.ancestorsOf (8):
  [0] {}
  [1] {1}
  [2] {2}
  [3] {3}
  [4] {4}
  [5] {5}
  [6] {6}
  [7] {7}
-- nameMap.pairMap (0 entries; size only)
-- statementLevelsMap (0):
-- localEncodedStatements (0):
-- localEncodedStatementsDelta (0):
-- intKnownStatements (0 packed (origId,validityId) keys):
-- equivalenceClassesMap (0):
-- integrationPrepared (0):
-- integrationPreparedMarker (0):
-- integrationStartIntMap (0):
-- expandedImplications (0):
-- weakVariables (0):
-- orAdmissionSet (0):
-- orBookkeeping (0):
-- orDisjunctCount (0):
-- orPendingBranches (0):
-- intValidityNam)GL_DUMP",
R"GL_DUMP(esToFilter (0):
-- pendingWipeScopes (0):
-- axedVariables (0):
-- intAxedVariables (0):
-- mailOut.statements (0):
-- mailOut.exprOriginMap (0):
-- sameIterationInternalMail.statements (0):
-- sameIterationInternalMail.exprOriginMap (0):
-- overallHashMemory.admissionMap (0):
-- overallHashMemory.admissionMapIntegration (0):
-- overallHashMemory.admissionSetIntegration (0):
-- overallHashMemory.admissionMapIntegrationDouble (0):
-- overallHashMemory.triggersForAdmissionSetIntegration (0):
-- overallHashMemory.rejectedMap (0):
-- overallHashMemory.rejectedMapIntegration (0):
-- overallHashMemory.rejectedMapOrdis (0):
-- overallHashMemory.rejectedMapOrdis2 (0):
-- overallHashMemory.admissionMapOrdis2 (0):
-- overallHashMemory.rejectedMapSubproof (0):
-- overallHashMemory.varsInAdmissionMapKeys (0):
-- overallHashMemory.varsInAdmissionMapIntegrationKeys (0):
-- overallHashMemory.admissionStatusMap (0):
-- overallHashMemory.productsOfRecursion (0):
-- overallHashMemory.productsOfRecursionIds (0):
)GL_DUMP",
R"GL_DUMP(-- externalStatements (0):
-- intExternalStatements (0 — lockstep int mirror of externalStatements)
-- phase2.statementUpload (0 uploads, 0 sent, 0 withheld by the premise patterns):
)GL_DUMP",
};
}}
