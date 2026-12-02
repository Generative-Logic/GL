/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
namespace gl::tests {
/// Public copy of the original field declarations used only to pin storage layout.
struct HashMemoryLayoutOracle {
LbArena* arena_;
DirtyState* dirty_;
OriginalsHeadIndex originalsHeadIndex;
bool ownerlessPending = false;
void* joinRules = nullptr;
int32_t joinPool = 0;
int32_t goalScanChainMark = 0;
int32_t contradictionChainMark = 0;
TypedColdBlobMap<IdVecKey, RuleOwnerRec> originals;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::LengthsView originalsLengths;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::BytesView originalsBytes;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::RunStartsView originalsRunStarts;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::BlobStartsView originalsBlobStarts;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::BlobPoolView originalsBlobPool;
TypedColdBlobMap<IdVecKey, RuleOwnerRec> premisePatterns;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::LengthsView premisePatternsLengths;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::BytesView premisePatternsBytes;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::RunStartsView premisePatternsRunStarts;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::BlobStartsView premisePatternsBlobStarts;
TypedColdBlobMap<IdVecKey, RuleOwnerRec>::BlobPoolView premisePatternsBlobPool;
TypedColdBlobMap<int64_t, AdmissionMapValue> admissionMap;
TypedColdBlobMap<int64_t, AdmissionMapValue>::KeysView admissionMapKeys;
TypedColdBlobMap<int64_t, AdmissionMapValue>::RunStartsView admissionMapRunStarts;
TypedColdBlobMap<int64_t, AdmissionMapValue>::BlobStartsView admissionMapBlobStarts;
TypedColdBlobMap<int64_t, AdmissionMapValue>::BlobPoolView admissionMapBlobPool;
TypedColdBlobMap<int64_t, IntegrationEntry> admissionMapIntegration;
TypedColdBlobMap<int64_t, IntegrationEntry>::KeysView admissionMapIntegrationKeys;
TypedColdBlobMap<int64_t, IntegrationEntry>::RunStartsView admissionMapIntegrationRunStarts;
TypedColdBlobMap<int64_t, IntegrationEntry>::BlobStartsView admissionMapIntegrationBlobStarts;
TypedColdBlobMap<int64_t, IntegrationEntry>::BlobPoolView admissionMapIntegrationBlobPool;
TypedColdSet<int64_t> admissionSetIntegration;
TypedColdSet<int64_t>::KeysView admissionSetIntegrationKeys;
TypedColdSet<int64_t> triggersForAdmissionSetIntegration;
TypedColdSet<int64_t>::KeysView triggersForAdmissionSetIntegrationKeys;
TypedColdMap<int64_t, int64_t> admissionMapIntegrationDouble;
TypedColdMap<int64_t, int64_t>::KeysView admissionMapIntegrationDoubleKeys;
TypedColdMap<int64_t, int64_t>::ValuesView admissionMapIntegrationDoubleValues;
TypedColdBlobMap<int64_t, RejectedMapValue> rejectedMap;
TypedColdBlobMap<int64_t, RejectedMapValue>::KeysView rejectedMapKeys;
TypedColdBlobMap<int64_t, RejectedMapValue>::RunStartsView rejectedMapRunStarts;
TypedColdBlobMap<int64_t, RejectedMapValue>::BlobStartsView rejectedMapBlobStarts;
TypedColdBlobMap<int64_t, RejectedMapValue>::BlobPoolView rejectedMapBlobPool;
TypedColdBlobMap<int64_t, RejectedMapIntegrationValue> rejectedMapIntegration;
TypedColdBlobMap<int64_t, RejectedMapIntegrationValue>::KeysView rejectedMapIntegrationKeys;
TypedColdBlobMap<int64_t, RejectedMapIntegrationValue>::RunStartsView rejectedMapIntegrationRunStarts;
TypedColdBlobMap<int64_t, RejectedMapIntegrationValue>::BlobStartsView rejectedMapIntegrationBlobStarts;
TypedColdBlobMap<int64_t, RejectedMapIntegrationValue>::BlobPoolView rejectedMapIntegrationBlobPool;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue> rejectedMapOrdis;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::KeysView rejectedMapOrdisKeys;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::RunStartsView rejectedMapOrdisRunStarts;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::BlobStartsView rejectedMapOrdisBlobStarts;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::BlobPoolView rejectedMapOrdisBlobPool;
TypedColdSet<NameId> varsInAdmissionMapKeys;
TypedColdSet<NameId>::KeysView varsInAdmissionMapKeysKeys;
TypedColdSet<NameId> varsInAdmissionMapIntegrationKeys;
TypedColdSet<NameId>::KeysView varsInAdmissionMapIntegrationKeysKeys;
TypedColdMap<int64_t, uint8_t> admissionStatusMap;
TypedColdMap<int64_t, uint8_t>::KeysView admissionStatusMapKeys;
TypedColdMap<int64_t, uint8_t>::ValuesView admissionStatusMapValues;
TypedColdSet<NameId> productsOfRecursionIds;
TypedColdSet<NameId>::KeysView productsOfRecursionIdsKeys;
TypedColdSet<int64_t> ordisRevisitInProgress;
TypedColdSet<int64_t>::KeysView ordisRevisitInProgressKeys;
TypedColdBlobMap<int64_t, AdmissionMapOrdis2Value> admissionMapOrdis2;
TypedColdBlobMap<int64_t, AdmissionMapOrdis2Value>::KeysView admissionMapOrdis2Keys;
TypedColdBlobMap<int64_t, AdmissionMapOrdis2Value>::RunStartsView admissionMapOrdis2RunStarts;
TypedColdBlobMap<int64_t, AdmissionMapOrdis2Value>::BlobStartsView admissionMapOrdis2BlobStarts;
TypedColdBlobMap<int64_t, AdmissionMapOrdis2Value>::BlobPoolView admissionMapOrdis2BlobPool;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue> rejectedMapOrdis2;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::KeysView rejectedMapOrdis2Keys;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::RunStartsView rejectedMapOrdis2RunStarts;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::BlobStartsView rejectedMapOrdis2BlobStarts;
TypedColdBlobMap<int64_t, RejectedMapOrdisValue>::BlobPoolView rejectedMapOrdis2BlobPool;
TypedColdSet<int64_t> ordis2RevisitInProgress;
TypedColdSet<int64_t>::KeysView ordis2RevisitInProgressKeys;
TypedColdBlobMap<int64_t, IntegrationEntry> rejectedMapSubproof;
TypedColdBlobMap<int64_t, IntegrationEntry>::KeysView rejectedMapSubproofKeys;
TypedColdBlobMap<int64_t, IntegrationEntry>::RunStartsView rejectedMapSubproofRunStarts;
TypedColdBlobMap<int64_t, IntegrationEntry>::BlobStartsView rejectedMapSubproofBlobStarts;
TypedColdBlobMap<int64_t, IntegrationEntry>::BlobPoolView rejectedMapSubproofBlobPool;
TypedColdSet<int64_t> subproofRevisitInProgress;
TypedColdSet<int64_t>::KeysView subproofRevisitInProgressKeys;
};
}
