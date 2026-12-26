/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/admission_memory.hpp"
#include <utility>
namespace gl::tests {
struct AdmissionMemoryFixture {
using IntegrationDemandContext = AdmissionMemory::IntegrationDemandContext;
template<class Owner, class... Args> static decltype(auto) deferredAncestorAdmissionLess(Owner& target, Args&&... args) { return target.deferredAncestorAdmissionLess(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isAdmitted(Owner& target, Args&&... args) { return target.isAdmitted(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) sealedStringRunLexCompare(Args&&... args) { return AdmissionMemory::sealedStringRunLexCompare(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) copySpanScratch(Args&&... args) { return AdmissionMemory::copySpanScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) copyNameIdScratch(Args&&... args) { return AdmissionMemory::copyNameIdScratch(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isPositiveFlatParenAtom(Args&&... args) { return AdmissionMemory::isPositiveFlatParenAtom(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) findUniqueArgumentPosition(Args&&... args) { return AdmissionMemory::findUniqueArgumentPosition(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) allArgumentsInSpanList(Args&&... args) { return AdmissionMemory::allArgumentsInSpanList(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) isAdmissionLabelOrPlaceholder(Args&&... args) { return AdmissionMemory::isAdmissionLabelOrPlaceholder(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) chooseFreeSmallDigit(Args&&... args) { return AdmissionMemory::chooseFreeSmallDigit(std::forward<Args>(args)...); }
template<bool VisitAndNodes, bool HasWalked, bool HasSkips, class... Args> static decltype(auto) walkInstructionAndSubtree(Args&&... args) { return AdmissionMemory::walkInstructionAndSubtree<VisitAndNodes, HasWalked, HasSkips>(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) prepareIntegrationDemandContext(Owner& target, Args&&... args) { return target.prepareIntegrationDemandContext(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) selectedIntegrationKeyAdmitsGates(Owner& target, Args&&... args) { return target.selectedIntegrationKeyAdmitsGates(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) resolveAlgebraAdmissionScopes(Args&&... args) { return AdmissionMemory::resolveAlgebraAdmissionScopes(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) insertAdmissionBlobAndTrack(Args&&... args) { return AdmissionMemory::insertAdmissionBlobAndTrack(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) resolveConfiguredTwoInputOp(Owner& target, Args&&... args) { return target.resolveConfiguredTwoInputOp(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) serveGoalShotsRange(Owner& target, Args&&... args) { return target.serveGoalShotsRange(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isAnchorArgumentAtScope(Owner& target, Args&&... args) { return target.isAnchorArgumentAtScope(std::forward<Args>(args)...); }
};
}
