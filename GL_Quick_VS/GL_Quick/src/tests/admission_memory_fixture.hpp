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
template<class Owner, class... Args> static decltype(auto) deferredAncestorAdmissionLess(Owner& target, Args&&... args) { return target.deferredAncestorAdmissionLess(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) isAdmitted(Owner& target, Args&&... args) { return target.isAdmitted(std::forward<Args>(args)...); }
template<class... Args> static decltype(auto) sealedStringRunLexCompare(Args&&... args) { return AdmissionMemory::sealedStringRunLexCompare(std::forward<Args>(args)...); }
};
}
