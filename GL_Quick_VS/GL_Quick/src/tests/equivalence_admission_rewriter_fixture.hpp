/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/equivalence_admission_rewriter.hpp"
#include <utility>
namespace gl::tests {
struct EquivalenceAdmissionRewriterFixture {
template<class Owner, class... Args> static decltype(auto) applyEquivalenceClassToRejectedOrdisCore(Owner& target, Args&&... args) { return target.applyEquivalenceClassToRejectedOrdisCore(std::forward<Args>(args)...); }
template<bool Integration, class Owner, class... Args> static decltype(auto) rewriteParkedExistences(Owner& target, Args&&... args) { return target.template rewriteParkedExistences<Integration>(std::forward<Args>(args)...); }
};
}
