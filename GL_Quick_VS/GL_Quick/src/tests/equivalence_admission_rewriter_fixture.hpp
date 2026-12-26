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
template<bool Integration, class Owner, class... Args> static decltype(auto) rewriteParkedExistences(Owner& target, Args&&... args) { return target.template rewriteParkedExistences<Integration>(std::forward<Args>(args)...); }
template<class Owner> using RewriteContext = typename Owner::RewriteContext;
template<class Owner, class... Args> static void collectAndSortTemplateKeys(Args&&... args) { Owner::collectAndSortTemplateKeys(std::forward<Args>(args)...); }
template<class MapT, class ClassT, class InspectFn, class DrainFn, class Owner> static void rekeyTemplateColdMap(Owner& target, MapT& map, const ClassT& clss, gl::Memory& mb, gl::StrSpan validityName, const gl::TypedColdSet<int64_t>* selected, bool buildSubIndex, bool buildAugIndex, bool skipNonParenOrAnchor, InspectFn&& inspectAndStage, DrainFn&& drainStaged) { target.rekeyTemplateColdMap(map, clss, mb, validityName, selected, buildSubIndex, buildAugIndex, skipNonParenOrAnchor, std::forward<InspectFn>(inspectAndStage), std::forward<DrainFn>(drainStaged)); }
};
}
