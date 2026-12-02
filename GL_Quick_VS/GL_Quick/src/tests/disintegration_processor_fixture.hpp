/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/disintegration_processor.hpp"
#include <utility>
namespace gl::tests {
struct DisintegrationProcessorFixture {
template<class Owner, class... Args> static decltype(auto) collectContrapositionProducts(Owner& target, Args&&... args) { return target.collectContrapositionProducts(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) disintegrateExprCore2(Owner& target, Args&&... args) { return target.disintegrateExprCore2(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) disintegrateExprCoreView(Owner& target, Args&&... args) { return target.disintegrateExprCoreView(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) makeMarkedExpr(Owner& target, Args&&... args) { return target.makeMarkedExpr(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) publishConjunctionRefutation(Owner& target, Args&&... args) { return target.publishConjunctionRefutation(std::forward<Args>(args)...); }
};
}
