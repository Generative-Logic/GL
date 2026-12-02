/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../inference/encoded_expression_normalizer.hpp"
#include <utility>
namespace gl::tests {
struct EncodedExpressionNormalizerFixture {
template<class Owner, class... Args> static decltype(auto) extractUnchangeables(Owner& target, Args&&... args) { return target.extractUnchangeables(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) getAllEncodedArgs(Owner& target, Args&&... args) { return target.getAllEncodedArgs(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) makeIntNormalizedKey(Owner& target, Args&&... args) { return target.makeIntNormalizedKey(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) makeIntNormalizedKeyWithMap(Owner& target, Args&&... args) { return target.makeIntNormalizedKeyWithMap(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) resetUnchangeables(Owner& target, Args&&... args) { return target.resetUnchangeables(std::forward<Args>(args)...); }
template<class Owner, class... Args> static decltype(auto) setUnchangeables(Owner& target, Args&&... args) { return target.setUnchangeables(std::forward<Args>(args)...); }
};
}
