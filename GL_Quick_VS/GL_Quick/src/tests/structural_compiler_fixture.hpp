/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../compiler/structural_compiler.hpp"
#include <utility>
namespace gl::tests {
struct StructuralCompilerFixture {
template <typename Owner, typename... Args> static decltype(auto) extendCoreExpressionMap(Owner& target, Args&&... args) { return target.extendCoreExpressionMap(std::forward<Args>(args)...); }
};
}
