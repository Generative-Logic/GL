/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/block_mail_processor.hpp"
#include <utility>
namespace gl::tests {
struct BlockMailProcessorFixture {
template<class Owner, class... Args> static decltype(auto) allowedForMail(Owner& target, Args&&... args) { return target.allowedForMail(std::forward<Args>(args)...); }
};
}
