/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/rejected_source_memory.hpp"
#include <utility>
namespace gl::tests {
struct RejectedSourceMemoryFixture {
template <typename... Args> static decltype(auto) eraseExistenceState(RejectedSourceMemory& target, Args&&... args) { return target.eraseExistenceState(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) indexPendingExistence(RejectedSourceMemory& target, Args&&... args) { return target.indexPendingExistence(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) refreshCanonicalSourceKey(RejectedSourceMemory& target, Args&&... args) { return target.refreshCanonicalSourceKey(std::forward<Args>(args)...); }
template <typename... Args> static decltype(auto) ensureReceiptLookupCurrent(RejectedSourceMemory& target, Args&&... args) { return target.ensureReceiptLookupCurrent(std::forward<Args>(args)...); }
};
}
