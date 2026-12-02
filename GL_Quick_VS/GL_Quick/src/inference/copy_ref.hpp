/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory_infra/scratch_arena.hpp"
namespace gl {
    /// @brief One emitted `multiplyImplication` copy as an arena reference — a
    ///        virtual byte-bump offset into the caller's string-tier
    ///        `outStrArena` plus its length.
    ///
    /// @details
    /// The span-form `multiplyImplication` emits each surviving multiplied copy
    /// as a `CopyRef` into a caller-owned `PagedVector<CopyRef>`; the caller
    /// resolves `outStrArena.resolve(off)` to read the bytes. A virtual
    /// `ArenaOffset` (never a raw `char*`) so the reference is stable under the
    /// arena's block bookkeeping (I-107 / 09b pitfall 16).
    ///
    /// @invariant `off` addresses `len` valid bytes on the emitting call's
    ///            `outStrArena` until the caller's enclosing `ScratchScope`
    ///            rewinds it.
    struct CopyRef {
        ArenaOffset off;
        int32_t len;
    };
}
