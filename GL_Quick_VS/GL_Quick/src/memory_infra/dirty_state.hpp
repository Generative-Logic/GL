/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <cstdint>

namespace gl {

    /// @brief Content-change state of an LB's statified aggregate since
    ///        its last deload dump (or reload) — the skip / tail-delta /
    ///        full-rewrite decision input.
    ///
    /// @details
    /// `Clean`: RAM still equals the on-disk file set — deload releases
    /// blocks without writing. `AppendedOnly`: every mutation since the
    /// last dump was a `push_back` — the new content is the old content
    /// plus per-container tails, so deload may write a small tail file
    /// (the WAL/journal pattern). `Restructured`: an erase / clear /
    /// rebuild / potential in-place write happened — only a full
    /// canonical rewrite represents the content. States only escalate
    /// between dumps; dump and reload reset to `Clean`.
    enum class DirtyState : uint8_t {
        Clean = 0,
        AppendedOnly = 1,
        Restructured = 2,
    };

}
