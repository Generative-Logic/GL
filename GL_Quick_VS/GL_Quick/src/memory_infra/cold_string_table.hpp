/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "cold_hash_map.hpp"

namespace gl {

    /// @brief The per-interner cold string table — now the byte-key
    ///        instantiation of the reusable cold-map family.
    ///
    /// @details
    /// `ColdStringTable` was a hand-rolled string interner (heap find-index +
    /// cold byte pool + location index). It is now exactly the byte-key SET of
    /// the cold-map family: `ColdHashSet<BytesKeyStore>` (`cold_hash_map.hpp`,
    /// D-165). The alias preserves the full public surface
    /// — `intern` / `lookup` / `view` / `decodeString` / `count` / `copyFrom` /
    /// `resetToFresh` / `release` / the canonical dump helpers + the
    /// `LengthsView` / `BytesView` deload facets — so the seven `LbMemory`
    /// interners, `NameMap`, and their tests compile unchanged, and the deload
    /// byte stream stays byte-identical.
    using ColdStringTable = ColdHashSet<BytesKeyStore>;

}
