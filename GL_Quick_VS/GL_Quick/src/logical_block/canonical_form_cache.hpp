/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
namespace gl {
namespace tests { struct RuntimeSupportFixture; }
class EquivalenceProcessor;
class Prover;
class WatchProcessor;

        /// @brief Canonical spellings computed during one watch maintenance
        ///        pass, reused while the block's canonical classes are
        ///        unchanged.
        ///
        /// @details
        /// Keys pack (original id, scope id). A value of 0 records that the
        /// expression is already canonical at the scope; any other value is
        /// the canonical text's id in `texts`. `version` is the
        /// `canonicalUses.version` the entries were computed under: every
        /// complete-view change increments it, and the next lookup then
        /// starts from an empty cache. Both containers ride the page tier of
        /// a generation scratch arena.
        /// @invariant Every stored form equals `canonicalFormAtScope` of its
        ///            key under the classes of `version`.
        /// @see canonicalFormCached; canonicalTextCached; canonicalIdCached.
        class CanonicalFormCache {
private:
friend class EquivalenceProcessor;
friend class Prover;
friend class WatchProcessor;
friend struct tests::RuntimeSupportFixture;

            DirtyState dirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> texts;
            TypedColdMap<int64_t, int32_t> forms;
            int32_t version = -1;

public:

            /// @brief Bind an empty cache to a generation scratch arena.
            /// @param arena Page-tier scratch arena that outlives the cache.
            /// @return (constructor)
            explicit CanonicalFormCache(ScratchArena& arena)
                : texts(&arena, &dirty), forms(&arena, &dirty) {}
            CanonicalFormCache(const CanonicalFormCache&) = delete;
            CanonicalFormCache& operator=(const CanonicalFormCache&) = delete;
        };
}
