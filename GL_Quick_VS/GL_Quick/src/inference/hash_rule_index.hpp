/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../proof/worker_context.hpp"
#include "../infra/rt_tracker.hpp"
#include "staged_sorted_unique.hpp"
namespace gl {
namespace tests { struct HashRuleIndexFixture; }
/// @brief Maintain the ordered owner runs of the rule indexes: the originals
///        chains and the premise patterns.
/// @details Mutations operate on the supplied hash memory or premise-pattern
/// index. Staging preserves first-touch key allocation, sorted owner runs and
/// the caller's scratch window.
class HashRuleIndex {
private:
friend struct tests::HashRuleIndexFixture;
/// @brief The plan of one section flush: which map id each staged
        ///        ordinal lands on, including the ids the new keys will take.
        ///
        /// @details
        /// `(*ordOfId)[id - 1]` is the staged ordinal of map id `id` (`0` = the
        /// section does not touch that key); ids `1..oldCount` are the stored
        /// keys, ids `oldCount + 1 .. oldCount + newN` are the keys the map
        /// lacks, assigned in staging first-touch order and minted in that
        /// order by `mintStagedKeys` AFTER the run rebuild. The table is a
        /// page-tier `PagedVector` the caller owns (a map may hold far more
        /// keys than one block of `int32` slots).
        struct StagedFlushPlan {
            PagedVector<int32_t>* ordOfId;   ///< id-1 -> staged ordinal, `0` = untouched.
            int32_t oldCount;                ///< Keys stored before the flush.
            int32_t newN;                    ///< Keys the flush adds.
        };
public:

//#pragma optimize("", off)

        // =================================================================
        // Static pipeline helpers (zero string operations in hot path)
        // =================================================================




/// @brief Add one owner to a key's owner run — the shared install door
        ///        of the owner-run maps (`originals`, `premisePatterns`).
        ///
        /// @details
        /// An absent key is created with the one-owner run; a present key's
        /// run is read (eight-byte `RuleOwnerRec` blobs, ascending), the owner
        /// inserted at its sorted position and the run written back whole
        /// (`assignRunAtId`) — an owner already in the run is a defined no-op
        /// (a rule with symmetric premises reaches the same key through two
        /// permutations). The run therefore stays sorted-unique, its bytes a
        /// pure function of the owner set (I-98). Zero heap: the merged run
        /// rides @p gArena under a mark/pop frame. Single-threaded install
        /// site only (I-83).
        ///
        /// @tparam OwnerMap A `TypedColdBlobMap<K, RuleOwnerRec>` over a byte key.
        /// @param map      The owner-run map.
        /// @param keyBytes The key's encoded bytes (`Codec<K>::encode` form).
        /// @param owner    The installing rule's packed owner.
        /// @param gArena   Per-slot gen-scratch arena for the merged run.
        /// @return `true` when the owner was added, `false` when it was already
        ///         in the run.
        /// @invariant Every present key has a non-empty owner run until the
        ///            end-of-apply `eraseEmptyRuns`.
        /// @see `RuleOwner`, `removeOwnerFromRun`, `Codec<RuleOwnerRec>`.
template <class OwnerMap>
        static bool addOwnerToRun(OwnerMap& map, StrSpan keyBytes,
                                  RuleOwner owner, ScratchArena& gArena) {
            constexpr int32_t kRec = static_cast<int32_t>(sizeof(RuleOwner));
            int32_t id = 0;
            {
                RT_SCOPE_HERE("OWNER_LOOKUP");
                id = map.inner().lookup(keyBytes);
            }
            if (id == 0) {
                RT_SCOPE_HERE("OWNER_WRITE");
                char blob[sizeof(RuleOwner)];
                std::memcpy(blob, &owner, sizeof(RuleOwner));
                const int32_t oneLen = kRec;
                map.inner().assignRun(keyBytes, blob, &oneLen, 1);
                return true;
            }
            const int32_t M = map.runLen(id);
            const ArenaOffset mark = gArena.cursor();
            RuleOwner* run = reinterpret_cast<RuleOwner*>(gArena.resolve(
                gArena.alloc((M + 1) * kRec, static_cast<int32_t>(alignof(RuleOwner)))));
            int32_t insertAt = M;
            {
            RT_SCOPE_HERE("OWNER_MERGE");
            RT_NOTE_ITERATIONS_HERE(M);   // owners peeked + copied
            for (int32_t j = 0; j < M; ++j) {
                int32_t bl = 0;
                const char* bp = map.peekRecordBytes(id, j, bl, gArena);
                assert(bl == kRec && "addOwnerToRun: owner blob length drift");
                RuleOwner o;
                std::memcpy(&o, bp, sizeof(RuleOwner));
                if (o == owner) {
                    gArena.popTo(mark);
                    return false;
                }
                run[j] = o;
                if (insertAt == M && o > owner) insertAt = j;
            }
            for (int32_t j = M; j > insertAt; --j) run[j] = run[j - 1];
            run[insertAt] = owner;
            } // RT_SCOPE OWNER_MERGE
            int32_t* lens = reinterpret_cast<int32_t*>(gArena.resolve(
                gArena.alloc((M + 1) * static_cast<int32_t>(sizeof(int32_t)),
                             static_cast<int32_t>(alignof(int32_t)))));
            for (int32_t j = 0; j <= M; ++j) lens[j] = kRec;
            {
                RT_SCOPE_HERE("OWNER_WRITE");
                map.inner().assignRunAtId(id, reinterpret_cast<const char*>(run),
                                          lens, M + 1);
            }
            gArena.popTo(mark);
            return true;
        }

/// @brief Delete one owner from a key's owner run — the removal twin
        ///        of `addOwnerToRun`.
        ///
        /// @details
        /// The key must be present and the owner must be in its run (both
        /// asserted — a removal re-enumerates the install's own keys, so a
        /// miss means the enumeration diverged from the install, Rule 19).
        /// Every writer keeps an owner run sorted ascending and unique
        /// (`addOwnerToRun`, `flushOwnerSection`, this removal), so a binary
        /// search over the stored records finds the owner, and
        /// `HashMap::eraseBlobFromRun` splices out that one record: the
        /// surviving records keep their stored bytes or shared-pool
        /// identifiers and are never re-interned (D-452).
        /// The run may become EMPTY: the key itself is erased later by
        /// `eraseOwnerlessEntries` / `eraseOwnerlessPremisePatterns` (one
        /// compacting pass per container per apply — a per-key erase would
        /// restructure the index each time).
        /// Zero heap: a record spanning pages is read through @p gArena under a
        /// mark/pop frame. Single-threaded seam only (I-83).
        ///
        /// @tparam OwnerMap A `TypedColdBlobMap<K, RuleOwnerRec>` over a byte key.
        /// @param map      The owner-run map.
        /// @param keyBytes The key's encoded bytes.
        /// @param owner    The leaving rule's packed owner.
        /// @param gArena   Per-slot gen-scratch arena for record reads.
        /// @return The number of owners left on the key (0 = the key is now
        ///         owner-less and awaits erasure).
        /// @see `addOwnerToRun`, `eraseOwnerlessEntries`.
template <class OwnerMap>
        static int32_t removeOwnerFromRun(OwnerMap& map, StrSpan keyBytes,
                                          RuleOwner owner, ScratchArena& gArena) {
            constexpr int32_t kRec = static_cast<int32_t>(sizeof(RuleOwner));
            const int32_t id = map.inner().lookup(keyBytes);
            assert(id != 0 && "removeOwnerFromRun: the key is absent");
            const int32_t M = map.runLen(id);
            const ArenaOffset mark = gArena.cursor();
            const auto ownerAt = [&](int32_t j) {
                int32_t bl = 0;
                const char* bp = map.peekRecordBytes(id, j, bl, gArena);
                assert(bl == kRec && "removeOwnerFromRun: owner blob length drift");
                RuleOwner o;
                std::memcpy(&o, bp, sizeof(RuleOwner));
                return o;
            };
            // First record not below the owner; the run is sorted-unique.
            int32_t lo = 0, hi = M;
            while (lo < hi) {
                const int32_t mid = lo + (hi - lo) / 2;
                if (ownerAt(mid) < owner) lo = mid + 1;
                else hi = mid;
            }
            assert(lo < M && ownerAt(lo) == owner
                && "removeOwnerFromRun: the owner is not on the key");
            gArena.popTo(mark);
            map.inner().eraseBlobFromRun(id, lo);
            return M - 1;
        }

/// @brief Erase the keys of one owner-run map whose owner run is empty —
        ///        one compacting pass.
        ///
        /// @details
        /// The victim set (a scratch key set) is collected BEFORE the pass,
        /// so the predicate never reads the container it is compacting; a
        /// map without an empty run is left untouched. The pass
        /// (`eraseBlobIf`, which rebuilds the key index once) keeps the
        /// survivors' order. Zero heap: the victim set rides @p gArena under
        /// a mark/pop frame. Single-threaded seam only.
        ///
        /// @tparam OwnerMap A `TypedColdBlobMap<K, RuleOwnerRec>` over a byte key.
        /// @param map    The owner-run map.
        /// @param gArena Per-slot gen-scratch arena for the victim set.
        /// @return Nothing.
        /// @see `eraseOwnerlessEntries`, `eraseOwnerlessPremisePatterns`.
template <class OwnerMap>
        static void eraseEmptyRuns(OwnerMap& map, ScratchArena& gArena) {
            const ArenaOffset mark = gArena.cursor();
            {
                DirtyState victimDirty = DirtyState::Clean;
                ColdHashSet<BytesKeyStore> victims(&gArena, &victimDirty);
                victims.resetToFresh();
                const int32_t n = map.count();
                for (int32_t id = 1; id <= n; ++id)
                    if (map.runLen(id) == 0) {
                        victims.mint(map.inner().keyAt(id));
                    }
                if (victims.count() > 0) {
                    map.inner().eraseBlobIf([&](auto k) {
                        return victims.lookup(StrSpan(k)) != 0;
                    });
                }
            }
            gArena.popTo(mark);
        }

/// @brief Erase every owner-less entry of one `HashMemory`'s owner
        ///        maps — the end-of-apply compaction that follows the
        ///        removals.
        ///
        /// @details
        /// One compacting pass per container (`eraseEmptyRuns`) instead of a
        /// per-key erase: the originals map and the premise-pattern map drop
        /// the keys whose owner run is empty. Runs on the single-threaded
        /// seam after every removal of an apply; a memory with no removal
        /// since the last pass is skipped by the `ownerlessPending` flag the
        /// removal doors raise. Zero heap.
        ///
        /// @param hm     The hash-memory instance.
        /// @param gArena Per-slot gen-scratch arena for the victim sets.
        /// @see `removeOwnerFromRun`, `eraseOwnerlessPremisePatterns`.
static void eraseOwnerlessEntries(HashMemory& hm, ScratchArena& gArena) {
            assert((ruleStagings().boundTo(currentGenSlot(), &hm) == nullptr
                    || ruleStagings().boundTo(currentGenSlot(), &hm)->empty())
                && "eraseOwnerlessEntries: staged rule-index writes reached the sweep");
            if (!hm.ownerlessPending) return;
            hm.ownerlessPending = false;
            // The chain map's compaction renumbers its key ids, which the
            // derived head-operator index stores as its list entries: a sweep
            // that erased a chain marks the index stale, and its next consumer
            // rebuilds it lazily (I-242).
            const int32_t originalsBefore = hm.originals.count();
            // The goal-rescan floor follows the renumbering: the compaction
            // keeps the survivors' order, so the chains every goal has seen
            // are exactly the survivors among the old ids 1..mark.
            assert(hm.goalScanChainMark >= 0 && hm.goalScanChainMark <= originalsBefore
                && "eraseOwnerlessEntries: goal-rescan floor above the chain count");
            int32_t survivorsBelowMark = hm.goalScanChainMark;
            for (int32_t id = 1; id <= hm.goalScanChainMark; ++id)
                if (hm.originals.runLen(id) == 0) --survivorsBelowMark;
            // The contradiction-demand floor follows the same renumbering
            // (D-560).
            assert(hm.contradictionChainMark >= 0 && hm.contradictionChainMark <= originalsBefore
                && "eraseOwnerlessEntries: contradiction-demand floor above the chain count");
            int32_t survivorsBelowContradictionMark = hm.contradictionChainMark;
            for (int32_t id = 1; id <= hm.contradictionChainMark; ++id)
                if (hm.originals.runLen(id) == 0) --survivorsBelowContradictionMark;
            eraseEmptyRuns(hm.originals, gArena);
            hm.goalScanChainMark = survivorsBelowMark;
            hm.contradictionChainMark = survivorsBelowContradictionMark;
            hm.originalsErasedChains += originalsBefore - hm.originals.count();
            if (hm.originals.count() != originalsBefore) {
                hm.originalsHeadIndex.markUnbuilt();
            }
            // A pattern key whose last owner left, and a reopened scope's
            // emptied closed record; shape keys keep their masks.
            eraseEmptyRuns(hm.premisePatterns, gArena);
        }

/// @brief Erase every owner-less entry of one rule pool's premise-pattern
        ///        index — the end-of-apply compaction that follows the
        ///        removals from the local or the new local pool.
        ///
        /// @details
        /// The premise-pattern half of `eraseOwnerlessEntries`, for an index
        /// held beside the overall memory (`LbMemory::localPremisePatterns`,
        /// `LbMemory::localDeltaPremisePatterns`): a pattern key whose last
        /// owner left and a reopened scope's emptied closed record leave in
        /// one compacting pass (`eraseEmptyRuns`); shape keys keep their
        /// masks. An index with no removal since the last pass is skipped by
        /// its flag, which the removal doors raise. Runs on the
        /// single-threaded seam after every removal of an apply. Zero heap.
        ///
        /// @param patterns         The premise-pattern index.
        /// @param ownerlessPending The index's owner-less flag
        ///                         (`LbMemory::premisePatternsOwnerlessPending`);
        ///                         cleared here.
        /// @param gArena           Per-slot gen-scratch arena for the victim set.
        /// @return Nothing.
        /// @pre No staged write of @p patterns waits on this slot (asserted).
        /// @see `eraseOwnerlessEntries`, `removePremisePattern`.
static void eraseOwnerlessPremisePatterns(PremisePatternMap& patterns, bool& ownerlessPending,
                                          ScratchArena& gArena) {
            assert((ruleStagings().boundTo(currentGenSlot(), &patterns) == nullptr
                    || ruleStagings().boundTo(currentGenSlot(), &patterns)->empty())
                && "eraseOwnerlessPremisePatterns: staged rule-index writes reached the sweep");
            if (!ownerlessPending) return;
            ownerlessPending = false;
            eraseEmptyRuns(patterns, gArena);
        }


        /// @brief Stage one owner under a raw key — the staging twin of
        ///        `addOwnerToRun`.
        ///
        /// @details
        /// The flush merges the key's staged owners into its run sorted-unique,
        /// which is the state the sequential `addOwnerToRun` calls leave (a
        /// repeated owner is a no-op there and a duplicate here).
        ///
        /// @param section  The owner map's staging section.
        /// @param keyBytes The key's encoded bytes.
        /// @param owner    The installing rule's packed owner.
        /// @return Nothing.
        /// @see `addOwnerToRun`, `flushOwnerSection`.
static void stageOwnerToRun(RuleIndexStagingSection& section,
                                    StrSpan keyBytes, RuleOwner owner) {
            section.stage(keyBytes, owner);
        }

/// @brief Stage one rule premise into the premise-pattern map — the
        ///        shape's mask record and the pattern's scope-major owner.
        ///
        /// @details
        /// The install half of the request statement filter's premise-pattern
        /// condition (`premisePatternAdmits`). The premise's shape key gains
        /// its mask record (`premiseUnchangeableMask` packed with the anchor
        /// ties), its pattern key under those masks gains the owner
        /// `(scope, copy id)`. The flush merges both runs sorted-unique
        /// (`flushOwnerSection`), so a premise repeated in one copy, a copy
        /// two rules share, and a reinstall add nothing. Single-threaded
        /// install seam (I-83).
        ///
        /// @param section    The premise-pattern staging section.
        /// @param premise    The encoded premise (its `u_` flags and literals).
        /// @param tieMask    The premise's anchor-tie mask (`premiseAnchorTies`;
        ///                   zero for a copy without an anchor premise).
        /// @param anchorSlot Per slot the anchor slot of a tied slot; may be
        ///                   null when @p tieMask is zero.
        /// @param scope      The NameMap id of the install scope.
        /// @param copyImplId The `ruleInterner` id of the multiplication copy.
        /// @return Nothing.
        /// @see `removePremisePattern`, `premisePatternAdmitsIn`.
static void stagePremisePattern(RuleIndexStagingSection& section,
                                        const IntEncodedExpr& premise,
                                        int64_t tieMask, const int32_t* anchorSlot,
                                        NameId scope, int32_t copyImplId) {
            char key[kMaxPremisePatternKeyBytes];
            const int64_t mask = premiseUnchangeableMask(premise);
            const int32_t shapeLen =
                premiseShapeKeyInto(premise, key, kMaxPremisePatternKeyBytes);
            section.stage(StrSpan(key, shapeLen), packPremiseMaskRecord(mask, tieMask));
            const int32_t patternLen =
                premisePatternKeyInto(premise, mask, tieMask, anchorSlot, key,
                                      kMaxPremisePatternKeyBytes);
            section.stage(StrSpan(key, patternLen),
                          packPremisePatternOwner(scope, copyImplId));
        }

/// @brief Stage the colour word of one rule premise into the
        ///        premise-pattern map.
        ///
        /// @details
        /// The colour index key of the premise's shape and masks gains the
        /// premise's foreign pair, and the word key of that pair gains the
        /// word (`premiseColourKeyInto`); the flush merges the runs
        /// sorted-unique, so premises of one colouring add one word. A rule
        /// removal leaves both: a stale word only makes the class
        /// application build a spelling no premise reads any more.
        /// Single-threaded install seam (I-83).
        ///
        /// @param section The premise-pattern staging section.
        /// @param premise The encoded premise.
        /// @param tieMask The premise's anchor-tie mask.
        /// @param colours The premise's colour word (`colourCopyPremises`).
        /// @param foreign The premise's foreign pair (`colourCopyPremises`).
        /// @return Nothing.
        /// @see `stagePremisePattern`, `collectPremiseShapeEntriesIn`.
static void stagePremiseColours(RuleIndexStagingSection& section,
                                        const IntEncodedExpr& premise,
                                        int64_t tieMask, int64_t colours, int64_t foreign) {
            char key[kMaxPremisePatternKeyBytes];
            const int64_t mask = premiseUnchangeableMask(premise);
            int32_t length = premiseColourKeyInto(premise, mask, tieMask, nullptr, key,
                                                  kMaxPremisePatternKeyBytes);
            section.stage(StrSpan(key, length), foreign);
            length = premiseColourKeyInto(premise, mask, tieMask, &foreign, key,
                                          kMaxPremisePatternKeyBytes);
            section.stage(StrSpan(key, length), colours);
        }

/// @brief Delete one rule premise's owner from the premise-pattern map
        ///        — the removal twin of `stagePremisePattern`.
        ///
        /// @details
        /// The pattern key loses the owner on its first visit of this removal
        /// (a premise repeated in the copy reaches the same key twice); the
        /// key, emptied, leaves at the end-of-apply `eraseOwnerlessEntries`.
        /// The shape's mask stays (a stale mask costs one lookup). A removal
        /// re-enumerates the install's own premises, so the owner is on the
        /// key — asserted by `removeOwnerFromRun`; a subtree wipe never deletes
        /// an owner (it records the closed scope instead).
        ///
        /// @param patterns   The premise-pattern index of the rule's pool.
        /// @param op         The removal policy (visited set).
        /// @param premise    The encoded premise.
        /// @param tieMask    The premise's anchor-tie mask, as at its install.
        /// @param anchorSlot Per slot the anchor slot of a tied slot; may be
        ///                   null when @p tieMask is zero.
        /// @param scope      The NameMap id of the install scope.
        /// @param copyImplId The `ruleInterner` id of the multiplication copy.
        /// @param gArena     Per-slot gen-scratch arena.
        /// @return Nothing.
        /// @see `stagePremisePattern`, `removeOwnerFromRun`.
static void removePremisePattern(PremisePatternMap& patterns, const RuleIndexOp& op,
                                         const IntEncodedExpr& premise,
                                         int64_t tieMask, const int32_t* anchorSlot,
                                         NameId scope, int32_t copyImplId,
                                         ScratchArena& gArena) {
            char key[kMaxPremisePatternKeyBytes];
            const int64_t mask = premiseUnchangeableMask(premise);
            const int32_t patternLen =
                premisePatternKeyInto(premise, mask, tieMask, anchorSlot, key,
                                      kMaxPremisePatternKeyBytes);
            const StrSpan keyView(key, patternLen);
            const RuleOwner owner = packPremisePatternOwner(scope, copyImplId);
            if (op.firstVisit(RuleIndexOp::PremisePattern, keyView, owner, gArena)) {
                removeOwnerFromRun(patterns, keyView, owner, gArena);
            }
        }

/// @brief Record that a subtree wipe closed a scope in one
        ///        premise-pattern index.
        ///
        /// @details
        /// The wipe killed the scope's rules; their premise
        /// owners stay (a later removal still finds them), and the filter
        /// skips owners at a recorded closed scope. The scope's key gets a
        /// one-record run (minted on first close, refilled after a reopen);
        /// a scope already recorded closed is left as it is. Single-threaded
        /// wipe seam.
        ///
        /// @param patterns The premise-pattern index whose scope the wipe closed.
        /// @param scope    The closed scope's NameMap id.
        /// @param gArena   Per-slot gen-scratch arena.
        /// @return Nothing.
        /// @see `reopenPremisePatternScope`, `premisePatternScopeClosed`.
static void recordClosedPremiseScope(PremisePatternMap& patterns, NameId scope,
                                             ScratchArena& gArena) {
            assert(scope > 0 && scope != NameMap::MAIN_ID
                && "recordClosedPremiseScope: main or an unminted scope closed");
            char key[kMaxPremisePatternKeyBytes];
            const int32_t len =
                premiseClosedScopeKeyInto(scope, key, kMaxPremisePatternKeyBytes);
            const StrSpan keyView(key, len);
            const int32_t id = patterns.inner().lookup(keyView);
            if (id != 0 && patterns.runLen(id) > 0) return;
            addOwnerToRun(patterns, keyView,
                          static_cast<RuleOwner>(scope), gArena);
        }

/// @brief Reopen a scope an install writes rules into — the scope's
        ///        closed record in the premise-pattern map, if any, is emptied.
        ///
        /// @details
        /// An install at a scope a subtree wipe once closed makes the scope's
        /// premise owners live again for the filter (the new rule's owner, and
        /// any stale owner from the scope's earlier rules, which only widens
        /// the filter). No closed record is a defined no-op.
        ///
        /// @param patterns The premise-pattern index of a pool the install writes.
        /// @param scope    The install scope's NameMap id.
        /// @return Nothing.
        /// @see `recordClosedPremiseScope`.
static void reopenPremisePatternScope(PremisePatternMap& patterns, NameId scope) {
            char key[kMaxPremisePatternKeyBytes];
            const int32_t len =
                premiseClosedScopeKeyInto(scope, key, kMaxPremisePatternKeyBytes);
            const int32_t id = patterns.inner().lookup(StrSpan(key, len));
            if (id == 0 || patterns.runLen(id) == 0) return;
            assert(patterns.runLen(id) == 1
                && "reopenPremisePatternScope: a closed record with several values");
            patterns.inner().eraseBlobFromRun(id, 0);
        }

/// @brief The caller's gen-scratch slot — the worker's core id, or the
        ///        registry's last slot at a single-threaded seam.
        /// @return The slot.
/// @details Maintains the documented rule-index ordering and scratch lifetime.
static unsigned currentGenSlot() {
            return (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
        }

/// @brief The staging serving one rule pool's index writes on a slot — the
        ///        install's door.
        ///
        /// @details
        /// The pool of all rules stages into the staging bound to the overall
        /// memory (its chains and premise patterns,
        /// `flushRuleIndexStaging(HashMemory&, RuleIndexStaging&)`); the local
        /// and the new local pool into the staging bound to their
        /// premise-pattern index (`LbMemory::premisePatternsOfPool`,
        /// `flushRuleIndexStaging(PremisePatternMap&, RuleIndexStaging&)`).
        /// The staging already bound to the index on the slot is returned; an
        /// unbound one is bound on first use (`RuleStagingRegistry::acquire`).
        /// The mailed pool keeps no index (asserted by
        /// `LbMemory::premisePatternsOfPool`).
        ///
        /// @param mb   The LB.
        /// @param pool One pool bit: `JoinRuleStore::kPoolAll`, `kPoolLocal` or
        ///             `kPoolNewLocal`.
        /// @param slot The caller's gen-scratch slot.
        /// @return The staging.
        /// @see `closeRuleIndexStaging`, `RuleStagingRegistry::acquire`.
static RuleIndexStaging& acquireStagingOfPool(Memory& mb, int32_t pool, unsigned slot) {
            PremisePatternMap& patterns = mb.lbMemory.premisePatternsOfPool(pool);
            if (pool == JoinRuleStore::kPoolAll)
                return ruleStagings().acquire(slot, &mb.overallHashMemory);
            return ruleStagings().acquire(slot, &patterns);
        }

/// @brief Flush a staging's rule-index writes into the `HashMemory`
        ///        instance it is bound to — the write half of a window close
        ///        and the removers' entry seam.
        ///
        /// @details
        /// One in-place rebuild per touched map (`flushOwnerSection` ×2 — the
        /// originals runs and the premise patterns), then the
        /// staging is emptied and unbound. A no-op on an empty
        /// staging (an O(1) probe) that KEEPS its binding: an empty bound
        /// staging belongs to an open frame that has not staged yet (a
        /// removal flushes mid-window), and only a window close
        /// (`closeRuleIndexStaging`) releases bindings. When an existing
        /// chain up to `hm.goalScanChainMark` without a `main` owner gains a
        /// new owner scope, `hm.goalScanChainMark` is lowered to `chainId - 1`
        /// so `IntegrationProcessor::rescanGoalsAgainstNewChains` revisits it
        /// (`D-1005`). Runs on the single-threaded install
        /// seam (the LB's worker claim or a post-join drain) with the slot's
        /// gen-scratch arena.
        ///
        /// @param hm The instance; a non-empty @p st must be bound to it.
        /// @param st The staging.
        /// @return Nothing.
        /// @invariant After return `st.empty()` and every map's bytes equal
        ///            the sequential doors' result.
        /// @see `RuleIndexStaging`, `RuleStagingRegistry`, `Memory::ruleStagingArmDepth`.
static void flushRuleIndexStaging(HashMemory& hm, RuleIndexStaging& st) {
            if (st.empty()) return;
            assert(st.boundTo == &hm
                && "flushRuleIndexStaging: the staging is bound to another instance");
            RT_SCOPE_HERE("RULE_STAGING_FLUSH");
            ScratchArena& gArena = genScratchArenas().forSlot(currentGenSlot());
            const ArenaOffset mark = gArena.cursor();
            int32_t minExistingNewScopeId = 0;
            {
                RT_SCOPE_HERE("FLUSH_ORIGINALS");
                RT_NOTE_ITERATIONS_HERE(st.originals.keyCount());
                flushOwnerSection(hm.originals, st.originals, gArena,
                                  &minExistingNewScopeId, hm.goalScanChainMark);
            }
            {
                RT_SCOPE_HERE("FLUSH_PREMISE_PATTERNS");
                RT_NOTE_ITERATIONS_HERE(st.premisePatterns.keyCount());
                flushOwnerSection(hm.premisePatterns, st.premisePatterns, gArena);
            }
            st.clear();
            st.boundTo = &hm;   // the binding survives a mid-window flush; only a window close releases it
            gArena.popTo(mark);
            if (minExistingNewScopeId > 0 && minExistingNewScopeId <= hm.goalScanChainMark) {
                hm.goalScanChainMark = minExistingNewScopeId - 1;
            }
        }

/// @brief Flush the staging bound to one instance on this slot, if any
        ///        — the removers' entry seam (mid-window: the binding stays).
        ///
        /// @param hm The instance.
        /// @return Nothing.
        /// @see `flushRuleIndexStaging(HashMemory&, RuleIndexStaging&)`.
/// @details Maintains the documented rule-index ordering and scratch lifetime.
static void flushRuleIndexStagingFor(HashMemory& hm) {
            RuleIndexStaging* st = ruleStagings().boundTo(currentGenSlot(), &hm);
            if (st != nullptr) flushRuleIndexStaging(hm, *st);
        }

/// @brief Flush a staging's premise-pattern writes into the premise-pattern
        ///        index it is bound to — the twin of
        ///        `flushRuleIndexStaging(HashMemory&, RuleIndexStaging&)` for
        ///        an index held beside the overall memory.
        ///
        /// @details
        /// The local and the new local pool keep only premise patterns
        /// (`LbMemory::localPremisePatterns`,
        /// `LbMemory::localDeltaPremisePatterns`), so their staging holds no
        /// chain (asserted). One in-place rebuild (`flushOwnerSection`), then
        /// the staging is emptied and keeps its binding, exactly as the
        /// overall memory's flush. A no-op on an empty staging. Runs on the
        /// single-threaded install seam with the slot's gen-scratch arena.
        ///
        /// @param patterns The premise-pattern index; a non-empty @p st must be
        ///                 bound to it.
        /// @param st       The staging.
        /// @return Nothing.
        /// @invariant After return `st.empty()` and the index's bytes equal
        ///            the sequential doors' result.
        /// @see `flushRuleIndexStagingFor(PremisePatternMap&)`, `RuleIndexStaging`.
static void flushRuleIndexStaging(PremisePatternMap& patterns, RuleIndexStaging& st) {
            if (st.empty()) return;
            assert(st.boundTo == &patterns
                && "flushRuleIndexStaging: the staging is bound to another index");
            assert(st.originals.empty()
                && "flushRuleIndexStaging: a premise-pattern index stages no chain");
            RT_SCOPE_HERE("RULE_STAGING_FLUSH");
            ScratchArena& gArena = genScratchArenas().forSlot(currentGenSlot());
            const ArenaOffset mark = gArena.cursor();
            {
                RT_SCOPE_HERE("FLUSH_PREMISE_PATTERNS");
                RT_NOTE_ITERATIONS_HERE(st.premisePatterns.keyCount());
                flushOwnerSection(patterns, st.premisePatterns, gArena);
            }
            st.clear();
            st.boundTo = &patterns;   // the binding survives a mid-window flush; only a window close releases it
            gArena.popTo(mark);
        }

/// @brief Flush the staging bound to one premise-pattern index on this
        ///        slot, if any — the removers' entry seam (mid-window: the
        ///        binding stays).
        ///
        /// @details
        /// The twin of `flushRuleIndexStagingFor(HashMemory&)` for the local
        /// and the new local premise patterns. No staging bound to the index
        /// on this slot is a defined no-op.
        ///
        /// @param patterns The premise-pattern index.
        /// @return Nothing.
        /// @see `flushRuleIndexStaging(PremisePatternMap&, RuleIndexStaging&)`.
static void flushRuleIndexStagingFor(PremisePatternMap& patterns) {
            RuleIndexStaging* st = ruleStagings().boundTo(currentGenSlot(), &patterns);
            if (st != nullptr) flushRuleIndexStaging(patterns, *st);
        }

/// @brief Close the LB's staging window on this slot: flush the
        ///        stagings bound to its overall memory and to its local and
        ///        new local premise patterns and release their bindings — the
        ///        closer of the absorb / apply windows and of the outermost
        ///        install.
        ///
        /// @details
        /// All three, because a window's nested processing rounds stage into
        /// any of them and defer to this closer. Only this LB's indexes: a
        /// staging bound to another LB belongs to that LB's
        /// still-open window further up the call stack (an install's nested
        /// deposit can run a whole processing round on another LB); the
        /// task-end seams assert that every window closed.
        ///
        /// @param mb The LB.
        /// @return Nothing.
        /// @see `flushRuleIndexStagingFor`, `RuleStagingRegistry::slotIsEmpty`.
static void closeRuleIndexStaging(Memory& mb) {
            const unsigned slot = currentGenSlot();
            if (RuleIndexStaging* st = ruleStagings().boundTo(slot, &mb.overallHashMemory)) {
                flushRuleIndexStaging(mb.overallHashMemory, *st);
                st->boundTo = nullptr;
            }
            PremisePatternMap* const indexes[2] = {
                &mb.lbMemory.localPremisePatterns, &mb.lbMemory.localDeltaPremisePatterns };
            for (PremisePatternMap* patterns : indexes) {
                RuleIndexStaging* st = ruleStagings().boundTo(slot, patterns);
                if (st == nullptr) continue;
                flushRuleIndexStaging(*patterns, *st);
                st->boundTo = nullptr;
            }
            refreshUsedAsPremise(mb);
        }

private:

/// @brief Plan a section flush: look every staged key up once and
        ///        assign the misses their future ids in first-touch order —
        ///        the shared prologue of the section flushes.
        ///
        /// @details
        /// The misses are assigned `oldCount + 1, oldCount + 2, ...` in
        /// ordinal order, which is the order the sequential writes minted them
        /// (a key's first write is its first staging), so the key ids after
        /// the flush equal the sequential ids. Nothing is minted here: the
        /// rebuild reads the stored runs first (a mint before it would put the
        /// run-start column and the key store out of step), then
        /// `mintStagedKeys` appends the keys.
        ///
        /// @tparam TypedMap A `TypedColdBlobMap` over a byte key.
        /// @param map     The cold map.
        /// @param section Its staging section.
        /// @param ordOfId The caller's empty page-tier table; filled with
        ///                `oldCount + newN` entries.
        /// @return The plan.
        /// @see `mintStagedKeys`, `HashMap::assignAllRunsGenerated`.
template <class TypedMap>
        static StagedFlushPlan planStagedFlush(TypedMap& map,
                                               const RuleIndexStagingSection& section,
                                               PagedVector<int32_t>& ordOfId) {
            assert(ordOfId.empty() && "planStagedFlush: the plan table must start empty");
            StagedFlushPlan plan{ &ordOfId, map.count(), 0 };
            const int32_t kN = section.keyCount();
            for (int32_t i = 0; i < plan.oldCount; ++i) ordOfId.push_back(0);
            for (int32_t ord = 1; ord <= kN; ++ord) {
                const int32_t id = map.inner().lookup(section.keyAt(ord));
                if (id != 0) {
                    assert(ordOfId[id - 1] == 0
                        && "planStagedFlush: two staged keys resolve to one id");
                    ordOfId.setAt(id - 1, ord);
                } else {
                    ordOfId.push_back(ord);
                    ++plan.newN;
                }
            }
            return plan;
        }

/// @brief Mint the keys a section flush adds, in the plan's id order —
        ///        the epilogue of the section flushes, after the rebuild.
        ///
        /// @tparam TypedMap A `TypedColdBlobMap` over a byte key.
        /// @param map     The cold map (its runs already rebuilt for
        ///                `plan.oldCount + plan.newN` keys).
        /// @param section The staging section.
        /// @param plan    The flush plan.
        /// @return Nothing.
        /// @invariant Every mint receives exactly the id the plan assigned.
        /// @see `planStagedFlush`.
/// @details Maintains the documented rule-index ordering and scratch lifetime.
template <class TypedMap>
        static void mintStagedKeys(TypedMap& map,
                                   const RuleIndexStagingSection& section,
                                   const StagedFlushPlan& plan) {
            for (int32_t i = 0; i < plan.newN; ++i) {
                const int32_t ord = (*plan.ordOfId)[plan.oldCount + i];
                const int32_t id = map.inner().mint(section.keyAt(ord));
                assert(id == plan.oldCount + i + 1
                    && "mintStagedKeys: a new key minted out of sequence");
            }
            assert(map.count() == plan.oldCount + plan.newN
                && "mintStagedKeys: key count diverged from the plan");
        }

/// @brief Flush an owner-run section into its map: every touched key's
        ///        run becomes the sorted-unique union of its run and the staged
        ///        owners; the others are carried over — one rebuild.
        ///
        /// @tparam TypedMap A `TypedColdBlobMap<K, RuleOwnerRec>` over a byte key.
        /// @param map                      The owner map.
        /// @param section                  Its staging section (emptied by the caller after).
        /// @param gArena                   Per-slot gen-scratch arena (page tier for the
        ///                                 tables, byte-bump for the sort chunks).
        /// @param minExistingNewScopeIdOut Optional output receiving the smallest existing key id
        ///                                 (`<= @p existingIdCap`) without a `main` owner that
        ///                                 gained a new owner scope, or `0` if none did.
        /// @param existingIdCap            Upper bound on existing key ids checked for new scopes.
        /// @return Nothing.
        /// @invariant Byte-identical to the sequential `addOwnerToRun` calls.
        /// @see `stageOwnerToRun`, `HashMap::assignAllRunsGenerated`.
/// @details Maintains the documented rule-index ordering and scratch lifetime.
template <class TypedMap>
        static void flushOwnerSection(TypedMap& map,
                                      const RuleIndexStagingSection& section,
                                      ScratchArena& gArena,
                                      int32_t* minExistingNewScopeIdOut = nullptr,
                                      int32_t existingIdCap = 0) {
            if (minExistingNewScopeIdOut != nullptr) *minExistingNewScopeIdOut = 0;
            if (section.empty()) return;
            constexpr int32_t kRec = static_cast<int32_t>(sizeof(RuleOwner));
            const ArenaOffset mark = gArena.cursor();
            DirtyState scratchDirty = DirtyState::Clean;
            PagedVector<int32_t> ordOfId(&gArena, &scratchDirty);
            PagedVector<RuleOwner> owners(&gArena, &scratchDirty);   // the current key's staged owners
            PagedVector<NameId> existingScopes(&gArena, &scratchDirty);
            PagedVector<NameId> newScopes(&gArena, &scratchDirty);
            const StagedFlushPlan plan = planStagedFlush(map, section, ordOfId);
            const int32_t oldCount = plan.oldCount;
            map.inner().assignAllRunsGenerated(oldCount + plan.newN,
                                               [&](int32_t id, auto&& sink) {
                const int32_t ord = ordOfId[id - 1];
                if (ord == 0) {
                    assert(id <= oldCount);
                    sink.unchanged(id);
                    return;
                }
                const bool trackScopeGain = (minExistingNewScopeIdOut != nullptr
                    && *minExistingNewScopeIdOut == 0
                    && id <= oldCount && id <= existingIdCap);
                bool existingHasMain = false;
                if (trackScopeGain) {
                    existingScopes.clear();
                    newScopes.clear();
                }
                const ArenaOffset keyMark = gArena.cursor();
                owners.clear();
                section.forEachItem(ord, [&](const StagedRuleItem& it) {
                    owners.push_back(it.owner);
                });
                StagedSortedUnique pull(gArena, owners.size(),
                    [&](int32_t a, int32_t b) { return owners[a] < owners[b]; },
                    [&](int32_t a, int32_t b) { return owners[a] == owners[b]; });
                int32_t cur = 0;
                bool has = pull.next(cur);
                const auto emitOwner = [&](RuleOwner o) {
                    if (trackScopeGain) {
                        newScopes.push_back(static_cast<NameId>(static_cast<uint64_t>(o) & 0xffffffffu));
                    }
                    char b[sizeof(RuleOwner)];
                    std::memcpy(b, &o, sizeof(RuleOwner));
                    sink.blob(b, kRec);
                };
                if (id <= oldCount) {
                    map.inner().forEachBlobContiguous(id, gArena,
                        [&](const char* bp, int32_t bl) {
                            assert(bl == kRec && "flushOwnerSection: owner blob length drift");
                            RuleOwner e;
                            std::memcpy(&e, bp, sizeof(RuleOwner));
                            if (trackScopeGain) {
                                const NameId es = static_cast<NameId>(static_cast<uint64_t>(e) & 0xffffffffu);
                                if (es == NameMap::MAIN_ID) existingHasMain = true;
                                else existingScopes.push_back(es);
                            }
                            while (has && owners[cur] < e) {
                                emitOwner(owners[cur]);
                                has = pull.next(cur);
                            }
                            if (has && owners[cur] == e) has = pull.next(cur);   // already on the key
                            sink.blob(bp, bl);
                        });
                }
                while (has) {
                    emitOwner(owners[cur]);
                    has = pull.next(cur);
                }
                if (trackScopeGain && !existingHasMain && !newScopes.empty()) {
                    for (int32_t ni = 0; ni < newScopes.size(); ++ni) {
                        const NameId ns = newScopes[ni];
                        bool seen = false;
                        for (int32_t ei = 0; ei < existingScopes.size() && !seen; ++ei)
                            seen = (existingScopes[ei] == ns);
                        if (!seen) {
                            *minExistingNewScopeIdOut = id;
                            break;
                        }
                    }
                }
                gArena.popTo(keyMark);
            }, gArena);
            mintStagedKeys(map, section, plan);
            newScopes.clear();
            existingScopes.clear();
            owners.clear();
            ordOfId.clear();
            gArena.popTo(mark);
        }

};
} // namespace gl
