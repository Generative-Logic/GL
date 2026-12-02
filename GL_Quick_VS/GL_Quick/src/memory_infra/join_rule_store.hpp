/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "paged_vector.hpp"
#include "typed_cold_map.hpp"
#include "../inference/join_core.hpp"

#include <cassert>
#include <cstdint>
#include <type_traits>

namespace gl {

    /// @brief One installed rule of the join engine.
    ///
    /// @details
    /// The rule's premises are `premiseCount` consecutive `JoinAtom`s from
    /// `firstAtom` in the store's atom column, with variables numbered from 0
    /// by first appearance in that premise order; the decimals of the rule's
    /// head template are those numbers plus one. The rule data (head
    /// template, levels, original, justification, scope, marker and demand
    /// fields) is one blob (`serializeLmvIdsBlob`) of `dataLength` bytes at
    /// `dataOffset` in the store's byte column, read through `LmvBlobView`.
    ///
    /// `owner` is the packed install owner that a removal names (the
    /// installed copy text's rule-interner id and the scope). `previousOfOwner`
    /// is the index of the owner's previous record, -1 at its first, so a
    /// removal walks only its owner's records. `pools` holds one bit per rule
    /// pool the record is in (`JoinRuleStore::kPoolAll` and the others); the
    /// bits of the new-local and the mailed pool count while `generation`
    /// equals the store's generation of that pool.
    ///
    /// `ruleOwner` is the packed owner of the rule whose install produced the
    /// copy (the installed rule text's rule-interner id and the scope; two
    /// rules can multiply into one copy), 0 for a record whose install lists
    /// no rule on the copy. `ownerPools` holds one bit per pool in which that
    /// rule still owns the copy: the record's pool bits at the append (none
    /// when `ruleOwner` is 0), a bit leaving when the rule's ownership is
    /// released in that pool or the pool is emptied; the bits of the
    /// new-local and the mailed pool count, as in `pools`, while `generation`
    /// is that pool's. A scope wipe and the removal of the copy's last owner
    /// clear `pools` only.
    ///
    /// An owner-only record (`JoinRuleStore::appendOwnerOnly`) carries only
    /// the ownership of a copy that has no head record: `premiseCount`,
    /// `variableCount`, `dataLength`, `validityId` and `pools` are 0, so it
    /// has no premise, no rule data and no pool; `ownerPools` holds the
    /// pools of its install.
    ///
    /// The field order leaves no padding, so the deload bytes are a pure
    /// function of content.
    struct JoinRuleRecord {
        int64_t owner;
        int64_t ruleOwner;
        int32_t firstAtom;
        int32_t dataOffset;
        int32_t dataLength;
        NameId validityId;
        int32_t generation;
        int32_t previousOfOwner;
        int16_t premiseCount;
        int16_t variableCount;
        int16_t pools;
        int16_t ownerPools;
    };
    static_assert(std::is_trivially_copyable_v<JoinRuleRecord>,
                  "JoinRuleRecord rides a paged column");
    static_assert(std::has_unique_object_representations_v<JoinRuleRecord>,
                  "JoinRuleRecord must have no padding (deload bytes)");
    static_assert(std::has_unique_object_representations_v<JoinAtom>,
                  "JoinAtom must have no padding (deload bytes)");

    /// @brief The installed rules of one logic block as the join engine
    ///        reads them.
    ///
    /// @details
    /// Three paged columns on the block's deloadable arena: the rule records,
    /// their premise atoms and their rule data bytes, and a map from each
    /// owner to its newest record. A rule is appended once per install and
    /// never moved; a removal or a scope wipe clears its pool bits in place.
    ///
    /// One store holds every rule pool of the block, one bit each: all rules
    /// (`kPoolAll`), the local rules (`kPoolLocal`), the new local rules
    /// (`kPoolNewLocal`) and the rules mailed this burst (`kPoolMailed`). An
    /// install appends one record with the bits of the pools it writes
    /// (`HashRuleInstaller::addToHashMemory`), a removal from one pool clears
    /// that pool's bit, and a reset empties one pool (`resetPool`; the
    /// overall memory, `HashMemory::joinPool`, empties the pool of all
    /// rules). The new-local and the mailed pool are emptied by a new
    /// generation, the other two by clearing their bit on every record.
    ///
    /// The records also carry which rules own each copy in each pool
    /// (`JoinRuleRecord::ruleOwner`, `ownerPools`): a copy leaves a pool's
    /// join only with its last owning rule (`releaseCopyOwner`, then `kill`).
    /// A copy without a head record keeps its ownership in an owner-only
    /// record (`appendOwnerOnly`), which is in no pool.
    struct JoinRuleStore {
        static constexpr int32_t kPoolAll = 1;
        static constexpr int32_t kPoolLocal = 2;
        static constexpr int32_t kPoolNewLocal = 4;
        static constexpr int32_t kPoolMailed = 8;

        PagedVector<JoinRuleRecord> rules;
        PagedVector<JoinAtom> atoms;
        PagedVector<char> data;
        TypedColdMap<int64_t, int32_t> lastOfOwner;
        TypedColdMap<int64_t, int32_t>::KeysView lastOfOwnerKeys{ &lastOfOwner.inner() };
        TypedColdMap<int64_t, int32_t>::ValuesView lastOfOwnerValues{ &lastOfOwner.inner() };
        int32_t deltaGeneration = 0;
        int32_t workingGeneration = 0;

        /// @brief Bind the columns and the owner map to the block's arena.
        ///
        /// @param arena The block's deloadable arena.
        /// @param dirty The block's deload dirty state.
        JoinRuleStore(LbArena* arena, DirtyState* dirty)
            : rules(arena, dirty), atoms(arena, dirty), data(arena, dirty),
              lastOfOwner(arena, dirty) {}

        JoinRuleStore(const JoinRuleStore&) = delete;
        JoinRuleStore& operator=(const JoinRuleStore&) = delete;

        /// @brief Append one rule.
        ///
        /// @details
        /// The record joins the pools named by @p pools; a rule is in at most
        /// one of the new-local and the mailed pool, whose generation it
        /// takes.
        ///
        /// @param premises       The rule's premises, variables numbered from
        ///                       0 by first appearance.
        /// @param premiseCount   How many premises there are (at least one).
        /// @param variableCount  How many variables the premises number.
        /// @param ruleData       The rule's data blob (`serializeLmvIdsBlob`).
        /// @param ruleDataLength The blob's length in bytes.
        /// @param owner          The packed install owner a removal names.
        /// @param validityId     The rule's scope.
        /// @param pools          The pool bits (at least one).
        /// @param ruleOwner      The packed owner of the rule whose install
        ///                       produced the copy, which then owns the copy
        ///                       in every pool of @p pools; 0 when the install
        ///                       lists no rule on the copy (the record is
        ///                       owned in no pool).
        /// @return The new record's index.
        int32_t append(const JoinAtom* premises, int32_t premiseCount, int32_t variableCount,
                       const char* ruleData, int32_t ruleDataLength, int64_t owner,
                       NameId validityId, int32_t pools, int64_t ruleOwner) {
            assert(premiseCount >= 1 && premiseCount <= INT16_MAX
                && "JoinRuleStore::append: a rule has a premise");
            assert(variableCount >= 0 && variableCount <= INT16_MAX
                && "JoinRuleStore::append: variable count out of range");
            assert(ruleDataLength > 0 && "JoinRuleStore::append: a rule has data");
            assert(pools != 0 && (pools & ~(kPoolAll | kPoolLocal | kPoolNewLocal | kPoolMailed)) == 0
                && "JoinRuleStore::append: unknown pool bits");
            assert(!((pools & kPoolNewLocal) != 0 && (pools & kPoolMailed) != 0)
                && "JoinRuleStore::append: a rule is new local or mailed, not both");
            assert(ruleOwner >= 0 && "JoinRuleStore::append: a packed rule owner is not negative");
            JoinRuleRecord record{};
            record.owner = owner;
            record.ruleOwner = ruleOwner;
            record.firstAtom = atoms.size();
            record.dataOffset = data.size();
            record.dataLength = ruleDataLength;
            record.validityId = validityId;
            record.generation = (pools & kPoolNewLocal) != 0 ? deltaGeneration
                              : ((pools & kPoolMailed) != 0 ? workingGeneration : 0);
            record.previousOfOwner = lastOfOwner.findOr(owner, -1);
            record.premiseCount = static_cast<int16_t>(premiseCount);
            record.variableCount = static_cast<int16_t>(variableCount);
            record.pools = static_cast<int16_t>(pools);
            record.ownerPools = ruleOwner != 0 ? record.pools : static_cast<int16_t>(0);
            for (int32_t k = 0; k < premiseCount; ++k) atoms.push_back(premises[k]);
            data.appendRun(ruleData, ruleDataLength);
            rules.push_back(record);
            const int32_t index = rules.size() - 1;
            lastOfOwner.upsert(owner, index);
            return index;
        }

        /// @brief Append an owner-only record: one rule's ownership of a copy
        ///        that has no head record.
        ///
        /// @details
        /// A copy with more premises than an install key holds gets no head
        /// record (`HashRuleInstaller::addToHashMemory`); its install appends
        /// this record instead, with the copy owner and the rule owner the
        /// head record would have had. The record has nothing to bind:
        /// `premiseCount`, `variableCount` and `dataLength` are 0,
        /// `firstAtom` and `dataOffset` are the current ends of the atom and
        /// the byte column (no atom and no byte is appended), and
        /// `validityId` is 0. `pools` is 0, so the record is in no pool:
        /// never alive, never bound or fired, and `forEachPremiseCore` and
        /// `TheoremStore::recordNewCores` read no core from it. `ownerPools`
        /// is @p pools and `generation` is stamped as `append` stamps it, so
        /// the rule owns the copy in every pool of the install, the
        /// new-local and the mailed pool in their current generation
        /// (`ownedIn`). The record joins the owner chain (`lastOfOwner`,
        /// `previousOfOwner`), so `copyRuleOwners`, `releaseCopyOwner` and
        /// every reader of the copy ownership see it. `kill` and
        /// `killScopes` find no pool bit to clear on it; `resetPool` clears
        /// its ownership bit of the pool of all rules or of the local pool,
        /// as on every record.
        ///
        /// @param owner     The packed copy owner (the copy text's
        ///                  rule-interner id and the install scope).
        /// @param ruleOwner The packed owner of the rule whose install
        ///                  produced the copy (positive, asserted).
        /// @param pools     The pool bits of the install: at least one,
        ///                  known bits only, not both the new-local and the
        ///                  mailed pool (asserted).
        /// @return The new record's index.
        /// @invariant Appends one record and no atom or rule byte.
        /// @see append, ownedIn, copyRuleOwners, releaseCopyOwner.
        int32_t appendOwnerOnly(int64_t owner, int64_t ruleOwner, int32_t pools) {
            assert(ruleOwner > 0
                && "JoinRuleStore::appendOwnerOnly: an owner-only record names the rule that owns the copy");
            assert(pools != 0
                && "JoinRuleStore::appendOwnerOnly: an owner-only record owns its copy in some pool");
            assert((pools & ~(kPoolAll | kPoolLocal | kPoolNewLocal | kPoolMailed)) == 0
                && "JoinRuleStore::appendOwnerOnly: unknown pool bits");
            assert(!((pools & kPoolNewLocal) != 0 && (pools & kPoolMailed) != 0)
                && "JoinRuleStore::appendOwnerOnly: a copy is new local or mailed, not both");
            JoinRuleRecord record{};
            record.owner = owner;
            record.ruleOwner = ruleOwner;
            record.firstAtom = atoms.size();
            record.dataOffset = data.size();
            record.dataLength = 0;
            record.validityId = 0;
            record.generation = (pools & kPoolNewLocal) != 0 ? deltaGeneration
                              : ((pools & kPoolMailed) != 0 ? workingGeneration : 0);
            record.previousOfOwner = lastOfOwner.findOr(owner, -1);
            record.premiseCount = 0;
            record.variableCount = 0;
            record.pools = 0;
            record.ownerPools = static_cast<int16_t>(pools);
            rules.push_back(record);
            const int32_t index = rules.size() - 1;
            lastOfOwner.upsert(owner, index);
            return index;
        }

        /// @brief Take an owner's rules out of some pools.
        ///
        /// @details
        /// An owner-only record (`appendOwnerOnly`) is in no pool and loses
        /// no bit.
        ///
        /// @param owner The packed install owner.
        /// @param pools The pool bits to clear.
        /// @return How many records lost a bit.
        int32_t kill(int64_t owner, int32_t pools) {
            int32_t killed = 0;
            for (int32_t i = lastOfOwner.findOr(owner, -1); i >= 0; ) {
                const JoinRuleRecord& r = rules[i];
                assert(r.owner == owner && "JoinRuleStore::kill: the owner chain left its owner");
                const int32_t previous = r.previousOfOwner;
                if ((r.pools & pools) != 0) {
                    JoinRuleRecord changed = r;
                    changed.pools = static_cast<int16_t>(changed.pools & ~pools);
                    rules.setAt(i, changed);
                    ++killed;
                }
                i = previous;
            }
            return killed;
        }

        /// @brief Take every rule whose scope a predicate closes out of all
        ///        pools.
        ///
        /// @details
        /// A record in no pool, an owner-only record included, is passed
        /// over: there is no bit to clear and its scope is not read.
        ///
        /// @tparam Closed Callable `bool(NameId validityId)`.
        /// @param closed True for a closed scope.
        /// @return How many records were taken out.
        template <class Closed>
        int32_t killScopes(Closed closed) {
            int32_t killed = 0;
            for (int32_t i = 0; i < rules.size(); ++i) {
                const JoinRuleRecord& r = rules[i];
                if (r.pools == 0 || !closed(r.validityId)) continue;
                JoinRuleRecord changed = r;
                changed.pools = 0;
                rules.setAt(i, changed);
                ++killed;
            }
            return killed;
        }

        /// @brief Empty one pool.
        ///
        /// @details
        /// The new-local and the mailed pool take a new generation, which ends
        /// both the membership and the rule ownership of their records. The
        /// other two clear their bit from the pool bits and the ownership bits
        /// of every record; when no record is left in any pool, the columns
        /// are emptied. An owner-only record is never in a pool, so it keeps
        /// no column alive.
        ///
        /// Emptying the columns drops the ownership the records still hold.
        /// It may drop none in the pool of all rules, the local or the new
        /// local pool (asserted): a removal releases that ownership first.
        /// The mailed pool's ownership of the current generation may go: the
        /// one caller that empties the pool of all rules, the theorem store's
        /// refill (`TheoremStore::withdraw`), resets the mailed pool in its
        /// next statement, so no reader sees the difference.
        ///
        /// @param pool One pool bit.
        void resetPool(int32_t pool) {
            if (pool == kPoolNewLocal) { ++deltaGeneration; return; }
            if (pool == kPoolMailed) { ++workingGeneration; return; }
            assert((pool == kPoolAll || pool == kPoolLocal)
                && "JoinRuleStore::resetPool: one pool bit");
            bool anyLeft = false;
            for (int32_t i = 0; i < rules.size(); ++i) {
                const JoinRuleRecord& r = rules[i];
                if ((r.pools & pool) != 0 || (r.ownerPools & pool) != 0) {
                    JoinRuleRecord changed = r;
                    changed.pools = static_cast<int16_t>(changed.pools & ~pool);
                    changed.ownerPools = static_cast<int16_t>(changed.ownerPools & ~pool);
                    rules.setAt(i, changed);
                }
                if (alive(rules[i])) anyLeft = true;
            }
            if (anyLeft) return;
            for (int32_t i = 0; i < rules.size(); ++i)
                assert(!ownedIn(rules[i], kPoolAll) && !ownedIn(rules[i], kPoolLocal)
                    && !ownedIn(rules[i], kPoolNewLocal)
                    && "JoinRuleStore::resetPool: emptying the columns drops no ownership outside the mailed pool");
            clear();
        }

        /// @brief Whether a record is in a pool.
        ///
        /// @param r    A record of this store.
        /// @param pool One pool bit.
        /// @return True when the record holds the bit and, for the new-local
        ///         and the mailed pool, belongs to the pool's generation.
        bool inPool(const JoinRuleRecord& r, int32_t pool) const {
            if ((r.pools & pool) == 0) return false;
            if (pool == kPoolNewLocal) return r.generation == deltaGeneration;
            if (pool == kPoolMailed) return r.generation == workingGeneration;
            return true;
        }

        /// @brief Whether a record is in any pool.
        ///
        /// @param r A record of this store.
        /// @return True when some pool still holds the record.
        bool alive(const JoinRuleRecord& r) const {
            return inPool(r, kPoolAll) || inPool(r, kPoolLocal)
                || inPool(r, kPoolNewLocal) || inPool(r, kPoolMailed);
        }

        /// @brief Whether a record's rule still owns the record's copy in a
        ///        pool.
        ///
        /// @details
        /// The ownership twin of `inPool`: the record holds the pool's bit in
        /// `ownerPools` and, for the new-local and the mailed pool, belongs
        /// to the pool's generation, so emptying a memory ends its
        /// ownerships exactly as it ends its membership. Ownership is
        /// independent of membership: a scope wipe or the removal of the
        /// copy's last owner takes a record out of a pool without touching
        /// its ownership bits.
        ///
        /// @param r    A record of this store.
        /// @param pool One pool bit (asserted).
        /// @return True when the record's `ruleOwner` owns the record's copy
        ///         in @p pool.
        /// @invariant Reads only.
        /// @see inPool, copyRuleOwners, releaseCopyOwner.
        bool ownedIn(const JoinRuleRecord& r, int32_t pool) const {
            assert((pool == kPoolAll || pool == kPoolLocal || pool == kPoolNewLocal || pool == kPoolMailed)
                && "JoinRuleStore::ownedIn: one pool bit");
            if ((r.ownerPools & pool) == 0) return false;
            if (pool == kPoolNewLocal) return r.generation == deltaGeneration;
            if (pool == kPoolMailed) return r.generation == workingGeneration;
            return true;
        }

        /// @brief The rules that own a copy in a pool, ascending.
        ///
        /// @details
        /// Walks the records of @p copyOwner (newest first, through
        /// `lastOfOwner` and `previousOfOwner`) and collects the distinct
        /// `ruleOwner` of every record owned in @p pool (`ownedIn`), sorted
        /// ascending: the owner run of the copy in the memory of @p pool. A
        /// copy without a record in this store has no owner here.
        ///
        /// @param copyOwner The packed copy owner (the copy text's
        ///                  rule-interner id and the install scope).
        /// @param pool      One pool bit.
        /// @param out       Receives the rule owners; capacity @p cap.
        /// @param cap       The capacity of @p out; more distinct owners than
        ///                  @p cap is a contract violation (asserted).
        /// @return How many rule owners own the copy in @p pool.
        /// @invariant Reads only; allocates nothing.
        /// @see ownedIn, releaseCopyOwner.
        int32_t copyRuleOwners(int64_t copyOwner, int32_t pool, int64_t* out, int32_t cap) const {
            assert((pool == kPoolAll || pool == kPoolLocal || pool == kPoolNewLocal || pool == kPoolMailed)
                && "JoinRuleStore::copyRuleOwners: one pool bit");
            int32_t count = 0;
            for (int32_t i = lastOfOwner.findOr(copyOwner, -1); i >= 0; ) {
                const JoinRuleRecord& r = rules[i];
                assert(r.owner == copyOwner
                    && "JoinRuleStore::copyRuleOwners: the owner chain left its owner");
                const int32_t previous = r.previousOfOwner;
                if (ownedIn(r, pool)) {
                    int32_t at = count;
                    while (at > 0 && out[at - 1] > r.ruleOwner) --at;
                    if (at == 0 || out[at - 1] != r.ruleOwner) {
                        assert(count < cap
                            && "JoinRuleStore::copyRuleOwners: more owners than the caller holds");
                        for (int32_t k = count; k > at; --k) out[k] = out[k - 1];
                        out[at] = r.ruleOwner;
                        ++count;
                    }
                }
                i = previous;
            }
            return count;
        }

        /// @brief The most rules `releaseCopyOwner` expects to own one copy
        ///        in one pool.
        static constexpr int32_t kMaxCopyRuleOwners = 256;

        /// @brief Release one rule's ownership of a copy in a pool.
        ///
        /// @details
        /// Clears the pool's bit from `ownerPools` on every record of the
        /// pair (@p copyOwner, @p ruleOwner) owned in @p pool, then counts the
        /// distinct rules that still own the copy there. The records stay in
        /// their pools: the caller takes the copy out of the pool (`kill`)
        /// when no rule is left.
        ///
        /// @param copyOwner The packed copy owner.
        /// @param ruleOwner The packed owner of the leaving rule (positive,
        ///                  asserted).
        /// @param pool      One pool bit (asserted).
        /// @return How many other rules still own the copy in @p pool.
        /// @invariant Allocates nothing; the count is bounded by
        ///            `kMaxCopyRuleOwners` (asserted).
        /// @see copyRuleOwners, kill.
        int32_t releaseCopyOwner(int64_t copyOwner, int64_t ruleOwner, int32_t pool) {
            assert(ruleOwner > 0 && "JoinRuleStore::releaseCopyOwner: a rule owner is positive");
            assert((pool == kPoolAll || pool == kPoolLocal || pool == kPoolNewLocal || pool == kPoolMailed)
                && "JoinRuleStore::releaseCopyOwner: one pool bit");
            for (int32_t i = lastOfOwner.findOr(copyOwner, -1); i >= 0; ) {
                const JoinRuleRecord& r = rules[i];
                assert(r.owner == copyOwner
                    && "JoinRuleStore::releaseCopyOwner: the owner chain left its owner");
                const int32_t previous = r.previousOfOwner;
                if (r.ruleOwner == ruleOwner && ownedIn(r, pool)) {
                    JoinRuleRecord changed = r;
                    changed.ownerPools = static_cast<int16_t>(changed.ownerPools & ~pool);
                    rules.setAt(i, changed);
                }
                i = previous;
            }
            int64_t owners[kMaxCopyRuleOwners];
            return copyRuleOwners(copyOwner, pool, owners, kMaxCopyRuleOwners);
        }

        /// @brief Copy a rule's premises into a caller array.
        ///
        /// @param r   A record of this store with premises; an owner-only
        ///            record has none (asserted).
        /// @param out Receives the premises; capacity at least `r.premiseCount`.
        void copyPremises(const JoinRuleRecord& r, JoinAtom* out) const {
            assert(r.premiseCount > 0
                && "JoinRuleStore::copyPremises: an owner-only record has no premise");
            atoms.copyRunTo(r.firstAtom, r.premiseCount, out);
        }

        /// @brief Whether a seeded join of a rule can bind a premise to a
        ///        seed row.
        ///
        /// @details
        /// Reads the premises' predicates in place, without copying the
        /// rule: the join asks this before it reads a rule of a seeded batch
        /// (`joinMarkSeedPredicates`).
        ///
        /// @param r         A record of this store.
        /// @param marks     The seed predicates in this store's name space.
        /// @param markCount The length of @p marks.
        /// @return True when some premise carries a marked predicate with
        ///         the marked negation.
        /// @invariant Reads only.
        /// @see joinPremiseSeeded.
        bool anyPremiseSeeded(const JoinRuleRecord& r, const uint8_t* marks, int32_t markCount) const {
            for (int32_t p = 0; p < r.premiseCount; ++p)
                if (joinPremiseSeeded(atoms[r.firstAtom + p], marks, markCount)) return true;
            return false;
        }

        /// @brief Copy a rule's data blob into a caller buffer.
        ///
        /// @param r   A record of this store with rule data; an owner-only
        ///            record has none (asserted).
        /// @param out Receives the blob; capacity at least `r.dataLength`.
        void copyData(const JoinRuleRecord& r, char* out) const {
            assert(r.dataLength > 0
                && "JoinRuleStore::copyData: an owner-only record has no rule data");
            data.copyRunTo(r.dataOffset, r.dataLength, out);
        }

        /// @brief Empty the store and restart both generations.
        void clear() {
            rules.clear();
            atoms.clear();
            data.clear();
            lastOfOwner.resetToFresh();
            deltaGeneration = 0;
            workingGeneration = 0;
        }

        /// @brief Drop every page of the store (the teardown path).
        void release() {
            rules.release();
            atoms.release();
            data.release();
            lastOfOwner.release();
            deltaGeneration = 0;
            workingGeneration = 0;
        }

        /// @brief The arena bytes the store pins.
        ///
        /// @return The sum of the columns' and the owner map's live bytes.
        int64_t liveBytes() const {
            return rules.liveBytes() + atoms.liveBytes() + data.liveBytes()
                + lastOfOwner.liveBytes();
        }
    };

} // namespace gl
