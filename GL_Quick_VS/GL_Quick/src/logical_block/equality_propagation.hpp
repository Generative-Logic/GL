/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory_infra/static_mappings_table.hpp"
#include "../logical_block/pending_int_group_queue.hpp"
#include "../logical_block/statement_registry_operations.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../project_paths.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory.hpp"
#include "../filter.hpp"
#include "../compilation_state.hpp"
#include "../compiler/expression_parser.hpp"
#include "../compiler/compilation_normalizer.hpp"
#include "../compiler/compilation_persistence.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../inference/hash_key_builder.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/hash_rule_classifier.hpp"
#include "../inference/hash_request_generator.hpp"
#include "../inference/hash_rule_evaluator.hpp"
#include "../inference/burst_stop_line.hpp"
#include "../logical_block/logic_block_identity.hpp"
#include "../logical_block/statement_knowledge.hpp"
#include "../logical_block/deferred_ancestor_admission.hpp"
#include "../logical_block/update_global_single_chapter_record.hpp"
#include "../logical_block/or_implication_refuter.hpp"
#include "../logical_block/or_implication_selection.hpp"
#include "../logical_block/watch_bridge.hpp"
#include "../logical_block/canonical_form_cache.hpp"
#include "../logical_block/compact_canon_pair.hpp"
#include "../logical_block/numeric_less.hpp"
#include "../logical_block/implication_subproof_outcome.hpp"
#include "../logical_block/collected_record.hpp"
#include "../logical_block/collected_arena.hpp"
#include "../logical_block/new_variable_store.hpp"
#include "../logical_block/witness_meta_store.hpp"
#include "../logical_block/rejection_record.hpp"
#include "../logical_block/rejection_store.hpp"
#include "../logical_block/scanned_token_runs.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/scope_type_resolver.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/integration_instruction_builder.hpp"
#include "../logical_block/unary_rule_memory.hpp"
#include "../logical_block/admission_marker_builder.hpp"
#include "../compiler/existence_rule_compiler.hpp"
#include "../compiler/implication_builder.hpp"
#include "../compiler/or_rule_compiler.hpp"
#include "../compiler/structural_compiler.hpp"
#include "../compiler/supporting_rule_compiler.hpp"
#include "../compiler/compilation_reuse.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../proof/worker_context.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../memory_infra/steward.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../mail_log.hpp"
#include "../simple_map_store.hpp"
#include "../memory_infra/or_implication_match_index.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "phase13_timing_slot.hpp"
#include "watch_ledger.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>
#include <vector>
namespace gl {
class CaseProcessor;
class ProofHistory;
class StatementMemory;
class WatchProcessor;
namespace tests { struct EqualityPropagationFixture; }

/// @brief Which application classes of a block hold a given member: the
///        postings `member id -> (class map bucket, class index)` over
///        `Memory::equivalenceClassesMap`.
///
/// @details
/// The lean negated-equality expansion asks, per scope, for the classes that
/// hold one of the two sides of the negation; every other class of the
/// scope yields nothing. The index is a snapshot: it is valid while the class
/// map is unchanged, which holds inside one class apply (nothing there admits
/// a positive equality) and inside one expansion (its publications are
/// negated equalities). Built once by `build`, read by `sideClasses`.
/// Postings follow the interner-plus-chain idiom of `EquiClassTable`: one
/// interned entry per member id, a head cell per entry, three node columns.
/// Transient scratch on a gen-scratch arena's page tier; no heap, no block
/// state.
///
/// @invariant After `build`, `scopeCount()` and `classCountAt(b)` equal the
///            class map's key count and run lengths at build time.
/// @see EqualityPropagation::applyEquivalenceClassToNegatedEquality,
///      EquiClassTable.
class NegatedEqualityClassIndex {
public:
    /// The most classes of one scope that hold a side (the classes of one
    /// scope are disjoint, so two suffice; the room is a tripwire margin).
    static constexpr int32_t kMaxSideClasses = 8;

    /// @brief Bind to a gen-scratch arena; nothing is allocated yet.
    ///
    /// @details
    /// The containers allocate pages on the arena's page tier at the first
    /// posting; an index that is never built allocates nothing.
    ///
    /// @param arena Page-tier gen-scratch arena.
    /// @param dirty The caller's scratch `DirtyState` cell.
    /// @return The empty, unbuilt index.
    NegatedEqualityClassIndex(LbArena* arena, DirtyState* dirty)
        : tokens_(arena, dirty), headById_(arena, dirty), nodeBucket_(arena, dirty),
          nodeClass_(arena, dirty), nodeNext_(arena, dirty), classCounts_(arena, dirty),
          sortedScopes_(arena, dirty) {
        assert(arena != nullptr && dirty != nullptr
            && "NegatedEqualityClassIndex: arena and dirty cell required");
    }

    NegatedEqualityClassIndex(const NegatedEqualityClassIndex&) = delete;
    NegatedEqualityClassIndex& operator=(const NegatedEqualityClassIndex&) = delete;

    /// @brief Post every member of every class of the block's class map.
    ///
    /// @details
    /// Walks the buckets `1..count()` of `equivalenceClassesMap` and their
    /// classes in stored order and posts `(bucket, class index)` under each
    /// member id. A class blob that straddles a page is assembled on
    /// @p viewScratch's byte tier and released right after its members are
    /// posted. Called once per index.
    ///
    /// @param mb          The block whose class map is indexed (read only).
    /// @param viewScratch Byte-tier scratch for straddling class blobs.
    /// @return Nothing.
    void build(const Memory& mb, ScratchArena& viewScratch) {
        assert(!built_ && "NegatedEqualityClassIndex: built once");
        const int32_t keyCount = mb.equivalenceClassesMap.count();
        for (int32_t bucket = 1; bucket <= keyCount; ++bucket) {
            const int32_t classCount = mb.equivalenceClassesMap.runLen(bucket);
            classCounts_.push_back(classCount);
            for (int32_t c = 0; c < classCount; ++c) {
                ScratchScope viewWindow(viewScratch);
                int32_t length = 0;
                const char* bytes = mb.equivalenceClassesMap.inner().peekBlobContiguous(
                    bucket, c, length, viewScratch);
                const EquivalenceClassView view{bytes, length};
                const int32_t memberCount = view.memberCount();
                for (int32_t m = 0; m < memberCount; ++m) post(view.memberId(m), bucket, c);
            }
        }
        if (keyCount == 1) {
            sortedScopes_.push_back(mb.equivalenceClassesMap.keyAt(1));
        } else if (keyCount > 1) {
            ScratchScope sortWindow(viewScratch);
            int32_t* order = reinterpret_cast<int32_t*>(viewScratch.resolve(
                viewScratch.alloc(keyCount * static_cast<int32_t>(sizeof(int32_t)), alignof(int32_t))));
            for (int32_t i = 0; i < keyCount; ++i) order[i] = i + 1;
            std::sort(order, order + keyCount, [&](int32_t a, int32_t b) {
                return compareSpans(mb.nameMap.decodeView(mb.equivalenceClassesMap.keyAt(a)),
                                    mb.nameMap.decodeView(mb.equivalenceClassesMap.keyAt(b))) < 0;
            });
            for (int32_t i = 0; i < keyCount; ++i)
                sortedScopes_.push_back(mb.equivalenceClassesMap.keyAt(order[i]));
        }
        built_ = true;
    }

    /// @brief Whether `build` has run.
    ///
    /// @details An unbuilt index answers nothing; the expansion builds its
    /// own when its caller passes none.
    ///
    /// @return True after `build`.
    bool built() const { return built_; }

    /// @brief The number of class map buckets the index was built over.
    ///
    /// @details The expansion asserts it against the live class map before
    /// each use: a mismatch means the map changed under the index.
    ///
    /// @return The key count of the class map at build time.
    int32_t scopeCount() const {
        assert(built_ && "NegatedEqualityClassIndex: read before build");
        return classCounts_.size();
    }

    /// @brief The number of classes bucket @p bucket held at build time.
    ///
    /// @details The expansion asserts it against the live run length before
    /// each use.
    ///
    /// @param bucket A class map bucket id, `1 <= bucket <= scopeCount()`.
    /// @return The bucket's class count at build time.
    int32_t classCountAt(int32_t bucket) const {
        assert(built_ && bucket >= 1 && bucket <= classCounts_.size()
            && "NegatedEqualityClassIndex: bucket outside the index");
        return classCounts_[bucket - 1];
    }

    /// @brief The classes of bucket @p bucket that hold @p left or
    ///        @p right, ascending by class index.
    ///
    /// @details
    /// Collects the postings of the two members at @p bucket, drops a class
    /// both members name, and sorts the indices: the order in which a scan of
    /// the bucket's classes meets the classes with a side. A member id 0 (a
    /// name not interned) and a member no class holds contribute nothing.
    ///
    /// @param bucket A class map bucket id.
    /// @param left   The negation's left member id, or 0.
    /// @param right  The negation's right member id, or 0.
    /// @param out    Receives the class indices.
    /// @param cap    Capacity of @p out; more classes assert (Rule 19).
    /// @return The number of class indices written.
    int32_t sideClasses(int32_t bucket, NameId left, NameId right,
                        int32_t* out, int32_t cap) const {
        assert(built_ && "NegatedEqualityClassIndex: read before build");
        int32_t n = 0;
        const NameId members[2] = {left, right};
        for (const NameId member : members) {
            if (member == 0) continue;
            const int32_t entry = tokens_.lookup(member);
            if (entry == 0) continue;
            for (int32_t node = headById_[entry - 1]; node != -1; node = nodeNext_[node]) {
                if (nodeBucket_[node] != bucket) continue;
                const int32_t c = nodeClass_[node];
                bool seen = false;
                for (int32_t k = 0; k < n && !seen; ++k) seen = out[k] == c;
                if (seen) continue;
                assert(n < cap && "NegatedEqualityClassIndex: more classes of one scope hold a side than the caller holds");
                out[n++] = c;
            }
        }
        std::sort(out, out + n);
        return n;
    }

    /// @brief Number of distinct equivalence-class scopes held in `sortedScopes_`.
    /// @details Matches `scopeCount()` once `build()` completes.
    /// @return Count of indexed scopes.
    /// @invariant Requires `built()`.
    int32_t sortedScopeCount() const {
        assert(built_ && "NegatedEqualityClassIndex: sortedScopeCount read before build");
        return sortedScopes_.size();
    }

    /// @brief Scope id at @p index in lexicographical scope-text order.
    /// @details Returns the pre-sorted `NameId` collected once during `build()`.
    /// @param index Zero-based position in `0 .. sortedScopeCount() - 1`.
    /// @return Scope `NameId` at @p index.
    /// @invariant Requires `built()` and valid bounds (both asserted).
    NameId sortedScopeAt(int32_t index) const {
        assert(built_ && index >= 0 && index < sortedScopes_.size()
            && "NegatedEqualityClassIndex: sortedScopeAt index out of bounds");
        return sortedScopes_[index];
    }

private:
    /// @brief Append one posting `(bucket, class index)` to @p member's chain.
    ///
    /// @details O(1): mints the member's entry on first sight, then prepends
    /// a node. Chain order is not observable (`sideClasses` sorts).
    ///
    /// @param member     The member id (non-zero).
    /// @param bucket     The class map bucket id.
    /// @param classIndex The class's index in the bucket's run.
    /// @return Nothing.
    void post(NameId member, int32_t bucket, int32_t classIndex) {
        assert(member != 0 && "NegatedEqualityClassIndex: a class member is not interned");
        const int32_t entry = tokens_.mint(member);
        assert(entry >= 1 && "NegatedEqualityClassIndex: mint returned a null id");
        while (headById_.size() < entry) headById_.push_back(-1);
        const int32_t node = nodeClass_.size();
        nodeBucket_.push_back(bucket);
        nodeClass_.push_back(classIndex);
        nodeNext_.push_back(headById_[entry - 1]);
        headById_.setAt(entry - 1, node);
    }

    ColdHashSet<PodKeyStore<NameId>> tokens_;
    PagedVector<int32_t> headById_;
    PagedVector<int32_t> nodeBucket_;
    PagedVector<int32_t> nodeClass_;
    PagedVector<int32_t> nodeNext_;
    PagedVector<int32_t> classCounts_;
    PagedVector<NameId> sortedScopes_;
    bool built_ = false;
};

/// @brief Zero-heap per-`(row, scope)` deduplicator for candidate argument tuples
///        passed to `stageProduct` inside `EqualityPropagation::stageReadSpellings`.
///
/// @details
/// Holds up to 32 distinct tuples inline in a stack-resident 64-slot open-addressed
/// table (SplitMix64-mixed hash, load factor at most 0.5) so common rows allocate
/// zero arena pages. On the 33rd distinct tuple it lazily constructs an
/// arena-backed `ColdHashSet<BytesKeyStore>`, copies the 32 inline tuples into it,
/// and serves all subsequent insertions from the overflow set.
///
/// @invariant Zero heap allocation; @p arena and @p dirty must outlive this object
///            and be destroyed in reverse order relative to any owning `ScratchScope`.
/// @see EqualityPropagation::stageReadSpellings, mixPremisePatternBits.
class TriedArgsSet {
public:
    static constexpr int32_t kInlineMax = 32;
    static constexpr int32_t kInlineSlots = 64;

    /// @brief Construct an empty tuple set for fixed-arity `NameId` arguments.
    ///
    /// @details Initializes the inline open-addressed slot array to empty (`-1`)
    ///          and leaves the overflow cold hash set unconstructed until the
    ///          33rd distinct tuple arrives.
    ///
    /// @param argN  Argument count per tuple (`0 <= argN <= MAX_ARITY`).
    /// @param arena Page-tier scratch arena for overflow storage.
    /// @param dirty Caller's scratch `DirtyState` flag.
    /// @return Constructed empty tuple set.
    TriedArgsSet(int32_t argN, LbArena* arena, DirtyState* dirty)
        : argN_(argN), arena_(arena), dirty_(dirty) {
        assert(argN >= 0 && argN <= ExecutionParameters::MAX_ARITY
            && "TriedArgsSet: arity out of bounds");
        assert(arena != nullptr && dirty != nullptr
            && "TriedArgsSet: arena and dirty cell required");
        for (int32_t i = 0; i < kInlineSlots; ++i) inlineSlots_[i] = -1;
    }

    TriedArgsSet(const TriedArgsSet&) = delete;
    TriedArgsSet& operator=(const TriedArgsSet&) = delete;

    /// @brief Insert @p args if not already present.
    ///
    /// @details Probes the inline open-addressed table while at most `kInlineMax`
    ///          distinct tuples have been recorded. When a 33rd distinct tuple
    ///          arrives, initializes the arena-backed `ColdHashSet<BytesKeyStore>`,
    ///          migrates the 32 inline tuples verbatim, and inserts @p args there.
    ///
    /// @param args Pointer to `argN_` argument ids (may be null only when `argN_ == 0`).
    /// @return `true` iff @p args was newly inserted; `false` iff it was already seen.
    bool tryInsert(const NameId* args) {
        assert((argN_ == 0 || args != nullptr)
            && "TriedArgsSet::tryInsert: non-zero arity requires argument array");
        const int32_t byteLen = argN_ * static_cast<int32_t>(sizeof(NameId));
        if (!useOverflow_) {
            const uint64_t h = hashArgs(args);
            int32_t slot = static_cast<int32_t>(h & (kInlineSlots - 1));
            while (inlineSlots_[slot] >= 0) {
                const NameId* stored = inlineArgs_ + inlineSlots_[slot] * argN_;
                if (argN_ == 0 || std::memcmp(stored, args, static_cast<std::size_t>(byteLen)) == 0)
                    return false;
                slot = (slot + 1) & (kInlineSlots - 1);
            }
            if (inlineCount_ < kInlineMax) {
                if (argN_ > 0) {
                    std::memcpy(inlineArgs_ + inlineCount_ * argN_, args,
                                static_cast<std::size_t>(byteLen));
                }
                inlineSlots_[slot] = inlineCount_++;
                return true;
            }
            overflow_.emplace(arena_, dirty_);
            for (int32_t i = 0; i < inlineCount_; ++i) {
                overflow_->mint(StrSpan(
                    reinterpret_cast<const char*>(inlineArgs_ + i * argN_), byteLen));
            }
            useOverflow_ = true;
            overflow_->mint(StrSpan(reinterpret_cast<const char*>(args), byteLen));
            return true;
        }
        const StrSpan key(reinterpret_cast<const char*>(args), byteLen);
        if (overflow_->lookup(key) != 0) return false;
        overflow_->mint(key);
        return true;
    }

private:
    /// @brief Compute a SplitMix64-mixed hash over `argN_` argument ids.
    ///
    /// @details Combines `argN_` with each argument id through `mixPremisePatternBits`
    ///          to spread adjacent or repeated `NameId` values evenly across `inlineSlots_`.
    ///
    /// @param args Pointer to `argN_` argument ids.
    /// @return 64-bit hash value.
    uint64_t hashArgs(const NameId* args) const noexcept {
        uint64_t h = mixPremisePatternBits(static_cast<uint64_t>(argN_));
        for (int32_t j = 0; j < argN_; ++j) {
            h = mixPremisePatternBits(
                h ^ (static_cast<uint64_t>(static_cast<uint32_t>(args[j]))
                     + 0x9e3779b97f4a7c15ull));
        }
        return h;
    }

    int32_t argN_ = 0;
    LbArena* arena_ = nullptr;
    DirtyState* dirty_ = nullptr;
    NameId inlineArgs_[kInlineMax * ExecutionParameters::MAX_ARITY] = {};
    int32_t inlineSlots_[kInlineSlots] = {};
    int32_t inlineCount_ = 0;
    bool useOverflow_ = false;
    std::optional<ColdHashSet<BytesKeyStore>> overflow_;
};

/// @brief Direct-mapped hash cache of `(scopeId, leftId, rightId)` negated-equality
///        triples already known in `intStatementLevelsMap`.
///
/// @details
/// Most candidate products emitted during negated-equality expansion across
/// `main` and descendant (`_ordis_`, `_subproof_`, `_orint_`) scopes already
/// live in `intStatementLevelsMap`. Storing `(scopeId, leftId, rightId)` entries
/// in a compact 64 KiB arena-allocated fixed table tied to
/// `LbMemory::statementLevelsMutEpoch` lets repeated probes skip string
/// formatting, `nameMap` lookup, and `intStatementLevelsMap` hashing when the
/// triple was already observed.
///
/// @invariant Zero heap allocation; single-worker usage per round or call;
///            invalidated whenever `statementLevelsMutEpoch` changes.
/// @see EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore,
///      NegatedEqualityClassIndex.
class NegatedEqualityMainKnownCache {
public:
    /// Number of direct-mapped slots (power of two).
    static constexpr int32_t kSlots = 4096;
    /// Bit mask for slot indexing (`kSlots - 1`).
    static constexpr int32_t kMask = kSlots - 1;

    /// One direct-mapped known negated-equality triple (`scope == 0` denotes empty).
    struct Slot {
        NameId scope;
        NameId left;
        NameId right;
        uint32_t pad;
    };
    static_assert(sizeof(Slot) == 16, "NegatedEqualityMainKnownCache::Slot must be 16 bytes");

    /// @brief Allocate and clear the fixed direct-mapped slot table on @p arena.
    /// @details Binds the initial `LbMemory::statementLevelsMutEpoch` watermark.
    /// @param arena                    Per-worker scratch arena hosting the table.
    /// @param statementLevelsMutEpoch  Current `intStatementLevelsMap` mutation epoch.
    /// @return Nothing.
    /// @invariant Must be called before `syncEpoch`, `contains`, or `insert`.
    void init(ScratchArena& arena, uint64_t statementLevelsMutEpoch) {
        assert(slots_ == nullptr && "NegatedEqualityMainKnownCache::init: already initialized");
        slots_ = reinterpret_cast<Slot*>(arena.resolve(arena.alloc(
            kSlots * static_cast<int32_t>(sizeof(Slot)),
            static_cast<int32_t>(alignof(Slot)))));
        std::memset(slots_, 0, static_cast<std::size_t>(kSlots) * sizeof(Slot));
        epoch_ = statementLevelsMutEpoch;
    }

    /// @brief Whether `init` has allocated backing storage.
    /// @details Allows callers to fall back to a call-local cache when uninitialized.
    /// @return True after `init()`.
    bool initialized() const { return slots_ != nullptr; }

    /// @brief Flush the table if `intStatementLevelsMap` was mutated (inserted or erased) since last sync.
    /// @details Resets all slots to the `0` empty sentinel whenever @p statementLevelsMutEpoch differs, covering both erasures and `addStatementForNegatedEquality` insertions.
    /// @param statementLevelsMutEpoch Current `LbMemory::statementLevelsMutEpoch`.
    /// @return Nothing.
    /// @invariant Requires `initialized()` (asserted).
    void syncEpoch(uint64_t statementLevelsMutEpoch) {
        assert(slots_ != nullptr && "NegatedEqualityMainKnownCache::syncEpoch: not initialized");
        if (statementLevelsMutEpoch != epoch_) {
            std::memset(slots_, 0, static_cast<std::size_t>(kSlots) * sizeof(Slot));
            epoch_ = statementLevelsMutEpoch;
        }
    }

    /// @brief Compute the direct-mapped slot index for a `(scopeId, leftId, rightId)` triple.
    /// @details Mixes `scopeId` with packed `(leftId, rightId)` and multiplies by
    ///          the 64-bit golden-ratio constant before extracting the upper 12 bits.
    /// @param scopeId Interned deposit scope `NameId` (positive).
    /// @param leftId  Interned left member `NameId` (positive).
    /// @param rightId Interned right member `NameId` (positive).
    /// @return Slot index in `0 .. kSlots - 1`.
    static uint32_t slotOf(NameId scopeId, NameId leftId, NameId rightId) {
        const uint64_t key = static_cast<uint64_t>(packInt32Pair(leftId, rightId))
            ^ (static_cast<uint64_t>(static_cast<uint32_t>(scopeId)) * 0xBF58476D1CE4E5B9ULL);
        return static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 52)
            & static_cast<uint32_t>(kMask);
    }

    /// @brief Check whether `!(=[leftId, rightId])` is cached as known at @p scopeId.
    /// @details Compares full `(scopeId, leftId, rightId)` identity at the hashed slot.
    /// @param scopeId Interned deposit scope `NameId` (positive, asserted).
    /// @param leftId  Interned left member `NameId` (positive, asserted).
    /// @param rightId Interned right member `NameId` (positive, asserted).
    /// @return True on cache hit, false otherwise.
    /// @invariant Requires `initialized()`, `scopeId > 0`, `leftId > 0`, and `rightId > 0` (asserted).
    bool contains(NameId scopeId, NameId leftId, NameId rightId) const {
        assert(slots_ != nullptr && scopeId > 0 && leftId > 0 && rightId > 0
            && "NegatedEqualityMainKnownCache::contains: invalid state or id");
        const Slot& s = slots_[slotOf(scopeId, leftId, rightId)];
        return s.scope == scopeId && s.left == leftId && s.right == rightId;
    }

    /// @brief Check whether `!(=[leftId, rightId])` is cached as known at `NameMap::MAIN_ID`.
    /// @details Convenience overload forwarding to `contains(NameMap::MAIN_ID, leftId, rightId)`.
    /// @param leftId  Interned left member `NameId` (positive, asserted).
    /// @param rightId Interned right member `NameId` (positive, asserted).
    /// @return True on cache hit, false otherwise.
    bool contains(NameId leftId, NameId rightId) const {
        return contains(NameMap::MAIN_ID, leftId, rightId);
    }

    /// @brief Record `!(=[leftId, rightId])` as known at @p scopeId.
    /// @details Overwrites the direct-mapped slot with `{scopeId, leftId, rightId, 0}`.
    /// @param scopeId Interned deposit scope `NameId` (positive, asserted).
    /// @param leftId  Interned left member `NameId` (positive, asserted).
    /// @param rightId Interned right member `NameId` (positive, asserted).
    /// @return Nothing.
    /// @invariant Requires `initialized()`, `scopeId > 0`, `leftId > 0`, and `rightId > 0` (asserted).
    void insert(NameId scopeId, NameId leftId, NameId rightId) {
        assert(slots_ != nullptr && scopeId > 0 && leftId > 0 && rightId > 0
            && "NegatedEqualityMainKnownCache::insert: invalid state or id");
        slots_[slotOf(scopeId, leftId, rightId)] = Slot{ scopeId, leftId, rightId, 0 };
    }

    /// @brief Record `!(=[leftId, rightId])` as known at `NameMap::MAIN_ID`.
    /// @details Convenience overload forwarding to `insert(NameMap::MAIN_ID, leftId, rightId)`.
    /// @param leftId  Interned left member `NameId` (positive, asserted).
    /// @param rightId Interned right member `NameId` (positive, asserted).
    /// @return Nothing.
    void insert(NameId leftId, NameId rightId) {
        insert(NameMap::MAIN_ID, leftId, rightId);
    }

private:
    Slot* slots_ = nullptr;
    uint64_t epoch_ = 0;
};

/// @brief Call-local cache of page-straddling `EquivalenceClass` blobs over
///        an `LbArena` byte-bump tier with a byte-bounded transient fallback.
///
/// @details
/// Most equivalence-class blobs fit inside one pool page (`peekBlobAt` is
/// zero-copy and touches no scratch). Larger classes (`length > pageBytes` or
/// `> blockBytes`) must be copied via `blobAt` onto contiguous byte-bump
/// scratch. In deep negated-equality depth-first search chains, stacking a fresh
/// copy per suspended frame consumes `depth * allocatedRunBytes` of `LbArena`
/// 32-bit offset space (`kNullOffset` at `4 GiB`). Because
/// `equivalenceClassesMap` is read-only during an expansion and
/// `EquivalenceClassView` is only read before child pushes, this cache copies
/// each distinct straddled `(bucket, classIndex)` blob once into the caller's
/// `ScratchScope` up to `byteCap_`, and loads any overflow transiently with a
/// single active RAII rewind lease on `ScopedView` destruction or `release()`.
///
/// Zero heap allocation (`TypedColdMap` + `LbArena`); non-copyable.
///
/// @invariant No cached entry is ever placed above an open transient
///            `ScopedView` (`activeTransientCount_ == 0` is required to pin a
///            cache entry), and every cached entry's stored length matches
///            `classMap` at lookup time.
/// @see EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore,
///      NegatedEqualityClassIndex.
class NegatedEqualityClassViewCache {
public:
    /// Default per-call byte-bump cache cap (`16 MiB` per worker slot).
    static constexpr int64_t kDefaultByteCap = 16LL * 1024 * 1024;

    /// @brief RAII lease of one resolved `EquivalenceClassView`, rewinding its
    ///        byte-bump scratch allocation on exit when loaded transiently.
    ///
    /// @details
    /// Contiguous single-page views and pinned cache hits set
    /// `rewindOnExit = false`; transient overflow loads set
    /// `rewindOnExit = true` and track `*transientCounter` so cached entries
    /// cannot be allocated above an active transient mark.
    struct ScopedView {
        EquivalenceClassView view{};
        ScratchArena* arena = nullptr;
        ScratchArena::Mark mark{};
        int32_t* transientCounter = nullptr;
        bool rewindOnExit = false;

        /// @brief Construct an empty `ScopedView`.
        ///
        /// @details
        /// Leaves `.view` empty and `rewindOnExit` false so destruction or
        /// `release()` is a no-op until a resolved view is moved into it.
        ScopedView() = default;

        ScopedView(const ScopedView&) = delete;
        ScopedView& operator=(const ScopedView&) = delete;
        ScopedView& operator=(ScopedView&&) = delete;

        /// @brief Move-construct a `ScopedView`, transferring any transient
        ///        rewind ownership.
        ///
        /// @details
        /// Transfers ownership of `.view`, the scratch mark, and the transient
        /// lease flag to the newly constructed handle while disarming @p other
        /// so only the destination rewinds the scratch arena on exit.
        ///
        /// @param other Source view left released (`rewindOnExit == false`).
        ScopedView(ScopedView&& other) noexcept
            : view(other.view), arena(other.arena), mark(other.mark),
              transientCounter(other.transientCounter),
              rewindOnExit(other.rewindOnExit) {
            other.view = EquivalenceClassView{};
            other.arena = nullptr;
            other.mark = ScratchArena::Mark{};
            other.transientCounter = nullptr;
            other.rewindOnExit = false;
        }

        /// @brief Release the view on scope exit, rewinding transient scratch.
        ///
        /// @details
        /// Invokes `release()` so any active transient scratch allocation is
        /// rewound back to its entry mark before the surrounding frame moves on.
        ~ScopedView() { release(); }

        /// @brief Explicitly release the view and rewind any transient
        ///        allocation back to its captured mark.
        ///
        /// @details Safe to call multiple times; idempotent once released.
        /// @return Nothing.
        void release() {
            if (rewindOnExit) {
                assert(arena != nullptr && transientCounter != nullptr
                    && *transientCounter > 0
                    && "NegatedEqualityClassViewCache::ScopedView: invalid transient state");
                arena->rewind(mark);
                --(*transientCounter);
                rewindOnExit = false;
                arena = nullptr;
                transientCounter = nullptr;
            }
            view = EquivalenceClassView{};
        }
    };

    /// @brief Construct a call-local class-view cache backed by @p arena.
    ///
    /// @details
    /// Binds an empty `TypedColdMap` lookup table to the caller's outer
    /// `ScratchScope` and `DirtyState` cell without acquiring pool blocks until
    /// a page-straddling class blob is resolved.
    ///
    /// @param arena   Scratch arena whose byte-bump and page tiers host cached
    ///                entries (inside the caller's outer `ScratchScope`).
    /// @param dirty   Caller's `DirtyState` cell for the cold lookup index.
    /// @param byteCap Maximum cumulative byte-bump advance pinned in the cache
    ///                (`0` forces transient rewind on every straddling blob).
    /// @invariant No pool blocks are acquired until the first straddling cache
    ///            insertion or transient fallback.
    NegatedEqualityClassViewCache(LbArena* arena, DirtyState* dirty,
                                  int64_t byteCap = kDefaultByteCap)
        : arena_(arena), entries_(arena, dirty), byteCap_(byteCap) {
        assert(arena_ != nullptr && dirty != nullptr && byteCap_ >= 0
            && "NegatedEqualityClassViewCache: arena, dirty cell, and non-negative cap required");
    }

    NegatedEqualityClassViewCache(const NegatedEqualityClassViewCache&) = delete;
    NegatedEqualityClassViewCache& operator=(const NegatedEqualityClassViewCache&) = delete;

    /// @brief Verify every transient view was released before cache teardown.
    ///
    /// @details
    /// Asserts that no transient `ScopedView` lease outlives the cache before
    /// the surrounding `ScratchScope` rewinds the pinned cache storage.
    ~NegatedEqualityClassViewCache() {
        assert(activeTransientCount_ == 0
            && "NegatedEqualityClassViewCache destroyed with an active transient ScopedView");
    }

    /// @brief Resolve `(bucket, classIndex)` from @p classMap as a contiguous
    ///        `EquivalenceClassView`, caching straddling blobs up to `byteCap_`.
    ///
    /// @details
    /// Checks `HashMap::peekBlobAt` first for zero-copy single-page blobs, then
    /// looks up `(bucket, classIndex)` in `entries_` for cached straddling
    /// blobs, pins new distinct straddling blobs while `cachedBytes_ + needed <=
    /// byteCap_`, and otherwise loads into a single active transient `ScopedView`
    /// that rewinds `arena_` back to its entry mark on release or destruction.
    ///
    /// @param classMap   Block's immutable application equivalence-class map.
    /// @param bucket     Valid bucket id in `classMap` (`>= 1`).
    /// @param classIndex Zero-based class index inside @p bucket (`>= 0`).
    /// @return `ScopedView` whose `.view` remains valid until `release()`,
    ///         destruction, or the caller's outer `ScratchScope` exit.
    /// @invariant The fast single-page `peekBlobAt` path allocates nothing, and
    ///            at most one transient `ScopedView` lease may be active at once.
    /// @see EquivalenceClassView, ScopedView.
    ScopedView resolve(const HashMap<PodKeyStore<NameId>, BlobCsrValueStore>& classMap,
                       int32_t bucket, int32_t classIndex) {
        assert(bucket >= 1 && classIndex >= 0
            && "NegatedEqualityClassViewCache::resolve: invalid bucket or class index");
        const char* direct = nullptr;
        int32_t length = 0;
        if (classMap.peekBlobAt(bucket, classIndex, direct, length)) {
            ScopedView out;
            out.view = EquivalenceClassView{ direct, length };
            return out;
        }
        assert(length > 0
            && "NegatedEqualityClassViewCache::resolve: straddling class blob has non-positive length");
        const int64_t key = packInt32Pair(bucket, classIndex);
        TypedColdMap<int64_t, int64_t>::InsertHint hint;
        const int32_t id = entries_.lookupForInsert(key, hint);
        if (id != 0) {
            const int64_t packed = entries_.valueAt(id);
            const ArenaOffset off =
                static_cast<ArenaOffset>(static_cast<uint64_t>(packed) >> 32);
            const int32_t cachedLen =
                static_cast<int32_t>(static_cast<uint32_t>(packed));
            assert(cachedLen == length
                && "NegatedEqualityClassViewCache: class blob length changed under cache");
            ++cacheHits_;
            ScopedView out;
            out.view = EquivalenceClassView{ arena_->resolve(off), cachedLen };
            return out;
        }
        const int32_t bb = arena_->blockBytes();
        assert(bb > 0 && (bb & (bb - 1)) == 0
            && "NegatedEqualityClassViewCache: blockBytes must be a positive power of two");
        const int64_t within = static_cast<int64_t>(arena_->cursor()) & (bb - 1);
        int64_t needed = 0;
        if (length > bb) {
            const int64_t padBytes = (within == 0) ? 0 : (bb - within);
            const int64_t runBytes = ((static_cast<int64_t>(length) + bb - 1) / bb) * bb;
            needed = padBytes + runBytes;
        } else {
            needed = (within + length > bb)
                ? (bb - within + length) : static_cast<int64_t>(length);
        }
        if (activeTransientCount_ == 0 && cachedBytes_ + needed <= byteCap_) {
            const ArenaOffset before = arena_->cursor();
            const ArenaOffset off = arena_->alloc(length, 1);
            char* dst = arena_->resolve(off);
            classMap.blobAt(bucket, classIndex, dst);
            assert(arena_->cursor() >= before
                && "NegatedEqualityClassViewCache: arena cursor moved backwards");
            const int64_t packed = static_cast<int64_t>(
                (static_cast<uint64_t>(off) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(length)));
            entries_.insertAt(key, packed, hint);
            cachedBytes_ += static_cast<int64_t>(arena_->cursor() - before);
            ++cacheInserts_;
            ScopedView out;
            out.view = EquivalenceClassView{ dst, length };
            return out;
        }
        assert(activeTransientCount_ == 0
            && "NegatedEqualityClassViewCache::resolve: concurrent transient ScopedView leases are not allowed");
        ScopedView out;
        out.arena = arena_;
        out.mark = arena_->mark();
        out.transientCounter = &activeTransientCount_;
        out.rewindOnExit = true;
        ++activeTransientCount_;
        const ArenaOffset off = arena_->alloc(length, 1);
        char* dst = arena_->resolve(off);
        classMap.blobAt(bucket, classIndex, dst);
        out.view = EquivalenceClassView{ dst, length };
        ++transientLoads_;
        return out;
    }

    /// @brief Total byte-bump offset advance consumed by pinned cache entries.
    ///
    /// @details
    /// Tracks cumulative `arena_->cursor()` advance across all pinned cache
    /// insertions (including any page-alignment pad) for comparison against
    /// `byteCap_`.
    ///
    /// @return Cached byte advance in bytes.
    int64_t cachedBytes() const { return cachedBytes_; }

    /// @brief Number of straddling cache hits served without re-copying.
    ///
    /// @details
    /// Counts `resolve()` calls that missed `peekBlobAt` but found an already
    /// pinned `(bucket, classIndex)` entry in `entries_`.
    ///
    /// @return Cache hit count.
    int32_t cacheHits() const { return cacheHits_; }

    /// @brief Number of distinct straddling blobs pinned into the cache.
    ///
    /// @details
    /// Counts unique straddling `(bucket, classIndex)` blobs copied onto
    /// `arena_` and recorded in `entries_` within `byteCap_`.
    ///
    /// @return Cache insertion count.
    int32_t cacheInserts() const { return cacheInserts_; }

    /// @brief Number of straddling blobs loaded transiently after hitting `byteCap_`.
    ///
    /// @details
    /// Counts straddling `resolve()` calls that fell back to an RAII-rewound
    /// transient `ScopedView` because pinning would exceed `byteCap_`.
    ///
    /// @return Transient fallback load count.
    int32_t transientLoads() const { return transientLoads_; }

private:
    LbArena* arena_;
    TypedColdMap<int64_t, int64_t> entries_;
    int64_t byteCap_;
    int64_t cachedBytes_ = 0;
    int32_t activeTransientCount_ = 0;
    int32_t cacheHits_ = 0;
    int32_t cacheInserts_ = 0;
    int32_t transientLoads_ = 0;
};

/// @brief Test whether @p text contains the `_lev_` marker shared by every
///        special forced/integration/algebraic witness token regex pattern.
///
/// @details
/// Used on flat equality and anchor arguments/names in `cleanUpExpressions` to
/// detect potential embedded substring witness tokens (such as `"print_0_lev_3_4"`)
/// before skipping the full regex-equivalent substring scan. Every pattern in
/// `scanSpecialTokens` contains `_lev_`.
/// @param text Borrowed byte span to inspect.
/// @return True iff `_lev_` appears anywhere inside @p text.
/// @invariant Pure read; allocates and mutates nothing.
inline bool hasLevSubstring(StrSpan text) noexcept {
    if (text.len < 5) return false;
    return std::string_view(text.ptr, static_cast<std::size_t>(text.len))
        .find("_lev_") != std::string_view::npos;
}

/// @brief Format a positive or negated equality atom into caller-owned bytes.
/// @details Writes `(=[left,right])` when @p negated is false or `!(=[left,right])`
/// when true, asserting exact written length against @p expectedLen (Rule 19).
/// @param out         Non-null destination buffer of at least @p expectedLen bytes.
/// @param expectedLen Expected byte length `(negated ? 4 : 3) + left.len + 1 + right.len + 2`.
/// @param left        Left operand span.
/// @param right       Right operand span.
/// @param negated     True for `!(=[...])`, false for `(=[...])`.
/// @return Nothing.
/// @invariant Pure write into @p out; zero heap allocation; no interning.
GL_FORCEINLINE void formatEqualityPairInto(char* out, int32_t expectedLen,
                                           StrSpan left, StrSpan right, bool negated) {
    assert(out != nullptr && "formatEqualityPairInto: destination buffer required");
    int32_t at = 0;
    if (negated) out[at++] = '!';
    out[at++] = '(';
    out[at++] = '=';
    out[at++] = '[';
    if (left.len > 0) std::memcpy(out + at, left.ptr, static_cast<std::size_t>(left.len));
    at += left.len;
    out[at++] = ',';
    if (right.len > 0) std::memcpy(out + at, right.ptr, static_cast<std::size_t>(right.len));
    at += right.len;
    out[at++] = ']';
    out[at++] = ')';
    assert(at == expectedLen && "formatEqualityPairInto: written length mismatch");
    (void)expectedLen;
}

/// @brief Allocate and format a positive or negated equality atom on @p arena.
/// @details Allocates `(negated ? 4 : 3) + left.len + 1 + right.len + 2` bytes on
/// @p arena and populates them via `formatEqualityPairInto`.
/// @param arena   Scratch arena owning the returned bytes for the caller's scope.
/// @param left    Left operand span.
/// @param right   Right operand span.
/// @param negated True for `!(=[...])`, false for `(=[...])`.
/// @return Borrowed `StrSpan` pointing into @p arena.
/// @invariant Zero heap allocation; returned span lives until @p arena rewinds.
GL_FORCEINLINE StrSpan formatEqualityPairScratch(ScratchArena& arena,
                                                 StrSpan left, StrSpan right, bool negated) {
    const int32_t length = (negated ? 4 : 3) + left.len + 1 + right.len + 2;
    char* buffer = arena.allocBytes(length);
    formatEqualityPairInto(buffer, length, left, right, negated);
    return StrSpan(buffer, length);
}

/// @brief Format a positive or negated atomic formula from interned argument ids on @p arena.
/// @details Decodes each id in @p argIds via `nameMap.decodeView` and writes
/// `wrapLeft + baseExpr + '[' + arg0,arg1,... + "])"` onto @p arena.
/// @param arena    Scratch arena owning the returned bytes for the caller's scope.
/// @param nameMap  Read-only name map decoding argument ids.
/// @param wrapLeft Leading wrapper span (`"("` or `"!("`).
/// @param baseExpr Predicate operator name span.
/// @param argIds   Pointer to @p argCount interned argument ids (may be null only when @p argCount == 0).
/// @param argCount Argument count in `0 .. ExecutionParameters::MAX_ARITY`.
/// @return Borrowed `StrSpan` pointing into @p arena.
/// @invariant Zero heap allocation; never mints @p nameMap.
GL_FORCEINLINE StrSpan formatAtomWithArgsScratch(ScratchArena& arena, const NameMap& nameMap,
                                                 StrSpan wrapLeft, StrSpan baseExpr,
                                                 const NameId* argIds, int32_t argCount) {
    assert(argCount >= 0 && argCount <= ExecutionParameters::MAX_ARITY
        && (argCount == 0 || argIds != nullptr)
        && "formatAtomWithArgsScratch: invalid argument array");
    int32_t textLen = wrapLeft.len + baseExpr.len + 3;
    StrSpan names[ExecutionParameters::MAX_ARITY];
    for (int32_t j = 0; j < argCount; ++j) {
        names[j] = nameMap.decodeView(argIds[j]);
        textLen += names[j].len + (j > 0 ? 1 : 0);
    }
    char* buffer = arena.allocBytes(textLen);
    int32_t at = 0;
    if (wrapLeft.len > 0) std::memcpy(buffer + at, wrapLeft.ptr, static_cast<std::size_t>(wrapLeft.len));
    at += wrapLeft.len;
    if (baseExpr.len > 0) std::memcpy(buffer + at, baseExpr.ptr, static_cast<std::size_t>(baseExpr.len));
    at += baseExpr.len;
    buffer[at++] = '[';
    for (int32_t j = 0; j < argCount; ++j) {
        if (j > 0) buffer[at++] = ',';
        if (names[j].len > 0) std::memcpy(buffer + at, names[j].ptr, static_cast<std::size_t>(names[j].len));
        at += names[j].len;
    }
    buffer[at++] = ']';
    buffer[at++] = ')';
    assert(at == textLen && "formatAtomWithArgsScratch: written length mismatch");
    return StrSpan(buffer, textLen);
}

/// @brief Split a positive or negated atomic statement into its wrapper prefix and base operator.
/// @details Sets @p wrapLeft to `"("` with `extractExpressionSpan(text)` or to `"!("` with
/// `extractExpressionFromNegationSpan(text)`; asserts that @p text uses one of those forms.
/// @param text     Statement text to inspect.
/// @param baseExpr Output base operator span aliasing @p text.
/// @param wrapLeft Output wrapper prefix (`"("` or `"!("`).
/// @return Nothing.
/// @invariant Pure read; asserts valid positive or negated statement framing (Rule 19).
GL_FORCEINLINE void parseAtomWrapAndBase(StrSpan text, StrSpan& baseExpr, StrSpan& wrapLeft) {
    if (!text.empty() && text[0] == '(') {
        baseExpr = extractExpressionSpan(text);
        wrapLeft = StrSpan("(", 1);
    } else {
        assert(text.len >= 2 && text[0] == '!' && text[1] == '('
            && "parseAtomWrapAndBase: statement is neither (...) nor !(...)");
        baseExpr = extractExpressionFromNegationSpan(text);
        wrapLeft = StrSpan("!(", 2);
    }
}

/// @brief Test whether an equivalence-class view contains any id from @p members.
/// @details Scans the view's stored member ids against @p members without decoding strings.
/// Zero ids in @p members never match because stored class members are positive.
/// @param view    Read-only equivalence-class blob view.
/// @param members Pointer to @p count member ids (may be null only when @p count == 0).
/// @param count   Number of candidate member ids (`>= 0`).
/// @return True iff at least one id in @p members appears in @p view.
/// @invariant Pure read; zero heap allocation.
GL_FORCEINLINE bool classViewOverlapsMembers(const EquivalenceClassView& view,
                                             const NameId* members, int32_t count) {
    assert(count >= 0 && (count == 0 || members != nullptr)
        && "classViewOverlapsMembers: invalid member array");
    const int32_t memberCount = view.memberCount();
    for (int32_t ei = 0; ei < count; ++ei) {
        if (members[ei] == 0) continue;
        for (int32_t mi = 0; mi < memberCount; ++mi) {
            if (view.memberId(mi) == members[ei]) return true;
        }
    }
    return false;
}

/// @brief Test whether @p scope or any ancestor is frozen in @p mb.
/// @details Returns false immediately when @p anyFrozen is false; otherwise walks
/// `mb.nameMap.parentOf` upward probing `mb.frozenOrBranches`.
/// @param mb        Owning block holding the scope tree and frozen-branch set.
/// @param anyFrozen Cached `!mb.frozenOrBranches.empty()` flag.
/// @param scope     Scope id to test.
/// @return True iff @p scope or an ancestor is frozen.
/// @invariant Pure read; allocates and mints nothing.
GL_FORCEINLINE bool isScopeFrozenInBlock(const Memory& mb, bool anyFrozen, NameId scope) {
    if (!anyFrozen) return false;
    for (NameId current = scope; current != 0; current = mb.nameMap.parentOf(current)) {
        if (mb.frozenOrBranches.lookup(current) != 0) return true;
    }
    return false;
}

/// @brief Return the deeper of two comparable scopes, or zero when they are incomparable.
/// @details Returns @p rightScope when equal or strictly below @p leftScope,
/// @p leftScope when strictly below @p rightScope, and `0` otherwise.
/// @param nameMap    Read-only name map holding the scope ancestry forest.
/// @param leftScope  First scope id.
/// @param rightScope Second scope id.
/// @return Deeper comparable scope id, or `0` if incomparable.
/// @invariant Pure read; allocates and mints nothing.
GL_FORCEINLINE NameId deeperComparableScopeId(const NameMap& nameMap, NameId leftScope, NameId rightScope) {
    if (leftScope == rightScope || nameMap.isStrictAncestor(leftScope, rightScope)) return rightScope;
    if (nameMap.isStrictAncestor(rightScope, leftScope)) return leftScope;
    return 0;
}

/// @brief Merge all non-negative levels of a known statement into a sorted unique buffer.
/// @details Looks up `packStatementKey(origId, scopeId)` in `mb.intStatementLevelsMap`,
/// asserts the row exists, and inserts each level `>= 0` via `insertLevelSorted`.
/// @param mb         Owning block holding `intStatementLevelsMap`.
/// @param origId     Statement original `NameId`.
/// @param scopeId    Statement validity `NameId`.
/// @param levels     Caller-owned ascending level buffer of capacity @p cap.
/// @param levelCount Input/output count of entries in @p levels.
/// @param cap        Capacity of @p levels (`> 0`).
/// @return Nothing.
/// @invariant Asserts non-null buffer, positive capacity, and present level row (Rule 19).
GL_FORCEINLINE void appendPositiveStatementLevels(const Memory& mb, NameId origId, NameId scopeId,
                                                  int* levels, int32_t& levelCount, int32_t cap) {
    assert(levels != nullptr && levelCount >= 0 && cap > 0
        && "appendPositiveStatementLevels: invalid level buffer");
    const int32_t lvId = mb.intStatementLevelsMap.lookup(packStatementKey(origId, scopeId));
    assert(lvId != 0 && "appendPositiveStatementLevels: known statement has a level row");
    int rowLevels[256];
    const int32_t rowLvN = coldIntRunAt(mb.intStatementLevelsMap, lvId, rowLevels, 256);
    for (int32_t j = 0; j < rowLvN; ++j) {
        if (rowLevels[j] >= 0) levelCount = insertLevelSorted(levels, levelCount, rowLevels[j], cap);
    }
}

/// @brief Normalize an empty derived level run to the non-derived sentinel `{-1}`.
/// @details Leaves non-empty runs unchanged; when @p levelCount is `0`, writes `-1` at slot `0`
/// and sets @p levelCount to `1`.
/// @param levels     Caller-owned level buffer holding at least one slot.
/// @param levelCount Input/output count of entries in @p levels (`>= 0`).
/// @return Nothing.
/// @invariant Asserts non-null buffer and non-negative count (Rule 19).
GL_FORCEINLINE void finalizeNonDerivedLevels(int* levels, int32_t& levelCount) {
    assert(levels != nullptr && levelCount >= 0
        && "finalizeNonDerivedLevels: invalid level buffer");
    if (levelCount == 0) {
        levels[0] = -1;
        levelCount = 1;
    }
}

/// @brief Zero-heap open-addressed set of nonzero packed `int64_t` keys built
///        on caller scratch for `cleanUpExpressions`.
///
/// @details
/// Snapshots `usedAsPremiseCorePairs` and dropped `intLocalEncodedStatements`
/// keys into a dense open-addressed table pinned in L1/L2 cache for the call.
/// An empty table allocates zero bytes and answers `false` immediately.
///
/// @invariant Zero heap allocation; `0` marks an empty slot so every inserted
///            key must be nonzero; lifetime bounded by the caller's scratch frame.
struct CueCoreSet {
    int64_t* slots_ = nullptr;
    int32_t mask_ = 0;
    int32_t count_ = 0;

    /// @brief Mix a nonzero 64-bit packed key for linear probing.
    ///
    /// @details Applies SplitMix64 finalizer constants so neighboring key pairs
    ///          spread uniformly across power-of-two slots.
    /// @param key Nonzero packed key.
    /// @return 64-bit mixed hash code.
    /// @invariant Pure function; allocates and mutates nothing.
    static uint64_t mixKey(int64_t key) noexcept {
        uint64_t x = static_cast<uint64_t>(key);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    /// @brief Allocate an empty open-addressed set sized for up to @p maxEntries.
    ///
    /// @details Sizes storage to at least `4x` @p maxEntries (minimum 16 slots)
    ///          on @p arena byte-bump storage, or leaves `slots_` null when
    ///          @p maxEntries is zero.
    /// @param arena      Byte-bump scratch arena owning the table storage.
    /// @param maxEntries Upper bound on distinct nonzero keys to insert (`>= 0`).
    /// @return Nothing.
    /// @invariant @p maxEntries >= 0 (asserted).
    void init(ScratchArena& arena, int32_t maxEntries) {
        assert(maxEntries >= 0 && "CueCoreSet::init: expected non-negative capacity");
        count_ = 0;
        if (maxEntries == 0) {
            slots_ = nullptr;
            mask_ = 0;
            return;
        }
        int32_t cap = 16;
        while (cap < maxEntries * 4) {
            assert(cap <= (1 << 28) && "CueCoreSet::init: capacity overflow");
            cap <<= 1;
        }
        slots_ = reinterpret_cast<int64_t*>(arena.resolve(arena.alloc(
            cap * static_cast<int32_t>(sizeof(int64_t)),
            static_cast<int32_t>(alignof(int64_t)))));
        std::memset(slots_, 0, static_cast<std::size_t>(cap) * sizeof(int64_t));
        mask_ = cap - 1;
    }

    /// @brief Insert a nonzero key into an initialized `CueCoreSet` (idempotent).
    ///
    /// @details Linearly probes from `mixKey(key) & mask_` until finding @p key
    ///          or an empty slot; duplicates do not increment `count_`.
    /// @param key Nonzero packed key to insert.
    /// @return Nothing.
    /// @invariant Table initialized, @p key != 0, and load stays below capacity (asserted).
    void insert(int64_t key) noexcept {
        assert(slots_ != nullptr && key != 0
            && "CueCoreSet::insert: null table or zero sentinel key");
        assert(count_ <= mask_ / 2
            && "CueCoreSet::insert: table capacity exceeded");
        int32_t slot = static_cast<int32_t>(mixKey(key)) & mask_;
        while (slots_[slot] != 0) {
            if (slots_[slot] == key) return;
            slot = (slot + 1) & mask_;
        }
        slots_[slot] = key;
        ++count_;
    }

    /// @brief Build a dense scratch lookup set mirroring @p source.
    ///
    /// @details Initializes capacity for `source.count()` and inserts all
    ///          keys in `1..source.count()`.
    /// @tparam Set Container exposing `count()` and 1-based `keyAt(int32_t)`.
    /// @param arena  Byte-bump scratch arena owning the table storage.
    /// @param source Authoritative nonzero-key set to snapshot.
    /// @return Nothing.
    /// @invariant Every element in @p source must be nonzero (asserted).
    template<class Set>
    void build(ScratchArena& arena, const Set& source) {
        const int32_t n = source.count();
        init(arena, n);
        for (int32_t i = 1; i <= n; ++i) insert(source.keyAt(i));
    }

    /// @brief Test whether @p key is present in this snapshot set.
    ///
    /// @details Short-circuits when empty or when @p key is zero; otherwise
    ///          linearly probes from `mixKey(key) & mask_` to match or empty.
    /// @param key Packed key to query.
    /// @return True iff @p key was inserted.
    /// @invariant Pure read; allocates and mutates nothing.
    bool contains(int64_t key) const noexcept {
        if (count_ == 0 || key == 0) return false;
        int32_t slot = static_cast<int32_t>(mixKey(key)) & mask_;
        while (slots_[slot] != 0) {
            if (slots_[slot] == key) return true;
            slot = (slot + 1) & mask_;
        }
        return false;
    }
};

/// @brief Zero-heap open-addressed map from positive `NameId` keys to
///        non-negative `int32_t` class/ordinal values on caller scratch.
///
/// @details
/// Used per active scope in `cleanUpExpressions` to answer non-canonical
/// argument membership, forbidden special-token membership, and scope-to-ordinal
/// routing in a single dense probe without touching `ColdHashMap`s or
/// peeking equivalence-class blobs per row.
///
/// @invariant Zero heap allocation; `0` key marks an empty slot; stored values
///            are non-negative so `-1` unambiguously denotes absence.
struct CueIdMap {
    /// @brief Key/value slot stored in `CueIdMap`.
    struct Entry {
        NameId key;
        int32_t value;
    };

    Entry* slots_ = nullptr;
    int32_t mask_ = 0;
    int32_t count_ = 0;

    /// @brief Mix a positive 32-bit `NameId` into a hash index.
    ///
    /// @details Multiplies by the 32-bit golden ratio prime and XOR-folds upper
    ///          bits so sequential NameIds do not cluster.
    /// @param key Positive `NameId`.
    /// @return 32-bit mixed hash value.
    /// @invariant Pure function; allocates and mutates nothing.
    static uint32_t hashId(NameId key) noexcept {
        uint32_t x = static_cast<uint32_t>(key) * 0x9e3779b1u;
        x ^= x >> 16;
        return x;
    }

    /// @brief Allocate an empty open-addressed table sized for up to @p maxEntries.
    ///
    /// @details Allocates at least `4x` @p maxEntries slots (minimum 8) on
    ///          @p arena byte-bump storage, or nothing when @p maxEntries is 0.
    /// @param arena      Byte-bump scratch arena owning the table buffer.
    /// @param maxEntries Upper bound on distinct keys that will be inserted.
    /// @return Nothing.
    /// @invariant @p maxEntries >= 0 (asserted).
    void init(ScratchArena& arena, int32_t maxEntries) {
        assert(maxEntries >= 0 && "CueIdMap::init: expected non-negative capacity");
        count_ = 0;
        if (maxEntries == 0) {
            slots_ = nullptr;
            mask_ = 0;
            return;
        }
        int32_t cap = 8;
        while (cap < maxEntries * 4) {
            assert(cap <= (1 << 28) && "CueIdMap::init: capacity overflow");
            cap <<= 1;
        }
        slots_ = reinterpret_cast<Entry*>(arena.resolve(arena.alloc(
            cap * static_cast<int32_t>(sizeof(Entry)),
            static_cast<int32_t>(alignof(Entry)))));
        std::memset(slots_, 0, static_cast<std::size_t>(cap) * sizeof(Entry));
        mask_ = cap - 1;
    }

    /// @brief Insert `(key, value)` keeping the minimum `value` on duplicate @p key.
    ///
    /// @details Preserves first-class tie-breaking when identical member ids are
    ///          inserted across class order.
    /// @param key   Positive `NameId`.
    /// @param value Non-negative class index or ordinal.
    /// @return Nothing.
    /// @invariant @p key > 0, @p value >= 0, and table initialized (asserted).
    void insertMin(NameId key, int32_t value) noexcept {
        assert(slots_ != nullptr && key > 0 && value >= 0
            && "CueIdMap::insertMin: invalid key, value, or uninitialized map");
        assert(count_ <= mask_ / 2
            && "CueIdMap::insertMin: table capacity exceeded");
        int32_t slot = static_cast<int32_t>(hashId(key)) & mask_;
        while (slots_[slot].key != 0) {
            if (slots_[slot].key == key) {
                if (value < slots_[slot].value) slots_[slot].value = value;
                return;
            }
            slot = (slot + 1) & mask_;
        }
        slots_[slot] = Entry{ key, value };
        ++count_;
    }

    /// @brief Look up @p key and return its stored non-negative value or `-1`.
    ///
    /// @details Short-circuits when the table is empty or @p key <= 0.
    /// @param key `NameId` to look up.
    /// @return Stored non-negative value, or `-1` when absent.
    /// @invariant Pure read; allocates and mutates nothing.
    int32_t find(NameId key) const noexcept {
        if (count_ == 0 || key <= 0) return -1;
        int32_t slot = static_cast<int32_t>(hashId(key)) & mask_;
        while (slots_[slot].key != 0) {
            if (slots_[slot].key == key) return slots_[slot].value;
            slot = (slot + 1) & mask_;
        }
        return -1;
    }
};

/// @brief Equality Propagation operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class EqualityPropagation {
friend struct tests::EqualityPropagationFixture;
public:
/// @brief Bind inputs for equality propagation.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param allMappingsAna Borrowed StaticMappingsTable interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @param definitions Borrowed definition registry: the fixed element parameters the closure keeps; must outlive this component.
/// @param anchorInfo Borrowed batch anchor information: its arity bounds the anchor's own variables (1 to arity); must outlive this component.
/// @return None; construction binds the supplied references.
EqualityPropagation(AdmissionPolicy& admissionPolicy, const StaticMappingsTable& allMappingsAna, Canonicalizer& canonicalizer, const ProverParameters& parameters, CaseProcessor& caseProcessor, ProofHistory& proofHistory, StatementMemory& statementMemory, WatchProcessor& watchProcessor, const CompiledDefinitionRegistry& definitions, const ce::AnchorInfo& anchorInfo);

private:
/// @brief The flag-5 relay decision over one disintegration's witness
        ///        groups: mark every witness whose existence group is
        ///        UNCOVERED (no admitted witness) while its enclosing group is
        ///        covered — or that belongs to the top compound.
        ///
        /// @details
        /// Implements the "highest not-disintegrated compound" rule of
        /// [D-284]: an uncovered group nested inside another
        /// uncovered group is NOT selected (relaying the enclosing compound
        /// already delivers it), and a covered group is never selected. The
        /// caller dedups selected witnesses by their spawning-compact instance
        /// (the `it_` and `int_` witness of one existence share the group and
        /// the instance).
        ///
        /// @tparam CoveredFn Callable `bool(int32_t sigId)` — whether the
        ///         group with that signature id has an admitted witness.
        /// @param witnessSigId Per-witness group signature id, `n` entries.
        /// @param parentIdx Per-witness index of the enclosing witness in the
        ///        same arrays; `-1` for the top compound.
        /// @param n Witness count.
        /// @param covered The group-coverage predicate.
        /// @param outRelay Out: per-witness selection verdict, `n` entries.
        /// @return Number of selected witnesses.
        /// @see WitnessMetaStore, disintegrateExpr2.
template <typename CoveredFn>
        static int32_t selectRelayWitnesses(const int32_t* witnessSigId,
            const int32_t* parentIdx, int32_t n, CoveredFn covered,
            bool* outRelay);

private:
/// @brief Shared core of the two `filterIterations` overloads —
        ///        judge a statement's special tokens against one class's
        ///        canonical member.
        ///
        /// @details
        /// Selects the same special representative as weak-variable handling.
        /// Every scanned special token that belongs to the class must equal
        /// that representative; unrelated tokens impose no restriction.
        ///
        /// Token membership probes use `NameMap::lookup` — non-minting. A
        /// token that was never interned cannot be a class member (members
        /// are interned by `rebuildIntMirror`), so a lookup miss means
        /// not-a-member: a defined result, not a fallback. Tier-bucket
        /// membership and whole-class membership coincide for scanned
        /// tokens (a token's text fully matches its pattern, so its kind
        /// equals the scan tier), which the assert pins.
        ///
        /// @param scan    The statement's special tokens (cached or direct).
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + name-kind cache.
        /// @return `false` iff the statement carries a non-canonical member
        ///         token of this class.
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
template <class ClassT>
        inline bool filterIterationsCore(const SpecialTokenScan& scan,
            const ClassT& eqClass,
            Memory& mb);

private:
/// @brief One special-tier token of the per-class member walk.
        ///
        /// @details The per-token rule of `forEachNonCanonicalMemberTokenCore`
        /// for the two scanned sections: a never interned token or a non-member
        /// continues; a member's kind must be the section's tier (assert); a
        /// member other than @p canonicalId goes to @p sink.
        /// @param eqClass     The class judged.
        /// @param mb          Owning LB (name-kind cache).
        /// @param canonicalId The class's canonical member.
        /// @param tier        The scan section's tier.
        /// @param token       Token bytes.
        /// @param tokenId     Its NameMap id, 0 when never interned.
        /// @param sink        Walk sink; a true return stops the walk.
        /// @return True iff the sink asked to stop.
template <class ClassT, class Sink>
        inline bool visitSpecialMemberToken(const ClassT& eqClass, Memory& mb,
            NameId canonicalId, NameKind tier, StrSpan token, NameId tokenId, Sink& sink);

private:
/// @brief One normal-source token of the per-class member walk.
        ///
        /// @details The per-token rule of `forEachNonCanonicalMemberTokenCore`
        /// for bracket tokens: a never interned token or a non-member
        /// continues, a special tier is skipped (its section covered it), and a
        /// normal member other than @p canonicalId goes to @p sink.
        /// @param eqClass     The class judged.
        /// @param mb          Owning LB (name-kind cache).
        /// @param canonicalId The class's canonical member.
        /// @param token       Token bytes.
        /// @param tokenId     Its NameMap id, 0 when never interned.
        /// @param sink        Walk sink; a true return stops the walk.
        /// @return True iff the sink asked to stop.
template <class ClassT, class Sink>
        inline bool visitNormalMemberToken(const ClassT& eqClass, Memory& mb,
            NameId canonicalId, StrSpan token, NameId tokenId, Sink& sink);

private:
/// @brief The ONE per-class member-token walk core — behind the
        ///        registry filter (`filterIterationsCore`, view overload)
        ///        and the canonical door (`canonicalFormAtScope`),
        ///        parameterized by the token source, the canonical member,
        ///        and what happens on a non-canonical member token.
        ///
        /// @details
        /// Walks the statement's tokens against one class in a fixed
        /// order: the `force_lev_*` / `int_<depth>_lev_*` run, the `it_*_lev_*` run, then the
        /// normal-name tokens, each token with its NameMap id as @p runs
        /// supplies it (0 = never interned -> not a member). Per token — the
        /// `classHasMember` continue, the tier assert on the two special runs
        /// (a normal-run token whose kind is a special tier is skipped there:
        /// the special runs already covered it). A token that is a MEMBER but
        /// NOT @p canonicalId invokes @p sink; a truthy sink return stops the
        /// walk immediately (the filter's first-forbidden-token early exit).
        /// @p canonicalId == 0 walks nothing — the caller's "no canonical in
        /// this class" state.
        ///
        /// Two token sources feed it: `ScannedTokenRuns` looks each token up
        /// as it is reached (the registry filter, through the scan overload
        /// below), `ResolvedStatementTokens` carries ids resolved once per
        /// statement (`resolveStatementTokens`). Either way the tokens,
        /// their order and the per-token rule — including the assert's
        /// `kindOf` lazy fills into the deload-enrolled `kindById_` facet — are
        /// the same, so the probe sequence is byte-identical to the
        /// pre-refactor `filterIterationsCore` body (the [I-134] probe-order
        /// contract). The canonical door applies this per-token rule once per
        /// token with the recorded representatives instead of walking every
        /// class (`canonicalFormAtScope`, I-287).
        ///
        /// @param runs        Token source: `forEachInt` / `forEachIt` /
        ///                    `forEachNormal`, each taking a `(StrSpan token,
        ///                    NameId id) -> bool` visitor that stops on true.
        /// @param eqClass     The class to judge against.
        /// @param mb          Owning LB — name-kind cache.
        /// @param canonicalId The class member every other member token
        ///                    rewrites to; 0 = nothing to walk.
        /// @param sink        Callable `(StrSpan token, NameId tokenId,
        ///                    NameId canonicalId) -> bool`; `true` stops.
        /// @return `true` iff the sink stopped the walk (at least one
        ///         non-canonical member token was found AND the sink asked
        ///         to stop there).
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
        /// @see forEachNonCanonicalMemberToken — the registry filter's
        ///      forwarding wrapper; canonicalFormAtScope — the door's
        ///      token-wise twin of this rule; visitSpecialMemberToken /
        ///      visitNormalMemberToken — the per-token rule.
template <class Runs, class ClassT, class Sink>
        inline bool forEachNonCanonicalMemberTokenCore(
            const Runs& runs,
            const ClassT& eqClass,
            Memory& mb,
            const NameId canonicalId,
            Sink&& sink);

private:
/// @brief The member-token walk over a token scan and a normal-name
        ///        source — `forEachNonCanonicalMemberTokenCore` with the
        ///        scan-and-lookup token source.
        ///
        /// @details Builds `ScannedTokenRuns` over @p scan and @p normalSource
        /// and runs the core walk: the int section, the it section, then the
        /// tokens @p normalSource yields (a callable that invokes its argument
        /// once per bracket token of the statement; an empty source walks no
        /// normal tokens), each looked up (non-minting) just before it is
        /// judged.
        ///
        /// @param scan         View over the statement's canonical token blob.
        /// @param eqClass      The class to judge against.
        /// @param mb           Owning LB — NameMap + name-kind cache.
        /// @param canonicalId  The class member every other member token
        ///                     rewrites to; 0 = nothing to walk.
        /// @param normalSource Callable `(Fn) -> void` invoking `Fn(StrSpan
        ///                     token)` per normal-name token of the statement.
        /// @param sink         Callable `(StrSpan token, NameId tokenId,
        ///                     NameId canonicalId) -> bool`; `true` stops.
        /// @return See the core overload.
        /// @see forEachNonCanonicalMemberTokenCore (token-source overload).
template <class ClassT, class NormalSource, class Sink>
        inline bool forEachNonCanonicalMemberTokenCore(
            const SpecialTokenScanView& scan,
            const ClassT& eqClass,
            Memory& mb,
            const NameId canonicalId,
            NormalSource&& normalSource,
            Sink&& sink);

private:
/// @brief The registry filter's walk — the special-tier-only,
        ///        `firstSpecialMemberId`-canonical instance of
        ///        `forEachNonCanonicalMemberTokenCore`.
        ///
        /// @details
        /// Forwards with the class's `firstSpecialMemberId` as the
        /// canonical and an empty normal-name source, so the walk is the
        /// two scanned special sections only — byte-identical probe
        /// sequence to the pre-core `filterIterationsCore` body (the
        /// [I-134] contract): `firstSpecialMemberId` first (a class with
        /// neither special tier walks nothing), then the int section, then
        /// the it section.
        ///
        /// @param scan    View over the statement's canonical token blob.
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + name-kind cache.
        /// @param sink    Callable `(StrSpan token, NameId tokenId,
        ///                NameId canonicalId) -> bool`; `true` stops the walk.
        /// @return See `forEachNonCanonicalMemberTokenCore`.
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
        /// @see filterIterationsCore — the stop-at-first-hit wrapper.
template <class ClassT, class Sink>
        inline bool forEachNonCanonicalMemberToken(
            const SpecialTokenScanView& scan,
            const ClassT& eqClass,
            Memory& mb,
            Sink&& sink);

private:
/// @brief View overload of `filterIterationsCore` — same judgement
        ///        over a zero-copy `SpecialTokenScanView` cursor walk.
        ///
        /// @details
        /// A thin stop-at-first-hit wrapper over the shared
        /// `forEachNonCanonicalMemberToken` core — the judgement, the probe
        /// sequence, and the assert's `kindOf` lazy fills into the
        /// deload-enrolled `kindById_` facet are byte-identical to the heap
        /// form's (the [I-134] probe-order contract): the core walks the int
        /// section first, then the it section, and the always-stop sink
        /// reproduces the early exit on the first forbidden token.
        /// The heap overload stays untouched as the retained-oracle path
        /// (string `filterIterations` wrapper + unit tests).
        ///
        /// @param scan    View over the statement's canonical token blob.
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + name-kind cache.
        /// @return `false` iff the statement carries a non-canonical member
        ///         token of this class.
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
        /// @see forEachNonCanonicalMemberToken — the shared core.
template <class ClassT>
        inline bool filterIterationsCore(const SpecialTokenScanView& scan,
            const ClassT& eqClass,
            Memory& mb);

public:
/// @brief Class-canonical statement filter, id path — the statement
        ///        is identified by its interned original id and its token
        ///        scan is served from the per-id cache.
        ///
        /// @details One token scan per distinct expression id for the whole
        /// run (lazy, in `EqClassNameCaches::tokensViewOf`) instead of one
        /// per (statement × class) probe — and zero-heap on hit AND miss:
        /// the view core reads the memo blob in place; the miss build rides
        /// the per-slot gen-scratch byte-bump tier, reclaimed by the
        /// `popTo` below. LIFO safety of that pop: callers
        /// (`cleanUpExpressions`) hold their own peeked class views on the
        /// SAME slot arena BELOW this mark — untouched; the core allocates
        /// nothing on the arena, and the view (straddle copy or miss build)
        /// dies before the pop. Callers in the registry sweeps and in
        /// `addStatement` hold the row ids already.
        ///
        /// @param exprOriginalId NameMap id of the statement's original text.
        /// @param eqClass        The class to judge against.
        /// @param mb             Owning LB — NameMap + caches.
        /// @return See filterIterationsCore.
template <class ClassT>
        inline bool filterIterations(const NameId exprOriginalId,
            const ClassT& eqClass,
            Memory& mb);

public:
/// @brief Class-canonical statement filter, string path — for keys
        ///        that are not interned statements (admission / rejected map
        ///        keys, u_-stripped bare forms).
        ///
        /// @details Scans the text directly (uncached) via
        /// `scanSpecialTokens`; identical verdict to the id path on any
        /// input. RETAINED as the production-caller-free unit-test ORACLE
        /// wrapper (the `classifyName(std::string)` precedent): production
        /// rides the id path above; this overload keeps the regex scan +
        /// heap core pinned for the twin tests.
        ///
        /// @param expr2   Full expression text to judge.
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + caches.
        /// @return See filterIterationsCore.
template <class ClassT>
        inline bool filterIterations(const std::string& expr2,
            const ClassT& eqClass,
            Memory& mb);

private:
public:
/// @brief Once-per-burst sanitization of `toBeProved` under
        ///        the active equi-classes (called from
        ///        `standardProcessing` after discharge).
        ///
        /// @details Walks `mb.toBeProved`. For each entry, inspects its
        /// special witness arguments against the complete visible class.
        /// A strictly preferred special peer replaces the argument: forced,
        /// integration by numeric depth, then algebraic, with lexical ties.
        /// Ordinary names retain the existing special-only exclusion.
        ///
        /// The entry's `validityName` is preserved verbatim — the
        /// goal's namespace never changes. Only the body args at
        /// `it_/int_` positions get substituted. After the substitution
        /// the old entry is erased and the new key is inserted with
        /// the same value (the auxy set). If the new key already
        /// exists in `toBeProved`, only the erase happens — the two
        /// instances collapse to one.
        ///
        /// The goal-side surface retains its special-name replacement policy.
        /// One call per ordinary `standardProcessing` completion — at the
        /// final EXIT block after all equi-class machinery has
        /// stabilized for the burst.
        ///
        /// Interior (statified): the registry is snapshotted as packed keys
        /// on the per-slot gen-scratch arena and index-sorted by decoded
        /// spans — byte-identical processing order to the retired
        /// `decodeToBeProvedSorted` heap snapshot; the scan phase is
        /// nameMap-mint-free (every `decodeView` span stays valid); each
        /// pending rewrite carries OWNED payloads (string-arena
        /// `ScratchString` original, gen-arena auxy-run copy, packed key by
        /// value) because the apply loop mints. See
        /// `I-141`.
        ///
        /// No origin emission. Goals are exempt from the equality-line
        /// emission rule per CLAUDE.md Rule 16.
        ///
        /// @param mb   Owning LB.
inline void sanitizeToBeProved(Memory& mb);

public:
// For a negated equality !(=[a, b]), expand through the per-arg
        // equivalence classes at the given validity:
        //   * for each c in class(a) \ {a} -> emit !(=[c, b])
        //   * for each d in class(b) \ {b} -> emit !(=[a, d])
        // Each newly-generated expression is committed via the standard local
        // deposit block (intLocalEncodedStatements{,Delta},
        // intLocalEncodedStatements{,Delta}, newStatements), matching the
        // pattern used by addStatement's main branch.
        /// @brief Apply an equivalence class to negated-equality
        /// expressions `!(=[a,b])`, expanding via the one-sided rule
        /// of [I-12](../../docs/agentic_swdd/30_invariants.md#i-12).
        ///
        /// @details
        /// Per I-12, `addStatement` expands `!(=[a,b])` one-sidedly via
        /// equivalence classes; no symmetric cross-product. This
        /// function's analogue applies that rule when an equivalence
        /// class is applied to an existing negated-equality
        /// statement: it picks the appropriate side of the substitution
        /// (the deeper-scoped variable wins) and emits the rewritten
        /// negation, never the symmetric counterpart.
        ///
        /// **Scope symmetry.** The class walk covers all three scope
        /// directions, mirroring `applyEquivalenceClass`'s comparability
        /// rule: classes at the negation's own scope and at strict
        /// ancestors emit at the negation's scope; classes at strict
        /// DESCENDANTS emit at the class's scope
        /// (`deeperOf(negation scope, class scope)`), so an
        /// ancestor-scope negation fully substitutes for a
        /// descendant-scope copy — the precondition of the
        /// ancestor-known dedup contract.
        ///
        /// Each child expansion lives in an arena-backed depth-first frame. The
        /// statement door reports its expansion seam without re-entering this
        /// function; the child finishes before the parent publishes and resumes.
        /// Refuted target scopes are excluded before scanning and publication.
        /// Owned source spans outlive suspended children; straddling class
        /// blobs are served by a call-local bounded cache
        /// (`NegatedEqualityClassViewCache`) and released before child pushes.
        ///
        /// **Lean expansion** (unconditional). A class that holds neither side
        /// of the negation yields nothing, so a scope loads only the classes a
        /// `NegatedEqualityClassIndex` names for the two sides; the scopes and
        /// their refuted-branch checks keep their order. A product is built
        /// once from the member's decoded span and refused through its id (the
        /// refusal mints nothing); member and scope are copied only for a
        /// publication. The release staged for an ancestor-known refusal
        /// writes only `pendingOrReleases`, which `refutedOrBranchAtOrAbove`
        /// does not read, so it does not reset the cached clear scopes; nor is
        /// the own scope checked twice.
        ///
        /// @param expr Negated equality to expand.
        /// @param memoryBlock Owning block.
        /// @param local Whether resulting statements are local.
        /// @param levels Source supporting levels.
        /// @param levelCount Number of source levels.
        /// @param newStatements Receives emitted local statements.
        /// @param validityName Source validity scope.
        /// @param sharedClassIndex The caller's index of the block's classes,
        ///        built while the class map is what it is now, or null: the
        ///        lean expansion then builds one for the call.
        /// @param sharedMainKnownCache Optional round-scoped `MAIN_ID` known cache
        ///        shared across calls in `applyEquiClassesCore`.
        /// @return Nothing.
        /// @invariant [I-12](../../docs/agentic_swdd/30_invariants.md#i-12) —
        ///            one-sided expansion.
inline void applyEquivalenceClassToNegatedEquality(
            StrSpan expr,
            Memory& memoryBlock,
            bool local,
            const int* levels, int32_t levelCount,
            PagedVector<IntEncodedExpr>& newStatements,
            StrSpan validityName,
            const NegatedEqualityClassIndex* sharedClassIndex = nullptr,
            NegatedEqualityMainKnownCache* sharedMainKnownCache = nullptr);

        /// @brief Internal worker for one-sided negated-equality expansion deferring int-scope promotion to @p pendingGroups.
        /// @details Executes the same depth-first iterative expansion as `applyEquivalenceClassToNegatedEquality`, calling `StatementMemory::addStatementForNegatedEquality` to register rewritten negated equalities, capture `inductionGoalExit` expansions in `PendingNegEqExitQueue`, and enqueue finished int-scope groups into @p pendingGroups without calling `addStatement` or `drainPendingIntScopeGroups`.
        /// @param expr          Negated equality to expand.
        /// @param memoryBlock   Owning block.
        /// @param local         Whether resulting statements are local.
        /// @param levels        Source supporting levels.
        /// @param levelCount    Number of source levels.
        /// @param newStatements Receives emitted local statements.
        /// @param validityName  Source validity scope.
        /// @param pendingGroups FIFO queue receiving any finished integration-scope goal groups.
        /// @param sharedClassIndex The caller's index of the block's classes,
        ///        built while the class map is what it is now, or null: the
        ///        lean expansion then builds one for the call.
        /// @param sharedMainKnownCache Optional round-scoped `MAIN_ID` known cache
        ///        shared across calls in `applyEquiClassesCore`.
        /// @return Void.
        /// @invariant [I-12] one-sided expansion; never invokes `addStatementNoPromote` or `drainPendingIntScopeGroups`; zero heap allocation.
        /// @see applyEquivalenceClassToNegatedEquality, StatementMemory::addStatementForNegatedEquality.
inline void applyEquivalenceClassToNegatedEqualityCore(
            StrSpan expr,
            Memory& memoryBlock,
            bool local,
            const int* levels, int32_t levelCount,
            PagedVector<IntEncodedExpr>& newStatements,
            StrSpan validityName,
            PendingIntGroupQueue& pendingGroups,
            const NegatedEqualityClassIndex* sharedClassIndex = nullptr,
            NegatedEqualityMainKnownCache* sharedMainKnownCache = nullptr);

public:
/// @brief Drop, for every scheduled validity scope in one pass, the
        ///        statement-registry rows at that scope that mention a
        ///        non-canonical member of any equivalence class at that
        ///        scope — the deferred expression-side canonicalization that
        ///        follows `applyEquiClasses` (Step 4b of `standardProcessing`).
        ///
        /// @details
        /// A row is judged only against the classes of its OWN scope, so the
        /// scheduled scopes are independent of each other. Each of the three
        /// registries — `intLocalEncodedStatements`, its delta, and
        /// `intEncodedStatements` — is walked once to group the positions of
        /// the rows at a scheduled scope by that scope's ordinal in
        /// @p scopes, ascending within a group; rows at any other scope pass
        /// through untouched. The scopes are then judged in ordinal order:
        /// first the scope's local rows, then its delta rows, then its
        /// registry rows, each in registry order. A row is kept while unused,
        /// or when `filterIterations` keeps it for every class of its scope
        /// (classes probed in class order until the first drop). This is the
        /// exact `filterIterations` call sequence — and so the token memo's
        /// first-touch order — of one full-registry sweep per scope in
        /// ordinal order, and the kept rows and their order are the same. In a
        /// join batch, outside compressor mode, a used
        /// row other than an equality, a negated equality or an anchor is
        /// judged by the door's rule instead: it is dropped when it is not its
        /// canonical form at its scope (an argument's representative there,
        /// `Canonicalizer::representativeAt`, is another name); the class
        /// application of the same step registered the canonical form, so the
        /// join reads canonical rows only (D-863). A
        /// dropped delta row ships its origin history to mailOut before it
        /// goes (D-286), scope by scope and class-major within a scope, the
        /// mailbox mint order of the per-scope sweeps. After the judging the
        /// three lists compact their surviving shared references without
        /// re-interning records. The local packed-key set is re-minted from
        /// the kept rows unconditionally whenever a scheduled scope holds
        /// classes, because that rebuild is also what purges the set's
        /// stale keys after a single-row list erase — and the per-class
        /// waterlines are repaired once with the pre-erase positions of every
        /// dropped registry row. That single repair equals the per-scope
        /// repairs: a waterline moves down by the number of erased positions
        /// below it, and a position taken relative to an intermediate
        /// compaction is offset by exactly the count already erased below it.
        ///
        /// @param mb     Owning LB — registries, classes, NameMap, caches.
        /// @param scopes The distinct scopes to sweep. The ids `1..count()`
        ///               are the sweep order and `lookup` maps a row's scope
        ///               to its ordinal. A scope with no class bucket is a
        ///               defined no-op; a scope excluded from Phase 3 must
        ///               not be scheduled.
        /// @return Nothing.
        /// @invariant `intKnownStatements` and `intStatementLevelsMap` are
        ///            never touched (I-58 / D-93); kept rows keep their order;
        ///            unused rows keep their stored identity without class
        ///            token walks; used rows retain class first-touch order;
        ///            in a join batch, outside compressor mode, every
        ///            kept used row other than an equality, a negated equality
        ///            or an anchor is its canonical form at its scope.
        /// @see filterIterations, repairEqClassWaterlines, copyOriginRowsToMailOut,
        ///      standardProcessing (the Step-4b caller).
inline void
            cleanUpExpressions(Memory& mb,
                const ColdHashSet<PodKeyStore<NameId>>& scopes);

public:
/// @brief Mail one positive equality at `main` that the class-canonical
        ///        sweep drops from the outgoing delta — the merge it records
        ///        travels as a statement, not only as history.
        ///
        /// @details
        /// The sweep (`cleanUpExpressions`) drops every outgoing delta row that
        /// names a non-canonical member of a class at its scope, and only the
        /// row's history reaches `mailOut` (D-286). An
        /// equality that merges a member into a class always names that member,
        /// so without this call no merge would ever reach a descendant: the
        /// descendant keeps the aliases apart and never fires an inherited rule
        /// on their mailed rows (I-57). A positive equality at `main` that
        /// passes the statement channel's witness gate (`allowedForMail`: no
        /// ordinary integration witness) is inserted into `mailOut.statements`
        /// with its levels row, as `fillMailOut` would ship it. Any other row is a
        /// defined no-op: its history alone travels, the canonicalization
        /// policy unchanged (D-544).
        ///
        /// @param mb  Owning LB; resident and claimed (phase 3).
        /// @param row The dropped delta row; its levels row exists (I-58).
        /// @return True iff the row was inserted into `mailOut.statements`.
        /// @invariant An equality is never a pending relay or an unconditional
        ///            OR (asserted), so no `fillMailOut` flag is lost.
        /// @see cleanUpExpressions, BlockMailProcessor::fillMailOut,
        ///      BlockMailProcessor::allowedForMail.
inline bool
            shipDroppedMerge(Memory& mb, const IntEncodedExpr& row);

public:
public:
/// @brief Choose the row whose spellings stand for a registry row's: the
        ///        row itself, or the registered canonical row of a row that is
        ///        not canonical at its scope.
        ///
        /// @details
        /// A row and its canonical form at the row's scope have the same
        /// spellings under the scope's classes, so the class application
        /// builds them once, from the canonical row
        /// (D-837). The canonical form is looked
        /// up at the row's scope and then at its strict ancestors; when it is
        /// registered at none of them the row stays its own seed and the
        /// application registers the canonical form as one of its products.
        /// In compressor mode every row is its own seed: the compressor
        /// reads the history of every spelling. Reads only; the canonical
        /// text lives on the string scratch for the call.
        ///
        /// @param mb        The LB (classes, registry, NameMap read).
        /// @param row       The registry row.
        /// @param seedVid   Out: the seed's scope id.
        /// @param seedId    Out: the seed's text id.
        /// @param readCache Optional per-apply round cache (`ReadSpellingsRoundCache`)
        ///                  supplying cached `=` and `main`-bucket lookups.
        /// @return Nothing.
        /// @invariant `(seedId, seedVid)` has a levels row.
        /// @see stageReadSpellings.
void chooseSpellingSeed(Memory& mb, const IntEncodedExpr& row,
                                NameId& seedVid, NameId& seedId,
                                ReadSpellingsRoundCache* readCache = nullptr);

public:
/// @brief Stage, for one registry row, its canonical form at every scope
        ///        below it and every spelling a live rule premise can read —
        ///        the class application's products
        ///        (D-837).
        ///
        /// @details
        /// The seed is the row, or for a row that is not the canonical form
        /// at its scope the registered canonical row (`chooseSpellingSeed`);
        /// a seed is staged once per round, and a seed at or below a refuted
        /// OR case is not staged at all (I-181). The deposit scopes are the
        /// seed's scope and, in @p classScopes order (shallower first), every
        /// class scope strictly below it. At a deposit scope the complete
        /// class view (`canonicalEquivalenceClassesMap`) assigns every
        /// argument slot its class; a slot whose argument is in no class
        /// keeps its name. A scope below the seed's whose own classes hold no
        /// member of the row's classes adds nothing to its parent's view and
        /// is skipped.
        ///
        /// Two kinds of product are staged as `Full` records (or `OriginOnly`
        /// records in compressor mode for already-known spellings missing an
        /// origin row) with the seed as source:
        ///
        /// 1. The canonical form at the scope (`canonicalFormAtScope`), when
        ///    it differs from the seed's text.
        /// 2. Every spelling that `premisePatternAdmits` accepts at the
        ///    scope. A premise reads a row only when the row repeats a name
        ///    exactly where the premise repeats an argument, so the
        ///    spellings are generated per repetition shape: the slots of one
        ///    class are split into blocks in every way (set partitions), a
        ///    shape without a premise of the predicate
        ///    (`collectPremiseShapeEntries`) is skipped, and the blocks of a
        ///    present shape take pairwise distinct names from the class's
        ///    writable members. A writable member is a strong member of an
        ///    application class visible at the scope. The names are chosen
        ///    per mask record of the shape and accepted by
        ///    `premiseRecordAdmits`: a block with a `u_` slot takes every
        ///    name (the record's pattern keys keep the literal's), a block
        ///    with an anchor-tied slot an anchor name, a block an equality
        ///    premise pins every name of a class its pin code allows
        ///    (`premisePinCode`; the two sides of one equality premise only
        ///    in one class), and a free block, per colour word of the
        ///    record's premises, the name of its colour's rank among the
        ///    class's names that no anchor statement carries, that no
        ///    literal or pinned block holds and that are no foreign name of
        ///    the word (D-838; every name when
        ///    the class has fewer such names than the copy has colours). A
        ///    record with a premise that has no colours
        ///    gives a free block every writable name. When the shape has more
        ///    kinds of premise than the entry list holds, every assignment
        ///    `premisePatternAdmits` accepts is staged. A class with
        ///    `maxSizeDefSetMapping` or more slots,
        ///    or `maxSizeTargetSetMapping` or more writable members, keeps
        ///    the seed's names at its slots (the bounds of the mapping table
        ///    the closure enumerates with).
        ///
        /// A join batch stages the first kind only: the join reads canonical
        /// rows, so no other spelling has a reader (D-863). In compressor
        /// mode, non-equality rows also stage matching non-canonical goals at
        /// each deposit scope from `mb.intToBeProved` in ascending decoded lexicographical
        /// order so every goal orbit retains `equality1` provenance without
        /// enumerating unused spellings.
        ///
        /// Every product passes the closure sink's filters in the same
        /// order: staged at the scope; known at the scope; known at a strict
        /// ancestor in the registry or among the staged records (refused
        /// with the I-174 signal when the text is interned); the iteration
        /// cap; the `countPatternOccurrences` cap at the scope (the unknowns,
        /// D-1040); an axed variable. Levels
        /// are the seed's run united with the pair levels of every changed
        /// slot, read from the slot's class in the complete view; the
        /// justifiers are the sorted distinct `(seed argument, new argument)`
        /// pairs. Nothing here mints the NameMap (asserted).
        ///
        /// @param mb          The LB (registry, classes, NameMap read; the
        ///                    refusal signal's pending set written).
        /// @param table       The apply's class table (writable members).
        /// @param rowIdx      The registry row.
        /// @param staged      The round's product list (appended to).
        /// @param classScopes The distinct scopes of the table's classes,
        ///                    shallower first (`collectEquiClassScopes`).
        /// @param anchors     The block's anchor names (`BlockAnchorNames`),
        ///                    for the anchor-tied slots of the premise
        ///                    patterns.
        /// @return Nothing.
        /// @invariant Every record staged here is a `Seed`, `Full`, or
        ///            compressor-mode `OriginOnly` record whose source is its
        ///            seed and whose class index is -1.
        /// @see drainStagedEquiProducts.
void stageReadSpellings(Memory& mb, const EquiClassTable& table, int32_t rowIdx,
                                StagedEquiProducts& staged,
                                const PagedVector<NameId>& classScopes,
                                const BlockAnchorNames& anchors,
                                const MemberTouchedScopeIndex* touchedScopes = nullptr,
                                const PagedVector<int32_t>* classScopeBuckets = nullptr,
                                ReadSpellingsRoundCache* readCache = nullptr);

public:
/// @brief Convert the round's staged products into the cold containers
        ///        in one step — the commit block of the pairwise
        ///        `applyEquivalenceClass` per `Full` record, its `equality1`
        ///        row per `Full` / `OriginOnly` record, then one `ordisMerge`
        ///        pass over the committed rows.
        ///
        /// @details
        /// Records drain in staging order. A `Full` record mints its text,
        /// asserts it is still unknown at its scope (nothing registers between
        /// staging and drain), writes the levels row, the known + local bits,
        /// the local set and the three registry pushes. Under `trackHistory`
        /// a record without an origin row gets the `equality1` row (I-34):
        /// source = the record it was rewritten from (a registry row or an
        /// earlier product) at that record's scope, then each justifier
        /// `(=[from,to])` cited at `findEqualityCiteScope` from the producing
        /// class's scope. The target scope name is copied to the string tier
        /// before the mints (`encodeExpression` may mint a stripped argument
        /// name, I-3). After the commits, a product in an induction scope or
        /// an `_if_` scope that is an open goal at the fence's root or above
        /// is committed at the root as well, with the raw-only
        /// `induction scope` row (D-519, D-723), and joins the
        /// committed rows. Then the
        /// committed rows run `ordisMerge` in commit order over the whole
        /// batch. The first matching deposit selects any capped OR
        /// contradiction witness.
        ///
        /// @param mb        The LB (registry, levels, origins, or bookkeeping written).
        /// @param staged    The round's product list.
        /// @param table     The apply's class table (class scopes for the citations).
        /// @param committed Out: the committed rows in commit order (cleared first).
        /// @param gArena    The apply's gen-scratch arena for the merge window.
        /// @invariant Every `Full` record is unknown at its scope when it commits.
        /// @see stageReadSpellings, `applyEquivalenceClass` (the pairwise oracle).
void drainStagedEquiProducts(Memory& mb, const StagedEquiProducts& staged,
                                     const EquiClassTable& table,
                                     PagedVector<IntEncodedExpr>& committed,
                                     ScratchArena& gArena);

public:
/// @brief Canonicalize an unused deposit and record its equality bridge.
        ///
        /// @details
        /// All substitutions use the completed classes at the row's own scope
        /// and the original argument text. Eligible cores and excluded shapes
        /// return unchanged. The caller owns the returned text and level run.
        ///
        /// @param row Original encoded row used for core eligibility.
        /// @param text Stable original expression text.
        /// @param validity Stable scope text.
        /// @param mb Owning block and current eligibility snapshots.
        /// @param local Input locality, enriched by locally justified rewrites.
        /// @param levels Caller-owned ascending level buffer, capacity 256.
        /// @param levelCount Input/output length of the level buffer.
        /// @param source Incoming producer origin, or absent for an existing row.
        /// @param arena String scratch owning rewritten text and dependencies.
        /// @return Canonical text and the complete simultaneous substitution evidence.
        /// @invariant History is written but never consulted for a proof decision.
        /// @see canonicalFormAtScope, usedAsPremise.
CanonicalForm canonicalizeUnusedDeposit(const IntEncodedExpr& row,
            StrSpan text, StrSpan validity, Memory& mb, bool& local,
            int* levels, int32_t& levelCount, const TransientOrigin& source,
            ScratchArena& arena);
private:
/// @brief Prepared seed metadata used by `stageReadSpellings`.
struct PreparedSpellingSeed {
    NameId seedVid = 0;
    NameId seedId = 0;
    StrSpan seedText{};
    StrSpan baseExpr{};
    StrSpan wrapLeft{};
    int seedLv[256];
    int32_t seedLvN = 0;
    NameId seedArgs[ExecutionParameters::MAX_ARITY];
    int32_t argN = 0;
    int32_t seedRec = -1;
};

/// @brief Zero-heap descendant scope candidate list for spelling generation.
/// @details Holds up to 64 descendant indices inline and spills to a page-tier
/// `PagedVector` only on larger scope trees.
struct DescendantScopeCandidates {
    int32_t stack[64];
    int32_t count = 0;
    bool useOverflow = false;
    PagedVector<int32_t> overflow;
    int32_t totalLoopIters = 1;

    /// @brief Construct an empty candidate list bound to @p arena and @p dirty.
    /// @details Defers page-tier allocation until more than 64 descendants are pushed.
    /// @param arena Page-tier scratch arena for overflow indices.
    /// @param dirty Caller's scratch `DirtyState` flag.
    DescendantScopeCandidates(LbArena* arena, DirtyState* dirty) : overflow(arena, dirty) {}

    /// @brief Return the scope index in `classScopes` for loop iteration @p iter.
    /// @details Iteration `0` yields `-1` (the seed's own scope); later iterations
    /// return the indexed descendant or linear `iter - 1` when @p touchedScopes is null.
    /// @param iter          Loop index in `0 .. totalLoopIters - 1`.
    /// @param touchedScopes Pre-built member-to-scope index, or null for linear scan.
    /// @return `-1` for self scope, or a non-negative index into `classScopes`.
    /// @invariant Asserts @p iter is within `[0, totalLoopIters)` (Rule 19).
    GL_FORCEINLINE int32_t scopeIndexAt(int32_t iter, const MemberTouchedScopeIndex* touchedScopes) const {
        assert(iter >= 0 && iter < totalLoopIters
            && "DescendantScopeCandidates::scopeIndexAt: iteration out of range");
        if (iter == 0) return -1;
        if (touchedScopes == nullptr) return iter - 1;
        assert(iter - 1 < count
            && "DescendantScopeCandidates::scopeIndexAt: index exceeds collected candidate count");
        return useOverflow ? overflow[iter - 1] : stack[iter - 1];
    }
};

/// @brief Resolve, validate, and stage the spelling seed for one registry row.
/// @details Runs `chooseSpellingSeed`, skips refuted OR branches (and equalities when
/// @p skipEqOrNegEq is true), marks already-seeded rows visited, copies the level run
/// and interned argument ids, stages the `Seed` record, and parses wrapper/operator spans.
/// @param mb            Owning block (read-only on `NameMap`).
/// @param row           Registry row being expanded.
/// @param staged        Product table receiving the `Seed` record.
/// @param skipEqOrNegEq True in `joinMode` inside `stageReadSpellings` to skip equalities before `hasSeed`.
/// @param readCache     Optional per-apply round cache forwarded to `chooseSpellingSeed`.
/// @param out           Populated seed record metadata when returning true.
/// @return True when the caller should proceed to enumerate scopes; false when skipped.
/// @invariant Zero `NameMap` mints; asserts anchor exclusion and interned arguments (Rule 19).
GL_FORCEINLINE bool prepareSpellingSeedRecord(Memory& mb, const IntEncodedExpr& row,
                                              StagedEquiProducts& staged, bool skipEqOrNegEq,
                                              ReadSpellingsRoundCache* readCache,
                                              PreparedSpellingSeed& out);

/// @brief Collect strict-descendant candidate indices into @p classScopes for @p seedArgs.
/// @details Uses @p touchedScopes to gather only scopes touched by distinct seed arguments,
/// sorting and deduplicating when multiple arguments contribute; otherwise configures linear scan.
/// @param mb            Owning block holding the scope ancestry tree.
/// @param seedVid       Seed validity scope id.
/// @param seedArgs      Interned seed argument ids.
/// @param argN          Argument count (`0 .. ExecutionParameters::MAX_ARITY`).
/// @param classScopes   Refutation-filtered class scopes, shallower first.
/// @param touchedScopes Optional member-to-scope inverted index.
/// @param genArena      Generation-tier scratch arena for overflow sorting.
/// @param out           Candidate list populated for iteration.
/// @return Nothing.
/// @invariant Zero heap allocation; zero `NameMap` mints.
GL_FORCEINLINE void collectDescendantScopeCandidates(const Memory& mb, NameId seedVid,
                                                     const NameId* seedArgs, int32_t argN,
                                                     const PagedVector<NameId>& classScopes,
                                                     const MemberTouchedScopeIndex* touchedScopes,
                                                     ScratchArena& genArena,
                                                     DescendantScopeCandidates& out);

/// @brief Test whether @p text is already known or staged at any strict ancestor of @p scope.
/// @details Checks `StatementKnowledge::ancestorKnown` (when @p prodId != 0) followed by
/// `staged.contains` across strict ancestors of @p scope.
/// @param mb     Owning block.
/// @param staged Round product table holding previously staged records.
/// @param scope  Deposit scope id.
/// @param prodId Interned product id, or `0` if not yet interned.
/// @param text   Candidate statement text.
/// @return True iff present at a strict ancestor in registry or @p staged.
/// @invariant Pure read; zero heap allocation.
GL_FORCEINLINE bool isAncestorKnownOrStaged(Memory& mb, const StagedEquiProducts& staged,
                                            NameId scope, NameId prodId, StrSpan text);

/// @brief Check iteration cap, secondary-variable cap, and axed-variable exclusion for a product.
/// @details Skips the iteration and pattern-count checks unless @p text contains `"it_"`.
/// Always rejects any product carrying an axed argument id.
/// @param mb    Owning block.
/// @param scope Deposit scope id.
/// @param text  Candidate product text.
/// @param args  Candidate argument ids.
/// @param argN  Argument count.
/// @return True if and only if the product passes every filter.
/// @invariant Pure read; zero heap allocation.
GL_FORCEINLINE bool passesSpellingWitnessFilters(Memory& mb, NameId scope, StrSpan text,
                                                 const NameId* args, int32_t argN);

/// @brief Format, filter, collect pair levels/justifiers, and stage one spelling product.
/// @details Shared tail helper of `stageReadSpellings`.
/// Invokes @p forEachPairLevel(slotIndex, fromId, toId, emitLevel) once per distinct
/// changed `(from, to)` argument pair after all sink filters pass. Stages `Full` for
/// unknown products and `OriginOnly` for already-known products in compressor mode.
/// @tparam ForEachPairLevel Callable enumerating equality pair levels for a changed slot.
/// @param mb               Owning block (zero `NameMap` mints).
/// @param staged           Round product table receiving the `Full` or `OriginOnly` record.
/// @param strArena         String-tier scratch arena for temporary text assembly.
/// @param seed             Prepared seed metadata.
/// @param scope            Target deposit scope id.
/// @param args             Candidate argument ids (`seed.argN` entries).
/// @param forEachPairLevel Level-emitter callback for each distinct changed slot pair.
/// @return Nothing.
/// @invariant Asserts at least one changed slot pair and zero `NameMap` mints (Rule 19).
template <class ForEachPairLevel>
GL_FORCEINLINE void stageFormattedSpellingProduct(Memory& mb, StagedEquiProducts& staged,
                                                  ScratchArena& strArena,
                                                  const PreparedSpellingSeed& seed,
                                                  NameId scope, const NameId* args,
                                                  ForEachPairLevel&& forEachPairLevel);

/// @brief Scan one canonical class blob and classify its strong members as anchor or non-anchor.
/// @details Shared inner loop of the cached-miss and uncached paths in `stageReadSpellings`.
/// Updates @p anchorSlots, @p nonAnchorCount, and @p ownClassTouches, and invokes
/// @p emitWritable(member, anchorName, hasSlot, rank) once per strong member.
/// @tparam EmitWritable Callable receiving `(NameId member, bool anchorName, bool hasSlot, int32_t rank)`.
/// @param mb              Owning block.
/// @param table           Apply class table providing strong-member membership.
/// @param view            Canonical class blob view at @p scope.
/// @param scope           Effective canonical deposit scope.
/// @param anchors         Block anchor slot masks.
/// @param chainAnchors    Block chain anchor names.
/// @param chainAnchorN    Count of entries in @p chainAnchors.
/// @param anchorSlots     Accumulated anchor-slot bitmask across class members.
/// @param nonAnchorCount  Accumulated count of strong non-anchor members.
/// @param ownClassTouches Set true when a table class at @p scope touches any member.
/// @param emitWritable    Callback storing each surviving strong member.
/// @return Nothing.
/// @invariant Zero heap allocation; zero `NameMap` mints.
template <class EmitWritable>
GL_FORCEINLINE void scanCanonicalClassMembers(const Memory& mb, const EquiClassTable& table,
                                              const EquivalenceClassView& view, NameId scope,
                                              const BlockAnchorNames& anchors,
                                              const NameId* chainAnchors, int32_t chainAnchorN,
                                              uint32_t& anchorSlots, int32_t& nonAnchorCount,
                                              bool& ownClassTouches, EmitWritable&& emitWritable);

/// @brief Advance negated-equality expansion cursor from the left side to the right side.
/// @details When currently scanning side `0` and either the left side is absent or all
/// @p memberCount members have been visited, switches @p side to `1` and resets @p memberIndex
/// to `0`. Reports whether at least one member remains to inspect on the active side.
/// @param side        Input/output active side (`0` for left, `1` for right).
/// @param memberIndex Input/output zero-based index into the active class's members.
/// @param memberCount Total member count of the active class (`>= 0`).
/// @param hasLeft     True when the active class contains the left operand.
/// @param hasRight    True when the active class contains the right operand.
/// @return True iff a member remains to visit; false when both sides are exhausted.
/// @invariant Zero heap allocation; preserves exact one-sided traversal order (`I-12`).
static GL_FORCEINLINE bool advanceNegatedEqualitySide(int32_t& side, int32_t& memberIndex,
                                                      int32_t memberCount, bool hasLeft,
                                                      bool hasRight);

/// @brief Test whether a writable member offset is already assigned to an earlier unit of @p unitClass.
/// @details Scans DFS depths `[0, depth)` and checks whether any prior unit belonging to
/// @p unitClass already selected @p candidate.
/// @param classOfSlot Maps each unit slot to its owning `SlotClass` index.
/// @param unitOrder   DFS ordering mapping each depth to its unit slot.
/// @param choice      Chosen writable-member offsets for depths `[0, depth)`.
/// @param depth       Current DFS depth (`>= 0`).
/// @param unitClass   Class index of the current unit.
/// @param candidate   Writable-member offset being tested for reuse.
/// @return True iff @p candidate is already taken by an earlier unit of @p unitClass.
/// @invariant Pure read; zero heap allocation.
static GL_FORCEINLINE bool isSpellingChoiceTaken(const int32_t* classOfSlot,
                                                 const int32_t* unitOrder,
                                                 const int32_t* choice,
                                                 int32_t depth,
                                                 int32_t unitClass,
                                                 int32_t candidate);

/// @brief Pick the next unused anchor-slot writable member starting at @p startPos.
/// @details Iterates anchor entries `[startPos, anchorCount)` of one class, skipping
/// entries without an anchor slot or already taken by an earlier unit of @p unitClass.
/// @param classOfSlot   Maps each unit slot to its owning `SlotClass` index.
/// @param unitOrder     DFS ordering mapping each depth to its unit slot.
/// @param choice        Chosen writable-member offsets for depths `[0, depth)`.
/// @param depth         Current DFS depth (`>= 0`).
/// @param unitClass     Class index of the current unit.
/// @param anchorOffsets Pool of writable-member offsets for anchor members.
/// @param anchorHasSlot Parallel flags indicating whether each anchor entry carries a slot bit.
/// @param anchorStart   Start index of this class's run in the anchor pools.
/// @param anchorCount   Length of this class's run in the anchor pools.
/// @param startPos      First anchor offset position to inspect.
/// @param cursorOut     Updated to `pos + 1` on success.
/// @param nextOut       Updated to the chosen writable-member offset on success.
/// @return True iff an unused anchor-slot member was found.
/// @invariant Zero heap allocation; deterministic scan order.
static GL_FORCEINLINE bool pickTiedAnchorMember(const int32_t* classOfSlot,
                                                const int32_t* unitOrder,
                                                const int32_t* choice,
                                                int32_t depth,
                                                int32_t unitClass,
                                                const int32_t* anchorOffsets,
                                                const uint8_t* anchorHasSlot,
                                                int32_t anchorStart,
                                                int32_t anchorCount,
                                                int32_t startPos,
                                                int32_t& cursorOut,
                                                int32_t& nextOut);

/// @brief Pick the next unused strong writable member starting at @p startW.
/// @details Scans `[startW, strongCount)` and returns the first offset not already taken
/// by an earlier unit of @p unitClass.
/// @param classOfSlot Maps each unit slot to its owning `SlotClass` index.
/// @param unitOrder   DFS ordering mapping each depth to its unit slot.
/// @param choice      Chosen writable-member offsets for depths `[0, depth)`.
/// @param depth       Current DFS depth (`>= 0`).
/// @param unitClass   Class index of the current unit.
/// @param strongCount Number of strong writable members in this class.
/// @param startW      First writable-member offset to inspect.
/// @param cursorOut   Updated to `w + 1` on success.
/// @param nextOut     Updated to the chosen writable-member offset on success.
/// @return True iff an unused strong member was found.
/// @invariant Zero heap allocation; deterministic scan order.
static GL_FORCEINLINE bool pickStrongSpellingMember(const int32_t* classOfSlot,
                                                    const int32_t* unitOrder,
                                                    const int32_t* choice,
                                                    int32_t depth,
                                                    int32_t unitClass,
                                                    int32_t strongCount,
                                                    int32_t startW,
                                                    int32_t& cursorOut,
                                                    int32_t& nextOut);

/// @brief Advance DFS depth or materialize and stage a complete spelling assignment.
/// @details When more units remain, checks @p checkMask if `depth == lastCheckDepth`
/// (unless @p invariantAccept is true) and pushes `depth + 1` with @p nextCursorInit.
/// At the leaf depth, fills @p args, skips identity assignments, checks @p checkMask if
/// needed, and calls @p stageProduct.
/// @tparam SlotClassT     Class descriptor exposing `.free` and `.strongStart`.
/// @tparam CheckMaskFn    Callable `bool(const int32_t* choice)`.
/// @tparam StageProductFn Callable `void(const NameId* args)`.
/// @param unitN           Total number of free units (`> 0`).
/// @param argN            Row arity.
/// @param seedArgs        Seed argument ids (`argN` entries).
/// @param classOfSlot     Maps each argument slot to its `SlotClassT` index, or `-1`.
/// @param classes         Active class descriptors.
/// @param writable        Flat pool of writable member ids.
/// @param depthOfUnit     Maps each unit slot to its DFS depth.
/// @param unitOfSlot      Maps each argument slot to its owning unit slot.
/// @param invariantAccept True when no free slot carries a mask bit.
/// @param lastCheckDepth  Deepest DFS level touching a masked free slot.
/// @param depth           Current DFS depth (incremented when descending).
/// @param cursor          Per-depth iteration cursor array.
/// @param choice          Per-depth selected writable offsets.
/// @param args            Caller-owned output argument buffer (`argN` entries).
/// @param nextCursorInit  Initial cursor value pushed for `depth + 1`.
/// @param checkMask       Predicate invoked at @p lastCheckDepth.
/// @param stageProduct    Sink invoked for changed, accepted leaf assignments.
/// @return Nothing.
/// @invariant Zero heap allocation; preserves exact DFS check and staging order.
template <class SlotClassT, class CheckMaskFn, class StageProductFn>
static GL_FORCEINLINE void advanceOrStageSpellingChoice(
    int32_t unitN, int32_t argN, const NameId* seedArgs,
    const int32_t* classOfSlot, const SlotClassT* classes,
    const NameId* writable, const int32_t* depthOfUnit,
    const int32_t* unitOfSlot, bool invariantAccept,
    int32_t lastCheckDepth, int32_t& depth, int32_t* cursor,
    const int32_t* choice, NameId* args, int32_t nextCursorInit,
    CheckMaskFn&& checkMask, StageProductFn&& stageProduct);

/// @brief Collect row positions in @p list whose shared expression slot fails the cleanup drop predicate.
/// @details Scans @p list once, memoizing per-slot verdicts in @p slotStatus (`-1` unevaluated,
/// `0` keep, `1` drop) and caching the previous row's scope ordinal in `lastScope`/`lastK`
/// across calls to @p resolveScope. Appends every dropped row index to @p outPos in order.
/// @tparam ListT          Shared-expression list exposing `.size()` and `.idAt(i)`.
/// @tparam ResolveScopeFn Callable `int32_t(NameId scope, NameId& lastScope, int32_t& lastK)`.
/// @tparam DropClassFn    Callable `bool(int32_t scopeOrdinal, const IntEncodedExpr& row)`.
/// @param mb           Owning block holding `lbMemory.sharedExpressions`.
/// @param list         Statement list scanned in ascending index order.
/// @param slotStatus   Caller-owned per-slot memo array initialized to `-1`, `0`, or `1`.
/// @param resolveScope Callback mapping a row's validity scope to its active ordinal (or `<= 0`).
/// @param dropClass    Predicate returning true iff the row should be dropped at its scope ordinal.
/// @param outPos       Output vector receiving ascending dropped row positions.
/// @return Nothing.
/// @invariant Pure read on @p mb; zero heap allocation; updates @p slotStatus and @p outPos only.
template <class ListT, class ResolveScopeFn, class DropClassFn>
static GL_FORCEINLINE void collectDroppedRowPositionsBySlotStatus(
    const Memory& mb, const ListT& list, int8_t* slotStatus,
    ResolveScopeFn&& resolveScope, DropClassFn&& dropClass,
    PagedVector<int32_t>& outPos);

static constexpr int kEqRewriteLevelCap = 256;
AdmissionPolicy& admissionPolicy;
const StaticMappingsTable& allMappingsAna;
Canonicalizer& canonicalizer;
const ProverParameters& parameters;
CaseProcessor& caseProcessor;
ProofHistory& proofHistory;
StatementMemory& statementMemory;
WatchProcessor& watchProcessor;
const CompiledDefinitionRegistry& definitions;
const ce::AnchorInfo& anchorInfo;
};
}
#include "../logical_block/case_processor.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/statement_memory.hpp"
#include "../logical_block/watch_processor.hpp"
namespace gl {

/// @brief The flag-5 relay decision over one disintegration's witness
        ///        groups: mark every witness whose existence group is
        ///        UNCOVERED (no admitted witness) while its enclosing group is
        ///        covered — or that belongs to the top compound.
        ///
        /// @details
        /// Implements the "highest not-disintegrated compound" rule of
        /// [D-284]: an uncovered group nested inside another
        /// uncovered group is NOT selected (relaying the enclosing compound
        /// already delivers it), and a covered group is never selected. The
        /// caller dedups selected witnesses by their spawning-compact instance
        /// (the `it_` and `int_` witness of one existence share the group and
        /// the instance).
        ///
        /// @tparam CoveredFn Callable `bool(int32_t sigId)` — whether the
        ///         group with that signature id has an admitted witness.
        /// @param witnessSigId Per-witness group signature id, `n` entries.
        /// @param parentIdx Per-witness index of the enclosing witness in the
        ///        same arrays; `-1` for the top compound.
        /// @param n Witness count.
        /// @param covered The group-coverage predicate.
        /// @param outRelay Out: per-witness selection verdict, `n` entries.
        /// @return Number of selected witnesses.
        /// @see WitnessMetaStore, disintegrateExpr2.
template <typename CoveredFn>
inline int32_t EqualityPropagation::selectRelayWitnesses(const int32_t* witnessSigId,
            const int32_t* parentIdx, int32_t n, CoveredFn covered,
            bool* outRelay) {
            int32_t selected = 0;
            for (int32_t i = 0; i < n; ++i) {
                const bool own = covered(witnessSigId[i]);
                const bool parentCovered =
                    parentIdx[i] < 0 || covered(witnessSigId[parentIdx[i]]);
                outRelay[i] = !own && parentCovered;
                if (outRelay[i]) ++selected;
            }
            return selected;
        }

/// @brief Shared core of the two `filterIterations` overloads —
        ///        judge a statement's special tokens against one class's
        ///        canonical member.
        ///
        /// @details
        /// Selects the same special representative as weak-variable handling.
        /// Every scanned special token that belongs to the class must equal
        /// that representative; unrelated tokens impose no restriction.
        ///
        /// Token membership probes use `NameMap::lookup` — non-minting. A
        /// token that was never interned cannot be a class member (members
        /// are interned by `rebuildIntMirror`), so a lookup miss means
        /// not-a-member: a defined result, not a fallback. Tier-bucket
        /// membership and whole-class membership coincide for scanned
        /// tokens (a token's text fully matches its pattern, so its kind
        /// equals the scan tier), which the assert pins.
        ///
        /// @param scan    The statement's special tokens (cached or direct).
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + name-kind cache.
        /// @return `false` iff the statement carries a non-canonical member
        ///         token of this class.
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
template <class ClassT>
        inline bool EqualityPropagation::filterIterationsCore(const SpecialTokenScan& scan,
            const ClassT& eqClass,
            Memory& mb) {
            const NameId canonicalId = canonicalizer.firstSpecialMemberId(eqClass, mb);
            if (canonicalId == 0) {
                // No special variables in this class -> no filtering needed.
                return true;
            }

            const auto isMember = [&eqClass](const NameId id) {
                return classHasMember(eqClass, id);
            };
            const auto hasForbiddenToken = [&](const std::vector<std::string>& tokens,
                                               const NameKind tier) {
                for (const std::string& token : tokens) {
                    const NameId tokenId = mb.nameMap.lookup(token);
                    if (tokenId == 0) continue;        // never interned -> not a member
                    if (!isMember(tokenId)) continue;
                    assert(mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap) == tier
                        || (tier == NameKind::IntLev && mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap) == NameKind::Forced));
                    if (tokenId != canonicalId) return true;
                }
                return false;
            };
            if (hasForbiddenToken(scan.intTokens, NameKind::IntLev)) return false;
            if (hasForbiddenToken(scan.itTokens, NameKind::ItLev)) return false;
            return true;
        }

/// @brief One special-tier token of the per-class member walk.
        ///
        /// @details The per-token rule of `forEachNonCanonicalMemberTokenCore`
        /// for the two scanned sections: a never interned token or a non-member
        /// continues; a member's kind must be the section's tier (assert); a
        /// member other than @p canonicalId goes to @p sink.
        /// @param eqClass     The class judged.
        /// @param mb          Owning LB (name-kind cache).
        /// @param canonicalId The class's canonical member.
        /// @param tier        The scan section's tier.
        /// @param token       Token bytes.
        /// @param tokenId     Its NameMap id, 0 when never interned.
        /// @param sink        Walk sink; a true return stops the walk.
        /// @return True iff the sink asked to stop.
template <class ClassT, class Sink>
        inline bool EqualityPropagation::visitSpecialMemberToken(const ClassT& eqClass, Memory& mb,
            NameId canonicalId, NameKind tier, StrSpan token, NameId tokenId, Sink& sink) {
            if (tokenId == 0) return false;            // never interned -> not a member
            if (!classHasMember(eqClass, tokenId)) return false;
            assert(mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap) == tier
                        || (tier == NameKind::IntLev && mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap) == NameKind::Forced));
            (void)tier;
            return tokenId != canonicalId && sink(token, tokenId, canonicalId);
        }

/// @brief One normal-source token of the per-class member walk.
        ///
        /// @details The per-token rule of `forEachNonCanonicalMemberTokenCore`
        /// for bracket tokens: a never interned token or a non-member
        /// continues, a special tier is skipped (its section covered it), and a
        /// normal member other than @p canonicalId goes to @p sink.
        /// @param eqClass     The class judged.
        /// @param mb          Owning LB (name-kind cache).
        /// @param canonicalId The class's canonical member.
        /// @param token       Token bytes.
        /// @param tokenId     Its NameMap id, 0 when never interned.
        /// @param sink        Walk sink; a true return stops the walk.
        /// @return True iff the sink asked to stop.
template <class ClassT, class Sink>
        inline bool EqualityPropagation::visitNormalMemberToken(const ClassT& eqClass, Memory& mb,
            NameId canonicalId, StrSpan token, NameId tokenId, Sink& sink) {
            if (tokenId == 0) return false;            // never interned -> not a member
            if (!classHasMember(eqClass, tokenId)) return false;
            if (mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap)
                    != NameKind::Normal) return false; // special tiers walked above
            return tokenId != canonicalId && sink(token, tokenId, canonicalId);
        }

/// @brief The ONE per-class member-token walk core — behind the
        ///        registry filter (`filterIterationsCore`, view overload)
        ///        and the canonical door (`canonicalFormAtScope`),
        ///        parameterized by the token source, the canonical member,
        ///        and what happens on a non-canonical member token.
        ///
        /// @details
        /// Walks the statement's tokens against one class in a fixed
        /// order: the `force_lev_*` / `int_<depth>_lev_*` run, the `it_*_lev_*` run, then the
        /// normal-name tokens, each token with its NameMap id as @p runs
        /// supplies it (0 = never interned -> not a member). Per token — the
        /// `classHasMember` continue, the tier assert on the two special runs
        /// (a normal-run token whose kind is a special tier is skipped there:
        /// the special runs already covered it). A token that is a MEMBER but
        /// NOT @p canonicalId invokes @p sink; a truthy sink return stops the
        /// walk immediately (the filter's first-forbidden-token early exit).
        /// @p canonicalId == 0 walks nothing — the caller's "no canonical in
        /// this class" state.
        ///
        /// Two token sources feed it: `ScannedTokenRuns` looks each token up
        /// as it is reached (the registry filter, through the scan overload
        /// below), `ResolvedStatementTokens` carries ids resolved once per
        /// statement (`resolveStatementTokens`). Either way the tokens,
        /// their order and the per-token rule — including the assert's
        /// `kindOf` lazy fills into the deload-enrolled `kindById_` facet — are
        /// the same, so the probe sequence is byte-identical to the
        /// pre-refactor `filterIterationsCore` body (the [I-134] probe-order
        /// contract). The canonical door applies this per-token rule once per
        /// token with the recorded representatives instead of walking every
        /// class (`canonicalFormAtScope`, I-287).
        ///
        /// @param runs        Token source: `forEachInt` / `forEachIt` /
        ///                    `forEachNormal`, each taking a `(StrSpan token,
        ///                    NameId id) -> bool` visitor that stops on true.
        /// @param eqClass     The class to judge against.
        /// @param mb          Owning LB — name-kind cache.
        /// @param canonicalId The class member every other member token
        ///                    rewrites to; 0 = nothing to walk.
        /// @param sink        Callable `(StrSpan token, NameId tokenId,
        ///                    NameId canonicalId) -> bool`; `true` stops.
        /// @return `true` iff the sink stopped the walk (at least one
        ///         non-canonical member token was found AND the sink asked
        ///         to stop there).
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
        /// @see forEachNonCanonicalMemberToken — the registry filter's
        ///      forwarding wrapper; canonicalFormAtScope — the door's
        ///      token-wise twin of this rule; visitSpecialMemberToken /
        ///      visitNormalMemberToken — the per-token rule.
template <class Runs, class ClassT, class Sink>
        inline bool EqualityPropagation::forEachNonCanonicalMemberTokenCore(
            const Runs& runs,
            const ClassT& eqClass,
            Memory& mb,
            const NameId canonicalId,
            Sink&& sink) {
            if (canonicalId == 0) {
                // No canonical member in this class -> nothing to walk.
                return false;
            }
            if (runs.forEachInt([&](StrSpan token, NameId tokenId) {
                    return visitSpecialMemberToken(eqClass, mb, canonicalId,
                        classifyName(token), token, tokenId, sink);
                })) return true;
            if (runs.forEachIt([&](StrSpan token, NameId tokenId) {
                    return visitSpecialMemberToken(eqClass, mb, canonicalId,
                        NameKind::ItLev, token, tokenId, sink);
                })) return true;
            return runs.forEachNormal([&](StrSpan token, NameId tokenId) {
                return visitNormalMemberToken(eqClass, mb, canonicalId,
                    token, tokenId, sink);
            });
        }

/// @brief The member-token walk over a token scan and a normal-name
        ///        source — `forEachNonCanonicalMemberTokenCore` with the
        ///        scan-and-lookup token source.
        ///
        /// @details Builds `ScannedTokenRuns` over @p scan and @p normalSource
        /// and runs the core walk: the int section, the it section, then the
        /// tokens @p normalSource yields (a callable that invokes its argument
        /// once per bracket token of the statement; an empty source walks no
        /// normal tokens), each looked up (non-minting) just before it is
        /// judged.
        ///
        /// @param scan         View over the statement's canonical token blob.
        /// @param eqClass      The class to judge against.
        /// @param mb           Owning LB — NameMap + name-kind cache.
        /// @param canonicalId  The class member every other member token
        ///                     rewrites to; 0 = nothing to walk.
        /// @param normalSource Callable `(Fn) -> void` invoking `Fn(StrSpan
        ///                     token)` per normal-name token of the statement.
        /// @param sink         Callable `(StrSpan token, NameId tokenId,
        ///                     NameId canonicalId) -> bool`; `true` stops.
        /// @return See the core overload.
        /// @see forEachNonCanonicalMemberTokenCore (token-source overload).
template <class ClassT, class NormalSource, class Sink>
        inline bool EqualityPropagation::forEachNonCanonicalMemberTokenCore(
            const SpecialTokenScanView& scan,
            const ClassT& eqClass,
            Memory& mb,
            const NameId canonicalId,
            NormalSource&& normalSource,
            Sink&& sink) {
            const ScannedTokenRuns<std::remove_reference_t<NormalSource>> runs{
                scan, normalSource, mb };
            return forEachNonCanonicalMemberTokenCore(runs, eqClass, mb, canonicalId,
                static_cast<Sink&&>(sink));
        }

/// @brief The registry filter's walk — the special-tier-only,
        ///        `firstSpecialMemberId`-canonical instance of
        ///        `forEachNonCanonicalMemberTokenCore`.
        ///
        /// @details
        /// Forwards with the class's `firstSpecialMemberId` as the
        /// canonical and an empty normal-name source, so the walk is the
        /// two scanned special sections only — byte-identical probe
        /// sequence to the pre-core `filterIterationsCore` body (the
        /// [I-134] contract): `firstSpecialMemberId` first (a class with
        /// neither special tier walks nothing), then the int section, then
        /// the it section.
        ///
        /// @param scan    View over the statement's canonical token blob.
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + name-kind cache.
        /// @param sink    Callable `(StrSpan token, NameId tokenId,
        ///                NameId canonicalId) -> bool`; `true` stops the walk.
        /// @return See `forEachNonCanonicalMemberTokenCore`.
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
        /// @see filterIterationsCore — the stop-at-first-hit wrapper.
template <class ClassT, class Sink>
        inline bool EqualityPropagation::forEachNonCanonicalMemberToken(
            const SpecialTokenScanView& scan,
            const ClassT& eqClass,
            Memory& mb,
            Sink&& sink) {
            return forEachNonCanonicalMemberTokenCore(
                scan, eqClass, mb, canonicalizer.firstSpecialMemberId(eqClass, mb),
                [](auto&&) {}, static_cast<Sink&&>(sink));
        }

/// @brief View overload of `filterIterationsCore` — same judgement
        ///        over a zero-copy `SpecialTokenScanView` cursor walk.
        ///
        /// @details
        /// A thin stop-at-first-hit wrapper over the shared
        /// `forEachNonCanonicalMemberToken` core — the judgement, the probe
        /// sequence, and the assert's `kindOf` lazy fills into the
        /// deload-enrolled `kindById_` facet are byte-identical to the heap
        /// form's (the [I-134] probe-order contract): the core walks the int
        /// section first, then the it section, and the always-stop sink
        /// reproduces the early exit on the first forbidden token.
        /// The heap overload stays untouched as the retained-oracle path
        /// (string `filterIterations` wrapper + unit tests).
        ///
        /// @param scan    View over the statement's canonical token blob.
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + name-kind cache.
        /// @return `false` iff the statement carries a non-canonical member
        ///         token of this class.
        /// @invariant Canonical selection uses class and numeric depth, then
        ///            decoded lexical ties — never interner identifier order
        ///            ([I-84](../../docs/agentic_swdd/30_invariants.md#i-84)).
        /// @see forEachNonCanonicalMemberToken — the shared core.
template <class ClassT>
        inline bool EqualityPropagation::filterIterationsCore(const SpecialTokenScanView& scan,
            const ClassT& eqClass,
            Memory& mb) {
            return !forEachNonCanonicalMemberToken(scan, eqClass, mb,
                [](StrSpan, NameId, NameId) { return true; });
        }

/// @brief Class-canonical statement filter, id path — the statement
        ///        is identified by its interned original id and its token
        ///        scan is served from the per-id cache.
        ///
        /// @details One token scan per distinct expression id for the whole
        /// run (lazy, in `EqClassNameCaches::tokensViewOf`) instead of one
        /// per (statement × class) probe — and zero-heap on hit AND miss:
        /// the view core reads the memo blob in place; the miss build rides
        /// the per-slot gen-scratch byte-bump tier, reclaimed by the
        /// `popTo` below. LIFO safety of that pop: callers
        /// (`cleanUpExpressions`) hold their own peeked class views on the
        /// SAME slot arena BELOW this mark — untouched; the core allocates
        /// nothing on the arena, and the view (straddle copy or miss build)
        /// dies before the pop. Callers in the registry sweeps and in
        /// `addStatement` hold the row ids already.
        ///
        /// @param exprOriginalId NameMap id of the statement's original text.
        /// @param eqClass        The class to judge against.
        /// @param mb             Owning LB — NameMap + caches.
        /// @return See filterIterationsCore.
template <class ClassT>
        inline bool EqualityPropagation::filterIterations(const NameId exprOriginalId,
            const ClassT& eqClass,
            Memory& mb) {
            ScratchArena& gArena = workerGenScratch();
            const ArenaOffset mark = gArena.cursor();
            const bool verdict = filterIterationsCore(
                mb.eqClassNameCaches.tokensViewOf(exprOriginalId, mb.nameMap,
                                                  gArena),
                eqClass, mb);
            gArena.popTo(mark);
            return verdict;
        }

/// @brief Class-canonical statement filter, string path — for keys
        ///        that are not interned statements (admission / rejected map
        ///        keys, u_-stripped bare forms).
        ///
        /// @details Scans the text directly (uncached) via
        /// `scanSpecialTokens`; identical verdict to the id path on any
        /// input. RETAINED as the production-caller-free unit-test ORACLE
        /// wrapper (the `classifyName(std::string)` precedent): production
        /// rides the id path above; this overload keeps the regex scan +
        /// heap core pinned for the twin tests.
        ///
        /// @param expr2   Full expression text to judge.
        /// @param eqClass The class to judge against.
        /// @param mb      Owning LB — NameMap + caches.
        /// @return See filterIterationsCore.
template <class ClassT>
        inline bool EqualityPropagation::filterIterations(const std::string& expr2,
            const ClassT& eqClass,
            Memory& mb) {
            const SpecialTokenScan scan = scanSpecialTokens(expr2);
            return filterIterationsCore(scan, eqClass, mb);
        }

/// @brief Once-per-burst sanitization of `toBeProved` under
        ///        the active equi-classes (called from
        ///        `standardProcessing` after discharge).
        ///
        /// @details Walks `mb.toBeProved`. For each entry, inspects its
        /// special witness arguments against the complete visible class.
        /// A strictly preferred special peer replaces the argument: forced,
        /// integration by numeric depth, then algebraic, with lexical ties.
        /// Ordinary names retain the existing special-only exclusion.
        ///
        /// The entry's `validityName` is preserved verbatim — the
        /// goal's namespace never changes. Only the body args at
        /// `it_/int_` positions get substituted. After the substitution
        /// the old entry is erased and the new key is inserted with
        /// the same value (the auxy set). If the new key already
        /// exists in `toBeProved`, only the erase happens — the two
        /// instances collapse to one.
        ///
        /// The goal-side surface retains its special-name replacement policy.
        /// One call per ordinary `standardProcessing` completion — at the
        /// final EXIT block after all equi-class machinery has
        /// stabilized for the burst.
        ///
        /// Interior (statified): the registry is snapshotted as packed keys
        /// on the per-slot gen-scratch arena and index-sorted by decoded
        /// spans — byte-identical processing order to the retired
        /// `decodeToBeProvedSorted` heap snapshot; the scan phase is
        /// nameMap-mint-free (every `decodeView` span stays valid); each
        /// pending rewrite carries OWNED payloads (string-arena
        /// `ScratchString` original, gen-arena auxy-run copy, packed key by
        /// value) because the apply loop mints. See
        /// `I-141`.
        ///
        /// No origin emission. Goals are exempt from the equality-line
        /// emission rule per CLAUDE.md Rule 16.
        ///
        /// @param mb   Owning LB.
inline void EqualityPropagation::sanitizeToBeProved(Memory& mb) {
            if (parameters.skip_eq_classes) return;
            if (mb.intToBeProved.empty()) return;

            // Slot + arenas (house idiom; phase-3 finalize worker slot, or
            // the reserved last slot in single-threaded setup).
            ScratchArena& gArena = workerGenScratch();
            ScratchArena& strArena = workerStringScratch();
            const ArenaOffset gMark = gArena.cursor();
            ScratchScope strScope(strArena);  // owns every ScratchString below
                                              // until function exit

            /// @brief One staged goal rewrite — OWNED payloads only: the
            ///        rewritten original as string-arena bytes, the packed old
            ///        key by value, the auxy run as a gen-arena byte-bump
            ///        copy. Nothing aliases NameMap cold bytes (the apply
            ///        loop mints).
            struct PendingTbpRec {
                ScratchString newOriginal;
                int64_t oldKey;
                ArenaOffset lvlOff;
                int32_t lvlCount;
            };

            // ---- snapshot (packed keys; the idx sort — compareSpans on the
            //      decoded high half, tie on the decoded low half — is
            //      byte-identical to decodeToBeProvedSorted's (original,
            //      validityName) sort; the sortStatementRows idiom) ----
            DirtyState keysDirty = DirtyState::Clean;
            PagedVector<int64_t> tbpKeys(&gArena, &keysDirty);
            const int32_t n = mb.intToBeProved.count();
            for (int32_t id = 1; id <= n; ++id)
                tbpKeys.push_back(mb.intToBeProved.keyAt(id));
            int32_t* idx = reinterpret_cast<int32_t*>(gArena.resolve(gArena.alloc(
                n * static_cast<int32_t>(sizeof(int32_t)),
                static_cast<int32_t>(alignof(int32_t)))));
            for (int32_t k = 0; k < n; ++k) idx[k] = k;
            std::sort(idx, idx + n, [&](int32_t a, int32_t b) {
                const int64_t ka = tbpKeys[a], kb = tbpKeys[b];
                const int c = compareSpans(
                    mb.nameMap.decodeView(Codec<StatementKey>::decode(ka).orig),
                    mb.nameMap.decodeView(Codec<StatementKey>::decode(kb).orig));
                if (c != 0) return c < 0;
                return compareSpans(
                    mb.nameMap.decodeView(Codec<StatementKey>::decode(ka).validity),
                    mb.nameMap.decodeView(Codec<StatementKey>::decode(kb).validity)) < 0;
            });

            // ---- scan (NON-MINTING w.r.t. nameMap: decodeView reads,
            //      non-minting lookups, strictAncestorSpans (lookup +
            //      decodeView), bestSanitizePeer (non-minting; its kindOf memo
            //      write hits a different container — I-3), getArgsSpans /
            //      classifyName / compareSpans / replaceKeysScratch pure or
            //      scratch-only, intToBeProved reads only. No decodeView span
            //      can dangle during the scan; the pending payloads are the
            //      only state that must survive the minting apply loop, and
            //      they are OWNED copies.) ----
            DirtyState pendDirty = DirtyState::Clean;
            PagedVector<PendingTbpRec> pending(&gArena, &pendDirty);
            for (int32_t k = 0; k < n; ++k) {
                const int64_t key = tbpKeys[idx[k]];
                const NameId origId = Codec<StatementKey>::decode(key).orig;
                const NameId valId = Codec<StatementKey>::decode(key).validity;
                if (mb.phase3IgnoresScope(valId)) continue;
                const StrSpan origSpan = mb.nameMap.decodeView(origId);
                if (origSpan.len == 0) continue;  // twin of row.original.empty()
                const StrSpan valSpan = mb.nameMap.decodeView(valId);

                StrSpan argSpans[ExecutionParameters::MAX_ARITY];
                const int32_t argN = getArgsSpans(
                    origSpan, argSpans, ExecutionParameters::MAX_ARITY);

                StrSpan scopes[ExecutionParameters::MAX_SCOPE_DEPTH];
                scopes[0] = valSpan;
                const int32_t ancN = mb.nameMap.strictAncestorSpans(
                    valSpan, scopes + 1,
                    ExecutionParameters::MAX_SCOPE_DEPTH - 1);
                const int32_t scopeCount = 1 + ancN;

                StrReplacement pairs[ExecutionParameters::MAX_ARITY];
                int32_t pairN = 0;
                for (int32_t ai = 0; ai < argN; ++ai) {
                    const NameKind argKind = classifyName(argSpans[ai]);
                    if (argKind == NameKind::Normal) continue;
                    // Non-minting: a never-interned arg is in no class.
                    const NameId argId = mb.nameMap.lookup(argSpans[ai]);

                    StrSpan bestPeer;
                    bool bestPeerIsInt = false;
                    bestSanitizePeer(mb, argId, scopes, scopeCount, gArena,
                                     bestPeer, bestPeerIsInt);
                    if (bestPeer.len == 0) continue;

                    const bool argRanksAbove = compareWitnessNames(argSpans[ai], bestPeer) <= 0;
                    if (argRanksAbove) continue;

                    addSanitizeSubstPair(pairs, pairN, argSpans[ai], bestPeer,
                                         ExecutionParameters::MAX_ARITY);
                }
                if (pairN == 0) continue;
                sortSanitizeSubstPairs(pairs, pairN);

                const ScratchString newScratch =
                    replaceKeysScratch(strArena, origSpan, pairs, pairN);
                if (equalSpans(StrSpan(newScratch), origSpan)) continue;

                const int32_t rowId = mb.intToBeProved.lookup(key);
                assert(rowId != 0
                       && "sanitizeToBeProved: snapshot row vanished mid-staging");
                PendingTbpRec rec;
                rec.newOriginal = newScratch;
                rec.oldKey = key;
                rec.lvlCount = mb.intToBeProved.runLen(rowId);
                rec.lvlOff = 0;
                if (rec.lvlCount > 0) {
                    rec.lvlOff = gArena.alloc(
                        rec.lvlCount * static_cast<int32_t>(sizeof(int)),
                        static_cast<int32_t>(alignof(int)));
                    int* run = reinterpret_cast<int*>(gArena.resolve(rec.lvlOff));
                    for (int32_t j = 0; j < rec.lvlCount; ++j)
                        run[j] = mb.intToBeProved.valueAt(rowId, j);
                }
                pending.push_back(rec);
            }

            // ---- apply (MINTS: nameMap.encode + registry mutation; every
            //      pending payload is an owned copy, so nothing dangles) ----
            const int32_t pendN = pending.size();
            for (int32_t pi = 0; pi < pendN; ++pi) {
                const PendingTbpRec& p = pending[pi];
                // Re-key the packed registry. The rewritten original may be
                // fresh (write site — encode is allowed); the validity id is
                // reused verbatim from the old key: the goal's namespace
                // never changes (I-45).
                const NameId tbpValId =
                    Codec<StatementKey>::decode(p.oldKey).validity;
                assert(mb.intToBeProved.lookup(p.oldKey) != 0
                       && "sanitizeToBeProved: pending old key missing");
                mb.intToBeProved.eraseSet(p.oldKey);
                // In a join batch a goal `x = x` holds by reflexivity and the
                // goal door writes the row that closes it
                // (D-866). No re-key has produced such
                // a goal so far; one that does needs the same row written here.
                assert(!(parameters.inference_engine == InferenceEngine::join
                         && isReflexiveEquality(StrSpan(p.newOriginal)))
                    && "sanitizeToBeProved: a goal became x = x and needs its reflexive witness");
                const int64_t newPk = packStatementKey(
                    mb.nameMap.encode(StrSpan(p.newOriginal)), tbpValId);
                if (mb.intToBeProved.lookup(newPk) == 0) {
                    const int* rp = (p.lvlCount > 0)
                        ? reinterpret_cast<const int*>(gArena.resolve(p.lvlOff))
                        : nullptr;
                    mb.intToBeProved.assignSet(newPk, rp, p.lvlCount);
                    // The re-keyed goal skipped the goal door's full CNFE
                    // scan: the next goal rescan visits every chain again.
                    mb.overallHashMemory.goalScanChainMark = 0;
                }
            }

            gArena.popTo(gMark);  // byte tier: idx + auxy runs + peek straddles;
                                  // the page containers self-free on destruction
        }

// For a negated equality !(=[a, b]), expand through the per-arg
        // equivalence classes at the given validity:
        //   * for each c in class(a) \ {a} -> emit !(=[c, b])
        //   * for each d in class(b) \ {b} -> emit !(=[a, d])
        // Each newly-generated expression is committed via the standard local
        // deposit block (intLocalEncodedStatements{,Delta},
        // intLocalEncodedStatements{,Delta}, newStatements), matching the
        // pattern used by addStatement's main branch.
/// @brief Internal worker for one-sided negated-equality expansion deferring int-scope promotion to @p pendingGroups.
/// @details Executes the same depth-first iterative expansion as `applyEquivalenceClassToNegatedEquality`, calling `StatementMemory::addStatementForNegatedEquality` to register rewritten negated equalities, capture `inductionGoalExit` expansions in `PendingNegEqExitQueue`, and enqueue finished int-scope groups into @p pendingGroups without calling `addStatement` or `drainPendingIntScopeGroups`.
/// @param expr          Negated equality to expand.
/// @param memoryBlock   Owning block.
/// @param local         Whether resulting statements are local.
/// @param levels        Source supporting levels.
/// @param levelCount    Number of source levels.
/// @param newStatements Receives emitted local statements.
/// @param validityName  Source validity scope.
/// @param pendingGroups FIFO queue receiving any finished integration-scope goal groups.
/// @param sharedClassIndex The caller's index of the block's classes, built while the class map is what it is now, or null (in which case one is built for the call).
/// @return Void.
/// @invariant [I-12] one-sided expansion; never invokes `addStatementNoPromote` or `drainPendingIntScopeGroups`; zero heap allocation.
/// @see applyEquivalenceClassToNegatedEquality, StatementMemory::addStatementForNegatedEquality.
inline void EqualityPropagation::applyEquivalenceClassToNegatedEqualityCore(
            StrSpan expr,
            Memory& memoryBlock,
            bool local,
            const int* levels, int32_t levelCount,
            PagedVector<IntEncodedExpr>& newStatements,
            StrSpan validityName,
            PendingIntGroupQueue& pendingGroups,
            const NegatedEqualityClassIndex* sharedClassIndex,
            NegatedEqualityMainKnownCache* sharedMainKnownCache) {
            assert(canonicalizer.isNegatedEquality(expr));
            assert(levelCount >= 0 && levelCount <= 256);
            RT_RECORD_KINDS(kinds);
            RT_RECORD_KIND(kinds, "NEGEQ_ENTRY");
            if (memoryBlock.equivalenceClassesMap.count() == 0) return;
            const NameId sourceScope = memoryBlock.nameMap.lookup(validityName);
            assert(sourceScope != 0);
            if (caseProcessor.refutedOrBranchAtOrAbove(sourceScope, memoryBlock) != 0) return;
            ScratchArena& strings = workerStringScratch();
            ScratchArena& arena = workerGenScratch();
            ScratchScope stringWindow(strings);
            ScratchScope frameWindow(arena);

            NegatedEqualityMainKnownCache localMainKnownCache;
            NegatedEqualityMainKnownCache* mainKnownCache = nullptr;
            if (sharedMainKnownCache != nullptr && sharedMainKnownCache->initialized()) {
                sharedMainKnownCache->syncEpoch(memoryBlock.lbMemory.statementLevelsMutEpoch);
                mainKnownCache = sharedMainKnownCache;
            } else {
                localMainKnownCache.init(arena, memoryBlock.lbMemory.statementLevelsMutEpoch);
                mainKnownCache = &localMainKnownCache;
            }

            // Page-backed frames live on `arena` while straddling class blobs
            // are resolved through `classViewCache` (pinned once up to the
            // cache byte cap or rewound transiently per step before any child
            // push or `addStatementForNegatedEquality` call). The source levels
            // of a frame live in `levelPool`, so a loop step copies a small
            // record.
            struct Frame {
                StrSpan expression, validity, left, right;
                ScratchArena::Mark stringMark{}, emissionMark{};
                int32_t levelStart = 0, levelCount = 0;
                NameId validityId = 0, classScope = 0, depositScope = 0;
                NameId leftId = 0, rightId = 0;
                int32_t scopeBase = 0, scopeCount = 0, ancestorCount = 0;
                int32_t scopeIndex = 0, bucket = 0, classCount = 0, classIndex = 0;
                int32_t side = 0, memberIndex = 0, memberCount = 0;
                // Lean expansion: the active scope's classes that hold a side,
                // ascending; `classCount` then counts these.
                int32_t sideClasses[NegatedEqualityClassIndex::kMaxSideClasses]{};
                bool sideClassesOnly = false;
                bool descendantsPrepared = false, scopeActive = false;
                bool classPrepared = false, hasLeft = false, hasRight = false;
                bool awaitingChild = false;
                // The value of `writes` at which the frame's own scope, and
                // its deposit scope `depositClearScope`, were last found free
                // of a refuted OR branch; 0 before the first check.
                uint32_t ownClearAt = 0, depositClearAt = 0;
                NameId depositClearScope = 0;
                StrSpan pendingExpression, pendingScope;
            };
            static_assert(std::is_trivially_copyable<Frame>::value,
                "negated-equality continuations must be plain arena records");
            DirtyState dirty = DirtyState::Clean;
            PagedVector<Frame> frames(&arena, &dirty);
            PagedVector<NameId> scopeStack(&arena, &dirty);
            PagedVector<int32_t> levelPool(&arena, &dirty);
            PagedVector<IntEncodedExpr> discardedOutputs(&arena, &dirty);
            // The class index and straddling-blob cache of this call: the
            // call's own publications are negated equalities and change no
            // class, so one index and one read-only blob cache serve every
            // frame of the call.
            NegatedEqualityClassIndex callClassIndex(&arena, &dirty);
            NegatedEqualityClassViewCache classViewCache(&arena, &dirty);
            const NegatedEqualityClassIndex* classIndex = sharedClassIndex;
            // Counts this expansion's writes to the block: a publication, a
            // staged release of a refused deposit (full way only), a dead
            // branch staged by the refuted-branch check itself. That check
            // reads only block state, so between two writes a scope found
            // clear stays clear and is not checked again. The release staged
            // for a refused deposit writes only `pendingOrReleases`, which the
            // check does not read: the lean expansion does not count it.
            uint32_t writes = 1;

            const auto copyText = [&](StrSpan text) {
                const ScratchString copy = ScratchString::copyFrom(strings, text.ptr, text.len);
                return StrSpan(copy);
            };
            const auto pushFrame = [&](StrSpan expression, StrSpan validity,
                                       const int* sourceLevels, int32_t sourceLevelCount) {
                RT_RECORD_KIND(kinds, "NEGEQ_PUSH_FRAME");
                assert(sourceLevelCount >= 0 && sourceLevelCount <= 256);
                Frame frame;
                frame.stringMark = strings.mark();
                frame.expression = copyText(expression);
                frame.validity = copyText(validity);
                StrSpan arguments[ExecutionParameters::MAX_ARITY];
                const int32_t count = getArgsSpans(frame.expression, arguments,
                    ExecutionParameters::MAX_ARITY);
                assert(count == 2);
                frame.left = arguments[0];
                frame.right = arguments[1];
                frame.leftId = memoryBlock.nameMap.lookup(frame.left);
                frame.rightId = memoryBlock.nameMap.lookup(frame.right);
                frame.validityId = memoryBlock.nameMap.lookup(frame.validity);
                assert(frame.validityId != 0);
                if (frame.leftId == 0 && frame.rightId == 0) {
                    strings.rewind(frame.stringMark);
                    return;
                }
                frame.levelStart = levelPool.size();
                frame.levelCount = sourceLevelCount;
                for (int32_t i = 0; i < sourceLevelCount; ++i) levelPool.push_back(sourceLevels[i]);
                frame.scopeBase = scopeStack.size();
                scopeStack.push_back(frame.validityId);
                if (frame.validityId == NameMap::MAIN_ID) {
                    frame.ancestorCount = 0;
                } else {
                    StrSpan ancestors[ExecutionParameters::MAX_SCOPE_DEPTH];
                    frame.ancestorCount = memoryBlock.nameMap.strictAncestorSpans(
                        frame.validity, ancestors, ExecutionParameters::MAX_SCOPE_DEPTH);
                    for (int32_t i = 0; i < frame.ancestorCount; ++i) {
                        const NameId id = memoryBlock.nameMap.lookup(ancestors[i]);
                        assert(id != 0);
                        scopeStack.push_back(id);
                    }
                }
                frame.scopeCount = 1 + frame.ancestorCount;
                frames.push_back(frame);
            };
            const auto popFrame = [&](const Frame& frame, int32_t depth) {
                scopeStack.truncate(frame.scopeBase);
                levelPool.truncate(frame.levelStart);
                frames.truncate(depth);
                strings.rewind(frame.stringMark);
            };
            const auto buildPair = [&](StrSpan left, StrSpan right, bool negated) {
                return formatEqualityPairScratch(strings, left, right, negated);
            };
            const auto publishAfterChild = [&](const Frame& frame, int32_t depth) {
                RT_RECORD_KIND(kinds, "NEGEQ_PUBLISH");
                ++writes;
                if (local) {
                    const IntEncodedExpr emitted = encodeExpression(
                        frame.pendingExpression, frame.pendingScope, memoryBlock.nameMap);
                    if (depth == 0) newStatements.push_back(emitted);
                    else discardedOutputs.push_back(emitted);
                }
            };
            pushFrame(expr, validityName, levels, levelCount);
            while (!frames.empty()) {
                RT_RECORD_KIND(kinds, "NEGEQ_STEP");
                const int32_t depth = frames.size() - 1;
                Frame frame = frames[depth];
                if (frame.awaitingChild) {
                    // The child's registration and full closure precede this
                    // publication, exactly as a returned depth-first call does.
                    publishAfterChild(frame, depth);
                    strings.rewind(frame.emissionMark);
                    frame.awaitingChild = false;
                    frames.setAt(depth, frame);
                    continue;
                }
                if (frame.ownClearAt != writes) {
                    RT_RECORD_KIND(kinds, "NEGEQ_OWN_CHECK");
                    if (caseProcessor.refutedOrBranchAtOrAbove(frame.validityId, memoryBlock) != 0) {
                        popFrame(frame, depth);
                        continue;
                    }
                    frame.ownClearAt = writes;
                    RT_RECORD_KIND(kinds, "NEGEQ_STEP");
                }
                if (frame.scopeIndex == frame.scopeCount && !frame.descendantsPrepared) {
                    RT_RECORD_KIND(kinds, "NEGEQ_DESCENDANTS");
                    if (memoryBlock.equivalenceClassesMap.count() == 1
                        && memoryBlock.equivalenceClassesMap.keyAt(1) == frame.validityId) {
                        frame.descendantsPrepared = true;
                        frames.setAt(depth, frame);
                        continue;
                    }
                    // Descendants are selected only after self and ancestors
                    // finish; child publications may have changed scope state.
                    int32_t count = 0;
                    if (classIndex == nullptr) {
                        callClassIndex.build(memoryBlock, arena);
                        classIndex = &callClassIndex;
                    }
                    assert(classIndex->scopeCount() == memoryBlock.equivalenceClassesMap.count()
                        && "negated-equality expansion: the class map changed under its index");
                    const int32_t sortedCount = classIndex->sortedScopeCount();
                    for (int32_t i = 0; i < sortedCount; ++i) {
                        const NameId id = classIndex->sortedScopeAt(i);
                        if (memoryBlock.nameMap.isStrictAncestor(frame.validityId, id)) {
                            scopeStack.push_back(id);
                            ++count;
                        }
                    }
                    frame.scopeCount += count;
                    frame.descendantsPrepared = true;
                    frames.setAt(depth, frame);
                    continue;
                }
                if (frame.scopeIndex == frame.scopeCount) {
                    assert(!frame.classPrepared);
                    popFrame(frame, depth);
                    continue;
                }
                const NameId selectedScope = scopeStack[frame.scopeBase + frame.scopeIndex];
                const NameId depositScope = frame.scopeIndex <= frame.ancestorCount
                    ? frame.validityId : selectedScope;
                if (frame.depositClearAt != writes || frame.depositClearScope != depositScope) {
                    if (depositScope != frame.validityId || frame.ownClearAt != writes) {
                        RT_RECORD_KIND(kinds, "NEGEQ_DEPOSIT_CHECK");
                        if (caseProcessor.refutedOrBranchAtOrAbove(depositScope, memoryBlock) != 0) {
                            ++writes;
                            frame.classPrepared = false;
                            frame.scopeActive = false;
                            ++frame.scopeIndex;
                            frames.setAt(depth, frame);
                            continue;
                        }
                        RT_RECORD_KIND(kinds, "NEGEQ_STEP");
                    }
                    frame.depositClearAt = writes;
                    frame.depositClearScope = depositScope;
                }
                if (!frame.scopeActive) {
                    frame.classScope = selectedScope;
                    frame.depositScope = depositScope;
                    if (frame.leftId == 0) frame.leftId = memoryBlock.nameMap.lookup(frame.left);
                    if (frame.rightId == 0) frame.rightId = memoryBlock.nameMap.lookup(frame.right);
                    frame.bucket = memoryBlock.equivalenceClassesMap.lookup(selectedScope);
                    frame.classCount = frame.bucket == 0 ? 0
                        : memoryBlock.equivalenceClassesMap.runLen(frame.bucket);
                    frame.classIndex = 0;
                    frame.sideClassesOnly = false;
                    if (frame.classCount > 0) {
                        RT_RECORD_KIND(kinds, "NEGEQ_SIDE_CLASSES");
                        if (classIndex == nullptr) {
                            callClassIndex.build(memoryBlock, arena);
                            classIndex = &callClassIndex;
                        }
                        assert(classIndex->scopeCount() == memoryBlock.equivalenceClassesMap.count()
                            && classIndex->classCountAt(frame.bucket) == frame.classCount
                            && "negated-equality expansion: the class map changed under its index");
                        frame.classCount = classIndex->sideClasses(frame.bucket, frame.leftId,
                            frame.rightId, frame.sideClasses, NegatedEqualityClassIndex::kMaxSideClasses);
                        frame.sideClassesOnly = true;
                        RT_RECORD_KIND(kinds, "NEGEQ_STEP");
                    }
                    frame.scopeActive = true;
                }
                if (frame.classIndex == frame.classCount) {
                    frame.scopeActive = false;
                    ++frame.scopeIndex;
                    frames.setAt(depth, frame);
                    continue;
                }
                const int32_t storedIndex = frame.sideClassesOnly
                    ? frame.sideClasses[frame.classIndex] : frame.classIndex;
                auto classView = classViewCache.resolve(
                    memoryBlock.equivalenceClassesMap.inner(), frame.bucket, storedIndex);
                if (!frame.classPrepared) {
                    RT_RECORD_KIND(kinds, "NEGEQ_CLASS_LOAD");
                    frame.hasLeft = frame.leftId != 0 && classHasMember(classView.view, frame.leftId);
                    frame.hasRight = frame.rightId != 0 && classHasMember(classView.view, frame.rightId);
                    assert((!frame.sideClassesOnly || frame.hasLeft || frame.hasRight)
                        && "negated-equality expansion: an indexed class holds no side");
                    frame.memberCount = classView.view.memberCount();
                    frame.side = 0; frame.memberIndex = 0;
                    frame.classPrepared = true;
                    RT_RECORD_KIND(kinds, "NEGEQ_STEP");
                }
                NameId oldMember = 0;
                NameId memberId = 0;
                NameId prodLeftId = 0;
                NameId prodRightId = 0;
                StrSpan member;
                StrSpan targetScope;
                StrSpan product;
                while (true) {
                    if (!advanceNegatedEqualitySide(frame.side, frame.memberIndex,
                                                    frame.memberCount, frame.hasLeft,
                                                    frame.hasRight)) break;
                    const NameId candidateOld = frame.side == 0 ? frame.leftId : frame.rightId;
                    const NameId candidateMember = classView.view.memberId(frame.memberIndex++);
                    if (candidateMember == candidateOld) continue;
                    RT_RECORD_KIND(kinds, "NEGEQ_PRODUCT_BUILD");
                    const NameId cLeftId = (frame.side == 0) ? candidateMember : frame.leftId;
                    const NameId cRightId = (frame.side == 0) ? frame.rightId : candidateMember;
                    const StrSpan memberView = memoryBlock.nameMap.decodeView(candidateMember);
                    const StrSpan pLeft = (frame.side == 0) ? memberView : frame.left;
                    const StrSpan pRight = (frame.side == 0) ? frame.right : memberView;
                    if (frame.depositScope != 0 && cLeftId != 0 && cRightId != 0
                        && mainKnownCache->contains(frame.depositScope, cLeftId, cRightId)) {
                        continue;
                    }
                    char pairBuf[256];
                    const int32_t pairLen = 4 + pLeft.len + 1 + pRight.len + 2;
                    const bool fitsStack = pairLen <= 256;
                    ScratchArena::Mark prodMark{};
                    StrSpan candidateProduct;
                    if (fitsStack) {
                        formatEqualityPairInto(pairBuf, pairLen, pLeft, pRight, true);
                        candidateProduct = StrSpan(pairBuf, pairLen);
                    } else {
                        prodMark = strings.mark();
                        candidateProduct = buildPair(pLeft, pRight, true);
                    }
                    NameId candidateProdId = 0;
                    bool accepted = false;
                    do {
                        RT_RECORD_KIND(kinds, "NEGEQ_KNOWN_CHECK");
                        candidateProdId = memoryBlock.nameMap.lookup(candidateProduct);
                        const bool known = candidateProdId != 0
                            && memoryBlock.intStatementLevelsMap.lookup(
                                   packStatementKey(candidateProdId, frame.depositScope)) != 0;
                        if (known) {
                            if (frame.depositScope != 0 && cLeftId != 0 && cRightId != 0)
                                mainKnownCache->insert(frame.depositScope, cLeftId, cRightId);
                            break;
                        }
                        RT_RECORD_KIND(kinds, "NEGEQ_OTHER_CHECKS");
                        if (!parameters.compressor_mode && candidateProdId != 0
                            && gl::StatementKnowledge::ancestorKnown(
                                   memoryBlock, candidateProdId, frame.depositScope, false)) {
                            caseProcessor.stageOrReleaseForRefusedDeposit(
                                memoryBlock, candidateProdId, frame.depositScope);
                            break;
                        }
                        const int iteration = admissionPolicy.extractMaxIterationNumber(candidateProduct);
                        if (iteration != -1 && iteration > parameters.maxIterationNumberVariable) break;
                        if (admissionPolicy.countPatternOccurrences(candidateProduct, memoryBlock, frame.depositScope)
                                > parameters.maxNumberSecondaryVariables) break;
                        if (caseProcessor.refutedOrBranchAtOrAbove(frame.depositScope, memoryBlock) != 0) break;
                        accepted = true;
                    } while (false);
                    if (!accepted) {
                        if (!fitsStack) strings.rewind(prodMark);
                        continue;
                    }
                    if (fitsStack) {
                        frame.emissionMark = strings.mark();
                        product = copyText(candidateProduct);
                    } else {
                        frame.emissionMark = prodMark;
                        product = candidateProduct;
                    }
                    memberId = candidateMember;
                    oldMember = candidateOld;
                    prodLeftId = cLeftId;
                    prodRightId = cRightId;
                    frames.setAt(depth, frame);
                    break;
                }
                if (memberId == 0) {
                    frame.classPrepared = false;
                    ++frame.classIndex;
                    frames.setAt(depth, frame);
                    continue;
                }
                RT_RECORD_KIND(kinds, "NEGEQ_PUBLISH");
                member = copyText(memoryBlock.nameMap.decodeView(memberId));
                targetScope = copyText(memoryBlock.nameMap.decodeView(frame.depositScope));
                const StrSpan classScope = copyText(memoryBlock.nameMap.decodeView(frame.classScope));
                const StrSpan equality = buildPair(frame.side == 0 ? frame.left : frame.right, member, false);
                int pairLevels[64]; int32_t pairCount = 0;
                classView.view.forEachLevel(packEqPairKey(oldMember, memberId), [&](int level) {
                    assert(pairCount < 64 && "negated-equality pair run exceeds 64");
                    pairLevels[pairCount++] = level;
                });
                // Release any transient straddling blob BEFORE statement
                // admission and child frame pushes so byte-bump scratch never
                // stacks across depth-first search depth.
                classView.release();
                StrSpan citationScope = classScope;
                if (parameters.trackHistory) {
                    const auto originAt = [&](StrSpan scope) {
                        int64_t key = 0;
                        if (!lookupOriginKey(memoryBlock.originInterner, equality, scope, key)) return false;
                        const int32_t row = memoryBlock.exprOriginMap.lookup(key);
                        return row != 0 && memoryBlock.exprOriginMap.runLen(row) > 0;
                    };
                    bool found = originAt(classScope);
                    if (!found && frame.validity.len < classScope.len && originAt(frame.validity)) {
                        found = true; citationScope = frame.validity;
                    }
                    for (int32_t i = frame.ancestorCount - 1; i >= 0 && !found; --i) {
                        const StrSpan ancestor = memoryBlock.nameMap.decodeView(
                            scopeStack[frame.scopeBase + 1 + i]);
                        if (ancestor.len >= classScope.len) continue;
                        if (originAt(ancestor)) { found = true; citationScope = copyText(ancestor); }
                    }
                    assert(found && "negated-equality expansion: justifying equality has no origin row at the class scope or any of its ancestors");
                }
                const OriginDep dependencies[2] = {
                    {frame.expression, frame.validity}, {equality, citationScope}};
                const TransientOrigin origin{true, OriginTag::equality1, dependencies, 2};
                int mergedLevels[256]; int32_t mergedCount = 0;
                for (int32_t i = 0; i < frame.levelCount; ++i)
                    mergedCount = insertLevelSorted(mergedLevels, mergedCount,
                        levelPool[frame.levelStart + i], 256);
                for (int32_t i = 0; i < pairCount; ++i)
                    mergedCount = insertLevelSorted(mergedLevels, mergedCount, pairLevels[i], 256);
                discardedOutputs.clear();
                bool expansionReady = false;
                PendingNegEqExitQueue exitExpansions;
                const ArenaOffset cursorBeforeAddStmt = arena.cursor();
                statementMemory.addStatementForNegatedEquality(product, memoryBlock, local, mergedLevels, mergedCount,
                    origin, targetScope, discardedOutputs, expansionReady, exitExpansions, pendingGroups);
                assert(arena.cursor() == cursorBeforeAddStmt
                    && "negated-equality expansion: addStatementForNegatedEquality left byte-bump scratch un-rewound");
                mainKnownCache->syncEpoch(memoryBlock.lbMemory.statementLevelsMutEpoch);
                if (frame.depositScope != 0 && expansionReady
                    && prodLeftId != 0 && prodRightId != 0) {
                    const NameId prodId = memoryBlock.nameMap.lookup(product);
                    if (prodId != 0
                        && memoryBlock.intStatementLevelsMap.lookup(
                               packStatementKey(prodId, frame.depositScope)) != 0) {
                        mainKnownCache->insert(frame.depositScope, prodLeftId, prodRightId);
                    }
                }
                ++writes;
                frame.pendingExpression = product;
                frame.pendingScope = targetScope;
                if (expansionReady || exitExpansions.count > 0) {
                    frame.awaitingChild = true;
                    frames.setAt(depth, frame);
                    if (expansionReady) {
                        pushFrame(product, targetScope, mergedLevels, mergedCount);
                    }
                    for (int32_t ek = exitExpansions.count - 1; ek >= 0; --ek) {
                        const PendingNegEqExit& ex = exitExpansions.items[ek];
                        pushFrame(memoryBlock.nameMap.decodeView(ex.exprId),
                            memoryBlock.nameMap.decodeView(ex.scopeId), ex.levels, ex.levelCount);
                    }
                } else {
                    publishAfterChild(frame, depth);
                    strings.rewind(frame.emissionMark);
                }
            }
        }

        /// @brief Apply an equivalence class to negated-equality
        /// expressions `!(=[a,b])`, expanding via the one-sided rule
        /// of [I-12](../../docs/agentic_swdd/30_invariants.md#i-12).
        ///
        /// @details
        /// Per I-12, `addStatement` expands `!(=[a,b])` one-sidedly via
        /// equivalence classes; no symmetric cross-product. This
        /// function's analogue applies that rule when an equivalence
        /// class is applied to an existing negated-equality
        /// statement: it picks the appropriate side of the substitution
        /// (the deeper-scoped variable wins) and emits the rewritten
        /// negation, never the symmetric counterpart.
        ///
        /// **Scope symmetry.** The class walk covers all three scope
        /// directions, mirroring `applyEquivalenceClass`'s comparability
        /// rule: classes at the negation's own scope and at strict
        /// ancestors emit at the negation's scope; classes at strict
        /// DESCENDANTS emit at the class's scope
        /// (`deeperOf(negation scope, class scope)`), so an
        /// ancestor-scope negation fully substitutes for a
        /// descendant-scope copy — the precondition of the
        /// ancestor-known dedup contract.
        ///
        /// Each child expansion lives in an arena-backed depth-first frame. The
        /// statement door reports its expansion seam without re-entering this
        /// function; the child finishes before the parent publishes and resumes.
        /// Refuted target scopes are excluded before scanning and publication.
        /// Owned source spans outlive suspended children; straddling class
        /// blobs are served by a call-local bounded cache
        /// (`NegatedEqualityClassViewCache`) and released before child pushes.
        ///
        /// **Lean expansion** (unconditional). A class that holds neither side
        /// of the negation yields nothing, so a scope loads only the classes a
        /// `NegatedEqualityClassIndex` names for the two sides; the scopes and
        /// their refuted-branch checks keep their order. A product is built
        /// once from the member's decoded span and refused through its id (the
        /// refusal mints nothing); member and scope are copied only for a
        /// publication. The release staged for an ancestor-known refusal
        /// writes only `pendingOrReleases`, which `refutedOrBranchAtOrAbove`
        /// does not read, so it does not reset the cached clear scopes; nor is
        /// the own scope checked twice.
        ///
        /// @param expr Negated equality to expand.
        /// @param memoryBlock Owning block.
        /// @param local Whether resulting statements are local.
        /// @param levels Source supporting levels.
        /// @param levelCount Number of source levels.
        /// @param newStatements Receives emitted local statements.
        /// @param validityName Source validity scope.
        /// @param sharedClassIndex The caller's index of the block's classes,
        ///        built while the class map is what it is now, or null: the
        ///        lean expansion then builds one for the call.
        /// @param sharedMainKnownCache Optional round-scoped `MAIN_ID` known cache
        ///        shared across calls in `applyEquiClassesCore`.
        /// @return Nothing.
        /// @invariant [I-12](../../docs/agentic_swdd/30_invariants.md#i-12) —
        ///            one-sided expansion.
inline void EqualityPropagation::applyEquivalenceClassToNegatedEquality(
            StrSpan expr,
            Memory& memoryBlock,
            bool local,
            const int* levels, int32_t levelCount,
            PagedVector<IntEncodedExpr>& newStatements,
            StrSpan validityName,
            const NegatedEqualityClassIndex* sharedClassIndex,
            NegatedEqualityMainKnownCache* sharedMainKnownCache) {
            LogicalBlockWorkQueue workQueue;
            ActiveWorkQueueGuard workGuard(workQueue);
            PendingIntGroupQueue pendingGroups;
            applyEquivalenceClassToNegatedEqualityCore(expr, memoryBlock, local, levels, levelCount,
                newStatements, validityName, pendingGroups, sharedClassIndex, sharedMainKnownCache);
            if (!pendingGroups.empty()) {
                statementMemory.drainPendingIntScopeGroups(memoryBlock, pendingGroups, newStatements, nullptr);
            }
            statementMemory.drainWorkQueue(workQueue);
        }


/// @brief Drop, for every scheduled validity scope in one pass, the
        ///        statement-registry rows at that scope that mention a
        ///        non-canonical member of any equivalence class at that
        ///        scope — the deferred expression-side canonicalization that
        ///        follows `applyEquiClasses` (Step 4b of `standardProcessing`).
        ///
        /// @details
        /// A row is judged only against the classes of its OWN scope, so the
        /// scheduled scopes are independent of each other. Each of the three
        /// registries — `intLocalEncodedStatements`, its delta, and
        /// `intEncodedStatements` — is walked once to group the positions of
        /// the rows at a scheduled scope by that scope's ordinal in
        /// @p scopes, ascending within a group; rows at any other scope pass
        /// through untouched. The scopes are then judged in ordinal order:
        /// first the scope's local rows, then its delta rows, then its
        /// registry rows, each in registry order. A row is kept while unused,
        /// or when `filterIterations` keeps it for every class of its scope
        /// (classes probed in class order until the first drop). This is the
        /// exact `filterIterations` call sequence — and so the token memo's
        /// first-touch order — of one full-registry sweep per scope in
        /// ordinal order, and the kept rows and their order are the same. In a
        /// join batch, outside compressor mode, a used
        /// row other than an equality, a negated equality or an anchor is
        /// judged by the door's rule instead: it is dropped when it is not its
        /// canonical form at its scope (an argument's representative there,
        /// `Canonicalizer::representativeAt`, is another name); the class
        /// application of the same step registered the canonical form, so the
        /// join reads canonical rows only (D-863). A
        /// dropped delta row ships its origin history to mailOut before it
        /// goes (D-286), scope by scope and class-major within a scope, the
        /// mailbox mint order of the per-scope sweeps; a dropped positive
        /// equality at `main` ships as a statement too
        /// (`shipDroppedMerge`, D-544). After the judging the three lists compact
        /// their surviving shared references in place via `eraseSortedPositions`
        /// when rows dropped without copying or re-interning records. When no
        /// local row dropped and `LbMemory::localEncodedSetStale` is false (all
        /// external `intLocalEncodedStatements` erasers flag it), the local
        /// packed-key set stays untouched; when clean locals dropped, it erases
        /// only the dropped keys via `eraseIf` instead of re-minting all
        /// survivors; otherwise it rebuilds cleanly from the survivors. The
        /// per-class waterlines are repaired once with the pre-erase positions of
        /// every dropped registry row. That single repair equals the per-scope
        /// repairs: a waterline moves down by the number of erased positions
        /// below it, and a position taken relative to an intermediate
        /// compaction is offset by exactly the count already erased below it.
        ///
        /// @param mb     Owning LB — registries, classes, NameMap, caches.
        /// @param scopes The distinct scopes to sweep. The ids `1..count()`
        ///               are the sweep order and `lookup` maps a row's scope
        ///               to its ordinal. A scope with no class bucket is a
        ///               defined no-op; a scope excluded from Phase 3 must
        ///               not be scheduled.
        /// @return Nothing.
        /// @invariant `intKnownStatements` and `intStatementLevelsMap` are
        ///            never touched (I-58 / D-93); kept rows keep their order;
        ///            unused rows keep their stored identity without class
        ///            token walks; used rows retain class first-touch order;
        ///            in a join batch, outside compressor mode, every
        ///            kept used row other than an equality, a negated equality
        ///            or an anchor is its canonical form at its scope.
        /// @see filterIterations, repairEqClassWaterlines, copyOriginRowsToMailOut,
        ///      shipDroppedMerge, standardProcessing (the Step-4b caller).
inline void
            EqualityPropagation::cleanUpExpressions(Memory& mb,
                const ColdHashSet<PodKeyStore<NameId>>& scopes) {
            // The former `newStatements`-pair filter (a cross-subsystem sink whose
            // only caller passed an empty throwaway and discarded the return, per
            // D-93 / I-58) is retired with the L5 newStatements id-form flip — this
            // routine's live work is the intEncodedStatements / level-registry
            // canonicalization below.
            const int32_t scopeCount = scopes.count();

            // Per-call page-tier scratch — the class views, the row groups and
            // the filtered-row rebuilds.
            ScratchArena& cueArena = workerGenScratch();
            ScratchScope cueFrame(cueArena);
            DirtyState cueDirty = DirtyState::Clean;

            // Classes read via EquivalenceClassView over the cold blob run — no
            // heap std::vector<EquivalenceClass> decode. The views of every
            // scheduled scope are peeked up front (zero-copy, or a page straddle
            // assembled once onto cueArena's byte-bump tier) and stay valid for
            // the whole call: cleanUpExpressions never mutates
            // equivalenceClassesMap, and filterIterations pops the slot arena
            // only back to its own mark, taken above them. filterIterations is
            // templated on the class type (equi-7b), so it takes a view
            // unchanged. Ordinal k's classes are
            // classViews[classFirst[k] .. classFirst[k] + classCountOf[k]);
            // ordinal 0 stands for a row that passes through.
            PagedVector<EquivalenceClassView> classViews(&cueArena, &cueDirty);
            PagedVector<int32_t> classFirst(&cueArena, &cueDirty);
            PagedVector<int32_t> classCountOf(&cueArena, &cueDirty);
            classFirst.push_back(0);
            classCountOf.push_back(0);
            bool anyClasses = false;
            {
                RT_SCOPE_HERE("CUE_CLASS_VIEWS");
                for (int32_t k = 1; k <= scopeCount; ++k) {
                    const NameId scope = scopes.keyAt(k);
                    assert(!mb.phase3IgnoresScope(scope)
                        && "cleanUpExpressions: a scope excluded from Phase 3 "
                           "was scheduled");
                    const int32_t bucketId =
                        mb.canonicalEquivalenceClassesMap.lookup(scope);
                    const int32_t classCount = (bucketId == 0)
                        ? 0
                        : static_cast<int32_t>(
                              mb.canonicalEquivalenceClassesMap.runLen(bucketId));
                    classFirst.push_back(classViews.size());
                    classCountOf.push_back(classCount);
                    for (int32_t ci = 0; ci < classCount; ++ci) {
                        int32_t clsLen = 0;
                        const char* clsPtr =
                            mb.canonicalEquivalenceClassesMap.inner().peekBlobContiguous(
                                bucketId, ci, clsLen, cueArena);
                        classViews.push_back(EquivalenceClassView{ clsPtr, clsLen });
                    }
                    if (classCount > 0) anyClasses = true;
                }
                RT_NOTE_ITERATIONS_HERE(static_cast<int>(classViews.size()));
            }
            if (!anyClasses) return;

            // Row groups of one registry: `ordinal[i]` is the ordinal of row
            // i's scope when that scope is scheduled and holds classes, else 0
            // (the row passes through); it becomes -1 once the row is dropped.
            // Ordinal k's rows are rows[start[k] .. start[k + 1]), ascending.
            const bool useSpecialOnly = parameters.inference_engine == InferenceEngine::hash
                || parameters.compressor_mode;

            assert(!mb.theoremStoreBlock
                && "cleanUpExpressions: a theorem store block keeps no premise cores of its own");
            // Snapshot premise-core eligibility once and precompute, per active
            // scheduled scope, flat scratch maps for non-canonical arguments and
            // forbidden special tokens. Each row is checked in O(1) per argument
            // (or skipped when the scope has no relevant forbidden tokens) instead
            // of probing cold hash tables per row/argument across 40M+ checks.
            CueCoreSet usedCoreSet;
            usedCoreSet.build(cueArena, mb.lbMemory.usedAsPremiseCorePairs);

            struct ScopeDropTable {
                CueIdMap nonCanon;
                CueIdMap forbidSpecial;
            };
            ScopeDropTable* scopeTables = reinterpret_cast<ScopeDropTable*>(cueArena.resolve(
                cueArena.alloc((scopeCount + 1) * static_cast<int32_t>(sizeof(ScopeDropTable)),
                    static_cast<int32_t>(alignof(ScopeDropTable)))));
            for (int32_t k = 0; k <= scopeCount; ++k) scopeTables[k] = ScopeDropTable{};

            struct MemberClassPair {
                NameId member;
                int32_t ci;
            };
            CueIdMap scopeToActiveOrdinal;
            scopeToActiveOrdinal.init(cueArena, scopeCount);
            {
                RT_SCOPE_HERE("CUE_GROUP_ROWS");
                for (int32_t k = 1; k <= scopeCount; ++k) {
                    const int32_t classCount = classCountOf[k];
                    if (classCount == 0) continue;
                    const NameId scope = scopes.keyAt(k);
                    const int32_t firstClass = classFirst[k];
                    int32_t totalMembers = 0;
                    for (int32_t ci = 0; ci < classCount; ++ci)
                        totalMembers += classViews[firstClass + ci].memberCount();
                    if (totalMembers == 0) continue;

                    const ArenaOffset tmpMark = cueArena.cursor();
                    MemberClassPair* nonCanonTmp = reinterpret_cast<MemberClassPair*>(cueArena.resolve(
                        cueArena.alloc(totalMembers * static_cast<int32_t>(sizeof(MemberClassPair)),
                            static_cast<int32_t>(alignof(MemberClassPair)))));
                    MemberClassPair* forbidTmp = reinterpret_cast<MemberClassPair*>(cueArena.resolve(
                        cueArena.alloc(totalMembers * static_cast<int32_t>(sizeof(MemberClassPair)),
                            static_cast<int32_t>(alignof(MemberClassPair)))));
                    int32_t nonCanonN = 0;
                    int32_t forbidN = 0;

                    for (int32_t ci = 0; ci < classCount; ++ci) {
                        const EquivalenceClassView& cls = classViews[firstClass + ci];
                        const int32_t mCount = cls.memberCount();
                        for (int32_t mi = 0; mi < mCount; ++mi) {
                            const NameId member = cls.memberId(mi);
                            if (!useSpecialOnly) {
                                const NameId rep = canonicalizer.representativeAt(mb, member, scope, cueArena);
                                if (rep != 0 && rep != member)
                                    nonCanonTmp[nonCanonN++] = MemberClassPair{ member, ci };
                            }
                            const int64_t* recorded =
                                mb.lbMemory.canonicalMemberRepresentatives.find(
                                    packStatementKey(member, scope));
                            if (recorded != nullptr) {
                                const NameId special = canonicalRecordSpecial(*recorded);
                                if (special != 0 && member != special
                                    && mb.eqClassNameCaches.kindOf(member, mb.nameMap) != NameKind::Normal) {
                                    forbidTmp[forbidN++] = MemberClassPair{ member, ci };
                                }
                            }
                        }
                    }

                    if (nonCanonN > 0 || forbidN > 0) {
                        CueIdMap nonCanonMap;
                        CueIdMap forbidMap;
                        nonCanonMap.init(cueArena, nonCanonN);
                        for (int32_t j = 0; j < nonCanonN; ++j)
                            nonCanonMap.insertMin(nonCanonTmp[j].member, nonCanonTmp[j].ci);
                        forbidMap.init(cueArena, forbidN);
                        for (int32_t j = 0; j < forbidN; ++j)
                            forbidMap.insertMin(forbidTmp[j].member, forbidTmp[j].ci);
                        scopeTables[k].nonCanon = nonCanonMap;
                        scopeTables[k].forbidSpecial = forbidMap;
                        scopeToActiveOrdinal.insertMin(scope, k);
                    } else {
                        cueArena.popTo(tmpMark);
                    }
                }
            }

            const int originCap = parameters.compressor_mode
                ? parameters.compressor_max_origins_per_expr
                : parameters.max_origin_per_expr;
            const NameId equalityName = mb.nameMap.lookup(StrSpan("=", 1));

            // Special-token drop rule (exact substring fallback reproducing `filterIterations`).
            const auto droppingClassFastScan = [&](int32_t k, const NameId originalId,
                                                   const bool needIndex) -> int32_t {
                const CueIdMap& forbidMap = scopeTables[k].forbidSpecial;
                if (forbidMap.count_ == 0) return -1;
                const ArenaOffset mark = cueArena.cursor();
                const SpecialTokenScanView scan = mb.eqClassNameCaches.tokensViewOf(
                    originalId, mb.nameMap, cueArena);
                int32_t best = -1;
                const auto judge = [&](SpecialTokenScanView::TokenCursor cursor,
                                       const bool intRun) -> bool {
                    StrSpan token;
                    while (cursor.next(token)) {
                        const NameId tokenId = mb.nameMap.lookup(token);
                        if (tokenId == 0) continue;
                        const int32_t ci = forbidMap.find(tokenId);
                        if (ci < 0) continue;
                        const NameKind tier = intRun ? classifyName(token) : NameKind::ItLev;
                        assert(mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap) == tier
                            || (tier == NameKind::IntLev
                                && mb.eqClassNameCaches.kindOf(tokenId, mb.nameMap) == NameKind::Forced));
                        (void)tier;
                        if (!needIndex) { best = 0; return true; }
                        if (best < 0 || ci < best) best = ci;
                    }
                    return false;
                };
                if (!judge(scan.intTokens(), true)) judge(scan.itTokens(), false);
                cueArena.popTo(mark);
                return best;
            };

            // Flat-argument fast path for equality and anchor rows, falling back
            // to `droppingClassFastScan` only when a normal token carries `_lev_`.
            const auto droppingClassFastExpr = [&](int32_t k, const IntEncodedExpr& ie,
                                                   const bool needIndex) -> int32_t {
                const CueIdMap& forbidMap = scopeTables[k].forbidSpecial;
                if (forbidMap.count_ == 0) return -1;
                if (ie.isAnchor != 0) {
                    assert(ie.nameId > 0 && "cleanUpExpressions: anchor row missing nameId");
                    const StrSpan nameSpan = mb.nameMap.decodeView(ie.nameId);
                    if (nameSpan.len >= 12 && hasLevSubstring(nameSpan))
                        return droppingClassFastScan(k, ie.originalId, needIndex);
                }
                int32_t best = -1;
                for (int32_t a = 0; a < ie.arity; ++a) {
                    const NameId argId = ie.argFullId[a];
                    if (argId == 0)
                        return droppingClassFastScan(k, ie.originalId, needIndex);
                    const int32_t ci = forbidMap.find(argId);
                    if (ci >= 0) {
                        if (!needIndex) return 0;
                        if (best < 0 || ci < best) best = ci;
                        continue;
                    }
                    const StrSpan argSpan = mb.nameMap.decodeView(argId);
                    if (argSpan.len >= 12
                        && hasLevSubstring(argSpan)
                        && classifyName(argSpan) == NameKind::Normal) {
                        return droppingClassFastScan(k, ie.originalId, needIndex);
                    }
                }
                return best;
            };

            // Door-canonical drop rule (`Canonicalizer::representativeAt`).
            const auto nonCanonicalClassFast = [&](int32_t k, const IntEncodedExpr& ie,
                                                   const bool needIndex) -> int32_t {
                const CueIdMap& nonCanonMap = scopeTables[k].nonCanon;
                if (nonCanonMap.count_ == 0) return -1;
                int32_t best = -1;
                for (int32_t a = 0; a < ie.arity; ++a) {
                    const int32_t ci = nonCanonMap.find(ie.argFullId[a]);
                    if (ci < 0) continue;
                    if (!needIndex) return 0;
                    if (best < 0 || ci < best) best = ci;
                }
                return best;
            };

            // Combined drop predicate preserving exact `usedAsPremise` and
            // anchor/equality/compressor precedence.
            const auto dropClassForScope = [&](int32_t k, const IntEncodedExpr& ie,
                                               const bool needIndex) -> int32_t {
                const bool equality = equalityName != 0 && ie.nameId == equalityName;
                if (equality || ie.isAnchor != 0)
                    return droppingClassFastExpr(k, ie, needIndex);
                if (!usedCoreSet.contains(packInt32Pair(ie.nameId, ie.negation)))
                    return -1;
                if (useSpecialOnly)
                    return droppingClassFastScan(k, ie.originalId, needIndex);
                return nonCanonicalClassFast(k, ie, needIndex);
            };

            // Scope-to-active-ordinal resolver caching the previous row's scope.
            const auto resolveScopeOrdinal = [](const CueIdMap& map, NameId scope,
                                                NameId& lastScope, int32_t& lastOrdinal) -> int32_t {
                if (scope != lastScope) {
                    lastScope = scope;
                    lastOrdinal = map.find(scope);
                }
                return lastOrdinal;
            };

            // Per-slot verdict memo shared across local, delta, and main statement
            // lists (`-1` unevaluated, `0` keep, `1` drop). Each shared slot's
            // `IntEncodedExpr` includes `validityId`, so a shared slot always maps
            // to the exact same row text, predicate, arguments, and scope.
            assert(mb.intLocalEncodedStatements.store() == &mb.lbMemory.sharedExpressions
                && mb.intLocalEncodedStatementsDelta.store() == &mb.lbMemory.sharedExpressions
                && mb.intEncodedStatements.store() == &mb.lbMemory.sharedExpressions
                && "cleanUpExpressions: statement lists must share lbMemory.sharedExpressions");
            const int32_t slotN = mb.lbMemory.sharedExpressions.slotCount();
            int8_t* slotStatus = nullptr;
            if (slotN > 0) {
                slotStatus = reinterpret_cast<int8_t*>(cueArena.resolve(cueArena.alloc(
                    slotN * static_cast<int32_t>(sizeof(int8_t)),
                    static_cast<int32_t>(alignof(int8_t)))));
                std::memset(slotStatus, -1, static_cast<std::size_t>(slotN));
            }

            // ---- Pass 1: local statement registry ----
            PagedVector<int32_t> droppedLocalPos(&cueArena, &cueDirty);
            {
                RT_SCOPE_HERE("CUE_LOCAL_FILTER");
                collectDroppedRowPositionsBySlotStatus(
                    mb, mb.intLocalEncodedStatements, slotStatus,
                    [&](NameId scope, NameId& lastScope, int32_t& lastK) {
                        return resolveScopeOrdinal(scopeToActiveOrdinal, scope, lastScope, lastK);
                    },
                    [&](int32_t k, const IntEncodedExpr& ie) {
                        return dropClassForScope(k, ie, false) >= 0;
                    },
                    droppedLocalPos);
            }

            // ---- Pass 2: local delta registry + class-major origin/merge shipping ----
            struct DroppedDeltaRow {
                int32_t scopeOrdinal;
                int32_t classIdx;
                int32_t rowIdx;
            };
            PagedVector<DroppedDeltaRow> droppedDelta(&cueArena, &cueDirty);
            {
                const int32_t deltaN = mb.intLocalEncodedStatementsDelta.size();
                RT_SCOPE_HERE("CUE_LOCAL_DELTA_FILTER");
                RT_NOTE_ITERATIONS_HERE(deltaN);
                NameId lastScope = 0;
                int32_t lastK = -1;
                for (int32_t i = 0; i < deltaN; ++i) {
                    const int32_t sid = mb.intLocalEncodedStatementsDelta.idAt(i);
                    const int8_t st = slotStatus[sid];
                    if (st == 0) continue;
                    const IntEncodedExpr& ie = mb.lbMemory.sharedExpressions.at(sid);
                    const int32_t k = resolveScopeOrdinal(
                        scopeToActiveOrdinal, ie.validityId, lastScope, lastK);
                    if (k <= 0) {
                        assert(st < 0
                            && "cleanUpExpressions: dropped slot expected active scope");
                        slotStatus[sid] = 0;
                        continue;
                    }
                    const int32_t dc = dropClassForScope(k, ie, true);
                    assert((st != 1 || dc >= 0)
                        && "cleanUpExpressions: slot memo disagreed on drop verdict");
                    if (st < 0) slotStatus[sid] = (dc >= 0) ? 1 : 0;
                    if (dc >= 0) droppedDelta.push_back(DroppedDeltaRow{ k, dc, i });
                }
                // Ship dropped delta rows in exact scope-ordinal, class-major, row-index
                // order on a scratch copy so `droppedDelta` keeps ascending `rowIdx`
                // for `eraseSortedPositions` (D-286 / I-26 / D-544).
                if (!droppedDelta.empty()) {
                    const int32_t dropN = droppedDelta.size();
                    const ArenaOffset shipMark = cueArena.cursor();
                    DroppedDeltaRow* shipOrder = reinterpret_cast<DroppedDeltaRow*>(cueArena.resolve(
                        cueArena.alloc(dropN * static_cast<int32_t>(sizeof(DroppedDeltaRow)),
                            static_cast<int32_t>(alignof(DroppedDeltaRow)))));
                    for (int32_t d = 0; d < dropN; ++d) shipOrder[d] = droppedDelta[d];
                    std::sort(shipOrder, shipOrder + dropN,
                        [](const DroppedDeltaRow& a, const DroppedDeltaRow& b) {
                            if (a.scopeOrdinal != b.scopeOrdinal) return a.scopeOrdinal < b.scopeOrdinal;
                            if (a.classIdx != b.classIdx) return a.classIdx < b.classIdx;
                            return a.rowIdx < b.rowIdx;
                        });
                    for (int32_t d = 0; d < dropN; ++d) {
                        const IntEncodedExpr& dropped =
                            mb.intLocalEncodedStatementsDelta[shipOrder[d].rowIdx];
                        proofHistory.copyOriginRowsToMailOut(mb,
                            mb.nameMap.decodeView(dropped.originalId),
                            mb.nameMap.decodeView(dropped.validityId),
                            originCap);
                        shipDroppedMerge(mb, dropped);
                    }
                    cueArena.popTo(shipMark);
                }
            }

            // ---- Pass 3: statement registry ----
            PagedVector<int32_t> droppedPos(&cueArena, &cueDirty);
            {
                RT_SCOPE_HERE("CUE_STMTS_FILTER");
                collectDroppedRowPositionsBySlotStatus(
                    mb, mb.intEncodedStatements, slotStatus,
                    [&](NameId scope, NameId& lastScope, int32_t& lastK) {
                        return resolveScopeOrdinal(scopeToActiveOrdinal, scope, lastScope, lastK);
                    },
                    [&](int32_t k, const IntEncodedExpr& ie) {
                        return dropClassForScope(k, ie, false) >= 0;
                    },
                    droppedPos);
            }

            // Dropped locals leave the runtime registries only. Their
            // intStatementLevelsMap rows are RETAINED, exactly like
            // intKnownStatements ([I-58] / [D-93]): the registered bit is
            // immortal and every registration path skips row re-creation
            // while it is set, so an erased row would make the statement
            // re-emittable but never re-registrable — the negated-equality
            // expansion's emit gate reads this row as its permanent
            // already-emitted memory and would regenerate sibling
            // variants without bound.

            // Compact survivor references without copying or re-interning
            // records, then rebuild the parallel set from their packed keys.
            // The set rebuild is unconditional even when
            // nothing was dropped: the single-row erasers of the local list
            // (resetParkedOrStatementRegistries) leave the set untouched, and
            // this rebuild is what purges their stale keys.
            {
                RT_SCOPE_HERE("CUE_LOCAL_REBUILD");
                const auto eraseDroppedLocalLists = [&]() {
                    if (!droppedLocalPos.empty()) {
                        mb.intLocalEncodedStatements.eraseSortedPositions(
                            droppedLocalPos.size(),
                            [&](int32_t idx) { return droppedLocalPos[idx]; });
                    }
                    if (!droppedDelta.empty()) {
                        mb.intLocalEncodedStatementsDelta.eraseSortedPositions(
                            droppedDelta.size(),
                            [&](int32_t idx) { return droppedDelta[idx].rowIdx; });
                    }
                };
                const int32_t preEraseLocalSize = mb.intLocalEncodedStatements.size();
                const bool canIncrementalEraseSet = !droppedLocalPos.empty()
                    && !mb.lbMemory.localEncodedSetStale
                    && (mb.intLocalEncodedStatementsSet.count() == preEraseLocalSize);
                if (canIncrementalEraseSet) {
                    if (droppedLocalPos.size() == 1) {
                        const IntEncodedExpr& dropped =
                            mb.intLocalEncodedStatements[droppedLocalPos[0]];
                        const int64_t singleKey =
                            packStatementKey(dropped.originalId, dropped.validityId);
                        eraseDroppedLocalLists();
                        mb.intLocalEncodedStatementsSet.eraseIf(
                            [singleKey](int64_t key) { return key == singleKey; });
                    } else {
                        CueCoreSet droppedKeys;
                        droppedKeys.init(cueArena, droppedLocalPos.size());
                        for (int32_t d = 0; d < droppedLocalPos.size(); ++d) {
                            const IntEncodedExpr& dropped =
                                mb.intLocalEncodedStatements[droppedLocalPos[d]];
                            droppedKeys.insert(
                                packStatementKey(dropped.originalId, dropped.validityId));
                        }
                        eraseDroppedLocalLists();
                        mb.intLocalEncodedStatementsSet.eraseIf(
                            [&droppedKeys](int64_t key) { return droppedKeys.contains(key); });
                    }
                    assert(mb.intLocalEncodedStatementsSet.count() == mb.intLocalEncodedStatements.size()
                        && "cleanUpExpressions: incremental local set erase desynced");
                } else {
                    eraseDroppedLocalLists();
                    const bool needSetRebuild = !droppedLocalPos.empty()
                        || mb.lbMemory.localEncodedSetStale
                        || (mb.intLocalEncodedStatementsSet.count() != mb.intLocalEncodedStatements.size());
                    if (needSetRebuild) {
                        mb.intLocalEncodedStatementsSet.resetToFresh();
                        for (int32_t j = 0; j < mb.intLocalEncodedStatements.size(); ++j) {
                            const IntEncodedExpr& kept = mb.intLocalEncodedStatements[j];
                            mb.intLocalEncodedStatementsSet.mint(packStatementKey(
                                kept.originalId, kept.validityId));
                        }
                        mb.lbMemory.localEncodedSetStale = false;
                    }
                }
            }

            // Dropped rows leave intEncodedStatements only. Neither
            // intKnownStatements nor intStatementLevelsMap is touched
            // ([I-58] / [D-93]). The registry record means "already
            // added, do not re-enter the kernel"; the levels row is the
            // emit-side twin of that memory — the negated-equality
            // expansion's emit gate and addEquality's registered-bit
            // skip both assume a registered statement still owns its
            // row. Erasing it leaves a registered-but-rowless statement:
            // re-emittable, never re-registrable — the class expansion
            // then regenerates sibling variants without bound on the
            // emit path, and an equality re-arrival trips the post-loop
            // intStatementLevelsMap assert.
            if (!droppedPos.empty()) {
                {
                    RT_SCOPE_HERE("CUE_STMTS_REBUILD");
                    mb.intEncodedStatements.eraseSortedPositions(droppedPos.size(),
                        [&](int32_t idx) { return droppedPos[idx]; });
                }
                // Every dropped row shifts the rows above it down by one, and
                // the persistent per-class waterlines
                // (eqClassSttmntIndexMapMap) point into the compacted list —
                // without the repair a waterline points past the rows that
                // slid under it and the class application silently skips
                // them (the same repair removeExpressionFromMemoryBlock runs
                // for its single-row erase). One repair with the pre-erase
                // positions of every scope's dropped rows equals the former
                // per-scope repairs (see @details).
                RT_SCOPE_HERE("CUE_WATERLINE_REPAIR");
                gl::StatementRegistryOperations::repairEqClassWaterlines(mb, droppedPos,
                                        static_cast<int32_t>(droppedPos.size()));
            }
        }

/// @brief Choose the row whose spellings stand for a registry row's: the
        ///        row itself, or the registered canonical row of a row that is
        ///        not canonical at its scope.
        ///
        /// @details
        /// A row and its canonical form at the row's scope have the same
        /// spellings under the scope's classes, so the class application
        /// builds them once, from the canonical row
        /// (D-837). The canonical form is looked
        /// up at the row's scope and then at its strict ancestors; when it is
        /// registered at none of them the row stays its own seed and the
        /// application registers the canonical form as one of its products.
        /// In compressor mode every row is its own seed: the compressor
        /// reads the history of every spelling. Reads only; the canonical
        /// text lives on the string scratch for the call.
        ///
        /// @param mb        The LB (classes, registry, NameMap read).
        /// @param row       The registry row.
        /// @param seedVid   Out: the seed's scope id.
        /// @param seedId    Out: the seed's text id.
        /// @param readCache Optional per-apply round cache (`ReadSpellingsRoundCache`)
        ///                  supplying cached `=` and `main`-bucket lookups.
        /// @return Nothing.
        /// @invariant `(seedId, seedVid)` has a levels row.
        /// @see stageReadSpellings.
inline void EqualityPropagation::chooseSpellingSeed(Memory& mb, const IntEncodedExpr& row,
                                NameId& seedVid, NameId& seedId,
                                ReadSpellingsRoundCache* readCache) {
            seedVid = row.validityId;
            seedId = row.originalId;
            if (parameters.compressor_mode || row.isAnchor != 0 || row.arity <= 0) return;
            NameId eqNameId = 0;
            if (readCache != nullptr && readCache->cachedEqNameId > 0) {
                eqNameId = readCache->cachedEqNameId;
            } else {
                eqNameId = mb.nameMap.lookup(StrSpan("=", 1));
                if (readCache != nullptr && eqNameId > 0) readCache->cachedEqNameId = eqNameId;
            }
            if (eqNameId != 0 && row.nameId == eqNameId) return;
            int32_t bucket = 0;
            if (row.validityId == NameMap::MAIN_ID && readCache != nullptr
                && readCache->cachedMainBucket >= 0) {
                bucket = readCache->cachedMainBucket;
            } else {
                bucket = mb.canonicalEquivalenceClassesMap.lookup(row.validityId);
                if (row.validityId == NameMap::MAIN_ID && readCache != nullptr)
                    readCache->cachedMainBucket = bucket;
            }
            if (bucket == 0 || mb.canonicalEquivalenceClassesMap.runLen(bucket) == 0) return;
            const StrSpan origView = mb.nameMap.decodeView(row.originalId);
            if (origView.len < 4 || origView[origView.len - 1] != ')'
                || origView[origView.len - 2] != ']') return;

            NameId canonArgs[ExecutionParameters::MAX_ARITY];
            bool changed = false;
            ScratchArena* genArena = nullptr;
            const bool checkWeak = mb.intWeakVariables.count() > 0;
            for (int32_t j = 0; j < row.arity; ++j) {
                const NameId argId = row.argId[j];
                assert(argId != 0 && "chooseSpellingSeed: row argument id must be non-zero");
                const int64_t* recorded = mb.lbMemory.canonicalMemberRepresentatives.find(
                    packStatementKey(argId, row.validityId));
                NameId rep = (recorded != nullptr) ? canonicalRecordNormal(*recorded) : 0;
                if (rep != 0 && checkWeak && mb.intWeakVariables.contains(packStatementKey(rep, row.validityId))) {
                    if (genArena == nullptr) genArena = &workerGenScratch();
                    ScratchScope gScope(*genArena);
                    rep = canonicalizer.representativeAt(mb, argId, row.validityId, *genArena);
                }
                if (rep != 0 && rep != argId) {
                    canonArgs[j] = rep;
                    changed = true;
                } else {
                    canonArgs[j] = argId;
                }
            }
            if (!changed) return;

            ScratchArena& arena = workerStringScratch();
            ScratchScope frame(arena);
            const StrSpan baseName = mb.nameMap.decodeView(row.nameId);
            const StrSpan wrapLeft = (row.negation != 0) ? StrSpan("!(", 2) : StrSpan("(", 1);
            const StrSpan canonSpan = formatAtomWithArgsScratch(
                arena, mb.nameMap, wrapLeft, baseName, canonArgs, row.arity);
            const NameId canonId = mb.nameMap.lookup(canonSpan);
            if (canonId == 0) return;
            if (mb.intStatementLevelsMap.lookup(
                    packStatementKey(canonId, row.validityId)) != 0) {
                seedId = canonId;
                return;
            }
            const int32_t ancN = mb.nameMap.ancLen(row.validityId);
            for (int32_t k = 0; k < ancN - 1; ++k) {
                const NameId anc = mb.nameMap.ancAt(row.validityId, k);
                if (mb.intStatementLevelsMap.lookup(packStatementKey(canonId, anc)) != 0) {
                    seedId = canonId;
                    seedVid = anc;
                    return;
                }
            }
        }

/// @brief Resolve, validate, and stage the spelling seed for one registry row.
/// @details Runs `chooseSpellingSeed`, skips refuted OR branches (and equalities when
/// @p skipEqOrNegEq is true), marks already-seeded rows visited, copies the level run
/// and interned argument ids, stages the `Seed` record, and parses wrapper/operator spans.
/// @param mb            Owning block (read-only on `NameMap`).
/// @param row           Registry row being expanded.
/// @param staged        Product table receiving the `Seed` record.
/// @param skipEqOrNegEq True in `joinMode` inside `stageReadSpellings` to skip equalities before `hasSeed`.
/// @param readCache     Optional per-apply round cache forwarded to `chooseSpellingSeed`.
/// @param out           Populated seed record metadata when returning true.
/// @return True when the caller should proceed to enumerate scopes; false when skipped.
/// @invariant Zero `NameMap` mints; asserts anchor exclusion and interned arguments (Rule 19).
GL_FORCEINLINE bool EqualityPropagation::prepareSpellingSeedRecord(Memory& mb,
                                                                   const IntEncodedExpr& row,
                                                                   StagedEquiProducts& staged,
                                                                   bool skipEqOrNegEq,
                                                                   ReadSpellingsRoundCache* readCache,
                                                                   PreparedSpellingSeed& out) {
            out.seedVid = 0;
            out.seedId = 0;
            this->chooseSpellingSeed(mb, row, out.seedVid, out.seedId, readCache);
            // A row at or below a refuted OR case is content of a subtree the
            // burst wipes (I-181); the probe stages the case for retirement.
            if (out.seedVid != NameMap::MAIN_ID
                && caseProcessor.refutedOrBranchAtOrAbove(out.seedVid, mb) != 0) {
                return false;
            }
            out.seedText = mb.nameMap.decodeView(out.seedId);
            if (skipEqOrNegEq
                && (canonicalizer.isEquality(out.seedText)
                    || canonicalizer.isNegatedEquality(out.seedText))) {
                return false;
            }
            if (staged.hasSeed(out.seedVid, out.seedText)) {
                if (out.seedId == row.originalId) {
                    const bool first = staged.markRowVisited(out.seedVid, out.seedText);
                    assert(first
                        && "prepareSpellingSeedRecord: a registry row's (scope, text) is seeded twice");
                    (void)first;
                }
                return false;
            }
            const int32_t seedLvId = mb.intStatementLevelsMap.lookup(
                packStatementKey(out.seedId, out.seedVid));
            assert(seedLvId != 0 && mb.intStatementLevelsMap.runLen(seedLvId) > 0
                && "statement registry / intStatementLevelsMap invariant violated");
            out.seedLvN = coldIntRunAt(mb.intStatementLevelsMap, seedLvId, out.seedLv, 256);
            if (out.seedId == row.originalId) {
                out.argN = row.arity;
                for (int32_t i = 0; i < out.argN; ++i) {
                    out.seedArgs[i] = row.argId[i];
                    assert(out.seedArgs[i] != 0
                        && "prepareSpellingSeedRecord: a seed argument is not interned");
                }
            } else {
                StrSpan seedArgSpans[ExecutionParameters::MAX_ARITY];
                out.argN = getArgsSpans(out.seedText, seedArgSpans,
                    ExecutionParameters::MAX_ARITY);
                assert(out.argN == row.arity
                    && "prepareSpellingSeedRecord: the seed's arity differs from the row's");
                for (int32_t i = 0; i < out.argN; ++i) {
                    out.seedArgs[i] = mb.nameMap.lookup(seedArgSpans[i]);
                    assert(out.seedArgs[i] != 0
                        && "prepareSpellingSeedRecord: a seed argument is not interned");
                }
            }
            out.seedRec = staged.stage(out.seedVid, out.seedText,
                StagedEquiProducts::Seed, -1, -1, out.seedLv, out.seedLvN,
                nullptr, nullptr, 0, out.seedArgs, out.argN);
            if (out.seedId == row.originalId) staged.markRowVisited(out.seedVid, out.seedText);
            parseAtomWrapAndBase(out.seedText, out.baseExpr, out.wrapLeft);
            assert(!(out.baseExpr.len >= 6 && std::memcmp(out.baseExpr.ptr, "Anchor", 6) == 0)
                && "prepareSpellingSeedRecord: an anchor row reached the class application");
            return true;
        }

/// @brief Collect strict-descendant candidate indices into @p classScopes for @p seedArgs.
/// @details Uses @p touchedScopes to gather only scopes touched by distinct seed arguments,
/// sorting and deduplicating when multiple arguments contribute; otherwise configures linear scan.
/// @param mb            Owning block holding the scope ancestry tree.
/// @param seedVid       Seed validity scope id.
/// @param seedArgs      Interned seed argument ids.
/// @param argN          Argument count (`0 .. ExecutionParameters::MAX_ARITY`).
/// @param classScopes   Refutation-filtered class scopes, shallower first.
/// @param touchedScopes Optional member-to-scope inverted index.
/// @param genArena      Generation-tier scratch arena for overflow sorting.
/// @param out           Candidate list populated for iteration.
/// @return Nothing.
/// @invariant Zero heap allocation; zero `NameMap` mints.
GL_FORCEINLINE void EqualityPropagation::collectDescendantScopeCandidates(
    const Memory& mb, NameId seedVid, const NameId* seedArgs, int32_t argN,
    const PagedVector<NameId>& classScopes, const MemberTouchedScopeIndex* touchedScopes,
    ScratchArena& genArena, DescendantScopeCandidates& out) {
            out.count = 0;
            out.useOverflow = false;
            if (out.overflow.size() > 0) out.overflow.clear();
            if (touchedScopes == nullptr) {
                out.totalLoopIters = 1 + classScopes.size();
                return;
            }
            if (!touchedScopes->empty()) {
                const auto pushCand = [&](int32_t sIdx) {
                    if (!out.useOverflow) {
                        if (out.count < 64) {
                            out.stack[out.count++] = sIdx;
                            return;
                        }
                        for (int32_t k = 0; k < out.count; ++k) out.overflow.push_back(out.stack[k]);
                        out.useOverflow = true;
                    }
                    out.overflow.push_back(sIdx);
                    ++out.count;
                };
                int32_t contributedArgs = 0;
                for (int32_t j = 0; j < argN; ++j) {
                    const NameId aId = seedArgs[j];
                    bool seenArg = false;
                    for (int32_t k = 0; k < j; ++k) {
                        if (seedArgs[k] == aId) { seenArg = true; break; }
                    }
                    if (seenArg) continue;
                    const int32_t before = out.count;
                    touchedScopes->forEachScope(aId, [&](int32_t sIdx) {
                        if (mb.nameMap.isStrictAncestor(seedVid, classScopes[sIdx])) {
                            pushCand(sIdx);
                        }
                    });
                    if (out.count > before) ++contributedArgs;
                }
                if (contributedArgs > 1 && out.count > 1) {
                    if (!out.useOverflow) {
                        std::sort(out.stack, out.stack + out.count);
                        out.count = static_cast<int32_t>(
                            std::unique(out.stack, out.stack + out.count) - out.stack);
                    } else {
                        int32_t* tmp = reinterpret_cast<int32_t*>(genArena.resolve(genArena.alloc(
                            out.count * static_cast<int32_t>(sizeof(int32_t)),
                            static_cast<int32_t>(alignof(int32_t)))));
                        for (int32_t k = 0; k < out.count; ++k) tmp[k] = out.overflow[k];
                        std::sort(tmp, tmp + out.count);
                        out.count = static_cast<int32_t>(std::unique(tmp, tmp + out.count) - tmp);
                        for (int32_t k = 0; k < out.count; ++k) out.overflow.setAt(k, tmp[k]);
                    }
                }
            }
            out.totalLoopIters = 1 + out.count;
        }

/// @brief Test whether @p text is already known or staged at any strict ancestor of @p scope.
/// @details Checks `StatementKnowledge::ancestorKnown` (when @p prodId != 0) followed by
/// `staged.contains` across strict ancestors of @p scope.
/// @param mb     Owning block.
/// @param staged Round product table holding previously staged records.
/// @param scope  Deposit scope id.
/// @param prodId Interned product id, or `0` if not yet interned.
/// @param text   Candidate statement text.
/// @return True iff present at a strict ancestor in registry or @p staged.
/// @invariant Pure read; zero heap allocation.
GL_FORCEINLINE bool EqualityPropagation::isAncestorKnownOrStaged(Memory& mb,
                                                         const StagedEquiProducts& staged,
                                                         NameId scope, NameId prodId,
                                                         StrSpan text) {
            if (prodId != 0
                && gl::StatementKnowledge::ancestorKnown(mb, prodId, scope,
                                                         /*includeSelf=*/false)) {
                return true;
            }
            const int32_t ancN = mb.nameMap.ancLen(scope);
            for (int32_t k = 0; k < ancN - 1; ++k) {
                if (staged.contains(mb.nameMap.ancAt(scope, k), text)) return true;
            }
            return false;
        }

/// @brief Check iteration cap, secondary-variable cap, and axed-variable exclusion for a product.
/// @details Skips the iteration and pattern-count checks unless @p text contains `"it_"`.
/// Always rejects any product carrying an axed argument id.
/// @param mb    Owning block.
/// @param scope Deposit scope id.
/// @param text  Candidate product text.
/// @param args  Candidate argument ids.
/// @param argN  Argument count.
/// @return True if and only if the product passes every filter.
/// @invariant Pure read; zero heap allocation.
GL_FORCEINLINE bool EqualityPropagation::passesSpellingWitnessFilters(Memory& mb, NameId scope,
                                                              StrSpan text, const NameId* args,
                                                              int32_t argN) {
            if (containsSpan(text, StrSpan("it_", 3))) {
                const int maxIter = admissionPolicy.extractMaxIterationNumber(text);
                if (maxIter != -1 && maxIter > parameters.maxIterationNumberVariable) return false;
                if (admissionPolicy.countPatternOccurrences(text, mb, scope)
                    > parameters.maxNumberSecondaryVariables) {
                    return false;
                }
            }
            for (int32_t j = 0; j < argN; ++j) {
                if (mb.intAxedVariables.contains(args[j])) return false;
            }
            return true;
        }

/// @brief Format, filter, collect pair levels/justifiers, and stage one spelling product.
/// @details Shared tail helper of `stageReadSpellings`.
/// Invokes @p forEachPairLevel(slotIndex, fromId, toId, emitLevel) once per distinct
/// changed `(from, to)` argument pair after all sink filters pass. Stages `Full` for
/// unknown products and `OriginOnly` for already-known products in compressor mode.
/// @tparam ForEachPairLevel Callable enumerating equality pair levels for a changed slot.
/// @param mb               Owning block (zero `NameMap` mints).
/// @param staged           Round product table receiving the `Full` or `OriginOnly` record.
/// @param strArena         String-tier scratch arena for temporary text assembly.
/// @param seed             Prepared seed metadata.
/// @param scope            Target deposit scope id.
/// @param args             Candidate argument ids (`seed.argN` entries).
/// @param forEachPairLevel Level-emitter callback for each distinct changed slot pair.
/// @return Nothing.
/// @invariant Asserts at least one changed slot pair and zero `NameMap` mints (Rule 19).
template <class ForEachPairLevel>
GL_FORCEINLINE void EqualityPropagation::stageFormattedSpellingProduct(Memory& mb,
                                                               StagedEquiProducts& staged,
                                                               ScratchArena& strArena,
                                                               const PreparedSpellingSeed& seed,
                                                               NameId scope, const NameId* args,
                                                               ForEachPairLevel&& forEachPairLevel) {
            ScratchScope textScope(strArena);
            const StrSpan text = formatAtomWithArgsScratch(
                strArena, mb.nameMap, seed.wrapLeft, seed.baseExpr, args, seed.argN);
            if (staged.hasProduct(scope, text)) return;
            const NameId prodId = mb.nameMap.lookup(text);
            const bool known = prodId != 0 && mb.intStatementLevelsMap.lookup(
                    packStatementKey(prodId, scope)) != 0;
            if (known && !parameters.compressor_mode) {
                return;
            }
            if (!parameters.compressor_mode && !known && isAncestorKnownOrStaged(mb, staged, scope, prodId, text)) {
                if (prodId != 0) caseProcessor.stageOrReleaseForRefusedDeposit(mb, prodId, scope);
                return;
            }
            if (!passesSpellingWitnessFilters(mb, scope, text, args, seed.argN)) return;

            int levelBuf[kEqRewriteLevelCap];
            int levelRaw = 0;
            NameId from[ExecutionParameters::MAX_ARITY];
            NameId to[ExecutionParameters::MAX_ARITY];
            int32_t pairN = 0;
            for (int32_t j = 0; j < seed.argN; ++j) {
                if (args[j] == seed.seedArgs[j]) continue;
                bool repeated = false;
                for (int32_t k = 0; k < pairN && !repeated; ++k) {
                    repeated = from[k] == seed.seedArgs[j] && to[k] == args[j];
                }
                if (repeated) continue;
                forEachPairLevel(j, seed.seedArgs[j], args[j], [&](int lv) {
                    assert(levelRaw < kEqRewriteLevelCap);
                    levelBuf[levelRaw++] = lv;
                });
                from[pairN] = seed.seedArgs[j];
                to[pairN] = args[j];
                ++pairN;
            }
            assert(pairN > 0 && "stageFormattedSpellingProduct: a product equals its seed");
            std::sort(levelBuf, levelBuf + levelRaw);
            const int32_t extraN = static_cast<int32_t>(
                std::unique(levelBuf, levelBuf + levelRaw) - levelBuf);
            int lv[256];
            const int32_t lvN = mergeLevelRuns(seed.seedLv, seed.seedLvN, levelBuf, extraN, lv, 256);
            // Justifiers in (from name, to name) order, the order the closure's rows carry.
            for (int32_t a = 1; a < pairN; ++a) {
                for (int32_t b = a; b > 0; --b) {
                    const int c = compareSpans(mb.nameMap.decodeView(from[b - 1]),
                                               mb.nameMap.decodeView(from[b]));
                    const bool swap = c > 0 || (c == 0
                        && compareSpans(mb.nameMap.decodeView(to[b - 1]),
                                        mb.nameMap.decodeView(to[b])) > 0);
                    if (!swap) break;
                    std::swap(from[b - 1], from[b]);
                    std::swap(to[b - 1], to[b]);
                }
            }
            staged.stage(scope, text,
                known ? StagedEquiProducts::OriginOnly : StagedEquiProducts::Full,
                seed.seedRec, -1, lv, lvN, from, to, pairN, args, seed.argN);
        }

/// @brief Scan one canonical class blob and classify its strong members as anchor or non-anchor.
/// @details Shared inner loop of the cached-miss and uncached paths in `stageReadSpellings`.
/// Updates @p anchorSlots, @p nonAnchorCount, and @p ownClassTouches, and invokes
/// @p emitWritable(member, anchorName, hasSlot, rank) once per strong member.
/// @tparam EmitWritable Callable receiving `(NameId member, bool anchorName, bool hasSlot, int32_t rank)`.
/// @param mb              Owning block.
/// @param table           Apply class table providing strong-member membership.
/// @param view            Canonical class blob view at @p scope.
/// @param scope           Effective canonical deposit scope.
/// @param anchors         Block anchor slot masks.
/// @param chainAnchors    Block chain anchor names.
/// @param chainAnchorN    Count of entries in @p chainAnchors.
/// @param anchorSlots     Accumulated anchor-slot bitmask across class members.
/// @param nonAnchorCount  Accumulated count of strong non-anchor members.
/// @param ownClassTouches Set true when a table class at @p scope touches any member.
/// @param emitWritable    Callback storing each surviving strong member.
/// @return Nothing.
/// @invariant Zero heap allocation; zero `NameMap` mints.
template <class EmitWritable>
GL_FORCEINLINE void EqualityPropagation::scanCanonicalClassMembers(const Memory& mb,
                                                           const EquiClassTable& table,
                                                           const EquivalenceClassView& view,
                                                           NameId scope,
                                                           const BlockAnchorNames& anchors,
                                                           const NameId* chainAnchors,
                                                           int32_t chainAnchorN,
                                                           uint32_t& anchorSlots,
                                                           int32_t& nonAnchorCount,
                                                           bool& ownClassTouches,
                                                           EmitWritable&& emitWritable) {
            const int32_t memberN = view.memberCount();
            for (int32_t m = 0; m < memberN; ++m) {
                const NameId member = view.memberId(m);
                anchorSlots = anchorSlots | anchors.slotsOf(member);
                bool strongHere = false;
                table.forEachClassContaining(member, [&](int32_t tc) {
                    const EquiClassTable::ClassRow& cr = table.rowAt(tc);
                    if (cr.vid == scope) ownClassTouches = true;
                    if (strongHere) return;
                    if (cr.vid != scope && !mb.nameMap.isStrictAncestor(cr.vid, scope)) return;
                    for (int32_t s = 0; s < cr.strongCount && !strongHere; ++s) {
                        strongHere = cr.strong[s] == member;
                    }
                });
                if (!strongHere) continue;
                const uint32_t memberSlots = anchors.slotsOf(member);
                const bool hasSlot = memberSlots != 0;
                bool anchorName = hasSlot;
                for (int32_t a = 0; a < chainAnchorN && !anchorName; ++a) {
                    anchorName = chainAnchors[a] == member;
                }
                const int32_t rank = anchorName ? 0 : ++nonAnchorCount;
                emitWritable(member, anchorName, hasSlot, rank);
            }
        }

/// @brief Advance negated-equality expansion cursor from the left side to the right side.
/// @details When currently scanning side `0` and either the left side is absent or all
/// @p memberCount members have been visited, switches @p side to `1` and resets @p memberIndex
/// to `0`. Reports whether at least one member remains to inspect on the active side.
/// @param side        Input/output active side (`0` for left, `1` for right).
/// @param memberIndex Input/output zero-based index into the active class's members.
/// @param memberCount Total member count of the active class (`>= 0`).
/// @param hasLeft     True when the active class contains the left operand.
/// @param hasRight    True when the active class contains the right operand.
/// @return True iff a member remains to visit; false when both sides are exhausted.
/// @invariant Zero heap allocation; preserves exact one-sided traversal order (`I-12`).
GL_FORCEINLINE bool EqualityPropagation::advanceNegatedEqualitySide(int32_t& side,
                                                                    int32_t& memberIndex,
                                                                    int32_t memberCount,
                                                                    bool hasLeft,
                                                                    bool hasRight) {
            if (side == 0 && (!hasLeft || memberIndex == memberCount)) {
                side = 1;
                memberIndex = 0;
            }
            return !(side == 1 && (!hasRight || memberIndex == memberCount));
        }

/// @brief Test whether a writable member offset is already assigned to an earlier unit of @p unitClass.
/// @details Scans DFS depths `[0, depth)` and checks whether any prior unit belonging to
/// @p unitClass already selected @p candidate.
/// @param classOfSlot Maps each unit slot to its owning `SlotClass` index.
/// @param unitOrder   DFS ordering mapping each depth to its unit slot.
/// @param choice      Chosen writable-member offsets for depths `[0, depth)`.
/// @param depth       Current DFS depth (`>= 0`).
/// @param unitClass   Class index of the current unit.
/// @param candidate   Writable-member offset being tested for reuse.
/// @return True iff @p candidate is already taken by an earlier unit of @p unitClass.
/// @invariant Pure read; zero heap allocation.
GL_FORCEINLINE bool EqualityPropagation::isSpellingChoiceTaken(const int32_t* classOfSlot,
                                                               const int32_t* unitOrder,
                                                               const int32_t* choice,
                                                               int32_t depth,
                                                               int32_t unitClass,
                                                               int32_t candidate) {
            for (int32_t d = 0; d < depth; ++d) {
                if (classOfSlot[unitOrder[d]] == unitClass && choice[d] == candidate) {
                    return true;
                }
            }
            return false;
        }

/// @brief Pick the next unused anchor-slot writable member starting at @p startPos.
/// @details Iterates anchor entries `[startPos, anchorCount)` of one class, skipping
/// entries without an anchor slot or already taken by an earlier unit of @p unitClass.
/// @param classOfSlot   Maps each unit slot to its owning `SlotClass` index.
/// @param unitOrder     DFS ordering mapping each depth to its unit slot.
/// @param choice        Chosen writable-member offsets for depths `[0, depth)`.
/// @param depth         Current DFS depth (`>= 0`).
/// @param unitClass     Class index of the current unit.
/// @param anchorOffsets Pool of writable-member offsets for anchor members.
/// @param anchorHasSlot Parallel flags indicating whether each anchor entry carries a slot bit.
/// @param anchorStart   Start index of this class's run in the anchor pools.
/// @param anchorCount   Length of this class's run in the anchor pools.
/// @param startPos      First anchor offset position to inspect.
/// @param cursorOut     Updated to `pos + 1` on success.
/// @param nextOut       Updated to the chosen writable-member offset on success.
/// @return True iff an unused anchor-slot member was found.
/// @invariant Zero heap allocation; deterministic scan order.
GL_FORCEINLINE bool EqualityPropagation::pickTiedAnchorMember(const int32_t* classOfSlot,
                                                              const int32_t* unitOrder,
                                                              const int32_t* choice,
                                                              int32_t depth,
                                                              int32_t unitClass,
                                                              const int32_t* anchorOffsets,
                                                              const uint8_t* anchorHasSlot,
                                                              int32_t anchorStart,
                                                              int32_t anchorCount,
                                                              int32_t startPos,
                                                              int32_t& cursorOut,
                                                              int32_t& nextOut) {
            for (int32_t pos = startPos; pos < anchorCount; ++pos) {
                if (anchorHasSlot[anchorStart + pos] == 0) continue;
                const int32_t w = anchorOffsets[anchorStart + pos];
                if (!isSpellingChoiceTaken(classOfSlot, unitOrder, choice, depth, unitClass, w)) {
                    nextOut = w;
                    cursorOut = pos + 1;
                    return true;
                }
            }
            return false;
        }

/// @brief Pick the next unused strong writable member starting at @p startW.
/// @details Scans `[startW, strongCount)` and returns the first offset not already taken
/// by an earlier unit of @p unitClass.
/// @param classOfSlot Maps each unit slot to its owning `SlotClass` index.
/// @param unitOrder   DFS ordering mapping each depth to its unit slot.
/// @param choice      Chosen writable-member offsets for depths `[0, depth)`.
/// @param depth       Current DFS depth (`>= 0`).
/// @param unitClass   Class index of the current unit.
/// @param strongCount Number of strong writable members in this class.
/// @param startW      First writable-member offset to inspect.
/// @param cursorOut   Updated to `w + 1` on success.
/// @param nextOut     Updated to the chosen writable-member offset on success.
/// @return True iff an unused strong member was found.
/// @invariant Zero heap allocation; deterministic scan order.
GL_FORCEINLINE bool EqualityPropagation::pickStrongSpellingMember(const int32_t* classOfSlot,
                                                                  const int32_t* unitOrder,
                                                                  const int32_t* choice,
                                                                  int32_t depth,
                                                                  int32_t unitClass,
                                                                  int32_t strongCount,
                                                                  int32_t startW,
                                                                  int32_t& cursorOut,
                                                                  int32_t& nextOut) {
            for (int32_t w = startW; w < strongCount; ++w) {
                if (!isSpellingChoiceTaken(classOfSlot, unitOrder, choice, depth, unitClass, w)) {
                    nextOut = w;
                    cursorOut = w + 1;
                    return true;
                }
            }
            return false;
        }

/// @brief Advance DFS depth or materialize and stage a complete spelling assignment.
/// @details When more units remain, checks @p checkMask if `depth == lastCheckDepth`
/// (unless @p invariantAccept is true) and pushes `depth + 1` with @p nextCursorInit.
/// At the leaf depth, fills @p args, skips identity assignments, checks @p checkMask if
/// needed, and calls @p stageProduct.
/// @tparam SlotClassT     Class descriptor exposing `.free` and `.strongStart`.
/// @tparam CheckMaskFn    Callable `bool(const int32_t* choice)`.
/// @tparam StageProductFn Callable `void(const NameId* args)`.
/// @param unitN           Total number of free units (`> 0`).
/// @param argN            Row arity.
/// @param seedArgs        Seed argument ids (`argN` entries).
/// @param classOfSlot     Maps each argument slot to its `SlotClassT` index, or `-1`.
/// @param classes         Active class descriptors.
/// @param writable        Flat pool of writable member ids.
/// @param depthOfUnit     Maps each unit slot to its DFS depth.
/// @param unitOfSlot      Maps each argument slot to its owning unit slot.
/// @param invariantAccept True when no free slot carries a mask bit.
/// @param lastCheckDepth  Deepest DFS level touching a masked free slot.
/// @param depth           Current DFS depth (incremented when descending).
/// @param cursor          Per-depth iteration cursor array.
/// @param choice          Per-depth selected writable offsets.
/// @param args            Caller-owned output argument buffer (`argN` entries).
/// @param nextCursorInit  Initial cursor value pushed for `depth + 1`.
/// @param checkMask       Predicate invoked at @p lastCheckDepth.
/// @param stageProduct    Sink invoked for changed, accepted leaf assignments.
/// @return Nothing.
/// @invariant Zero heap allocation; preserves exact DFS check and staging order.
template <class SlotClassT, class CheckMaskFn, class StageProductFn>
GL_FORCEINLINE void EqualityPropagation::advanceOrStageSpellingChoice(
    int32_t unitN, int32_t argN, const NameId* seedArgs,
    const int32_t* classOfSlot, const SlotClassT* classes,
    const NameId* writable, const int32_t* depthOfUnit,
    const int32_t* unitOfSlot, bool invariantAccept,
    int32_t lastCheckDepth, int32_t& depth, int32_t* cursor,
    const int32_t* choice, NameId* args, int32_t nextCursorInit,
    CheckMaskFn&& checkMask, StageProductFn&& stageProduct) {
            if (depth + 1 < unitN) {
                if (!invariantAccept && depth == lastCheckDepth && !checkMask(choice)) {
                    return;
                }
                cursor[++depth] = nextCursorInit;
                return;
            }
            bool changed = false;
            for (int32_t j = 0; j < argN; ++j) {
                args[j] = seedArgs[j];
                if (classOfSlot[j] < 0 || !classes[classOfSlot[j]].free) continue;
                args[j] = writable[classes[classOfSlot[j]].strongStart
                    + choice[depthOfUnit[unitOfSlot[j]]]];
                changed = changed || args[j] != seedArgs[j];
            }
            if (!changed) return;
            if (!invariantAccept && depth == lastCheckDepth && !checkMask(choice)) {
                return;
            }
            stageProduct(args);
        }

/// @brief Collect row positions in @p list whose shared expression slot fails the cleanup drop predicate.
/// @details Scans @p list once, memoizing per-slot verdicts in @p slotStatus (`-1` unevaluated,
/// `0` keep, `1` drop) and caching the previous row's scope ordinal in `lastScope`/`lastK`
/// across calls to @p resolveScope. Appends every dropped row index to @p outPos in order.
/// @tparam ListT          Shared-expression list exposing `.size()` and `.idAt(i)`.
/// @tparam ResolveScopeFn Callable `int32_t(NameId scope, NameId& lastScope, int32_t& lastK)`.
/// @tparam DropClassFn    Callable `bool(int32_t scopeOrdinal, const IntEncodedExpr& row)`.
/// @param mb           Owning block holding `lbMemory.sharedExpressions`.
/// @param list         Statement list scanned in ascending index order.
/// @param slotStatus   Caller-owned per-slot memo array initialized to `-1`, `0`, or `1`.
/// @param resolveScope Callback mapping a row's validity scope to its active ordinal (or `<= 0`).
/// @param dropClass    Predicate returning true iff the row should be dropped at its scope ordinal.
/// @param outPos       Output vector receiving ascending dropped row positions.
/// @return Nothing.
/// @invariant Pure read on @p mb; zero heap allocation; updates @p slotStatus and @p outPos only.
template <class ListT, class ResolveScopeFn, class DropClassFn>
GL_FORCEINLINE void EqualityPropagation::collectDroppedRowPositionsBySlotStatus(
    const Memory& mb, const ListT& list, int8_t* slotStatus,
    ResolveScopeFn&& resolveScope, DropClassFn&& dropClass,
    PagedVector<int32_t>& outPos) {
            const int32_t listSize = list.size();
            RT_NOTE_ITERATIONS_HERE(listSize);
            NameId lastScope = 0;
            int32_t lastK = -1;
            for (int32_t i = 0; i < listSize; ++i) {
                const int32_t sid = list.idAt(i);
                int8_t st = slotStatus[sid];
                if (st < 0) {
                    const IntEncodedExpr& ie = mb.lbMemory.sharedExpressions.at(sid);
                    const int32_t k = resolveScope(ie.validityId, lastScope, lastK);
                    st = (k > 0 && dropClass(k, ie)) ? 1 : 0;
                    slotStatus[sid] = st;
                }
                if (st != 0) outPos.push_back(i);
            }
        }

/// @brief Stage, for one registry row, its canonical form at every scope
///        below it and every spelling a live rule premise can read
///        (D-837).
///
/// @details
/// Iterates the seed scope and stricter descendant scopes (narrowed via
/// @p touchedScopes when supplied), consulting @p classScopeBuckets and
/// @p readCache (or a local temporary cache when null) to avoid redundant
/// bucket lookups and shape rebuilding while producing exact canonical and
/// premise-read `Full` records (or `OriginOnly` records in compressor mode
/// for already-known spellings missing an origin row) with complete `equality1`
/// levels and sorted justifiers. Under `InferenceEngine::join`, stops after
/// canonical staging. In compressor mode, non-equality rows also stage matching
/// non-canonical goals at each deposit scope from `mb.intToBeProved` in ascending decoded
/// lexicographical order. Nothing here mints the NameMap.
///
/// @param mb                The LB (registry, classes, NameMap read; refusal set written).
/// @param table             The apply's class table (writable members).
/// @param rowIdx            The registry row.
/// @param staged            The round's product list (appended to).
/// @param classScopes       The distinct scopes of the table's classes, shallower first.
/// @param anchors           The block's anchor names (`BlockAnchorNames`).
/// @param touchedScopes     Optional pre-built member-to-scope inverted index.
/// @param classScopeBuckets Optional per-scope cold-map bucket cache parallel to @p classScopes.
/// @param readCache         Optional per-apply round cache (`ReadSpellingsRoundCache`).
/// @return Nothing.
/// @invariant Every record staged here is a `Seed`, `Full`, or compressor-mode
///            `OriginOnly` record with class index -1.
/// @see drainStagedEquiProducts.
inline void EqualityPropagation::stageReadSpellings(Memory& mb, const EquiClassTable& table,
                              int32_t rowIdx, StagedEquiProducts& staged,
                              const PagedVector<NameId>& classScopes,
                              const BlockAnchorNames& anchors,
                              const MemberTouchedScopeIndex* touchedScopes,
                              const PagedVector<int32_t>* classScopeBuckets,
                              ReadSpellingsRoundCache* readCache) {
            const int32_t nameCountAtEntry = mb.nameMap.nameCount();
            RT_RECORD_KINDS(rspKinds);
            RT_RECORD_KIND(rspKinds, "RSP_SEED");
            const IntEncodedExpr& row = mb.intEncodedStatements[rowIdx];
            if (mb.phase3IgnoresScope(row.validityId)) return;

            ScratchArena& strArena = workerStringScratch();
            ScratchArena& genArena = workerGenScratch();
            DirtyState localCacheDirty = DirtyState::Clean;
            std::optional<ReadSpellingsRoundCache> localReadCache;
            if (readCache == nullptr) {
                localReadCache.emplace(&genArena, &localCacheDirty);
                readCache = &*localReadCache;
            }

            const bool joinMode = (parameters.inference_engine == InferenceEngine::join);
            PreparedSpellingSeed seed;
            if (!prepareSpellingSeedRecord(mb, row, staged, /*skipEqOrNegEq=*/joinMode, readCache, seed)) {
                return;
            }
            const NameId seedVid = seed.seedVid;
            const StrSpan seedText = seed.seedText;
            const int32_t argN = seed.argN;
            const NameId* seedArgs = seed.seedArgs;
            const bool seedIsEqOrNegEq = canonicalizer.isEquality(seedText)
                || canonicalizer.isNegatedEquality(seedText);

            // One class of the row at a deposit scope: its slots, its class
            // index in the bucket, its live canonical rep, and its writable members.
            struct SlotClass {
                NameId key;             // the class's recorded representative
                int32_t bucketClassIdx; // class index in canonicalEquivalenceClassesMap bucket
                NameId liveCanonRep;    // live representative at scope (0 if all weak)
                int32_t slots[ExecutionParameters::MAX_ARITY];
                int32_t slotCount;
                int32_t strongStart;    // run in the writable-member pool
                int32_t strongCount;
                int32_t nonAnchorCount; // writable members no anchor statement carries
                int32_t anchorStart;    // run in the anchorOffsets / anchorHasSlot pools
                int32_t anchorCount;
                int32_t nonAnchorStart; // run in the nonAnchorOffsets pool
                uint32_t anchorSlots;   // the anchor slots its members carry
                bool free;              // its slots take other names
            };
            constexpr int32_t kWritableCap =
                ExecutionParameters::MAX_ARITY * ExecutionParameters::MAX_KEY_SLOTS;

            // The names of the block's anchor element count as anchor names:
            // the rule install leaves them out of the foreign names.
            if (!joinMode && !readCache->chainAnchorsLoaded) {
                readCache->chainAnchorN = blockChainAnchorNames(mb, readCache->chainAnchors,
                    ExecutionParameters::MAX_ARITY);
                readCache->chainAnchorsLoaded = true;
            }
            const NameId* chainAnchors = readCache->chainAnchors;
            const int32_t chainAnchorN = readCache->chainAnchorN;

            RT_RECORD_KIND(rspKinds, "RSP_CANDIDATES");
            ScratchScope candScopeFrame(genArena);
            DirtyState candDirty = DirtyState::Clean;
            DescendantScopeCandidates candidates(&genArena, &candDirty);
            collectDescendantScopeCandidates(mb, seedVid, seedArgs, argN,
                classScopes, touchedScopes, genArena, candidates);

            for (int32_t iter = 0; iter < candidates.totalLoopIters; ++iter) {
                RT_RECORD_KIND(rspKinds, "RSP_SCOPE_CLASSES");
                const int32_t si = candidates.scopeIndexAt(iter, touchedScopes);
                const NameId scope = si < 0 ? seedVid : classScopes[si];
                if (si >= 0 && touchedScopes == nullptr
                    && !mb.nameMap.isStrictAncestor(seedVid, scope)) continue;
                if (mb.phase3IgnoresScope(scope)) continue;
                int32_t bucket = 0;
                if (si >= 0 && classScopeBuckets != nullptr) {
                    bucket = (*classScopeBuckets)[si];
                } else if (si < 0 && scope == NameMap::MAIN_ID && readCache->cachedMainBucket >= 0) {
                    bucket = readCache->cachedMainBucket;
                } else {
                    bucket = mb.canonicalEquivalenceClassesMap.lookup(scope);
                    if (si < 0 && scope == NameMap::MAIN_ID)
                        readCache->cachedMainBucket = bucket;
                }
                if (bucket == 0 || mb.canonicalEquivalenceClassesMap.runLen(bucket) == 0) continue;
                ScratchScope scopeFrame(genArena);
                DirtyState triedDirty = DirtyState::Clean;
                TriedArgsSet triedArgs(argN, &genArena, &triedDirty);

                // The row's classes at this scope.
                SlotClass classes[ExecutionParameters::MAX_ARITY];
                int32_t classN = 0;
                int32_t classOfSlot[ExecutionParameters::MAX_ARITY];
                NameId writable[kWritableCap];
                // Per writable member: whether an anchor statement carries it,
                // else its 1-based rank among the class's other members.
                bool writableAnchor[kWritableCap];
                int32_t writableRank[kWritableCap];
                int32_t anchorOffsets[kWritableCap];
                uint8_t anchorHasSlot[kWritableCap];
                int32_t nonAnchorOffsets[kWritableCap];
                int32_t writableN = 0;
                int32_t anchorOffsetsN = 0;
                int32_t nonAnchorOffsetsN = 0;
                bool ownClassTouches = false;
                for (int32_t j = 0; j < argN; ++j) {
                    classOfSlot[j] = -1;
                    const int64_t* recorded = mb.lbMemory.canonicalMemberRepresentatives.find(
                        packStatementKey(seedArgs[j], scope));
                    if (recorded == nullptr) continue;
                    const NameId key = canonicalRecordNormal(*recorded);
                    if (key == 0) continue;
                    int32_t c = 0;
                    while (c < classN && classes[c].key != key) ++c;
                    if (c == classN) {
                        SlotClass& fresh = classes[classN++];
                        fresh.key = key;
                        fresh.slotCount = 0;
                        fresh.strongStart = writableN;
                        const int64_t cacheKey = packStatementKey(key, scope);
                        const int32_t* foundIdx = readCache->scopeClassMap.find(cacheKey);
                        int32_t cacheIdx = (foundIdx != nullptr) ? *foundIdx : -1;
                        if (cacheIdx < 0) {
                            ScratchScope missScope(genArena);
                            int32_t bClassIdx = -1;
                            const EquivalenceClassView view = canonicalizer.canonicalClassContaining(
                                mb, bucket, seedArgs[j], genArena, &bClassIdx);
                            const NameId liveRep = mb.intWeakVariables.contains(cacheKey)
                                ? canonicalizer.chooseCanonicalId(view, mb, scope)
                                : key;
                            ReadSpellingsRoundCache::CachedScopeClass cached{};
                            cached.bucketClassIdx = bClassIdx;
                            cached.liveCanonRep = liveRep;
                            cached.strongStart = readCache->writable.size();
                            cached.anchorStart = readCache->anchorOffsets.size();
                            cached.nonAnchorStart = readCache->nonAnchorOffsets.size();
                            bool touched = false;
                            if (!joinMode) {
                                scanCanonicalClassMembers(mb, table, view, scope, anchors,
                                    chainAnchors, chainAnchorN,
                                    cached.anchorSlots, cached.nonAnchorCount, touched,
                                    [&](NameId member, bool anchorName, bool hasSlot, int32_t rank) {
                                        const int32_t offsetInClass =
                                            readCache->writable.size() - cached.strongStart;
                                        if (anchorName) {
                                            readCache->anchorOffsets.push_back(offsetInClass);
                                            readCache->anchorHasSlot.push_back(hasSlot ? 1 : 0);
                                        } else {
                                            readCache->nonAnchorOffsets.push_back(offsetInClass);
                                        }
                                        readCache->writable.push_back(member);
                                        readCache->writableAnchor.push_back(anchorName ? 1 : 0);
                                        readCache->writableRank.push_back(rank);
                                    });
                            } else {
                                for (int32_t m = 0; m < view.memberCount() && !touched; ++m) {
                                    table.forEachClassContaining(view.memberId(m), [&](int32_t tc) {
                                        if (table.rowAt(tc).vid == scope) touched = true;
                                    });
                                }
                            }
                            cached.ownClassTouches = touched ? 1 : 0;
                            cached.strongCount = readCache->writable.size() - cached.strongStart;
                            cached.anchorCount = readCache->anchorOffsets.size() - cached.anchorStart;
                            assert(cached.nonAnchorCount
                                == readCache->nonAnchorOffsets.size() - cached.nonAnchorStart);
                            cacheIdx = readCache->scopeClasses.size();
                            readCache->scopeClasses.push_back(cached);
                            readCache->scopeClassMap.insert(cacheKey, cacheIdx);
                        }
                        const ReadSpellingsRoundCache::CachedScopeClass& cc =
                            readCache->scopeClasses[cacheIdx];
                        fresh.bucketClassIdx = cc.bucketClassIdx;
                        fresh.liveCanonRep = cc.liveCanonRep;
                        fresh.nonAnchorCount = cc.nonAnchorCount;
                        fresh.anchorSlots = cc.anchorSlots;
                        fresh.anchorStart = anchorOffsetsN;
                        fresh.anchorCount = cc.anchorCount;
                        fresh.nonAnchorStart = nonAnchorOffsetsN;
                        for (int32_t w = 0; w < cc.strongCount; ++w) {
                            assert(writableN < kWritableCap
                                && "stageReadSpellings: writable members exceed the pool");
                            writable[writableN] = readCache->writable[cc.strongStart + w];
                            writableAnchor[writableN] =
                                readCache->writableAnchor[cc.strongStart + w] != 0;
                            writableRank[writableN] = readCache->writableRank[cc.strongStart + w];
                            ++writableN;
                        }
                        for (int32_t w = 0; w < cc.anchorCount; ++w) {
                            assert(anchorOffsetsN < kWritableCap
                                && "stageReadSpellings: anchor offsets exceed the pool");
                            anchorOffsets[anchorOffsetsN] = readCache->anchorOffsets[cc.anchorStart + w];
                            anchorHasSlot[anchorOffsetsN] = readCache->anchorHasSlot[cc.anchorStart + w];
                            ++anchorOffsetsN;
                        }
                        for (int32_t w = 0; w < cc.nonAnchorCount; ++w) {
                            assert(nonAnchorOffsetsN < kWritableCap
                                && "stageReadSpellings: non-anchor offsets exceed the pool");
                            nonAnchorOffsets[nonAnchorOffsetsN] =
                                readCache->nonAnchorOffsets[cc.nonAnchorStart + w];
                            ++nonAnchorOffsetsN;
                        }
                        fresh.strongCount = cc.strongCount;
                        if (cc.ownClassTouches != 0) ownClassTouches = true;
                    }
                    SlotClass& cls = classes[c];
                    cls.slots[cls.slotCount++] = j;
                    classOfSlot[j] = c;
                }
                if (classN == 0) continue;
                if (si >= 0) {
                    if (touchedScopes != nullptr) {
                        assert(ownClassTouches
                            && "stageReadSpellings: MemberTouchedScopeIndex returned untouched scope");
                    } else if (!ownClassTouches) {
                        continue;
                    }
                }
                for (int32_t c = 0; c < classN; ++c) {
                    SlotClass& cls = classes[c];
                    cls.free = cls.strongCount > 0
                        && cls.slotCount < parameters.maxSizeDefSetMapping
                        && cls.strongCount < parameters.maxSizeTargetSetMapping;
                }

                // Stage one product: the sink's filters in order, then levels
                // and justifiers from the complete view.
                const auto stageProduct = [&](const NameId* args) {
                    if (!triedArgs.tryInsert(args)) return;
                    RT_SCOPE_HERE("RSP_STAGE_PRODUCT");
                    stageFormattedSpellingProduct(mb, staged, strArena, seed, scope, args,
                        [&](int32_t slotIdx, NameId fromId, NameId toId, auto&& emitLevel) {
                            assert(classOfSlot[slotIdx] >= 0
                                && "stageReadSpellings: a slot outside every class changed its name");
                            ScratchScope peekScope(genArena);
                            int32_t blen = 0;
                            const char* bp = mb.canonicalEquivalenceClassesMap.peekRecordBytes(
                                bucket, classes[classOfSlot[slotIdx]].bucketClassIdx, blen, genArena);
                            const EquivalenceClassView view{ bp, blen };
                            view.forEachLevel(packEqPairKey(fromId, toId), emitLevel);
                        });
                };

                RT_RECORD_KIND(rspKinds, "RSP_CANONICAL");
                // 1. The canonical form at this scope (integer-native).
                if (!seedIsEqOrNegEq) {
                    NameId canonArgs[ExecutionParameters::MAX_ARITY];
                    bool canonChanged = false;
                    for (int32_t j = 0; j < argN; ++j) {
                        const int32_t c = classOfSlot[j];
                        const NameId rep = (c >= 0 && classes[c].liveCanonRep != 0)
                            ? classes[c].liveCanonRep
                            : seedArgs[j];
                        canonArgs[j] = rep;
                        if (rep != seedArgs[j]) canonChanged = true;
                    }
                    if (canonChanged) stageProduct(canonArgs);
                }
                if (!seedIsEqOrNegEq && parameters.compressor_mode && !mb.intToBeProved.empty()) {
                    const StrSpan rowPred = mb.nameMap.decodeView(row.nameId);
                    const int32_t goalCount = mb.intToBeProved.count();
                    ScratchScope goalSortFrame(genArena);
                    int32_t* matchedGoals = allocScratchArray<int32_t>(genArena, goalCount);
                    int32_t matchN = 0;
                    const auto extractGoalArgs = [&](int32_t g, NameId* outArgs) -> bool {
                        const StatementKey gk = mb.intToBeProved.decodeKey(g);
                        if (gk.validity != scope) return false;
                        const StrSpan gText = mb.nameMap.decodeView(gk.orig);
                        const bool gNeg = gText.len > 1 && gText.ptr[0] == '!';
                        if ((gNeg ? 1 : 0) != (row.negation != 0 ? 1 : 0)) return false;
                        const StrSpan gPos = gNeg ? StrSpan(gText.ptr + 1, gText.len - 1) : gText;
                        if (gPos.len < 3 || gPos.ptr[0] != '(' || gPos.ptr[gPos.len - 1] != ')'
                            || gPos.ptr[gPos.len - 2] != ']') {
                            return false;
                        }
                        if (std::memchr(gPos.ptr + 1, '(',
                                static_cast<std::size_t>(gPos.len - 2)) != nullptr) {
                            return false;
                        }
                        if (!equalSpans(extractExpressionSpan(gPos), rowPred)) return false;
                        StrSpan gArgSpans[ExecutionParameters::MAX_ARITY];
                        if (getArgsSpans(gPos, gArgSpans, ExecutionParameters::MAX_ARITY) != argN) {
                            return false;
                        }
                        bool changed = false;
                        for (int32_t j = 0; j < argN; ++j) {
                            const NameId gid = mb.nameMap.lookup(gArgSpans[j]);
                            if (gid == 0) return false;
                            if (gid != seedArgs[j]) {
                                if (classOfSlot[j] < 0) return false;
                                const int64_t* rec = mb.lbMemory.canonicalMemberRepresentatives.find(
                                    packStatementKey(gid, scope));
                                if (rec == nullptr
                                    || canonicalRecordNormal(*rec) != classes[classOfSlot[j]].key) {
                                    return false;
                                }
                                changed = true;
                            }
                            if (outArgs != nullptr) outArgs[j] = gid;
                        }
                        return changed;
                    };
                    for (int32_t g = 1; g <= goalCount; ++g) {
                        if (extractGoalArgs(g, nullptr)) matchedGoals[matchN++] = g;
                    }
                    if (matchN > 1) {
                        std::sort(matchedGoals, matchedGoals + matchN, [&](int32_t a, int32_t b) {
                            return compareSpans(
                                mb.nameMap.decodeView(mb.intToBeProved.decodeKey(a).orig),
                                mb.nameMap.decodeView(mb.intToBeProved.decodeKey(b).orig)) < 0;
                        });
                    }
                    for (int32_t i = 0; i < matchN; ++i) {
                        NameId gArgs[ExecutionParameters::MAX_ARITY];
                        const bool ok = extractGoalArgs(matchedGoals[i], gArgs);
                        assert(ok && "stageReadSpellings: sorted compressor goal unexpectedly stopped matching");
                        (void)ok;
                        stageProduct(gArgs);
                    }
                }

                // A join batch stages no other spelling: the join reads
                // canonical rows only (D-863).
                if (parameters.inference_engine == InferenceEngine::join) continue;

                RT_RECORD_KIND(rspKinds, "RSP_SPELLINGS");
                // 2. The spellings a premise reads. A unit is a set of slots
                // that carry one name: the slots of one kept name, or one
                // block of a free class's slots.
                int32_t freeClass[ExecutionParameters::MAX_ARITY];
                int32_t freeIdxOfClass[ExecutionParameters::MAX_ARITY];
                int32_t freeN = 0;
                for (int32_t c = 0; c < classN; ++c) {
                    if (classes[c].free) {
                        freeIdxOfClass[c] = freeN;
                        freeClass[freeN++] = c;
                    } else {
                        freeIdxOfClass[c] = -1;
                    }
                }
                if (freeN == 0) continue;
                // Restricted growth string of every free class's slots.
                int32_t blockOfSlot[ExecutionParameters::MAX_ARITY];
                for (int32_t j = 0; j < argN; ++j) blockOfSlot[j] = 0;
                IntEncodedExpr shapeProbe = row;
                shapeProbe.validityId = scope;
                for (int32_t j = 0; j < argN; ++j) shapeProbe.argUnchangeable[j] = 0;
                while (true) {
                    // The shape of this split: units numbered by first slot.
                    // A unit id is its first slot; equal ids mean one name.
                    int32_t unitOfSlot[ExecutionParameters::MAX_ARITY];
                    for (int32_t j = 0; j < argN; ++j) {
                        unitOfSlot[j] = j;
                        for (int32_t k = 0; k < j; ++k) {
                            const bool sameName = classOfSlot[j] >= 0
                                && classes[classOfSlot[j]].free
                                ? (classOfSlot[k] == classOfSlot[j]
                                   && blockOfSlot[k] == blockOfSlot[j])
                                : seedArgs[k] == seedArgs[j];
                            if (sameName) { unitOfSlot[j] = unitOfSlot[k]; break; }
                        }
                    }
                    for (int32_t j = 0; j < argN; ++j) {
                        // Distinct placeholder ids per unit: the shape key
                        // reads only which slots share an id.
                        shapeProbe.argId[j] = static_cast<NameId>(unitOfSlot[j] + 1);
                        shapeProbe.argFullId[j] = shapeProbe.argId[j];
                    }
                    // The premises that read this shape; entries with equal
                    // masks are the premises of one mask record.
                    constexpr int32_t kShapeEntryCap = 64;
                    PremiseShapeEntry entries[kShapeEntryCap];
                    int32_t entryN = 0;
                    bool everyEntry = true;
                    {
                        char skBuf[kMaxPremisePatternKeyBytes];
                        const int32_t skLen = premiseShapeKeyInto(
                            shapeProbe, skBuf, kMaxPremisePatternKeyBytes);
                        const StrSpan sk(skBuf, skLen);
                        const int64_t* cachedShape = readCache->shapeMap.find(sk);
                        if (cachedShape != nullptr) {
                            const uint64_t packed = static_cast<uint64_t>(*cachedShape);
                            everyEntry = (packed & 1ULL) != 0;
                            entryN = static_cast<int32_t>((packed >> 1) & 0x7FFFFFFFULL);
                            const int32_t start = static_cast<int32_t>(packed >> 32);
                            for (int32_t e = 0; e < entryN; ++e)
                                entries[e] = readCache->shapeEntries[start + e];
                        } else {
                            everyEntry = collectPremiseShapeEntries(
                                mb, shapeProbe, entries, kShapeEntryCap, entryN);
                            const int32_t start = readCache->shapeEntries.size();
                            for (int32_t e = 0; e < entryN; ++e)
                                readCache->shapeEntries.push_back(entries[e]);
                            const uint64_t packed = (everyEntry ? 1ULL : 0ULL)
                                | (static_cast<uint64_t>(static_cast<uint32_t>(entryN)) << 1)
                                | (static_cast<uint64_t>(static_cast<uint32_t>(start)) << 32);
                            readCache->shapeMap.insert(sk, static_cast<int64_t>(packed));
                        }
                    }
                    if (!(everyEntry && entryN == 0)) {
                        // The free units: the blocks of the free classes' slots,
                        // each named by its first slot.
                        int32_t unitSlot[ExecutionParameters::MAX_ARITY];
                        int32_t unitN = 0;
                        for (int32_t j = 0; j < argN; ++j) {
                            if (unitOfSlot[j] != j) continue;
                            if (classOfSlot[j] < 0 || !classes[classOfSlot[j]].free) continue;
                            unitSlot[unitN++] = j;
                        }
                        // Stage every assignment of pairwise distinct writable
                        // names to the units, taken in `order`, that `allowed`
                        // lets through and `accept(candProbe)` takes.
                        const auto enumerate = [&](const int32_t* order, bool updateProbe,
                                                   const auto& allowed, const auto& accept) {
                            int32_t depthOfUnit[ExecutionParameters::MAX_ARITY];
                            for (int32_t d = 0; d < unitN; ++d)
                                depthOfUnit[order[d]] = d;
                            int32_t choice[ExecutionParameters::MAX_ARITY];
                            NameId args[ExecutionParameters::MAX_ARITY];
                            IntEncodedExpr candProbe = shapeProbe;
                            int32_t depth = 0;
                            choice[0] = -1;
                            while (depth >= 0) {
                                const int32_t unitClass = classOfSlot[order[depth]];
                                const SlotClass& cls = classes[unitClass];
                                int32_t next = choice[depth] + 1;
                                for (; next < cls.strongCount; ++next) {
                                    if (!allowed(depth, choice, next)) continue;
                                    bool taken = false;
                                    for (int32_t d = 0; d < depth && !taken; ++d)
                                        taken = classOfSlot[order[d]] == unitClass && choice[d] == next;
                                    if (!taken) break;
                                }
                                if (next >= cls.strongCount) { --depth; continue; }
                                choice[depth] = next;
                                if (depth + 1 < unitN) {
                                    choice[++depth] = -1;
                                    continue;
                                }
                                bool changed = false;
                                for (int32_t j = 0; j < argN; ++j) {
                                    args[j] = seedArgs[j];
                                    if (classOfSlot[j] < 0 || !classes[classOfSlot[j]].free) continue;
                                    args[j] = writable[classes[classOfSlot[j]].strongStart
                                        + choice[depthOfUnit[unitOfSlot[j]]]];
                                    changed = changed || args[j] != seedArgs[j];
                                }
                                if (!changed) continue;
                                if (updateProbe) {
                                    for (int32_t j = 0; j < argN; ++j) {
                                        candProbe.argId[j] = args[j];
                                        candProbe.argFullId[j] = args[j];
                                    }
                                }
                                if (accept(candProbe)) stageProduct(args);
                            }
                        };
                        if (unitN > 0 && !everyEntry) {
                            // More kinds of premise than the list holds: every
                            // assignment some premise of the block reads.
                            enumerate(unitSlot, true,
                                [&](int32_t, const int32_t*, int32_t) { return true; },
                                [&](const IntEncodedExpr& candProbe) {
                                    return premisePatternAdmits(mb, candProbe, anchors);
                                });
                        }
                        for (int32_t first = 0; unitN > 0 && everyEntry && first < entryN; ) {
                            const int64_t masks = entries[first].masks;
                            const int64_t uMask = premiseRecordUMask(masks);
                            const int64_t tieMask = premiseRecordTieMask(masks);
                            int32_t last = first;
                            bool unranked = false;
                            for (; last < entryN && entries[last].masks == masks; ++last)
                                unranked = unranked || entries[last].colours == kUnrankedPremiseColours;
                            // Fixed non-free tied slots cannot take anchor names if seed lacks anchor slots.
                            const int64_t maskBits = uMask | tieMask;
                            bool fixedTieDead = false;
                            bool anyFreeMasked = false;
                            IntEncodedExpr maskProbe = shapeProbe;
                            int32_t freeMaskedSlots[ExecutionParameters::MAX_ARITY];
                            int32_t freeMaskedN = 0;
                            for (int32_t j = 0; j < argN; ++j) {
                                const bool isFree = classOfSlot[j] >= 0 && classes[classOfSlot[j]].free;
                                if (!isFree && ((tieMask >> j) & 1) != 0 && anchors.slotsOf(seedArgs[j]) == 0) {
                                    fixedTieDead = true;
                                    break;
                                }
                                if (((maskBits >> j) & 1) == 0) continue;
                                if (isFree) {
                                    anyFreeMasked = true;
                                    freeMaskedSlots[freeMaskedN++] = j;
                                } else {
                                    maskProbe.argId[j] = seedArgs[j];
                                    maskProbe.argFullId[j] = seedArgs[j];
                                }
                            }
                            if (fixedTieDead) {
                                first = last;
                                continue;
                            }
                            const bool invariantAccept = !anyFreeMasked;
                            if (invariantAccept && !premiseRecordAdmits(mb, maskProbe, masks, anchors)) {
                                first = last;
                                continue;
                            }

                            // The record's units in the order literal, pinned,
                            // anchor-tied, free: a free unit's rank skips the
                            // names of the literal and the pinned units.
                            constexpr int32_t kLiteralUnit = 0;
                            constexpr int32_t kPinnedUnit = 1;
                            constexpr int32_t kTiedUnit = 2;
                            constexpr int32_t kFreeUnit = 3;
                            int32_t order[ExecutionParameters::MAX_ARITY];
                            int32_t kind[ExecutionParameters::MAX_ARITY];
                            int32_t depthOfUnit[ExecutionParameters::MAX_ARITY];
                            int32_t lastCheckDepth = -1;
                            const auto orderUnits = [&](int64_t colours) {
                                int32_t orderN = 0;
                                for (int32_t wanted = kLiteralUnit; wanted <= kFreeUnit; ++wanted) {
                                    for (int32_t u = 0; u < unitN; ++u) {
                                        int32_t unitKind = kFreeUnit;
                                        for (int32_t k = unitSlot[u]; k < argN; ++k) {
                                            if (unitOfSlot[k] != unitSlot[u]) continue;
                                            if (((uMask >> k) & 1) != 0) {
                                                unitKind = kLiteralUnit;
                                            } else if (unitKind != kLiteralUnit
                                                       && colours != kUnrankedPremiseColours
                                                       && premiseColourOfSlot(colours, k) >= kPinnedSecondSide) {
                                                unitKind = kPinnedUnit;
                                            } else if (unitKind == kFreeUnit && ((tieMask >> k) & 1) != 0) {
                                                unitKind = kTiedUnit;
                                            }
                                        }
                                        if (unitKind != wanted) continue;
                                        order[orderN] = unitSlot[u];
                                        kind[orderN] = unitKind;
                                        ++orderN;
                                    }
                                }
                                assert(orderN == unitN);
                                for (int32_t d = 0; d < unitN; ++d)
                                    depthOfUnit[order[d]] = d;
                                lastCheckDepth = -1;
                                if (!invariantAccept) {
                                    for (int32_t m = 0; m < freeMaskedN; ++m) {
                                        const int32_t d = depthOfUnit[unitOfSlot[freeMaskedSlots[m]]];
                                        if (d > lastCheckDepth) lastCheckDepth = d;
                                    }
                                    assert(lastCheckDepth >= 0 && lastCheckDepth < unitN);
                                }
                            };
                            const auto checkMaskProbeAtDepth = [&](const int32_t* choice) {
                                for (int32_t m = 0; m < freeMaskedN; ++m) {
                                    const int32_t s = freeMaskedSlots[m];
                                    const int32_t c = classOfSlot[s];
                                    const NameId val = writable[classes[c].strongStart
                                        + choice[depthOfUnit[unitOfSlot[s]]]];
                                    maskProbe.argId[s] = val;
                                    maskProbe.argFullId[s] = val;
                                }
                                return premiseRecordAdmits(mb, maskProbe, masks, anchors);
                            };

                            const auto hasAnyAnchorSlot = [&](const SlotClass& cls) {
                                for (int32_t k = 0; k < cls.anchorCount; ++k) {
                                    if (anchorHasSlot[cls.anchorStart + k] != 0) return true;
                                }
                                return false;
                            };

                            // Unified DFS over unranked (single kUnrankedPremiseColours pass)
                            // and distinct coloured premises (per colour word and non-anchor
                            // foreign member offsets).
                            struct SeenColoured {
                                int64_t colours;
                                int32_t fw[ExecutionParameters::MAX_ARITY][2];
                            };
                            SeenColoured seenColoured[kShapeEntryCap];
                            int32_t seenColouredN = 0;
                            const int32_t entryEnd = unranked ? (first + 1) : last;
                            for (int32_t e = first; e < entryEnd; ++e) {
                                const int64_t colours = unranked ? kUnrankedPremiseColours : entries[e].colours;
                                const int64_t foreign = unranked ? int64_t{0} : entries[e].foreign;
                                int32_t colourCount = 0;
                                int32_t pinCode = 0;
                                if (!unranked) {
                                    assert(argN < kPremiseColourSlots
                                        && "stageReadSpellings: a coloured premise holds its colour count");
                                    colourCount = premiseColourOfSlot(colours, argN);
                                    pinCode = premisePinCode(colours, argN);
                                    int32_t firstSide = -1;
                                    int32_t secondSide = -1;
                                    for (int32_t j = 0; j < argN; ++j) {
                                        const int32_t value = premiseColourOfSlot(colours, j);
                                        if (value == kPinnedSecondSide) secondSide = j;
                                        if (value == kPinnedPremiseColour) firstSide = j;
                                    }
                                    if (secondSide >= 0
                                        && (firstSide < 0 || classOfSlot[firstSide] < 0
                                            || classOfSlot[firstSide] != classOfSlot[secondSide]))
                                        continue;
                                }

                                orderUnits(colours);
                                bool preDead = false;
                                for (int32_t d = 0; d < unitN && !preDead; ++d) {
                                    const SlotClass& cls = classes[classOfSlot[order[d]]];
                                    if (!unranked && kind[d] == kPinnedUnit) {
                                        if (!(pinCode == kPinnedToAnyEquality
                                              || (pinCode > 0 && ((cls.anchorSlots >> (pinCode - 1)) & 1) != 0)))
                                            preDead = true;
                                    } else if (kind[d] == kTiedUnit && !hasAnyAnchorSlot(cls)) {
                                        preDead = true;
                                    }
                                }
                                if (preDead) continue;

                                SeenColoured sc{};
                                if (!unranked) {
                                    const NameId f0 = premiseForeignName(foreign, 0);
                                    const NameId f1 = premiseForeignName(foreign, 1);
                                    sc.colours = colours;
                                    for (int32_t fi = 0; fi < freeN; ++fi) {
                                        const SlotClass& cls = classes[freeClass[fi]];
                                        int32_t fw0 = -1;
                                        int32_t fw1 = -1;
                                        if (f0 != 0 || f1 != 0) {
                                            for (int32_t w = 0; w < cls.strongCount; ++w) {
                                                const int32_t idx = cls.strongStart + w;
                                                if (writableAnchor[idx]) continue;
                                                const NameId member = writable[idx];
                                                if (member == f0 || member == f1) {
                                                    if (fw0 < 0) fw0 = w;
                                                    else if (fw1 < 0) fw1 = w;
                                                    else break;
                                                }
                                            }
                                        }
                                        sc.fw[fi][0] = fw0;
                                        sc.fw[fi][1] = fw1;
                                    }
                                    bool dupColoured = false;
                                    for (int32_t s = 0; s < seenColouredN && !dupColoured; ++s) {
                                        if (seenColoured[s].colours != sc.colours) continue;
                                        bool sameFw = true;
                                        for (int32_t fi = 0; fi < freeN && sameFw; ++fi) {
                                            sameFw = seenColoured[s].fw[fi][0] == sc.fw[fi][0]
                                                && seenColoured[s].fw[fi][1] == sc.fw[fi][1];
                                        }
                                        dupColoured = sameFw;
                                    }
                                    if (dupColoured) continue;
                                    assert(seenColouredN < kShapeEntryCap);
                                    seenColoured[seenColouredN++] = sc;
                                }

                                const int32_t resetCursor = unranked ? 0 : -1;
                                int32_t choice[ExecutionParameters::MAX_ARITY];
                                int32_t cursor[ExecutionParameters::MAX_ARITY];
                                NameId args[ExecutionParameters::MAX_ARITY];
                                int32_t depth = 0;
                                cursor[0] = resetCursor;
                                while (depth >= 0) {
                                    const int32_t unitClass = classOfSlot[order[depth]];
                                    const SlotClass& cls = classes[unitClass];
                                    int32_t next = -1;
                                    bool found = false;
                                    if (!unranked && kind[depth] == kFreeUnit) {
                                        if (cursor[depth] == -2) { --depth; continue; }
                                        if (cursor[depth] == -1) {
                                            int32_t skippedRanks[ExecutionParameters::MAX_ARITY + 2];
                                            int32_t skipped = 0;
                                            const auto addSkipped = [&](int32_t w) {
                                                const int32_t idx = cls.strongStart + w;
                                                if (writableAnchor[idx]) return;
                                                const int32_t r = writableRank[idx];
                                                for (int32_t s = 0; s < skipped; ++s)
                                                    if (skippedRanks[s] == r) return;
                                                assert(skipped < ExecutionParameters::MAX_ARITY + 2);
                                                skippedRanks[skipped++] = r;
                                            };
                                            for (int32_t d = 0; d < depth; ++d) {
                                                if (kind[d] > kPinnedUnit
                                                    || classOfSlot[order[d]] != unitClass) continue;
                                                addSkipped(choice[d]);
                                            }
                                            const int32_t fi = freeIdxOfClass[unitClass];
                                            for (int32_t f = 0; f < 2; ++f) {
                                                const int32_t fw = sc.fw[fi][f];
                                                if (fw >= 0) addSkipped(fw);
                                            }
                                            const int32_t colour =
                                                premiseColourOfSlot(colours, order[depth]);
                                            if (colour >= 1 && colour <= kMaxPremiseColour
                                                && cls.nonAnchorCount - skipped >= colourCount) {
                                                for (int32_t i = 1; i < skipped; ++i) {
                                                    const int32_t val = skippedRanks[i];
                                                    int32_t k = i;
                                                    while (k > 0 && skippedRanks[k - 1] > val) {
                                                        skippedRanks[k] = skippedRanks[k - 1];
                                                        --k;
                                                    }
                                                    skippedRanks[k] = val;
                                                }
                                                int32_t targetRank = colour;
                                                for (int32_t i = 0; i < skipped; ++i) {
                                                    if (skippedRanks[i] <= targetRank) ++targetRank;
                                                    else break;
                                                }
                                                cursor[depth] = -2;
                                                if (targetRank <= cls.nonAnchorCount) {
                                                    const int32_t w = nonAnchorOffsets[
                                                        cls.nonAnchorStart + (targetRank - 1)];
                                                    if (!isSpellingChoiceTaken(classOfSlot, order,
                                                                               choice, depth,
                                                                               unitClass, w)) {
                                                        next = w;
                                                        found = true;
                                                    }
                                                }
                                                if (!found) { --depth; continue; }
                                            } else {
                                                cursor[depth] = 0;
                                            }
                                        }
                                        if (!found
                                            && !pickStrongSpellingMember(classOfSlot, order, choice,
                                                                         depth, unitClass,
                                                                         cls.strongCount,
                                                                         cursor[depth],
                                                                         cursor[depth], next)) {
                                            --depth;
                                            continue;
                                        }
                                    } else if (kind[depth] == kTiedUnit) {
                                        const int32_t startPos = (cursor[depth] < 0) ? 0 : cursor[depth];
                                        if (!pickTiedAnchorMember(classOfSlot, order, choice,
                                                                  depth, unitClass, anchorOffsets,
                                                                  anchorHasSlot, cls.anchorStart,
                                                                  cls.anchorCount, startPos,
                                                                  cursor[depth], next)) {
                                            --depth;
                                            continue;
                                        }
                                    } else {
                                        const int32_t startW = (cursor[depth] < 0) ? 0 : cursor[depth];
                                        if (!pickStrongSpellingMember(classOfSlot, order, choice,
                                                                      depth, unitClass,
                                                                      cls.strongCount, startW,
                                                                      cursor[depth], next)) {
                                            --depth;
                                            continue;
                                        }
                                    }
                                    choice[depth] = next;
                                    advanceOrStageSpellingChoice(unitN, argN, seedArgs,
                                        classOfSlot, classes, writable, depthOfUnit,
                                        unitOfSlot, invariantAccept, lastCheckDepth,
                                        depth, cursor, choice, args, resetCursor,
                                        checkMaskProbeAtDepth, stageProduct);
                                }
                            }
                            first = last;
                        }
                    }
                    // Next split: advance the restricted growth strings, the
                    // last free class's last slot first.
                    bool advanced = false;
                    for (int32_t f = freeN - 1; f >= 0 && !advanced; --f) {
                        const SlotClass& cls = classes[freeClass[f]];
                        for (int32_t p = cls.slotCount - 1; p > 0; --p) {
                            int32_t largest = 0;
                            for (int32_t k = 0; k < p; ++k)
                                largest = std::max(largest, blockOfSlot[cls.slots[k]]);
                            if (blockOfSlot[cls.slots[p]] <= largest) {
                                ++blockOfSlot[cls.slots[p]];
                                for (int32_t k = p + 1; k < cls.slotCount; ++k)
                                    blockOfSlot[cls.slots[k]] = 0;
                                advanced = true;
                                break;
                            }
                        }
                        if (!advanced) {
                            for (int32_t k = 0; k < cls.slotCount; ++k)
                                blockOfSlot[cls.slots[k]] = 0;
                        }
                    }
                    if (!advanced) break;
                }
            }
            assert(mb.nameMap.nameCount() == nameCountAtEntry
                && "stageReadSpellings: the generator must not mint the NameMap");
        }

/// @brief Convert the round's staged products into the cold containers
        ///        in one step — the commit block of the pairwise
        ///        `applyEquivalenceClass` per `Full` record, its `equality1`
        ///        row per `Full` / `OriginOnly` record, then one `ordisMerge`
        ///        pass over the committed rows.
        ///
        /// @details
        /// Records drain in staging order. A `Full` record mints its text,
        /// asserts it is still unknown at its scope (nothing registers between
        /// staging and drain), writes the levels row, the known + local bits,
        /// the local set and the three registry pushes. Under `trackHistory`
        /// a record without an origin row gets the `equality1` row (I-34):
        /// source = the record it was rewritten from (a registry row or an
        /// earlier product) at that record's scope, then each justifier
        /// `(=[from,to])` cited at `findEqualityCiteScope` from the producing
        /// class's scope. The target scope name is copied to the string tier
        /// before the mints (`encodeExpression` may mint a stripped argument
        /// name, I-3). After the commits, a product in an induction scope or
        /// an `_if_` scope that is an open goal at the fence's root or above
        /// is committed at the root as well, with the raw-only
        /// `induction scope` row (D-519, D-723), and joins the
        /// committed rows. Then the
        /// committed rows run `ordisMerge` in commit order over the whole
        /// batch. The first matching deposit selects any capped OR
        /// contradiction witness.
        ///
        /// @param mb        The LB (registry, levels, origins, or bookkeeping written).
        /// @param staged    The round's product list.
        /// @param table     The apply's class table (class scopes for the citations).
        /// @param committed Out: the committed rows in commit order (cleared first).
        /// @param gArena    The apply's gen-scratch arena for the merge window.
        /// @invariant Every `Full` record is unknown at its scope when it commits.
        /// @see stageReadSpellings, `applyEquivalenceClass` (the pairwise oracle).
inline void EqualityPropagation::drainStagedEquiProducts(Memory& mb, const StagedEquiProducts& staged,
                                     const EquiClassTable& table,
                                     PagedVector<IntEncodedExpr>& committed,
                                     ScratchArena& gArena) {
            committed.clear();
            ScratchArena& strArena = workerStringScratch();
            const int maxOrigins = parameters.compressor_mode
                ? parameters.compressor_max_origins_per_expr
                : parameters.max_origin_per_expr;

            for (int32_t i = 0; i < staged.count(); ++i) {
                const StagedEquiProducts::Record& rec = staged.recordAt(i);
                if (rec.kind == StagedEquiProducts::Seed) continue;
                if (mb.phase3IgnoresScope(rec.targetVid)) continue;
                ScratchScope recScope(strArena);
                const StrSpan text = staged.textAt(i);
                const StrSpan tView = mb.nameMap.decodeView(rec.targetVid);
                const ScratchString tName =
                    ScratchString::copyFrom(strArena, tView.ptr, tView.len);

                if (rec.kind == StagedEquiProducts::Full) {
                    int lv[512];
                    const int32_t lvN = staged.copyLevels(i, lv, 512);
                    const IntEncodedExpr ie =
                        watchProcessor.commitDerivedLocalRow(mb, text, rec.targetVid, lv, lvN);
                    committed.push_back(ie);
                }

                if (parameters.trackHistory
                    && !proofHistory.originRowExists(mb, text, StrSpan(tName))) {
                    assert(rec.sourceRec >= 0
                        && "drainStagedEquiProducts: a product must carry its source");
                    const StrSpan srcText = staged.textAt(rec.sourceRec);
                    const StrSpan srcScopeV = mb.nameMap.decodeView(
                        staged.recordAt(rec.sourceRec).targetVid);
                    const ScratchString srcScope =
                        ScratchString::copyFrom(strArena, srcScopeV.ptr, srcScopeV.len);
                    // The class scope the equalities are cited from: the
                    // producing class's, or for a generated spelling (no
                    // single class) the product's own scope, whose complete
                    // class view holds every pair.
                    const StrSpan classScopeV = mb.nameMap.decodeView(
                        rec.classIdx >= 0 ? table.rowAt(rec.classIdx).vid : rec.targetVid);
                    const ScratchString classScope =
                        ScratchString::copyFrom(strArena, classScopeV.ptr, classScopeV.len);
                    const int32_t depN = 1 + rec.pairCount;
                    OriginDep deps[1 + ExecutionParameters::MAX_ARITY];
                    assert(depN <= 1 + ExecutionParameters::MAX_ARITY
                        && "drainStagedEquiProducts: equality1 dep run exceeds cap");
                    deps[0] = OriginDep{ srcText, StrSpan(srcScope) };
                    for (int32_t k = 0; k < rec.pairCount; ++k) {
                        const StrSpan f = mb.nameMap.decodeView(staged.pairFromAt(i, k));
                        const StrSpan t = mb.nameMap.decodeView(staged.pairToAt(i, k));
                        const StrSpan equality = formatEqualityPairScratch(strArena, f, t, false);
                        deps[1 + k] = OriginDep{ equality,
                            proofHistory.findEqualityCiteScope(mb, equality, StrSpan(classScope)) };
                    }
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner,
                        text, StrSpan(tName), OriginTag::equality1, deps, depN,
                        maxOrigins);
                }
            }

            // A product committed in an induction scope or an `_if_` scope
            // that is an open goal at the fence's root or above leaves to that
            // root, as a statement the statement door registers there does
            // (`StatementMemory::addStatement`): a derived row at the root
            // with the raw-only `induction scope` row citing the product
            // (D-519, D-723). It runs after the commit loop, so
            // no staged record of this round meets the root row.
            const int32_t productN = committed.size();
            for (int32_t r = 0; r < productN; ++r) {
                const IntEncodedExpr product = committed[r];
                NameId root = 0;
                if (!gl::ScopeSyntax::inductionGoalExit(mb, product.originalId, product.validityId, root))
                    continue;
                if (mb.intKnownStatements.find(StatementKey{ product.originalId, root }) != nullptr) continue;
                ScratchScope exitScope(strArena);
                const StrSpan textView = mb.nameMap.decodeView(product.originalId);
                const ScratchString text = ScratchString::copyFrom(strArena, textView.ptr, textView.len);
                const StrSpan leafView = mb.nameMap.decodeView(product.validityId);
                const ScratchString leaf = ScratchString::copyFrom(strArena, leafView.ptr, leafView.len);
                const StrSpan rootView = mb.nameMap.decodeView(root);
                const ScratchString rootName = ScratchString::copyFrom(strArena, rootView.ptr, rootView.len);
                const int32_t levelsId = mb.intStatementLevelsMap.lookup(
                    packStatementKey(product.originalId, product.validityId));
                assert(levelsId != 0 && "drainStagedEquiProducts: a committed product has its levels row");
                int lv[256];
                const int32_t lvN = coldIntRunAt(mb.intStatementLevelsMap, levelsId, lv, 256);
                committed.push_back(watchProcessor.commitDerivedLocalRow(mb, StrSpan(text), root, lv, lvN));
                if (parameters.trackHistory) {
                    const OriginDep leafDeps[1] = { { StrSpan(text), StrSpan(leaf) } };
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner, StrSpan(text), StrSpan(rootName),
                        OriginTag::inductionScope, leafDeps, 1, maxOrigins);
                }
            }

            // OR convergence follows the existing product commit order. The
            // branch-row removals of every convergence are applied together
            // after the loop: ordisMerge reads neither the statement lists
            // nor the class waterlines, so the lists end as if each removal
            // ran at once (StatementRegistryOperations::RowRemovalBatch).
            if (committed.size() > 0) {
                RT_SCOPE_HERE("AEC_BATCH_ORDIS");
                ScratchScope mergeScope(gArena);
                gl::StatementRegistryOperations::RowRemovalBatch rowRemovals(gArena);
                for (int32_t r = 0; r < committed.size(); ++r) {
                    const IntEncodedExpr& prod = committed[r];
                    ScratchScope prodScope(strArena);
                    const StrSpan origV = mb.nameMap.decodeView(prod.originalId);
                    const ScratchString original =
                        ScratchString::copyFrom(strArena, origV.ptr, origV.len);
                    const StrSpan validV = mb.nameMap.decodeView(prod.validityId);
                    const ScratchString validity =
                        ScratchString::copyFrom(strArena, validV.ptr, validV.len);
                    const int32_t plvId = mb.intStatementLevelsMap.lookup(
                        packStatementKey(prod.originalId, prod.validityId));
                    assert(plvId != 0 && mb.intStatementLevelsMap.runLen(plvId) > 0
                        && "drainStagedEquiProducts: committed product lost its levels row");
                    int prodLv[256];
                    const int32_t prodLvN = coldIntRunAt(mb.intStatementLevelsMap,
                                                         plvId, prodLv, 256);
                    caseProcessor.ordisMerge(StrSpan(original), StrSpan(validity),
                                     prodLv, prodLvN, mb, nullptr, &rowRemovals);
                }
                rowRemovals.apply(mb);
            }
        }

/// @brief Canonicalize an unused deposit and record its equality bridge.
        ///
        /// @details
        /// All substitutions use the completed classes at the row's own scope
        /// and the original argument text. Eligible cores and excluded shapes
        /// return unchanged. The caller owns the returned text and level run.
        ///
        /// @param row Original encoded row used for core eligibility.
        /// @param text Stable original expression text.
        /// @param validity Stable scope text.
        /// @param mb Owning block and current eligibility snapshots.
        /// @param local Input locality, enriched by locally justified rewrites.
        /// @param levels Caller-owned ascending level buffer, capacity 256.
        /// @param levelCount Input/output length of the level buffer.
        /// @param source Incoming producer origin, or absent for an existing row.
        /// @param arena String scratch owning rewritten text and dependencies.
        /// @return Canonical text and the complete simultaneous substitution evidence.
        /// @invariant History is written but never consulted for a proof decision.
        /// @see canonicalFormAtScope, usedAsPremise.
inline CanonicalForm EqualityPropagation::canonicalizeUnusedDeposit(const IntEncodedExpr& row,
            StrSpan text, StrSpan validity, Memory& mb, bool& local,
            int* levels, int32_t& levelCount, const TransientOrigin& source,
            ScratchArena& arena) {
            CanonicalForm unchanged{};
            unchanged.text = text;
            if (parameters.skip_eq_classes) return unchanged;
            // A theorem store block holds no equivalence class: its only
            // statements are theorem compacts (`TheoremStore::install`,
            // status 3), whose disintegration yields the compact and its
            // rules and no equality; the compressor source and the refill
            // write rules only (`addToHashMemory`). The doors that register
            // an equality or create a class assert that they never write a
            // store block
            // (`EquivalenceProcessor::addEquality`, `updateEquivalenceClasses`,
            // `Memory::assignClassesById`, `rebuildCanonicalScope`). The class
            // view at the deposit's scope is therefore empty, so
            // `canonicalFormAtScope` would return the text unchanged; the
            // block keeps no premise cores of its own to ask.
            if (mb.theoremStoreBlock) {
                const NameId storeScope = mb.nameMap.lookup(validity);
                const int32_t storeBucket = storeScope == 0
                    ? 0 : mb.canonicalEquivalenceClassesMap.lookup(storeScope);
                assert((storeBucket == 0 || mb.canonicalEquivalenceClassesMap.runLen(storeBucket) == 0)
                    && "canonicalizeUnusedDeposit: a theorem store block holds no equivalence class");
                return unchanged;
            }
            if (usedAsPremise(mb, row)) return unchanged;
            CanonicalForm result = canonicalizer.canonicalFormAtScope(text, validity, mb,
                arena, levels, levelCount, 256);
            if (!result.changed) return result;
            for (int32_t i = 0; i < result.eqN; ++i) local = local || result.eqLocal[i];
            if (parameters.trackHistory) {
                const int cap = parameters.compressor_mode
                    ? parameters.compressor_max_origins_per_expr
                    : parameters.max_origin_per_expr;
                if (source.present) {
                    assert(!source.alreadyStored
                        && "canonicalizeUnusedDeposit: origin sink received alreadyStored carrier");
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner,
                        text, validity, source.tag, source.deps, source.depN, cap);
                } else {
                    assert(proofHistory.originRowExists(mb, text, validity)
                        && "canonical-only rewrite has no source history");
                }
                if (local) proofHistory.copyOriginRowsToMailOut(mb, text, validity, cap);
                if (!proofHistory.originRowExists(mb, result.text, validity)) {
                    OriginDep dependencies[1 + ExecutionParameters::MAX_ARITY];
                    dependencies[0] = { text, validity };
                    for (int32_t i = 0; i < result.eqN; ++i) {
                        const StrSpan cite = proofHistory.findEqualityCiteScope(mb, result.eqJust[i], validity);
                        const ScratchString owned = ScratchString::copyFrom(arena, cite.ptr, cite.len);
                        dependencies[1 + i] = { result.eqJust[i], StrSpan(owned) };
                    }
                    addOriginEncoded(mb.exprOriginMap, mb.originInterner,
                        result.text, validity, OriginTag::equality1,
                        dependencies, 1 + result.eqN, cap);
                }
            }
            return result;
        }
}

namespace gl {
/// @brief Bind inputs for equality propagation.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param allMappingsAna Borrowed StaticMappingsTable interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param statementMemory Borrowed StatementMemory interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @param definitions Borrowed definition registry: the fixed element parameters the closure keeps; must outlive this component.
/// @param anchorInfo Borrowed batch anchor information: its arity bounds the anchor's own variables (1 to arity); must outlive this component.
/// @return None; construction binds the supplied references.
inline EqualityPropagation::EqualityPropagation(AdmissionPolicy& admissionPolicy, const StaticMappingsTable& allMappingsAna, Canonicalizer& canonicalizer, const ProverParameters& parameters, CaseProcessor& caseProcessor, ProofHistory& proofHistory, StatementMemory& statementMemory, WatchProcessor& watchProcessor, const CompiledDefinitionRegistry& definitions, const ce::AnchorInfo& anchorInfo) : admissionPolicy(admissionPolicy), allMappingsAna(allMappingsAna), canonicalizer(canonicalizer), parameters(parameters), caseProcessor(caseProcessor), proofHistory(proofHistory), statementMemory(statementMemory), watchProcessor(watchProcessor), definitions(definitions), anchorInfo(anchorInfo) {}
/// @brief Mail one positive equality at `main` that the class-canonical
        ///        sweep drops from the outgoing delta — the merge it records
        ///        travels as a statement, not only as history.
        ///
        /// @details
        /// The sweep (`cleanUpExpressions`) drops every outgoing delta row that
        /// names a non-canonical member of a class at its scope, and only the
        /// row's history reaches `mailOut` (D-286). An
        /// equality that merges a member into a class always names that member,
        /// so without this call no merge would ever reach a descendant: the
        /// descendant keeps the aliases apart and never fires an inherited rule
        /// on their mailed rows (I-57). A positive equality at `main` that
        /// passes the statement channel's witness gate (`allowedForMail`: no
        /// ordinary integration witness) is inserted into `mailOut.statements`
        /// with its levels row, as `fillMailOut` would ship it. Any other row is a
        /// defined no-op: its history alone travels, the canonicalization
        /// policy unchanged (D-544).
        ///
        /// @param mb  Owning LB; resident and claimed (phase 3).
        /// @param row The dropped delta row; its levels row exists (I-58).
        /// @return True iff the row was inserted into `mailOut.statements`.
        /// @invariant An equality is never a pending relay or an unconditional
        ///            OR (asserted), so no `fillMailOut` flag is lost.
        /// @see cleanUpExpressions, BlockMailProcessor::fillMailOut,
        ///      BlockMailProcessor::allowedForMail.
inline bool
            EqualityPropagation::shipDroppedMerge(Memory& mb, const IntEncodedExpr& row) {
            if (row.validityId != NameMap::MAIN_ID) return false;
            const StrSpan original = mb.nameMap.decodeView(row.originalId);
            const bool positiveEquality = original.len > 3 && original.ptr[0] == '('
                && original.ptr[1] == '=' && original.ptr[2] == '[';
            if (!positiveEquality || containsIntegrationWitness(original)) return false;
            assert(mb.pendingRelayIter.lookup(static_cast<int32_t>(row.originalId)) == 0
                && mb.lbMemory.pendingUnconditionalOrdis.lookup(row.originalId) == 0
                && "shipDroppedMerge: an equality is never a relay or an unconditional OR");
            const int64_t key = packStatementKey(row.originalId, row.validityId);
            const int32_t levelsId = mb.intStatementLevelsMap.lookup(key);
            assert(levelsId != 0 && mb.intStatementLevelsMap.runLen(levelsId) > 0
                && "shipDroppedMerge: a delta row has its levels row (I-58)");
            int levels[256];
            const int32_t levelN = coldIntRunAt(mb.intStatementLevelsMap, levelsId, levels, 256);
            // mailOut mints into its private interner only, so the NameMap
            // views stay valid (the fillMailOut argument).
            const StrSpan validity = mb.nameMap.decodeView(row.validityId);
            mb.insertMailOutStatement(original, validity, levels, levelN);
            return true;
        }
} // namespace gl
