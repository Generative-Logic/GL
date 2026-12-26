/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../logical_block/demand_built_rules.hpp"
#include "../logical_block/scope_syntax.hpp"
#include "../memory.hpp"
#include "../compiler/compiled_definition_registry.hpp"
#include "../inference/hash_rule_classifier.hpp"
#include "../logical_block/admission_policy.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../logical_block/canonical_template_matcher.hpp"
#include "../logical_block/rejected_source_memory.hpp"
#include "../logical_block/replay_visit_cache.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/case_ledger.hpp"
#include "../logical_block/proof_history.hpp"
#include "../logical_block/watch_processor.hpp"
#include <algorithm>
#include <cstring>
#include <string_view>
#include <type_traits>
namespace gl {
class AdmissionMemory;
class CaseProcessor;
namespace tests { struct RejectedSourceReplayFixture; }

/// @brief Append @p node to the tail of an intrusive singly-linked chain inside @p nodes.
/// @details Links the previous tail node's `next` field when @p tail is non-negative, otherwise initializes @p head,
///          then advances @p tail to the newly appended index.
/// @tparam Node Element type exposing an `int32_t next` member.
/// @param nodes Paged vector owning chain nodes.
/// @param head  Head node index (`-1` when the chain is empty); updated on first append.
/// @param tail  Tail node index (`-1` when the chain is empty); updated to the appended index.
/// @param node  New tail node value (caller sets `node.next = -1`).
/// @return Nothing.
/// @invariant Zero heap allocation; preserves FIFO insertion order.
template <class Node>
GL_FORCEINLINE void appendPagedChainNode(
        PagedVector<Node>& nodes, int32_t& head, int32_t& tail, const Node& node) {
    assert(node.next == -1 && "appendPagedChainNode: new tail node must have next == -1");
    assert((head < 0) == (tail < 0) && "appendPagedChainNode: empty head and tail must agree");
    const int32_t nodeIndex = nodes.size();
    nodes.push_back(node);
    if (tail >= 0) {
        Node previousNode = nodes[tail];
        previousNode.next = nodeIndex;
        nodes.setAt(tail, previousNode);
    } else {
        head = nodeIndex;
    }
    tail = nodeIndex;
}

/// @brief Lazy, scratch-backed statement index for the joins of the gated OR
///        case builds (`RejectedSourceReplay::buildGatedOrCaseInstancesForHeld`),
///        partitioning `intKnownStatements` by `(negated, core, arity)` so joins
///        walk only matching statements in ascending registration order.
///
/// @details
/// D-729. One bucket per premise signature of the held gated rules, each a
/// chain of the known statements of that signature (every scope), in
/// ascending statement id. On request a bucket also gets its argument
/// postings: for every argument position and every argument value a chain of
/// the bucket's nodes that hold the value at the position, in bucket order,
/// with its length. A join whose next premise has an argument the binding
/// already fixes reads one posting chain instead of the bucket: a statement
/// with another value at that position cannot match, so the matching
/// statements, and their order, are the same. Everything lives on the slot's
/// general scratch arena, for one offer call; nothing reaches the block.
struct GatedOrKnownIndex {
    /// @brief One `(negated, core, arity)` premise signature across held gated rules.
    struct PremiseBucketSpec {
        bool negated = false;
        StrSpan core;
        int32_t arity = 0;
    };
    /// @brief Singly-linked bucket node storing a `StatementKey` in registration order.
    struct KnownBucketNode {
        StatementKey key{};
        int32_t next = -1;
    };
    /// @brief One posting chain: the nodes of one bucket that hold one value at
    ///        one argument position, as indices into `postingNodes`, and their
    ///        number.
    struct PostingList {
        int32_t head = -1;
        int32_t tail = -1;
        int32_t count = 0;
    };
    /// @brief One element of a posting chain: a node of `nodes` and the next
    ///        element, -1 at the end.
    struct PostingNode {
        int32_t node = -1;
        int32_t next = -1;
    };

    DirtyState dirty = DirtyState::Clean;
    PagedVector<PremiseBucketSpec> specs;
    PagedVector<int32_t> heads;
    PagedVector<int32_t> tails;
    PagedVector<KnownBucketNode> nodes;
    /// @brief Per bucket, 1 once its argument postings are built.
    PagedVector<uint8_t> postingsBuilt;
    /// @brief The argument texts of the posted nodes, interned.
    ColdHashSet<BytesKeyStore> argumentValues;
    /// @brief The posting keys `(bucket, position, value id)`; the id of a key
    ///        minus one indexes `postings`.
    ColdHashSet<PodKeyStore<int64_t>> postingKeys;
    PagedVector<PostingList> postings;
    PagedVector<PostingNode> postingNodes;
    const int32_t* heldRules = nullptr;
    int32_t heldCount = 0;
    bool built = false;

    /// @brief Construct an empty lazy index bound to @p genArena and @p rules.
    GatedOrKnownIndex(ScratchArena& genArena, const int32_t* rules, int32_t count)
        : specs(&genArena, &dirty), heads(&genArena, &dirty), tails(&genArena, &dirty),
          nodes(&genArena, &dirty), postingsBuilt(&genArena, &dirty), argumentValues(&genArena, &dirty),
          postingKeys(&genArena, &dirty), postings(&genArena, &dirty), postingNodes(&genArena, &dirty),
          heldRules(rules), heldCount(count) {}

    /// @brief Find the bucket index for `(negated, core, arity)`, or -1.
    int32_t findBucket(bool negated, StrSpan core, int32_t arity) const {
        for (int32_t b = 0; b < specs.size(); ++b) {
            if (specs[b].negated == negated && specs[b].arity == arity
                && equalSpans(specs[b].core, core))
                return b;
        }
        return -1;
    }

    /// @brief Strip an optional leading `'!'` from @p atomText and slice its flat arguments into @p outArgs.
    /// @details Writes the polarity flag, unsigned body span, and parsed argument array in one step.
    /// @param atomText   Non-empty flat atom spelling (`(pred[...])` or `!(pred[...])`, asserted).
    /// @param outNegated Receives `true` iff @p atomText begins with `'!'`.
    /// @param outBody    Receives @p atomText with any leading `'!'` stripped.
    /// @param outArgs    Non-null output buffer of length `ExecutionParameters::MAX_ARITY` (asserted).
    /// @return Number of parsed arguments stored in @p outArgs.
    /// @invariant Pure read; allocates and mints nothing.
    static GL_FORCEINLINE int32_t extractSignedAtomArgs(
            StrSpan atomText, bool& outNegated, StrSpan& outBody, StrSpan* outArgs) {
        assert(outArgs != nullptr && "GatedOrKnownIndex::extractSignedAtomArgs: argument buffer required");
        assert(atomText.len > 0 && "GatedOrKnownIndex::extractSignedAtomArgs: atom text must be non-empty");
        outNegated = atomText.ptr[0] == '!';
        outBody = outNegated ? StrSpan(atomText.ptr + 1, atomText.len - 1) : atomText;
        return getArgsSpans(outBody, outArgs, ExecutionParameters::MAX_ARITY);
    }

    /// @brief Populate the index in one linear pass over `mb.intKnownStatements`
    ///        the first time an unbound join needs it.
    void ensureBuilt(const Memory& mb) {
        if (built) return;
        built = true;
        RT_SCOPE_HERE("WAITING_GATED_OR_INDEX");
        if (heldCount <= 0) return;
        const GatedOrCopyRegistry& registry = GatedOrCopyRegistry::instance();
        for (int32_t h = 0; h < heldCount; ++h) {
            const DemandBuiltRule& rule = registry.ruleAt(heldRules[h]);
            for (int32_t p = 0; p < rule.premiseCount; ++p) {
                bool negated = false;
                StrSpan premBody;
                StrSpan core;
                if (!parseFlatAtomHeader(rule.sliceSpan(rule.premises[p]), negated, premBody, core)) continue;
                StrSpan args[ExecutionParameters::MAX_ARITY];
                const int32_t arity = getArgsSpans(premBody, args, ExecutionParameters::MAX_ARITY);
                if (findBucket(negated, core, arity) < 0) {
                    specs.push_back(PremiseBucketSpec{ negated, core, arity });
                    heads.push_back(-1);
                    tails.push_back(-1);
                    postingsBuilt.push_back(0);
                }
            }
        }
        if (specs.empty()) return;
        const int32_t knownN = mb.intKnownStatements.count();
        for (int32_t id = 1; id <= knownN; ++id) {
            const StatementKey key = mb.intKnownStatements.decodeKey(id);
            bool stmtNeg = false;
            StrSpan stmtBody;
            StrSpan stmtCore;
            if (!parseFlatAtomHeader(mb.nameMap.decodeView(key.orig), stmtNeg, stmtBody, stmtCore)) continue;
            bool anyCoreMatch = false;
            for (int32_t b = 0; b < specs.size(); ++b) {
                if (specs[b].negated == stmtNeg && equalSpans(specs[b].core, stmtCore)) {
                    anyCoreMatch = true;
                    break;
                }
            }
            if (!anyCoreMatch) continue;
            StrSpan stmtArgs[ExecutionParameters::MAX_ARITY];
            const int32_t arity = getArgsSpans(stmtBody, stmtArgs, ExecutionParameters::MAX_ARITY);
            const int32_t bucket = findBucket(stmtNeg, stmtCore, arity);
            if (bucket < 0) continue;
            int32_t bucketHead = heads[bucket];
            int32_t bucketTail = tails[bucket];
            const bool wasEmpty = bucketTail < 0;
            appendPagedChainNode(nodes, bucketHead, bucketTail, KnownBucketNode{ key, -1 });
            if (wasEmpty) heads.setAt(bucket, bucketHead);
            tails.setAt(bucket, bucketTail);
        }
    }

    /// @brief The posting key of a bucket, an argument position and an
    ///        argument value id.
    ///
    /// @details
    /// Packs `bucket * MAX_ARITY + position` into the high and @p valueId into
    /// the low 32 bits: distinct triples give distinct keys.
    ///
    /// @param bucket   A bucket index (non-negative).
    /// @param position An argument position below `MAX_ARITY`.
    /// @param valueId  An id of `argumentValues` (positive).
    /// @return The packed key.
    static int64_t postingKey(int32_t bucket, int32_t position, int32_t valueId) {
        assert(bucket >= 0 && position >= 0 && position < ExecutionParameters::MAX_ARITY && valueId > 0
            && "GatedOrKnownIndex::postingKey: a bucket, a position and a value");
        const int64_t slot = static_cast<int64_t>(bucket) * ExecutionParameters::MAX_ARITY + position;
        return (slot << 32) | static_cast<int64_t>(static_cast<uint32_t>(valueId));
    }

    /// @brief Build the argument postings of one bucket, once.
    ///
    /// @details
    /// One pass over the bucket's chain: every node's statement is read again
    /// as the join reads it (the polarity prefix removed, the arguments sliced
    /// by `getArgsSpans`), each argument is interned in `argumentValues`, and
    /// the node is appended to the posting chain of its (bucket, position,
    /// value), so each posting chain holds its nodes in bucket order. A second
    /// call for the same bucket returns at once. The index must be built
    /// (`ensureBuilt`, asserted).
    ///
    /// @param mb     The block whose statements the index holds (read only).
    /// @param bucket The bucket (below `specs.size()`, asserted).
    /// @return Nothing; fills `postings` and `postingNodes`.
    /// @invariant Mints only in this index's own scratch interners; every node
    ///            of the bucket has the bucket's arity (asserted).
    /// @see postingFor, RejectedSourceReplay::buildGatedOrCaseInstancesForHeld.
    void ensurePostings(const Memory& mb, int32_t bucket) {
        assert(built && bucket >= 0 && bucket < specs.size()
            && "GatedOrKnownIndex::ensurePostings: a bucket of a built index");
        if (postingsBuilt[bucket] != 0) return;
        postingsBuilt.setAt(bucket, 1);
        RT_SCOPE_HERE("WAITING_GATED_OR_POSTINGS");
        const PremiseBucketSpec spec = specs[bucket];
        for (int32_t ni = heads[bucket]; ni != -1; ni = nodes[ni].next) {
            bool statementNegated = false;
            StrSpan statementBody;
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int32_t argumentN = extractSignedAtomArgs(
                mb.nameMap.decodeView(nodes[ni].key.orig), statementNegated, statementBody, arguments);
            assert(statementNegated == spec.negated && "GatedOrKnownIndex::ensurePostings: bucket polarity invariant");
            assert(argumentN == spec.arity && "GatedOrKnownIndex::ensurePostings: bucket arity invariant");
            for (int32_t j = 0; j < argumentN; ++j) {
                const int32_t list = postingKeys.mint(postingKey(bucket, j, argumentValues.mint(arguments[j]))) - 1;
                if (list == postings.size()) postings.push_back(PostingList{});
                assert(list < postings.size() && "GatedOrKnownIndex::ensurePostings: posting ids are dense");
                PostingList chain = postings[list];
                appendPagedChainNode(postingNodes, chain.head, chain.tail, PostingNode{ ni, -1 });
                chain.count += 1;
                postings.setAt(list, chain);
            }
        }
    }

    /// @brief The posting chain of the nodes of a bucket that hold a value at
    ///        an argument position.
    ///
    /// @details
    /// Reads only. -1 means that no node of the bucket holds @p value at
    /// @p position: the value was never posted at all, or never at that
    /// position of that bucket. The bucket's postings must be built
    /// (`ensurePostings`, asserted).
    ///
    /// @param bucket   The bucket.
    /// @param position The argument position.
    /// @param value    The argument text.
    /// @return The index of the chain in `postings`, or -1.
    /// @invariant Mints and allocates nothing.
    /// @see ensurePostings.
    int32_t postingFor(int32_t bucket, int32_t position, StrSpan value) const {
        assert(bucket >= 0 && bucket < specs.size() && postingsBuilt[bucket] != 0
            && "GatedOrKnownIndex::postingFor: the bucket's postings are built");
        const int32_t valueId = argumentValues.lookup(value);
        if (valueId == 0) return -1;
        return postingKeys.lookup(postingKey(bucket, position, valueId)) - 1;
    }
};

/// @brief Scratch-arena-hosted batch overlay over `Memory::deferredOrWaiting`
///        for `RejectedSourceReplay::drainDeferredOrEvents`.
///
/// @details
/// Accumulates newly parked wait keys (`addWait`) and pruned wait runs
/// (`replaceWaits`) in worker-local scratch storage during one drain call so
/// repeated interior CSR shifts (`insertSorted`) and per-row full-map hash
/// rebuilds (`eraseSet`) are replaced by a single end-of-call flush
/// (`flushTo`). Untouched premises stay resident in `Memory::deferredOrWaiting`
/// without copying; touched premises expose live wait queries (`hasWaits`,
/// `visitWaits`, `waitEpochFor`) identically to eager mutation.
struct DeferredOrWaitOverlay {
    /// @brief Singly-linked scratch list node storing one wait key.
    struct WaitNode {
        int64_t key = 0;
        int32_t next = -1;
    };

    /// @brief Per-premise wait overlay state indexed by `touchedPremises` id.
    struct PremiseSlot {
        int32_t existingRow = 0;
        int32_t replacedHead = -1;
        int32_t addedHead = -1;
        int32_t waitEpoch = 0;
        int32_t replaceCount = 0;
        bool replaced = false;
    };

    /// @brief Packed 16-byte deduplication key `(key, premiseId, generation)`.
    struct WaitPairKey {
        int64_t key = 0;
        int32_t premiseId = 0;
        int32_t generation = 0;
    };
    static_assert(sizeof(WaitPairKey) == 16 && std::is_trivially_copyable<WaitPairKey>::value,
        "DeferredOrWaitOverlay::WaitPairKey must be 16 contiguous bytes");

    DirtyState dirty = DirtyState::Clean;
    ScratchArena& arena;
    ColdHashSet<PodKeyStore<int32_t>> touchedPremises;
    PagedVector<PremiseSlot> slots;
    PagedVector<WaitNode> nodes;
    ColdHashSet<BytesKeyStore> seenPairs;
    int32_t globalWaitEpoch = 0;
    int32_t touchedExistingCount = 0;
    bool anyReplaced = false;

    /// @brief Construct an empty overlay bound to @p genArena.
    ///
    /// @details Allocates no pages until the first premise is touched or a wait
    ///          pair is recorded.
    ///
    /// @param genArena Worker-local general scratch arena outliving this overlay.
    /// @return Nothing.
    /// @invariant Zero heap allocations; all scratch state lives on @p genArena.
    explicit DeferredOrWaitOverlay(ScratchArena& genArena)
        : arena(genArena),
          touchedPremises(&genArena, &dirty),
          slots(&genArena, &dirty),
          nodes(&genArena, &dirty),
          seenPairs(&genArena, &dirty) {}

    /// @brief Binary-search an existing sorted `deferredOrWaiting` row for @p target.
    ///
    /// @details Exploits `TypedColdSetMap`'s strictly ascending per-run invariant
    ///          to avoid scanning all existing waits on a premise.
    ///
    /// @param map    Persistent waiting map (`Memory::deferredOrWaiting`).
    /// @param row    Positive key identifier inside @p map.
    /// @param target Packed `(exprId, scopeId)` wait key to test.
    /// @return True iff @p target appears in row @p row's sorted run.
    /// @invariant Pure read; allocates and mints nothing.
    static bool runContainsSorted(const TypedColdSetMap<int32_t, int64_t>& map,
        int32_t row, int64_t target) {
        assert(row > 0 && "DeferredOrWaitOverlay::runContainsSorted: row must be positive");
        int32_t lo = 0;
        int32_t hi = map.runLen(row);
        while (lo < hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            const int64_t v = map.valueAt(row, mid);
            if (v < target) lo = mid + 1;
            else if (target < v) hi = mid;
            else return true;
        }
        return false;
    }

    /// @brief Monotonic wait epoch recorded when @p premiseId last gained a new wait.
    ///
    /// @details Returns `0` when @p premiseId has received no newly added wait
    ///          during this overlay's lifetime; otherwise returns the latest
    ///          `globalWaitEpoch` minted by `addWait` for @p premiseId.
    ///
    /// @param premiseId Interned missing-premise statement identifier.
    /// @return Zero if unchanged by `addWait`, else positive monotonic epoch.
    /// @invariant Pure read; allocates and mints nothing.
    int32_t waitEpochFor(int32_t premiseId) const {
        if (touchedPremises.empty()) return 0;
        const int32_t tId = touchedPremises.lookup(premiseId);
        return tId != 0 ? slots[tId - 1].waitEpoch : 0;
    }

    /// @brief Whether @p premiseId currently has at least one active wait key.
    ///
    /// @details Reads the overlay slot when @p premiseId was touched, otherwise
    ///          probes `mb.deferredOrWaiting` directly.
    ///
    /// @param mb        Owning logical block holding pre-drain waits.
    /// @param premiseId Interned missing-premise statement identifier.
    /// @return True iff at least one wait key is live for @p premiseId.
    /// @invariant Pure read; allocates and mints nothing.
    bool hasWaits(const Memory& mb, int32_t premiseId) const {
        if (!touchedPremises.empty()) {
            const int32_t tId = touchedPremises.lookup(premiseId);
            if (tId != 0) {
                const PremiseSlot slot = slots[tId - 1];
                return (slot.replaced ? slot.replacedHead != -1 : slot.existingRow != 0)
                    || slot.addedHead != -1;
            }
        }
        return !mb.deferredOrWaiting.empty() && mb.deferredOrWaiting.lookup(premiseId) != 0;
    }

    /// @brief View @p pair as a contiguous 16-byte span for `seenPairs` hashing.
    /// @details Relies on the contiguous `static_assert` layout of `WaitPairKey`.
    /// @param pair Packed deduplication key outliving the returned span.
    /// @return `StrSpan` covering all 16 bytes of @p pair.
    /// @invariant Pure read; allocates and mints nothing.
    static GL_FORCEINLINE StrSpan waitPairBytes(const WaitPairKey& pair) {
        return StrSpan(reinterpret_cast<const char*>(&pair), static_cast<int32_t>(sizeof(pair)));
    }

    /// @brief Register a previously untouched @p premiseId slot in `touchedPremises` and `slots`.
    /// @details Asserts slot-index density and increments `touchedExistingCount` when @p existingRow is non-zero.
    /// @param premiseId   Untouched missing-premise statement identifier.
    /// @param existingRow Existing row id in `Memory::deferredOrWaiting`, or `0` if new.
    /// @return Zero-based index of the newly allocated `PremiseSlot`.
    /// @invariant Zero heap allocation; preserves 1-based id to 0-based slot mapping.
    GL_FORCEINLINE int32_t mintPremiseSlot(int32_t premiseId, int32_t existingRow) {
        const int32_t mintedId = touchedPremises.mint(premiseId);
        assert(mintedId == slots.size() + 1
            && "DeferredOrWaitOverlay::mintPremiseSlot: touchedPremises id matches slot index");
        slots.push_back(PremiseSlot{ existingRow, -1, -1, 0, 0, false });
        if (existingRow != 0) ++touchedExistingCount;
        return mintedId - 1;
    }

    /// @brief Visit every live wait key stored inside an already resolved overlay @p slot.
    /// @details Emits either the unreplaced `mb.deferredOrWaiting` run or `slot.replacedHead`, followed by `slot.addedHead`.
    /// @tparam Fn      Callable accepting `int64_t waitKey`.
    /// @param mb       Owning logical block holding pre-drain waits.
    /// @param slot     Resolved overlay slot state.
    /// @param visitor  Callback invoked per live wait key.
    /// @return Nothing.
    /// @invariant Pure read; allocates and mints nothing.
    template <class Fn>
    GL_FORCEINLINE void visitSlotWaits(const Memory& mb, const PremiseSlot& slot, Fn&& visitor) const {
        if (!slot.replaced) {
            if (slot.existingRow != 0) {
                const int32_t runLength = mb.deferredOrWaiting.runLen(slot.existingRow);
                for (int32_t index = 0; index < runLength; ++index)
                    visitor(mb.deferredOrWaiting.valueAt(slot.existingRow, index));
            }
        } else {
            for (int32_t nodeIndex = slot.replacedHead; nodeIndex != -1; nodeIndex = nodes[nodeIndex].next)
                visitor(nodes[nodeIndex].key);
        }
        for (int32_t nodeIndex = slot.addedHead; nodeIndex != -1; nodeIndex = nodes[nodeIndex].next)
            visitor(nodes[nodeIndex].key);
    }

    /// @brief Collect, sort, and deduplicate all live wait keys for @p slot onto `arena`.
    /// @details Caller holds a `ScratchScope` over `arena` covering @p outBuffer lifetime.
    /// @param mb         Owning logical block holding pre-drain waits.
    /// @param slot       Resolved overlay slot state.
    /// @param rawScratch Reusable page-tier scratch vector cleared before filling.
    /// @param outBuffer  Receives the sorted deduplicated array on `arena`, or null when count is zero.
    /// @return Count of unique wait keys written to @p outBuffer.
    /// @invariant Zero heap allocation; preserves deterministic ascending key order.
    GL_FORCEINLINE int32_t sortUniqueSlotWaits(
            const Memory& mb, const PremiseSlot& slot,
            PagedVector<int64_t>& rawScratch, int64_t*& outBuffer) const {
        collectRawWaits(mb, slot, rawScratch);
        const int32_t rawCount = rawScratch.size();
        if (rawCount == 0) {
            outBuffer = nullptr;
            return 0;
        }
        int64_t* sortedBuffer = allocScratchArray<int64_t>(arena, rawCount);
        for (int32_t index = 0; index < rawCount; ++index) sortedBuffer[index] = rawScratch[index];
        std::sort(sortedBuffer, sortedBuffer + rawCount);
        outBuffer = sortedBuffer;
        const int32_t uniqueCount = static_cast<int32_t>(
            std::unique(sortedBuffer, sortedBuffer + rawCount) - sortedBuffer);
        assert(uniqueCount > 0
            && "DeferredOrWaitOverlay::sortUniqueSlotWaits: non-empty raw produces positive unique run");
        return uniqueCount;
    }

    /// @brief Visit every active wait key registered under @p premiseId.
    ///
    /// @details Emits either the surviving `mb.deferredOrWaiting` row (when
    ///          unreplaced) or the overlay's `replacedHead` list, followed by any
    ///          newly added `addedHead` nodes.
    ///
    /// @tparam Fn       Callable accepting `int64_t waitKey`.
    /// @param mb        Owning logical block holding pre-drain waits.
    /// @param premiseId Interned missing-premise statement identifier.
    /// @param fn        Visitor callback invoked per live wait key.
    /// @return Nothing.
    /// @invariant Reads overlay and `mb.deferredOrWaiting` only; caller must not
    ///            mutate @p premiseId inside @p fn.
    template <class Fn>
    void visitWaits(const Memory& mb, int32_t premiseId, Fn&& fn) const {
        const int32_t tId = touchedPremises.empty() ? 0 : touchedPremises.lookup(premiseId);
        if (tId == 0) {
            if (mb.deferredOrWaiting.empty()) return;
            const int32_t row = mb.deferredOrWaiting.lookup(premiseId);
            if (row == 0) return;
            const int32_t wN = mb.deferredOrWaiting.runLen(row);
            for (int32_t j = 0; j < wN; ++j) fn(mb.deferredOrWaiting.valueAt(row, j));
            return;
        }
        visitSlotWaits(mb, slots[tId - 1], fn);
    }

    /// @brief Stage a wait key @p key under missing premise @p premiseId.
    ///
    /// @details Deduplicates against any unreplaced sorted run in
    ///          `mb.deferredOrWaiting` via binary search and against the
    ///          premise's current overlay generation via `seenPairs`. Updates
    ///          `waitEpoch` iff @p key was not already present.
    ///
    /// @param mb        Owning logical block holding pre-drain waits.
    /// @param premiseId Interned missing-premise statement identifier.
    /// @param key       Packed `(exprId, scopeId)` waiting event key.
    /// @return True iff @p key was newly added; false if already present.
    /// @invariant Mints only into scratch state on `arena`; preserves set uniqueness.
    bool addWait(const Memory& mb, int32_t premiseId, int64_t key) {
        int32_t slotIdx = -1;
        PremiseSlot slot{};
        const int32_t tId = touchedPremises.empty() ? 0 : touchedPremises.lookup(premiseId);
        if (tId == 0) {
            const int32_t existingRow = mb.deferredOrWaiting.empty()
                ? 0 : mb.deferredOrWaiting.lookup(premiseId);
            if (existingRow != 0 && runContainsSorted(mb.deferredOrWaiting, existingRow, key))
                return false;
            slotIdx = mintPremiseSlot(premiseId, existingRow);
            slot = slots[slotIdx];
        } else {
            slotIdx = tId - 1;
            slot = slots[slotIdx];
            if (!slot.replaced && slot.existingRow != 0
                && runContainsSorted(mb.deferredOrWaiting, slot.existingRow, key))
                return false;
        }
        const WaitPairKey pair{ key, premiseId, slot.replaceCount };
        const StrSpan pairSpan = waitPairBytes(pair);
        if (seenPairs.lookup(pairSpan) != 0) return false;
        seenPairs.mint(pairSpan);
        const int32_t nodeIdx = nodes.size();
        nodes.push_back(WaitNode{ key, slot.addedHead });
        slot.addedHead = nodeIdx;
        slot.waitEpoch = ++globalWaitEpoch;
        slots.setAt(slotIdx, slot);
        return true;
    }

    /// @brief Replace the live wait set of @p premiseId with @p kept.
    ///
    /// @details Drops any prior unreplaced run or added list for @p premiseId,
    ///          bumps `replaceCount`, stores @p kept into `replacedHead`, and
    ///          seeds `seenPairs` with every kept element under the new epoch.
    ///
    /// @param mb        Owning logical block holding pre-drain waits.
    /// @param premiseId Interned missing-premise statement identifier.
    /// @param kept      Surviving wait keys (may be empty).
    /// @return Nothing.
    /// @invariant Mints only into scratch state on `arena`.
    void replaceWaits(const Memory& mb, int32_t premiseId, const PagedVector<int64_t>& kept) {
        const int32_t tId = touchedPremises.lookup(premiseId);
        const int32_t slotIdx = tId == 0
            ? mintPremiseSlot(premiseId, mb.deferredOrWaiting.empty()
                ? 0 : mb.deferredOrWaiting.lookup(premiseId))
            : tId - 1;
        PremiseSlot slot = slots[slotIdx];
        slot.replaced = true;
        slot.replaceCount += 1;
        slot.replacedHead = -1;
        slot.addedHead = -1;
        for (int32_t j = 0; j < kept.size(); ++j) {
            const int64_t wKey = kept[j];
            const int32_t nodeIdx = nodes.size();
            nodes.push_back(WaitNode{ wKey, slot.replacedHead });
            slot.replacedHead = nodeIdx;
            const WaitPairKey pair{ wKey, premiseId, slot.replaceCount };
            seenPairs.mint(waitPairBytes(pair));
        }
        slots.setAt(slotIdx, slot);
        anyReplaced = true;
    }

    /// @brief Gather the raw active waits for @p slot into @p rawOut.
    ///
    /// @details Resets @p rawOut keeping its pages and appends all live waits
    ///          from either `mb.deferredOrWaiting` or `replacedHead`, plus
    ///          `addedHead`.
    ///
    /// @param mb     Owning logical block holding pre-drain waits.
    /// @param slot   Slot state to read.
    /// @param rawOut Destination page-tier scratch vector.
    /// @return Nothing.
    /// @invariant Pure read into @p rawOut; allocates no heap memory.
    void collectRawWaits(const Memory& mb, const PremiseSlot& slot,
        PagedVector<int64_t>& rawOut) const {
        rawOut.resetKeepingPages();
        visitSlotWaits(mb, slot, [&](int64_t waitKey) { rawOut.push_back(waitKey); });
    }

    /// @brief Persist all accumulated wait additions and prunings into
    ///        `mb.deferredOrWaiting`.
    ///
    /// @details Fast-paths when at most two existing premises were modified and
    ///          no existing premise became empty by issuing targeted `assignSet`
    ///          calls (all new keys append in `O(1)` without CSR shifts). When
    ///          more than two existing keys changed or any existing key became
    ///          empty, performs one linear rebuild into `mb.deferredOrWaiting`
    ///          via `resetToFresh()` + sorted `assignSet`, guaranteeing zero
    ///          empty runs and no `O(N^2)` CSR tail shifts or repeated index
    ///          rebuilds.
    ///
    /// @param mb Owning logical block whose `deferredOrWaiting` is updated.
    /// @return Nothing.
    /// @invariant Every surviving key holds a non-empty strictly ascending wait
    ///            set identical to incremental `eraseSet` + `insertSorted`.
    void flushTo(Memory& mb) {
        if (touchedPremises.empty()) return;
        const int32_t touchedN = touchedPremises.count();
        bool anyEmptied = false;
        if (anyReplaced) {
            for (int32_t t = 0; t < touchedN; ++t) {
                const PremiseSlot& slot = slots[t];
                if (slot.existingRow != 0 && slot.replaced
                    && slot.replacedHead == -1 && slot.addedHead == -1) {
                    anyEmptied = true;
                    break;
                }
            }
        }
        PagedVector<int64_t> raw(&arena, &dirty);
        if (touchedExistingCount <= 2 && !anyEmptied) {
            for (int32_t tId = 1; tId <= touchedN; ++tId) {
                const int32_t premiseId = touchedPremises.keyAt(tId);
                ScratchScope sortScope(arena);
                int64_t* sortedBuffer = nullptr;
                const int32_t uniqueCount = sortUniqueSlotWaits(mb, slots[tId - 1], raw, sortedBuffer);
                if (uniqueCount == 0) continue;
                mb.deferredOrWaiting.assignSet(premiseId, sortedBuffer, uniqueCount);
            }
            return;
        }
        PagedVector<int32_t> newKeys(&arena, &dirty);
        PagedVector<int32_t> newRunLens(&arena, &dirty);
        PagedVector<int64_t> newVals(&arena, &dirty);
        int32_t maxRunLen = 0;
        const auto emitSlot = [&](int32_t premiseId, const PremiseSlot& slot) {
            ScratchScope sortScope(arena);
            int64_t* sortedBuffer = nullptr;
            const int32_t uniqueCount = sortUniqueSlotWaits(mb, slot, raw, sortedBuffer);
            if (uniqueCount == 0) return;
            newKeys.push_back(premiseId);
            newRunLens.push_back(uniqueCount);
            for (int32_t index = 0; index < uniqueCount; ++index) newVals.push_back(sortedBuffer[index]);
            if (uniqueCount > maxRunLen) maxRunLen = uniqueCount;
        };
        const int32_t existingN = mb.deferredOrWaiting.count();
        for (int32_t id = 1; id <= existingN; ++id) {
            const int32_t premiseId = mb.deferredOrWaiting.decodeKey(id);
            const int32_t tId = touchedPremises.lookup(premiseId);
            if (tId == 0) {
                const int32_t rl = mb.deferredOrWaiting.runLen(id);
                assert(rl > 0 && "DeferredOrWaitOverlay::flushTo: surviving wait runs are non-empty");
                newKeys.push_back(premiseId);
                newRunLens.push_back(rl);
                for (int32_t j = 0; j < rl; ++j)
                    newVals.push_back(mb.deferredOrWaiting.valueAt(id, j));
                if (rl > maxRunLen) maxRunLen = rl;
            } else {
                emitSlot(premiseId, slots[tId - 1]);
            }
        }
        for (int32_t tId = 1; tId <= touchedN; ++tId) {
            const PremiseSlot slot = slots[tId - 1];
            if (slot.existingRow != 0) continue;
            emitSlot(touchedPremises.keyAt(tId), slot);
        }
        mb.deferredOrWaiting.resetToFresh();
        if (newKeys.empty()) return;
        ScratchScope flushScope(arena);
        int64_t* runBuf = allocScratchArray<int64_t>(arena, maxRunLen);
        int32_t valOff = 0;
        for (int32_t k = 0; k < newKeys.size(); ++k) {
            const int32_t len = newRunLens[k];
            for (int32_t j = 0; j < len; ++j) runBuf[j] = newVals[valOff + j];
            valOff += len;
            mb.deferredOrWaiting.assignSet(newKeys[k], runBuf, len);
        }
    }
};

/// @brief Rejected Source Replay operations for the proof algorithm.
/// @details Uses explicit peer interfaces while the supplied logical blocks retain storage and proof state.
class RejectedSourceReplay {
friend struct tests::RejectedSourceReplayFixture;
public:
/// @brief Bind inputs for rejected source replay.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param admissionPolicy Borrowed AdmissionPolicy interface or state; must outlive this component.
/// @param anchorInfo Borrowed anchor description of the batch; must outlive this component.
/// @param canonicalTemplates Borrowed CanonicalTemplateMatcher interface or state; must outlive this component.
/// @param canonicalizer Borrowed Canonicalizer interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param parameters Borrowed ProverParameters interface or state; must outlive this component.
/// @param rejectedSources Borrowed RejectedSourceMemory interface or state; must outlive this component.
/// @param admissionMemory Borrowed AdmissionMemory interface or state; must outlive this component.
/// @param caseLedger Borrowed CaseLedger interface or state; must outlive this component.
/// @param proofHistory Borrowed ProofHistory interface or state; must outlive this component.
/// @param watchProcessor Borrowed WatchProcessor interface or state; must outlive this component.
/// @param hashRuleClassifier Borrowed HashRuleClassifier (the install-time shape detectors an equality introduction's eager firing would read); must outlive this component.
/// @param caseProcessor Borrowed CaseProcessor (the implied-compact precheck and OR-release staging for refused builds); must outlive this component.
/// @return None; construction binds the supplied references.
RejectedSourceReplay(AdmissionPolicy& admissionPolicy, const ce::AnchorInfo& anchorInfo, CanonicalTemplateMatcher& canonicalTemplates, Canonicalizer& canonicalizer, const CompiledDefinitionRegistry& definitions, const ProverParameters& parameters, RejectedSourceMemory& rejectedSources, AdmissionMemory& admissionMemory, CaseLedger& caseLedger, ProofHistory& proofHistory, WatchProcessor& watchProcessor, HashRuleClassifier& hashRuleClassifier, CaseProcessor& caseProcessor)
    : admissionPolicy(admissionPolicy), anchorInfo(anchorInfo), canonicalTemplates(canonicalTemplates), canonicalizer(canonicalizer), definitions(definitions), parameters(parameters), rejectedSources(rejectedSources), admissionMemory(admissionMemory), caseLedger(caseLedger), proofHistory(proofHistory), watchProcessor(watchProcessor), hashRuleClassifier(hashRuleClassifier), caseProcessor(caseProcessor) {}

/// @brief Return the borrowed rejected-source storage interface bound at construction.
///
/// @details Allows cooperating pipeline components that hold a reference to
/// `RejectedSourceReplay` to perform source-map registrations and canonical
/// existence identity lookups through the shared `RejectedSourceMemory` component.
///
/// @return Mutable reference to the bound `RejectedSourceMemory` collaborator.
/// @invariant Zero allocation; never mutates block or replay state.
/// @see RejectedSourceMemory, IntegrationProcessor::promoteIntScopeRejectedParks.
RejectedSourceMemory& sourceMemory() { return rejectedSources; }

/// @brief Wake newly parked or rewritten sources against existing demand.
        /// @details A derived index maps prefix-stripped demand text to packed keys.
        /// Only matching keys enter the original decoded expression/scope sort;
        /// every wake retains the ordinary admission probe. An integration park
        /// is also woken at each double-marker key scope whose route-5 probe
        /// admits it (D-492), in decoded
        /// (template, scope) order.
        /// @param memoryBlock Owning memory block.
        /// @param algebraParks Concrete algebra keys to revisit.
        /// @param integrationParks Concrete integration keys to revisit.
        /// @param defer Whether an active canonical maintenance pass queues the parks.
        /// @param sharedTexts Optional caller scratch text set for deduplicating wakes.
        /// @param visitedAlgebra Optional caller scratch set of already-revisited algebra `(textId, scopeId)` pairs.
        /// @param visitedIntegration Optional caller scratch set of already-revisited integration `(textId, scopeId)` pairs.
        /// @return Void.
inline void wakeParkedExistencesAtExistingDemands(Memory& memoryBlock,
            const ColdHashSet<BytesKeyStore>& algebraParks,
            const ColdHashSet<BytesKeyStore>& integrationParks, bool defer = true,
            ColdHashSet<BytesKeyStore>* sharedTexts = nullptr,
            ColdHashSet<PodKeyStore<int64_t>>* visitedAlgebra = nullptr,
            ColdHashSet<PodKeyStore<int64_t>>* visitedIntegration = nullptr);

private:
/// @brief Coalesce a wake while canonical source and demand identities change.
        /// @details Outside maintenance the caller continues its ordinary immediate
        /// wake. During maintenance only logical template and scope keys are stored.
        /// @param mb Owning block.
        /// @param text Bare marked or ground wake template.
        /// @param validity Existing target scope.
        /// @param kind Algebra, integration, integration known-fact replay, or OR2 bit (1, 2, 4, or 8).
        /// @return True when queued, false when immediate wake processing applies.
bool queueCanonicalWake(Memory& mb, StrSpan text, StrSpan validity, int32_t kind) {
            assert(kind==1 || kind==2 || kind==4 || kind==8);
            auto& pending=mb.lbMemory.canonicalUses;
            if (!pending.deferWakes) return false;
            const NameId scope=mb.nameMap.lookup(validity);
            assert(scope!=0);
            const int64_t key=packStatementKey(mb.templateInterner.encode(text),scope);
            const int32_t* previous=pending.wakeKinds.find(key);
            pending.wakeKinds.upsert(key,kind | (previous==nullptr ? 0 : *previous));
            return true;
        }

public:
/// @brief Queue a rekeyed integration template so known statements replay into it after canonical maintenance.
        /// @details Records wake bit `4` under `(templateInterner.encode(bareKey), scopeId)` in `canonicalUses.wakeKinds`.
        ///          Runs only while `canonicalUses.deferWakes` is active (asserted); `drainCanonicalWakes` replays
        ///          matching already-known statements at @p validityName once all canonical rewrites settle.
        /// @param bareKey      Rewritten bare marker-form integration key (no `u_` prefixes).
        /// @param mb           Owning logical block with active canonical maintenance pass.
        /// @param validityName Registered target scope spelling.
        /// @return Nothing.
        /// @invariant Asserts `mb.lbMemory.canonicalUses.deferWakes` and that `queueCanonicalWake` accepts the entry.
        /// @see queueCanonicalWake, drainCanonicalWakes, replayKnownStatementsForIntegrationKeys.
void queueIntegrationKnownReplay(StrSpan bareKey, Memory& mb, StrSpan validityName) {
            assert(mb.lbMemory.canonicalUses.deferWakes
                && "queueIntegrationKnownReplay: runs inside a canonical maintenance pass");
            const bool queued = queueCanonicalWake(mb, bareKey, validityName, 4);
            assert(queued && "queueIntegrationKnownReplay: wake queue must accept entry");
            (void)queued;
        }

/// @brief Release coalesced wakes after the complete canonical maintenance pass.
        /// @details Source-last matches are collected against settled demand keys.
        /// Wakes run in decoded template and scope order with original kind priority;
        /// the queue is detached first so ordinary arrivals can wake immediately.
        /// After parked-source wakes complete, rekeyed integration keys queued via
        /// `queueIntegrationKnownReplay` (bit 4) replay matching already-known flat
        /// statements at the key's scope into `admissionMapIntegration`.
        /// @param mb Owning block with an active maintenance pass.
        /// @return Nothing.
        /// @invariant Obsolete rule removal and all source/demand re-keying precede this call.
        /// @see queueIntegrationKnownReplay, replayKnownStatementsForIntegrationKeys.
void drainCanonicalWakes(Memory& mb);

private:
/// @brief Replay already-known flat statements matching rekeyed integration keys into `admissionMapIntegration`.
        /// @details Builds a `KnownCoreIndex` once over `mb.intKnownStatements`, filters to statements sharing each
        ///          key's scope, polarity, core predicate, and arity with canonically matching fixed slots and
        ///          consistent `marker` slots (`pi_` matches any argument), deduplicates matched statements, sorts
        ///          them in ascending known-statement id order, and delivers each live statement through
        ///          `AdmissionMemory::updateAdmissionMapIntegrationNoDrain` (or `updateAdmissionMapIntegration` when
        ///          no work queue is active).
        /// @param mb       Owning logical block after canonical wakes detached `deferWakes`.
        /// @param keyRun   Array of packed `(templateId, scopeId)` bare integration keys whose key text changed.
        /// @param keyCount Number of entries in @p keyRun.
        /// @return Nothing.
        /// @invariant Does not modify `rejectedMapIntegration`; snapshots `StatementKey` ids before any replay write.
        /// @see queueIntegrationKnownReplay, drainCanonicalWakes, KnownCoreIndex.
void replayKnownStatementsForIntegrationKeys(Memory& mb, const int64_t* keyRun, int32_t keyCount);

struct ReplayVisit;

/// @brief Reject parked-source searches with no possible admission route.
        ///
        /// @details This is a conservative negative filter. Algebra reads local
        /// and ancestor demands at the target scope and preserves standalone
        /// single-input operator admission. Integration reads the prefixed
        /// instruction keys visible at the scope — owned there or at a strict
        /// ancestor (`AdmissionMemory::integrationDemandVisible`, or in an
        /// induction step block with a visit cache `populateRoute3Matches`;
        /// D-572), a key whose every instruction is served
        /// (`AdmissionMemory::instructionGoalServed`) counting as no demand in
        /// every block — and the exact-scope ordinary
        /// admission set, then the double-marker keys at the scope and its
        /// ancestors (route 5), then route 7, the value of a single-valued
        /// function at the weak step's index
        /// (`AdmissionMemory::stepFunctionValueAdmits`), which reads facts,
        /// not demands. A positive answer leaves every source-specific
        /// budget and replay check intact. Deferred canonical wakes are queued
        /// before this filter is called.
        /// @param mb Owning block and current demand indexes.
        /// @param key Caller-owned concrete marked key, stable across cache updates.
        /// @param validity Caller-owned interned target scope spelling.
        /// @param integration Select the integration rather than algebra route.
        /// @param visit Optional per-visit replay cache reused across exact and ancestor probes.
        /// @return False only when the existing replay predicate cannot admit a source.
        /// @invariant Ancestor demand is visible through the ordinary algebra
        ///            route and the double-marker route; the integration
        ///            instruction route reads, beyond its own scope, the
        ///            serving owner of an OR case
        ///            (`AdmissionMemory::ancestorDemandOwner`); the integration
        ///            admission set stays exact-scope.
        /// @see queueParkedExistence, revisitRejected2, revisitRejectedIntegration2.
inline bool hasPotentialParkedDemand(Memory& mb, StrSpan key,
                StrSpan validity, bool integration, ReplayVisit* visit = nullptr);

/// @brief The read-only probe results of one parked-source visit.
        ///
        /// @details
        /// A visit is one seam's walk over the parked records that one marked
        /// key reaches at one target scope through one rejected map
        /// `revisitRejected2`, `releaseAncestorRejectedImpl<false>`,
        /// `revisitRejectedIntegration2`, `releaseAncestorRejectedImpl<true>`,
        /// one park key of `recheckMarkedPremiseGroups`). Its records share the
        /// recursion-values (`gates.recursionValues == true`) algebra admission
        /// answer when their generation and secondary count agree, and the
        /// parked-record depth minimum when their canonical source, park scope
        /// and construction mask agree. Non-recursion-values algebra probes
        /// (`!gates.recursionValues`) consult each parked source's own expression
        /// via D-782 (`chainHoldsOriginal`) and are therefore never cached across
        /// distinct parked sources. A reused answer equals the recomputed one because
        /// the inputs of both probes stay fixed during the visit. The target scope is interned
        /// before the visit (`hasPotentialParkedDemand` asserts it;
        /// `recheckMarkedPremiseGroups` decodes it from the NameMap). The first
        /// algebra probe initializes the classes of the target and its
        /// ancestors itself (`CanonicalTemplateMatcher::canonicalAdmissionText`),
        /// and each call initializes them before its scan
        /// (`Canonicalizer::initializeCanonicalScope`), so no reuse crosses an
        /// initialization. The source index is built before the first scan
        /// (`RejectedSourceMemory::ensureExistenceSourceLookup`). The NameMap
        /// mints of a visit (`queueParkedExistence`, `queueSourceReplay`,
        /// `RejectedSourceMemory::canonicalExistenceId`) only add ids. Apart
        /// from that initialization and the first build of the source index,
        /// nothing in a visit writes admission records, classes, parked maps
        /// or the source index; its receipts and their use index, pending
        /// depths, mail and history are read by neither probe.
        ///
        /// @invariant Bound to one key, one target scope and one map
        ///            (asserted by `queueParkedExistence`); it ends with its seam.
struct ReplayVisit {
            /// Cache capacity for direct per-generation algebra admission answers.
            static constexpr int32_t kCachedGenCap = 16;
            /// Inline capacity for pre-filtered route-3 visible demand keys per visit.
            static constexpr int32_t kInlineRoute3Matches = 64;
            /// The marked key every record of the visit is asked for.
            StrSpan key;
            /// The target scope of the visit.
            StrSpan target;
            /// Whether the visit walks the integration map.
            bool integration = false;
            /// One parked-record minimum: the packed canonical source and park
            /// scope (0 for none) and the minimum integration depth.
            struct Depth { int64_t sourceScope = 0; int32_t value = 0; };
            /// The last minimum per construction mask (index mask - 1).
            Depth minimum[3]{};
            /// The generation of the last `gates.recursionValues` algebra probe
            /// (-1 for none, fallback for generation >= `kCachedGenCap`).
            int32_t generation = -1;
            /// The secondary count of the last `gates.recursionValues` algebra probe.
            int32_t secondary = -1;
            /// The answer of the last `gates.recursionValues` algebra probe.
            bool admitted = false;
            /// Whether visit-invariant fields below have been initialized.
            bool initialized = false;
            /// Non-minting NameId of `target` (0 if un-interned).
            NameId targetId = 0;
            /// Whether `target` mints no witness (`ScopeSyntax::mintsNoWitness`).
            bool targetRestricted = false;
            /// Number of `marker` occurrences in `key`.
            int32_t markerOccurrences = 0;
            /// Key pattern occurrences plus `markerOccurrences`.
            int32_t keySecondaryCount = 0;
            /// Max iteration number extracted from `key`.
            int32_t keyMaxIteration = 0;
            /// Cached `gates.recursionValues` algebra admission per generation (-1 unset, 0 false, 1 true).
            int8_t algebraAdmitted[kCachedGenCap]{};
            /// Cached source-independent route-3 answer when `recursionAuxyImplId == 0`.
            int8_t route3PlainAdmitted = -1;
            /// Number of cached route-3 matches (-1 uncomputed, -2 overflowed, >=0 cached).
            int32_t route3MatchCount = -1;
            /// Cached route-4 (`admissionSetIntegration`) answer (-1 unset, 0/1).
            int8_t route4Admitted = -1;
            /// Cached route-5 (`isAdmittedIntegrationDouble`) answer per `strongDemands`.
            int8_t route5Admitted[2] = {-1, -1};
            /// Cached route-7 (`stepFunctionValueAdmits`) answer (-1 unset, 0/1).
            int8_t route7Admitted = -1;
            /// Cached route-3 keys passing `matchingVisibleIntegrationDemands` & `strongStepKeyAdmits`, none served.
            int64_t route3Matches[kInlineRoute3Matches]{};
            /// Scratch arena backing overflow route-3 matches.
            ScratchArena* route3Arena = nullptr;
            /// Overflow array of route-3 visible demand keys on `route3Arena`.
            int64_t* route3ExtraMatches = nullptr;
            /// Per-visit route-6 (`markedGroupAdmits`) ready group cache.
            MarkedGroupVisitCache markedGroupCache{};
        };

/// @brief Queue one demanded existence for ordinary internal-mail absorption.
        /// @details Admission is probed without effects. A target scope that
        /// mints no witness (`ScopeSyntax::mintsNoWitness`: at or below a
        /// restricted scope or the block's step-head scope) queues nothing, as
        /// the split there admits nothing. Completed source/scope
        /// constructions and already queued constructions are deduplicated. The
        /// ancestor record stays available to other demanding scopes. The
        /// algebra admission answer and the parked-record depth minimum are
        /// reused from @p visit for the same inputs; the depth scan skips a
        /// record that cannot lower the running minimum and stops at 0, the
        /// lower bound of every saved depth. The scan reads the canonical
        /// identities of the parked source and of the records it compares
        /// through `RejectedSourceMemory::parkedSourceIdentity` (the identity
        /// cache of D-814 when one is bound).
        /// @param mb Owning memory block.
        /// @param key Concrete marked demand key.
        /// @param source Parked source record.
        /// @param parkValidity Source scope.
        /// @param targetValidity Demanding scope.
        /// @param integration Whether this is an integration demand index.
        /// @param visit Probe results of this key, target scope and map.
        /// @return Whether new replay work was queued.
inline bool queueParkedExistence(Memory& mb, StrSpan key,
            const RejectedValueBlobView& source, StrSpan parkValidity,
            StrSpan targetValidity, bool integration, ReplayVisit& visit);

public:
/// @brief Queue one existence source for ordinary internal-mail replay at
        ///        a scope — the shared tail of every source replay.
        ///
        /// @details
        /// Marks the construction kinds @p available as pending in the
        /// source's receipt at @p targetValidity (bits `available << 2`, the
        /// relay bit 16 following @p flags bit 8), deposits the source on the
        /// replay mail (`Memory::replayMailDuringAbsorb` while an absorb
        /// runs, `sameIterationInternalMail` otherwise) with its level run and
        /// a disintegration signal carrying the OR permission (@p flags bit 4),
        /// @p iteration and @p replayDepth, and marks the burst mutated. With
        /// history on, the deposit cites the source at @p parkValidity: a
        /// `zoom in` origin when the scopes differ, otherwise the source's own
        /// origin records copied onto the mail.
        ///
        /// @param mb             Owning block.
        /// @param existence      Source existence text (stable across mints
        ///                       into the NameMap, origin interner and mail).
        /// @param parkValidity   Scope where the source is known.
        /// @param targetValidity Scope that replays the source (the park scope
        ///                       or one below it).
        /// @param available      Construction kinds to replay (bit 1 algebra,
        ///                       bit 2 integration), nonzero.
        /// @param flags          Park-layout flags (4 OR disintegration
        ///                       allowed, 8 inherited relay source).
        /// @param iteration      Witness generation of the replayed source.
        /// @param levels         Ascending level run of the source.
        /// @param levelCount     Length of @p levels.
        /// @param replayDepth    Integration depth the replay assigns.
        /// @return Void.
        /// @invariant Mints the source and target into the NameMap only when new.
        /// @see queueParkedExistence, replayTrialSource.
void queueSourceReplay(Memory& mb, StrSpan existence, StrSpan parkValidity,
            StrSpan targetValidity, int32_t available, int32_t flags, int32_t iteration,
            const int* levels, int32_t levelCount, int32_t replayDepth) {
            assert(available != 0 && (available & ~3) == 0
                && "queueSourceReplay: replays a nonempty set of construction kinds");
            const NameId expressionId = mb.nameMap.encode(existence);
            const NameId scopeId = mb.nameMap.encode(targetValidity);
            const int64_t receiptKey = packOriginKey(expressionId, scopeId);
            const int32_t* saved = mb.existenceReplays.find(receiptKey);
            const int32_t state = saved ? *saved : 0;
            ColdMail& replayMail = activeReplayMail(mb);
            int32_t queued = state | (available << 2);
            if ((flags & 8) == 0) queued &= ~16;
            else if ((state & 12) == 0) queued |= 16;
            rejectedSources.writeExistenceState(mb, receiptKey, queued);
            insertInternalStatement(replayMail, mb.nameMap,
                existence, targetValidity, levels, levelCount);
            replayMail.setDisintegrationSignal(
                packOriginKey(expressionId, scopeId), false,
                (flags & 4) != 0, iteration, false, false, replayDepth);
            mb.mutatedThisBurst = true;
            if (parameters.trackHistory) {
                const int cap = maxOriginsCap();
                if (!equalSpans(parkValidity, targetValidity)) {
                    const OriginDep dependency{existence, parkValidity};
                    addInternalMailOrigin(replayMail, mb.originInterner, existence,
                        targetValidity, OriginTag::zoomIn, &dependency, 1, cap);
                    // The replayed source rides the internal mail, never the
                    // delta `fillMailOut` walks, while what is derived from it
                    // reaches the descendants; they must resolve its citation
                    // here (I-64 exception).
                    mb.addMailOutOrigin(existence, targetValidity, OriginTag::zoomIn, &dependency, 1, cap);
                } else {
                    // Ordinary absorption requires the source's paired history.
                    // Internal mail and local origins share the origin interner.
                    int64_t originKey = 0;
                    const bool hasKey = lookupOriginKey(mb.originInterner,
                        existence, parkValidity, originKey);
                    assert(hasKey);
                    const int32_t originId = mb.exprOriginMap.lookup(originKey);
                    assert(originId != 0 && mb.exprOriginMap.runLen(originId) > 0);
                    ScratchArena& arena = workerGenScratch();
                    ScratchScope historyFrame(arena);
                    for (int32_t r = 0; r < mb.exprOriginMap.runLen(originId); ++r) {
                        int32_t length = 0;
                        const char* bytes = mb.exprOriginMap.peekRecordBytes(originId, r, length, arena);
                        const IdOriginBlobView view = viewIdOriginBlob(bytes, length);
                        int64_t dependencies[ExecutionParameters::kMaxOriginDeps];
                        assert(view.depN <= ExecutionParameters::kMaxOriginDeps);
                        for (int32_t i = 0; i < view.depN; ++i)
                            dependencies[i] = idOriginDepAt(view, i);
                        addMailOriginRecord(replayMail.origins_, originKey,
                            view.tag, dependencies, view.depN, cap);
                    }
                }
            }
        }

/// @brief Replay a promoted integration trial's source at its parent scope
        ///        (D-481).
        ///
        /// @details
        /// The parent is the trial scope's NameMap parent. The source's level
        /// run is read at the nearest scope at or above the parent that
        /// stores it — the scope where the source is known, which the replay
        /// cites. When the source's integration construction at the parent is
        /// neither completed nor already pending (`existenceStateAt`), the
        /// construction is queued through `queueSourceReplay` with the trial's
        /// flags, generation and integration depth; the replayed source then
        /// meets the passed trial record, which admits the recorded witnesses
        /// under their recorded names, and the ordinary routes commit. A
        /// completed or pending construction needs no new replay.
        ///
        /// @param mb    Owning block.
        /// @param trial The passed trial record.
        /// @return True iff a replay was queued.
        /// @invariant Asserts that the source is known with levels at or above
        ///            the parent, and that the parent is a scope that mints
        ///            witnesses (`ScopeSyntax::mintsNoWitness` false: no trial
        ///            opens at or below a restricted or step-head scope).
        /// @see ImplicationSubproofs::drainIntegrationTrials, queueSourceReplay.
bool replayTrialSource(Memory& mb, const IntegrationTrialRec& trial) {
            assert(trial.status == IntegrationTrialRec::kPassed
                && "replayTrialSource: only a passed trial replays its source");
            const NameId parent = mb.nameMap.parentOf(trial.trialScope);
            assert(parent != 0 && "replayTrialSource: a trial scope has a parent");
            // A trial opens only where witnesses are minted, never at or below
            // the step-head scope (D-1014).
            assert(!gl::ScopeSyntax::mintsNoWitness(mb.nameMap, parent, mb.stepHeadContradictionScope)
                && "replayTrialSource: no trial source replays into a scope that mints no witness");
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            const ScratchString source = copyDecodedNameToScratch(mb.nameMap, trial.source, strings);
            const ScratchString parentValidity = copyDecodedNameToScratch(mb.nameMap, parent, strings);
            const NameId canonical = rejectedSources.canonicalExistenceId(mb, StrSpan(source), parent);
            const int32_t aggregate = rejectedSources.existenceStateAt(mb, canonical, parent);
            const int32_t available = 2 & ~(aggregate | (aggregate >> 2));
            if (available == 0) return false;
            // The source is known at the parent, or at an ancestor when it
            // reached the parent as a replay of an ancestor's park.
            NameId known = parent;
            int32_t run = 0;
            while (known != 0) {
                run = lookupStatementLevels(mb.intStatementLevelsMap, mb.nameMap, StrSpan(source),
                    mb.nameMap.decodeView(known));
                if (run != 0) break;
                known = mb.nameMap.parentOf(known);
            }
            assert(run != 0 && "replayTrialSource: the source is known with levels at or above the parent");
            const int32_t levelCount = mb.intStatementLevelsMap.runLen(run);
            assert(levelCount <= 256);
            int levels[256];
            for (int32_t i = 0; i < levelCount; ++i) levels[i] = mb.intStatementLevelsMap.valueAt(run, i);
            const ScratchString knownValidity = copyDecodedNameToScratch(mb.nameMap, known, strings);
            queueSourceReplay(mb, StrSpan(source), StrSpan(knownValidity), StrSpan(parentValidity),
                available, trial.flags, trial.generation, levels, levelCount, trial.integrationDepth);
            return true;
        }

/// @brief Wake the `rejectedMap` cohorts an admission key gain can
        ///        satisfy — the exact-scope cohort (erased, revived at the
        ///        key's scope) and every cohort parked at a strict ANCESTOR
        ///        scope (kept, released into the key's scope).
        ///
        /// @details
        /// Two paths on one key gain, both gated by the same two revival
        /// budgets (secondary-variable count and iteration depth of
        /// `markedExpr`):
        /// 1. **Exact scope.** The cohort parked under
        ///    `(markedExpr, validityName)` is snapshotted, erased, and every
        ///    record mailed on `sameIterationInternalMail` at `validityName`
        ///    through the `equality1` self-source revival door — unchanged.
        /// 2. **Ancestor scopes.** @ref releaseAncestorRejectedImpl (`Integration == false`) — a park at
        ///    a strict ancestor of `validityName` holds a product that is
        ///    valid at `validityName` too; the demand lives only here, so the
        ///    product is released INTO `validityName` and the ancestor's park
        ///    is left in place for the next scope that asks
        ///    (`D-341`).
        ///
        /// @param markedExpr   The admission template that gained a key
        ///                     (bare marker form).
        /// @param memoryBlock  The owning LB.
        /// @param validityName The key's validity scope.
        /// @return (void)
        /// @invariant Probes never mint (I-89); the ancestor path is
        ///            mail-only and cannot re-enter.
        /// @see releaseAncestorRejectedImpl, revisitRejectedIntegration2 — the
        ///      integration twin; drainAdmissionKeysAlgebra,
        ///      updateAdmissionMapRecursion, applyEquivalenceClassToAdmissionMap
        ///      and the D-243 park-side probe — the seams.
void revisitRejected2(StrSpan markedExpr,
            Memory& memoryBlock,
            StrSpan validityName);

public:
/// @brief Whether a source is parked under the key that
///        `revisitRejected2(markedExpr, mb, validityName)` reads, so that the
///        wake would hand it the demand
///        (D-1041).
///
/// @details
/// The read side of `revisitRejected2` (`revisitRejectedImpl<false>`)
/// without its effects. It refuses, as the wake's prefilter
/// `hasPotentialParkedDemand` does, a key whose iteration number exceeds
/// `maxIterationNumberVariable`; the prefilter's other part, a demand for the
/// key at the scope or an ancestor, is the entry its caller writes before the
/// wake, so it is not asked. Like the wake it reads nothing more when
/// `rejectedMap` is empty. It then looks the key up in `rejectedMap` exactly
/// as the wake does: through
/// `CanonicalTemplateMatcher::matchingCanonicalTemplates` over
/// `algebraParkMatches`, at the scope itself (owned there, compared there, as
/// `replayParkedScopes`), then at every strict ancestor
/// (`ScopeSyntax::copyStrictAncestorSpans`, owned at the ancestor, compared at
/// the scope, as `releaseAncestorRejectedImpl`). It answers true at the first
/// matched key whose run holds a record. A scope below @p validityName is not
/// read. The per-record checks of the replay (`queueParkedExistence`:
/// budgets, the admission probe, the deduplication of constructions) are not
/// part of the answer, and a wake that canonical maintenance defers
/// (`queueCanonicalWake`) reads the same key later.
///
/// @param markedExpr   The bare marked key (span over a stable buffer).
/// @param mb           The owning block.
/// @param validityName The key's scope, registered in the block's name map.
/// @return True iff a record is parked under the key at the scope or a strict
///         ancestor of it.
/// @invariant Replays, erases and queues nothing and writes no proof state:
///            `rejectedMap`, the admission maps, the mails, the name map and
///            the value interner are unchanged. Like the wake's own match it
///            may extend the derived match index `algebraParkMatches` (and
///            intern the canonical forms it records) when a class at the scope
///            makes the query depend on it. Allocates nothing on the heap.
/// @see revisitRejected2, revisitRejectedImpl, replayParkedScopes,
///      releaseAncestorRejectedImpl, hasPotentialParkedDemand,
///      IntegrationProcessor::markedCompoundPremiseConstruction — the caller.
bool sourceParkedUnderKey(StrSpan markedExpr, Memory& mb, StrSpan validityName);

/// @brief Iterate grounded conjunction refuters of a prepared `and` entity leaf.
/// @details Binds @p andEntity parameters to @p leafSpan arguments once and calls @p onRefuter
///          with each renamed refuter span, stopping early when @p onRefuter returns `true`.
/// @tparam VisitFn   Callable `bool(StrSpan refuterSpan)`.
/// @param andEntity  Prepared `EntityCategory::And` definition owning `conjunctionRefutations`.
/// @param leafSpan   Positive flat `and` atom text to bind against @p andEntity.
/// @param onRefuter  Callback invoked per grounded refuter; returning `true` stops iteration.
/// @return `true` iff @p onRefuter returned `true` for some refuter.
/// @invariant Zero heap allocation; mints nothing.
/// @see disjunctLeafRefutedOnChain, registerOrRefutationWaits.
template <class VisitFn>
static GL_FORCEINLINE bool forEachConjunctionRefuter(
        const StaticLogicalEntity& andEntity, StrSpan leafSpan, VisitFn&& onRefuter) {
    StrSpan andParams[ExecutionParameters::MAX_ARITY];
    StrSpan leafArgs[ExecutionParameters::MAX_ARITY];
    int32_t andCount = 0;
    if (!bindDemandBuiltEntityArgs(andEntity, leafSpan, andParams, leafArgs, andCount)) return false;
    for (const auto& row : andEntity.conjunctionRefutations) {
        char refuterBuffer[kDemandBuiltTextCap];
        int32_t refuterLength = 0;
        if (demandBuiltRename(row.first, andParams, leafArgs, andCount, true,
                refuterBuffer, kDemandBuiltTextCap, refuterLength)) {
            if (onRefuter(StrSpan(refuterBuffer, refuterLength))) return true;
        }
    }
    return false;
}

/// @brief Instantiate a `CaseDemand` trigger disjunct and format its direct complement.
/// @details Populates @p leafBuffer with the instantiated atom, parses its polarity and predicate core,
///          asserts flat-atom syntax, and writes its direct complement into @p complementBuffer when positive.
/// @param rule                Matched demand-built OR-headed rule.
/// @param triggerIndex        Index of the `CaseDemand` trigger inside @p rule.
/// @param values              Matched bound-variable values (non-null, asserted).
/// @param leafBuffer          Output buffer of size `kDemandBuiltTextCap` (non-null, asserted).
/// @param complementBuffer    Output buffer of size `kDemandBuiltTextCap + 1` (non-null, asserted).
/// @param outLeafSpan         Receives the instantiated leaf span aliasing @p leafBuffer.
/// @param outLeafNegated      Receives `true` iff the leaf is negated.
/// @param outLeafCore         Receives the predicate core span aliasing @p leafBuffer.
/// @param outDirectComplement Receives the direct complement span.
/// @return Nothing.
/// @invariant Zero heap allocation; asserts flat-atom trigger shape.
/// @see orRefutationLeavesAtMostOneDisjunct, registerOrRefutationWaits.
static void parseCaseDemandLeaf(
        const DemandBuiltRule& rule, int32_t triggerIndex, const StrSpan* values,
        char* leafBuffer, char* complementBuffer,
        StrSpan& outLeafSpan, bool& outLeafNegated, StrSpan& outLeafCore, StrSpan& outDirectComplement);

/// @brief Test whether an instantiated `CaseDemand` disjunct is refuted on @p targetScope's chain.
/// @details Checks @p directComplement (and its swapped equality twin) first; for positive atoms whose
///          compiled entity is a prepared `and` compact, stores it in @p outAndEntity and scans its
///          grounded conjunction refuters.
/// @param memoryBlock      Owning logical block.
/// @param targetScope      Event scope `NameId`.
/// @param ancestorCount    Precomputed `memoryBlock.nameMap.ancLen(targetScope)`.
/// @param leafSpan         Instantiated disjunct atom text.
/// @param leafNegated      Whether @p leafSpan begins with `'!'`.
/// @param leafCore         Predicate core span of @p leafSpan.
/// @param directComplement Direct complement spelling of @p leafSpan.
/// @param registry         Read-only compiled definition registry.
/// @param outAndEntity     Set to the prepared `and` entity when checked, otherwise `nullptr`.
/// @return `true` iff the disjunct is refuted at or above @p targetScope.
/// @invariant Zero heap allocation; read-only on @p memoryBlock.
/// @see forEachConjunctionRefuter, orRefutationLeavesAtMostOneDisjunct, registerOrRefutationWaits.
static bool disjunctLeafRefutedOnChain(
        const Memory& memoryBlock, NameId targetScope, int32_t ancestorCount,
        StrSpan leafSpan, bool leafNegated, StrSpan leafCore, StrSpan directComplement,
        const CompiledDefinitionRegistry& registry, const StaticLogicalEntity*& outAndEntity);

private:
/// @brief Full per-LB registry reset for a PARKED or statement about
        ///        to be re-deposited — the ordis revival's "un-know".
        ///
        /// @details
        /// The local-statement sibling of
        /// @ref resetResentExpressionRegistries: the parked or statement was
        /// consumed flat at its first arrival and is a KNOWN (and local)
        /// statement of the LB, so a plain re-deposit would be dropped by
        /// the Site F ancestor dedup before the or consumption re-runs.
        /// This helper erases the statement's rows from every dedup
        /// registry INCLUDING the local statement vectors (which
        /// `resetResentExpressionRegistries`'s non-local contract excludes):
        /// `intStatementLevelsMap`, `intKnownStatements` (the known bit's
        /// row — the documented, maintainer-approved exception to the
        /// OR-only flag discipline of I-85, precedented by the CE
        /// teardown's full paired reset per I-58),
        /// `intEncodedStatements`, `intLocalEncodedStatements`, and
        /// `intLocalEncodedStatementsDelta`. The
        /// `intLocalEncodedStatementsSet` membership is left in place: the
        /// re-absorbed statement re-registers as local, and the set is a
        /// monotone locality index whose transient over-approximation is
        /// harmless (the row-bearing registries are the gates). History
        /// (`exprOriginMap`) is NOT touched (I-44, Rule 16).
        ///
        /// @param mb           Owning LB.
        /// @param original     The parked or statement's clean text.
        /// @param validityName The cohort parent scope.
        /// @return (void)
        /// @invariant Called only by @ref revisitRejectedOrdis2, immediately
        ///            before the mail re-deposit of the same statement.
        /// @see resetResentExpressionRegistries — the non-local sibling.
void resetParkedOrStatementRegistries(Memory& mb,
            StrSpan original,
            StrSpan validityName);

public:
/// @brief Wake the or heads filed in `rejectedMapOrdis2` under one
        ///        ground-text key — the ordis2 pair's rendezvous, fired by
        ///        the demand drain (D-267).
        ///
        /// @details
        /// Wakes cohorts parked in `rejectedMapOrdis2`, pointed at the
        /// index, whose keys are eligible disjuncts' clean GROUND texts —
        /// the demand map's own key language, so the wake is a plain key
        /// rendezvous with no product-template translation. It is called by
        /// the two demand writers, `drainAdmissionKeysOrdis2` and
        /// `AdmissionMemory::fileHypothesisOrDemand` (the induction
        /// hypothesis's missing expression, D-575),
        /// and by `drainCanonicalWakes` for a wake deferred during canonical
        /// maintenance. The algebra key-gain seams keep waking only the old
        /// map — different key language; a cross-probe would double-wake
        /// operator-application disjuncts whose old-map product template IS
        /// the disjunct text. Mechanics mirror the twin: non-minting template
        /// probe (a never-interned text was never filed — a defined miss),
        /// the DEDICATED `ordis2RevisitInProgress` guard, copy-before-erase
        /// snapshot onto gen-scratch, whole-key `eraseBlobIf`, per-record
        /// @ref resetParkedOrStatementRegistries un-know + mail re-deposit on
        /// `sameIterationInternalMail`, or on the running absorb's output
        /// channel (`Memory::replayMailDuringAbsorb`) when the wake comes from
        /// inside an absorb, whose own input clear would drop it (the
        /// `queueParkedExistence` routing); the absorb re-runs the FULL or
        /// consumption, whose route-(c) probe reads the freshly-drained
        /// demand and opens while preserving it for other sources. Entries
        /// under other keys stay; the cohort
        /// bootstrap guard makes stale wakes idempotent. A route-(c) probe
        /// removes a satisfied demand, and scope wipe cleans at discharge.
        /// A parked free disjunction (`DemandBuiltRuleRegistry::isFreeDisjunction`)
        /// opens only for an induction hypothesis demand
        /// (`CaseProcessor::inductionHypothesisDemandedAt`, D-727) or an
        /// open-goal rule demand (`CaseProcessor::goalRuleDemandedAt`,
        /// D-1224); without either, it
        /// stays filed under the key, verbatim, and a key holding only such
        /// disjunctions is left untouched.
        ///
        /// @param groundText   The demand's ground compound premise text
        ///                     (polarity verbatim, I-175).
        /// @param memoryBlock  The owning LB.
        /// @param validityName The demand key's validity scope
        ///                     (exact-validity matching, like the twin).
        /// @return (void)
        /// @invariant Never inserts into `rejectedMapOrdis2`; re-park
        ///            happens only through the re-consumption's own park
        ///            path.
        /// @see revisitRejected2 — the revival discipline;
        ///      drainAdmissionKeysOrdis2, AdmissionMemory::fileHypothesisOrDemand,
        ///      drainCanonicalWakes — the calling seams.
void revisitRejectedOrdis2(StrSpan groundText,
            Memory& memoryBlock,
            StrSpan validityName, int64_t selectedKey = 0);

/// @brief Revisit integration-parked existences matching @p markedKey at @p validityName.
/// @details Emits newly admitted constituents to `sameIterationInternalMail` without
/// calling `addExprToMemoryBlock` or erasing the admission key, and releases compatible
/// parked cohorts from strict ancestor scopes (`releaseAncestorRejectedImpl<true>`).
/// @param markedKey Marked integration key text.
/// @param memoryBlock Owning memory block.
/// @param validityName Target validity scope spelling.
/// @param demandKnown True when caller already confirmed a demand exists at @p validityName.
/// @return Nothing.
/// @invariant Probes never mint (I-89); consumes no admission entry (I-22).
/// @see revisitRejectedIntegration2, releaseAncestorRejectedImpl, revisitRejected2.
void revisitRejectedIntegration2(StrSpan markedKey,
            Memory& memoryBlock,
            StrSpan validityName,
            bool demandKnown = false);

/// @brief Decide at a rule's installation whether it is demand-built, and
///        register it when it is.
///
/// @details
/// The block's anchor arguments bound the sets and operators the criterion
/// admits; `analyzeDemandBuiltRule` applies the criterion to the rule text and
/// the compiled definitions. A demand-built rule is parsed into the
/// process-wide registry, once per rule text; the caller then records that the
/// block holds it instead of installing it
/// (D-596, D-632). An equality introduction's record also carries the
/// disintegration flags its eager firing would give its head
/// (D-815): the D-241 half of
/// `HashRuleInstaller::addToHashMemory` (an installed rule's justification
/// is `implication`, so only `HashRuleClassifier::isOrIntroInstall` decides)
/// and the route-(b) signal of the firing (D-32: a premise holds a `u_`
/// argument, I-184: `HashRuleClassifier::isSubsetExclusionInstall` does not
/// hold). The first registration of a rule text writes one `[demand built]`
/// line to the run diagnostics log.
///
/// @param memoryBlock The installing block.
/// @param rule        The expanded rule text.
/// @param carrier     The statement whose expansion produced it.
/// @return True when the rule is demand-built and must not be installed.
/// @invariant Mints nothing in the block; allocates nothing.
/// @see analyzeDemandBuiltRule, CompactRuleProcessor::installExpandedImplication.
bool deferDemandBuiltRule(Memory& memoryBlock, StrSpan rule, StrSpan carrier);

/// @brief Record the levels a block installs an equality introduction with.
///
/// @details
/// D-815. An equality introduction is a
/// rule of the block's own definitions: one text may reach several blocks
/// from different carriers, so its builds cannot take the registered
/// record's carrier for the rule's levels, as the anchor-level kinds do. When
/// the block first holds such a rule at a scope, the install's level run is
/// recorded under the rule's `expandedImplications` pair
/// (`Memory::equalityIntroductionLevels`): the levels its eager firing would
/// carry as the rule's own, with the non-derived tier `{-1}` left out as
/// `HashRuleInstaller::addToHashMemory` leaves it out (I-51). A rule of
/// another kind records nothing.
///
/// @param memoryBlock The installing block.
/// @param rule        The rule text just recorded as held (registered,
///                    asserted).
/// @param scope       The scope it is held at (its pair is minted, asserted).
/// @param levels      The install's ascending level run.
/// @param levelCount  Its length.
/// @return Nothing; replaces the pair's level run.
/// @invariant Mints nothing in the name spaces; a real level run never mixes
///            in the non-derived tier (asserted).
/// @see CompactRuleProcessor::installExpandedImplication, buildDemandedInstance.
void recordEqualityIntroductionLevels(Memory& memoryBlock, StrSpan rule, StrSpan scope,
            const int* levels, int32_t levelCount);

/// @brief Record the levels and held registry index for a newly held local
///        negated contrapositive rule.
///
/// @details
/// D-1164. Mirrors
/// `recordEqualityIntroductionLevels` into `Memory::negatedContrapositiveLevels`
/// and `Memory::heldNegatedContrapositiveRules` so a block's demand-side builds
/// carry the exact eager install levels (excluding `-1`, I-51) while keeping
/// `Memory::equalityIntroductionLevels` exclusive to `EqualityIntroduction`
/// rules and per-block trigger checks O(held). A rule of another kind records
/// nothing.
///
/// @param memoryBlock The installing block.
/// @param rule        The rule text just recorded as held (registered, asserted).
/// @param scope       The scope it is held at (its pair is minted, asserted).
/// @param levels      The install's ascending level run.
/// @param levelCount  Its length.
/// @return Nothing; updates `negatedContrapositiveLevels` and `heldNegatedContrapositiveRules`.
/// @invariant Mints nothing in `nameMap`; a real level run never mixes in `-1`
///            and ascends (asserted).
/// @see recordEqualityIntroductionLevels, CompactRuleProcessor::installExpandedImplication,
///      buildDemandedInstance.
void recordNegatedContrapositiveLevels(Memory& memoryBlock, StrSpan rule, StrSpan scope,
            const int* levels, int32_t levelCount);

/// @brief Stage the equality-introduction instances an OR premise of the
///        variable-copy check requests.
///
/// @details
/// D-815, the variable-copy event. The
/// variable-copy check (CNFE, `IntegrationProcessor::checkNecessityForEquality`)
/// determines an OR premise of a rule whose head can conclude a goal and
/// writes variable copies `(=[Y,Y_copy])` for the goal arguments the premise
/// repeats. For every registered equality introduction, in rule-text order,
/// whose head (`Goal` template) matches @p premise, each bound variable's
/// value that is a copied name is replaced by its copy, and the instance so
/// spelled is requested at @p validityName: minted, recorded in
/// `Memory::equalityIntroductionRequests` and staged for
/// `drainDeferredOrEvents`, which builds it once its equalities (each copy
/// equal to its original) are known on the chain. A value that is an
/// uncopied name (the check met its copy verdict but reused an equivalence
/// class, so no copy exists) makes no request: the instance would rest on a
/// reflexive equality. A request made before stays as it is.
///
/// @param memoryBlock  The owning block.
/// @param premise      The determined OR premise, `u_` prefixes removed.
/// @param copied       The goal arguments with a copy, bare names.
/// @param copies       Their copies, position for position.
/// @param copyN        Their number.
/// @param uncopied     The goal arguments whose copy verdict holds without
///                     a copy.
/// @param uncopiedN    Their number.
/// @param validityName The goal's scope (minted, asserted).
/// @return Nothing; writes the request set and the pending events.
/// @invariant Heap-free (stack buffers); mints the instance text only.
/// @see IntegrationProcessor::checkNecessityForEquality, drainDeferredOrEvents.
void requestEqualityIntroductions(Memory& memoryBlock, StrSpan premise, const StrSpan* copied,
            const StrSpan* copies, int32_t copyN, const StrSpan* uncopied, int32_t uncopiedN,
            StrSpan validityName);

/// @brief Request the reflexive instance of an equality introduction a
///        join batch's block newly holds.
///
/// @details
/// D-920. A join batch writes no
/// variable copies (D-863), so the variable-copy event of D-815 never comes;
/// reflexivity (D-864) takes its place. The reflexive instance gives every
/// bound variable of the rule the fixed name a premise `(=[l,r])` equates it
/// with: the premise's other side, which is not a bound variable of the rule
/// (spelled `u_<name>` in the rule, bare in the instance). For
/// `(>[1](=[1,u_9])(>[2](=[2,u_10])(or1[1,2,u_11,u_9,u_10])))` that is
/// `(or1[9,10,11,9,10])`, whose premises `(=[9,9])` and `(=[10,10])` hold by
/// reflexivity at the root of every chain. The instance is minted, recorded
/// in `Memory::equalityIntroductionRequests` at @p scope and staged for
/// `drainDeferredOrEvents`, which matches it against the rule's `Goal`
/// template and builds it through `buildDemandedInstance`, as it builds a
/// variable-copy request. No request is made in a hash batch (its
/// introductions are served by the copies), for a rule of another
/// demand-built kind, when a bound variable has no premise that equates it
/// with a fixed name or has two that equate it with different fixed names,
/// and when the same instance is already requested at @p scope.
///
/// @param memoryBlock The block that newly holds the rule.
/// @param rule        The rule text just recorded as held (registered,
///                    asserted).
/// @param scope       The scope the rule is held at (minted, asserted).
/// @return Nothing; writes the request set and the pending events.
/// @invariant Heap-free (stack buffers); mints the instance text only,
///            after the scope's id is in hand and every span it reads
///            (the registry's record) is stable (I-3).
/// @see CompactRuleProcessor::installExpandedImplication,
///      requestEqualityIntroductions, drainDeferredOrEvents, buildRuleInstance.
void requestReflexiveInstance(Memory& memoryBlock, StrSpan rule, StrSpan scope);

/// @brief Stage an equality-introduction instance with explicit bound values at
///        @p scopeId for deferred drain (D-996).
///
/// @details
/// Instantiates @p rule's head on stack storage from @p values, deduplicates
/// against `Memory::equalityIntroductionRequests` at @p scopeId, and on first
/// request mints the `(instance, scopeId)` key and appends it to
/// `Memory::pendingDeferredOrEvents` so `drainDeferredOrEvents` builds the OR
/// instance once its equality premises hold.
///
/// @param memoryBlock The owning logical block.
/// @param rule        Registered `DemandBuiltRule` of kind
///                    `DemandBuiltKind::EqualityIntroduction` (asserted).
/// @param values      Bound argument spans aligned with `rule.bound`
///                    (non-null, spans stable across `nameMap` mints per I-3).
/// @param scopeId     Minted target scope id (non-zero, asserted).
/// @return `true` iff this `(instance, scopeId)` request was newly staged.
/// @invariant Heap-free (stack storage only); idempotent per `(instance, scopeId)`.
/// @see requestEqualityIntroductions, requestReflexiveInstance,
///      drainDeferredOrEvents, IntegrationProcessor::demandGoalEqualityIntroductions.
bool stageEqualityIntroductionAtScope(Memory& memoryBlock, const DemandBuiltRule& rule,
    const StrSpan* values, NameId scopeId);

/// @brief Whether a rule that is not demand-built is an anchored theorem
///        rule with a positive OR head.
///
/// @details
/// The first half of the gated-copy criterion (D-728):
/// such a rule's original is left out of hash memory when it also holds a
/// fact premise (`gatesOrHeadedRule`). Theorem rules only: the rule must
/// hold the block's anchor premise, so the compiler's OR-introduction rules
/// (no anchor premise) are never gated; those over positive equalities are
/// demand-built before this test (`deferDemandBuiltRule`), the others stay
/// installed. The head test is `hasPositiveOrHead` with the compiled
/// definitions.
///
/// @param rule The expanded rule text.
/// @return True when the rule holds the anchor premise and its head is a
///         positive compiled OR.
/// @invariant Pure; mints and allocates nothing.
/// @see hasPositiveOrHead, deferDemandBuiltRule,
///      CompactRuleProcessor::installExpandedImplication.
bool skipsOrHeadedRule(StrSpan rule) const;

/// @brief Whether an eager OR-headed theorem rule is installed as gated
///        copies.
///
/// @details
/// D-728: a rule that
/// `skipsOrHeadedRule` names and that holds a fact premise
/// (`hasFactPremise`) is installed as its gated copies (`gatedOrCopies`); a
/// rule over typings alone stays eager.
///
/// @param rule The expanded rule text (not demand-built).
/// @return True when the rule is installed as gated copies.
/// @invariant Pure; mints and allocates nothing.
/// @see gatedOrCopies, CompactRuleProcessor::installExpandedImplication.
bool gatesOrHeadedRule(StrSpan rule) const;

/// @brief Build and register the gated copies of an OR-headed rule.
///
/// @details
/// One copy per disjunct of the rule's OR head (`buildGatedOrCopies`), each
/// registered in the process-wide `GatedOrCopyRegistry` with the original,
/// its gate template and @p carrier, so that its firings cite the original
/// on the other premises. The original is parsed for its case builds
/// (`analyzeGatedOrRule`, `buildGatedOrCaseInstances`) and registered too.
///
/// @param memoryBlock The installing block (its anchor arguments).
/// @param rule    A rule `gatesOrHeadedRule` names (asserted).
/// @param carrier The statement whose expansion produced the rule.
/// @param copies  Receives the copies' texts.
/// @param lengths Receives their lengths.
/// @param cap     Capacity of @p copies (asserted against the disjuncts).
/// @return The number of copies.
/// @invariant Heap-free; registers each copy once per process.
/// @see buildGatedOrCopies, GatedOrCopyRegistry.
int32_t gatedOrCopies(const Memory& memoryBlock, StrSpan rule, StrSpan carrier,
                      char (*copies)[kDemandBuiltRuleTextCap], int32_t* lengths, int32_t cap) const;

/// @brief The strong-step copies of a demand-built rule that a strong step
///        block installs in hash memory.
///
/// @details
/// For a registered rule with an existence head, every number variable the
/// head makes the result of the anchor's addition or multiplication
/// (`demandBuiltCopyVariables`) yields one copy with that variable fixed to
/// the block's induction variable, `u_<n>` (`demandBuiltStrongCopy`); `n`
/// is the second argument of the block's key `(in2[recK,n,s])` (or of its
/// parent strong step block when @p memoryBlock is a strong-step
/// complement-reductio child). Each copy is registered with its original
/// (`DemandBuiltRuleRegistry::addCopy`), so its firings cite the original;
/// the first registration of a copy text writes one `[strong copy]` line to
/// the run diagnostics log. An OR-headed rule has no copies (D-628).
///
/// @param memoryBlock The installing strong step block (asserted).
/// @param rule        A registered demand-built rule's text (asserted).
/// @param copies      Receives the copies' texts.
/// @param lengths     Receives their lengths.
/// @param cap         Capacity of @p copies and @p lengths (asserted).
/// @return The number of copies written.
/// @invariant Mints nothing in the block; allocates nothing.
/// @see demandBuiltCopyVariables, demandBuiltStrongCopy,
///      CompactRuleProcessor::installExpandedImplication.
int32_t strongStepCopies(Memory& memoryBlock, StrSpan rule, char (*copies)[kDemandBuiltRuleTextCap],
    int32_t* lengths, int32_t cap);

/// @brief Build the instances of the demand-built rules a demand key names.
///
/// @details
/// Every registered rule whose witness template matches @p markedKey is built
/// for the matched values, in rule-text order, by `buildDemandedInstance`.
/// Called at every key gain that passes a revival seam with a visible demand,
/// and by `buildWaitingInstances`.
///
/// @param memoryBlock  The owning block.
/// @param markedKey    The demand key in bare marker form.
/// @param validityName The demand's scope.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free; the matched order is deterministic.
/// @see buildDemandedInstance, buildWaitingInstances.
void buildDemandedInstances(Memory& memoryBlock, StrSpan markedKey, StrSpan validityName);

/// @brief Offer every stored demand of a demand-built rule's shape to the
///        build again, once per burst.
///
/// @details
/// A demand filed before the block held the rule, or before an input was
/// typed, built nothing when it was filed; the eager rule would fire in the
/// burst the late rule or typing arrived. At the end of every burst's algebra
/// admission drain, each stored algebra and integration demand key that
/// matches a registered witness template and has a visible demand is offered
/// to `buildDemandedInstances`, and each stored case demand
/// (`admissionMapOrdis2`) shaped like a registered OR head's or gated OR
/// rule's disjunct is offered when `CaseProcessor::inductionHypothesisDemandedAt`
/// or `CaseProcessor::goalRuleDemandedAt` holds (`D-751`, `D-1056`,
/// `D-1224`); non-goal ordinary demands
/// build nothing (`D-727`, `I-381`), and a known instance builds nothing.
///
/// @param memoryBlock The owning block.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free; keys are visited in map order; an algebra key whose
///            visible demand is only goal back tracking values
///            (`demandOnlyGoalBacktrack`) is not offered.
/// @see AdmissionMemory::drainAdmissionKeysAlgebra.
void buildWaitingInstances(Memory& memoryBlock);

/// @brief Whether the algebra demand a key has at a scope consists of goal
///        back tracking values only.
///
/// @details
/// Reads the `admissionMap` runs of @p markedKey at @p validityName and at
/// every strict ancestor scope, the scopes whose demand is visible there. The
/// answer is true when at least one of these runs exists and every value of
/// every one of them carries `kAdmissionGoalBacktrackFlag`: such a key asks
/// to admit the one parked source goal back tracking filed it for and
/// replayed at filing: no demand-built rule is offered it
/// (`revisitRejectedImpl`, `buildWaitingInstances`), and `revisitRejectedImpl`
/// replays no other park and releases no ancestor park for it. One ordinary value at
/// the scope or an ancestor makes the key a demand as before; a key without
/// any run there is answered false, so the other admission routes keep their
/// behaviour.
///
/// @param memoryBlock  The owning block.
/// @param markedKey    The algebra demand key in bare marker form.
/// @param validityName The demand's scope.
/// @return True iff a run of @p markedKey exists at @p validityName or a
///         strict ancestor and all values of all those runs carry the flag.
/// @invariant Mints nothing; heap-free (the ancestor spans and peeked records
///            ride this slot's scratch arenas, released on return).
/// @see admissionKeyOnlyGoalBacktrack, GoalBacktrack::fileAdmission.
static bool demandOnlyGoalBacktrack(Memory& memoryBlock, StrSpan markedKey, StrSpan validityName);

/// @brief Replay the first source parked under exactly a key at a scope,
///        and nothing else.
///
/// @details
/// The admission goal back tracking files (`GoalBacktrack::fileAdmission`)
/// opens one parked existence: the first record of the `rejectedMap` run
/// stored under exactly (@p markedKey, @p validityName). That record is handed
/// to `queueParkedExistence` at its own scope, exactly as `replayParkedScopes`
/// hands each record of a run; the other records of the run stay parked, no
/// ancestor park is released and no demand-built rule is offered the key.
///
/// @param memoryBlock  The owning block (single-threaded seam, outside
///                     canonical maintenance: wakes are not deferred, asserted).
/// @param markedKey    The key the source is parked under (bare marker form).
/// @param validityName The park's scope, which is also the demanding scope.
/// @return Whether the replay queued new work (`queueParkedExistence`).
/// @invariant A run of at least one record is parked under the key at the
///            scope (asserted); never writes `rejectedMap` (I-37).
/// @see queueParkedExistence, replayParkedScopes, GoalBacktrack::fileAdmission.
bool replayFirstParkedSource(Memory& memoryBlock, StrSpan markedKey, StrSpan validityName);

/// @brief Serve the marked premise groups whose other premises are known
///        (D-740).
///
/// @details
/// Once per burst, after `AdmissionMemory::fileMarkedPremiseGroups`, every
/// group, in filing order, whose premises without the marker are known at
/// its scope or above (`AdmissionMemory::markedGroupOthersKnown`) is served:
/// - it is offered to every registered defined-witness demand-built rule
///   whose head holds the group's marked premises
///   (`MarkedPremiseGroups::matchDemandBuiltGroup`), which is built for the
///   matched values at the group's scope (`buildDemandedInstance`), exactly
///   as a demand on its witness builds it. The offer repeats every burst, as
///   `buildWaitingInstances` offers the stored demands again: a rule the
///   block receives later is built in the burst after it arrives, and a
///   known instance builds nothing;
/// - once, in the first burst its other premises are known, every parked
///   integration existence at the group's scope or below whose variant holds
///   the group through the park's constituent
///   (`MarkedPremiseGroups::coversGroup`) is queued for replay
///   (`queueParkedExistence`), which admits its witness through route 6. An
///   existence that arrives later meets route 6 at its own split.
///
/// @param memoryBlock The owning LB (single-threaded seam).
/// @return Nothing; writes the internal mail and the woken set.
/// @invariant 0% heap; parks are read through snapshots and never erased.
/// @see AdmissionMemory::markedGroupAdmits, buildWaitingInstances.
void recheckMarkedPremiseGroups(Memory& memoryBlock);

/// @brief Build the instances of the OR heads the staged events name
///        (D-597).
///
/// @details
/// Drains `Memory::pendingDeferredOrEvents` once per `standardProcessing`
/// call, before the OR exclusion drain. A staged row that is neither known,
/// nor an active goal (directly at its scope or in an active non-closed,
/// non-hypothetical, non-restricted descendant scope of an open `intToBeProved`
/// goal), nor a variable-copy request (`Memory::equalityIntroductionRequests`)
/// any more is skipped. When a known row arrives at a scope `S` and is named as
/// a missing premise in `Memory::deferredOrWaiting` by an active wait at `W`,
/// waits whose scope `W` sits at or below `S` (`W == S` or `S` strict ancestor
/// of `W`) are consumed and woken directly (Case 1), while an ancestor wait
/// `W` strictly above `S` stays registered for sibling branches and additionally
/// wakes `(waitExpr, S)` at the active descendant scope `S` (Case 2); waits in unrelated, closed,
/// ignored, frozen, hypothetical, or restricted
/// (`ScopeSyntax::atOrBelowRestrictedScope`) scopes are untouched, and dead
/// waits are pruned. A known row
/// that matches a registered OR head's refutation template or an equality
/// introduction's negation template, a goal that matches a goal template, or a
/// request that matches an equality introduction's goal template
/// (`matchDemandBuiltTemplate`, D-815), builds that instance through
/// `buildDemandedInstance` into @p output, in rule-text then template order;
/// an instance whose premise is not known on the row's chain waits under that
/// premise's text. Every other outcome (built, known, no rule held, diagonal,
/// beyond the generation cap) ends the event: a later rule arrival re-scans
/// the block (`stageExistingDeferredOrEvents`).
///
/// @param memoryBlock The owning block.
/// @param output      The running call's internal-mail output channel.
/// @return Nothing; writes @p output and the waiting index.
/// @invariant Heap-free (the slot's scratch arenas); the pending list is
///            empty on return. Deterministic wake ordering (`I-84`).
/// @see StatementArrivals::stageDeferredOrEvent, OrImplicationProcessor::drainOrImplications.
void drainDeferredOrEvents(Memory& memoryBlock, ColdMail& output);

/// @brief Stage every known row, goal, request, or active OR leaf that is an
///        event of a newly held OR-headed demand-built rule, equality
///        introduction, or local negated contrapositive (D-597, D-815,
///        D-1164).
///
/// @details
/// A fact that refuted a disjunct, a known negation of an instance, a goal
/// equal to an instance, a variable-copy request of one, or (for a negated
/// contrapositive) a known positive complement or active OR disjunct leaf
/// before the block held the rule built nothing when it arrived. When the block
/// first holds the rule at @p ruleScope, matching rows are staged for the next
/// `drainDeferredOrEvents`. An operator-totality or defined-witness rule stages
/// nothing (its demands are served by `buildWaitingInstances`).
///
/// @param memoryBlock The owning block.
/// @param rule        The rule text just recorded as held.
/// @param ruleScope   The scope the rule was just held at (defaults to `"main"`).
/// @return Nothing; appends to `Memory::pendingDeferredOrEvents` (and, for a
///         negated contrapositive, `Memory::negatedContrapositiveRequests`).
/// @invariant The rule is registered (asserted).
/// @see CompactRuleProcessor::installExpandedImplication.
void stageExistingDeferredOrEvents(Memory& memoryBlock, StrSpan rule,
            StrSpan ruleScope = StrSpan("main", 4));

/// @brief Build the instances of the OR heads a case demand names
///        (D-597).
///
/// @details
/// A case-split demand for a disjunct opens an OR only when that OR is
/// deposited. Every registered OR head is a typed OR theorem, so its instance
/// is a free disjunction; this builder is gated by
/// `CaseProcessor::inductionHypothesisDemandedAt` (D-727) or
/// `CaseProcessor::goalRuleDemandedAt` (D-751, D-1056,
/// D-1224), while ordinary non-goal
/// demands build nothing (I-381). Every registered OR head whose
/// case-demand template matches @p groundText is built through
/// `buildDemandedInstance`, in rule-text then template order, into the running
/// absorb's output channel inside an absorb, else into the same-iteration
/// channel. A refused build ends here: the stored demand is offered again once
/// per burst by `buildWaitingInstances`.
///
/// @param memoryBlock  The owning block.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free; copies its inputs before the build mints (I-3).
/// @see revisitRejectedOrdis2, buildWaitingInstances.
void buildDemandedOrCaseInstances(Memory& memoryBlock, StrSpan groundText, StrSpan validityName);

/// @brief Build the instances of the gated OR rules a case demand names.
///
/// @details
/// D-729. A gated
/// rule fires through its copies only where a fact refutes a disjunct, so a
/// case split on its instance finds no instance. When the demand key of
/// @p groundText at @p validityName holds an induction-hypothesis record
/// (`CaseProcessor::inductionHypothesisDemandedAt`) or a record of a rule
/// that concludes a goal of the block (`CaseProcessor::goalRuleDemandedAt`,
/// D-751, D-1056), every parsed gated rule whose
/// case-demand template matches @p groundText is built: the template binds
/// the variables the disjunct names, the remaining ones take their values
/// from known statements on the demand scope's chain that match a premise
/// (premises in chain order, statements in key order), and each complete
/// binding goes through `buildDemandedInstance`, which checks every premise,
/// writes the instance with the original rule's history and the premises'
/// levels, and refuses a known or untyped instance. Other demands build
/// nothing: their case splits stay suppressed.
///
/// @param memoryBlock  The owning block.
/// @param groundText   The demanded disjunct, ground text.
/// @param validityName The demand's scope.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free (the slot's scratch arenas); copies its inputs before
///            the builds mint (I-3), and collects every binding before the
///            first build.
/// @see analyzeGatedOrRule, buildDemandedOrCaseInstances, buildWaitingInstances.
void buildGatedOrCaseInstances(Memory& memoryBlock, StrSpan groundText, StrSpan validityName);

private:
/// @brief Match and build all `CaseDemand` trigger templates across the ordered
///        `DemandBuiltRuleRegistry` entries @p order `[0, count)`.
/// @details Scans @p order sequentially and evaluates each `CaseDemand` trigger template on @p text
///          via `matchDemandBuiltTemplate`, forwarding matched variable tuples to
///          `buildDemandedInstance` at @p scope into @p output.
/// @param memoryBlock The owning block.
/// @param order       Sorted registry indices of candidate OR-headed rules.
/// @param count       Number of indices in @p order.
/// @param text        Ground demanded disjunct text (caller-owned copy across mints).
/// @param scope       Demand scope text (caller-owned copy across mints).
/// @param output      Internal-mail channel receiving built instances.
/// @return Nothing.
/// @invariant Heap-free; delegates every matched build to `buildDemandedInstance`.
/// @see buildDemandedOrCaseInstances, buildWaitingInstances.
void buildMatchingOrCaseRules(Memory& memoryBlock, const int32_t* order, int32_t count,
            StrSpan text, StrSpan scope, ColdMail& output);
/// @brief Build one demand-built rule's instance for matched values, exactly
///        as the rule's firing would.
///
/// @details
/// Nothing is built unless, on the demand scope's chain, the block holds the
/// rule (its installed-rule index) and knows every instantiated premise; nor
/// in a hash batch for a repeated premise instance (the hash engine never
/// uses one statement for two premises; a join batch builds it,
/// D-864), a premise beyond the generation cap, or a head already
/// known. Otherwise the head instance enters @p output as the firing record
/// would deposit it: at the deepest of the rule's scope and the premises'
/// scopes (each the shallowest scope that knows it), with the union of their
/// levels and the rule's (the carrier's levels at the rule's scope; for an
/// equality introduction the block's own install levels,
/// `Memory::equalityIntroductionLevels`), witness generation one above the
/// premises', the `implication` history row (the rule, then the premises in
/// expression order) and the disintegration signals: an equality
/// introduction's those of its eager firing, then for every kind the
/// incubator disintegration gate (D-29).
///
/// @param memoryBlock    The owning block.
/// @param rule           The demand-built rule.
/// @param values         Each bound variable's value.
/// @param validityName   The demand's scope.
/// @param output         The internal-mail channel the instance enters.
/// @param missingPremise Receives the position of the first premise not known
///                       on the chain when the result is `Untyped`.
/// @return The outcome (`DemandBuildResult`).
/// @invariant Heap-free (stack buffers and the slot's scratch arena).
/// @see buildRuleInstance, HashRuleEvaluator::fireRuleRecord.
DemandBuildResult buildDemandedInstance(Memory& memoryBlock, const DemandBuiltRule& rule,
            const StrSpan* values, StrSpan validityName, ColdMail& output, int32_t& missingPremise);

public:
/// @brief Build the instances of the caller's already-filtered, sorted held
///        gated OR rules for one demanded disjunct, reusing @p knownIndex.
///
/// @details
/// Shared interior of `buildGatedOrCaseInstances`, `buildWaitingInstances`, and
/// `IntegrationProcessor::wakeGoalDemandedParkedOrs`:
/// checks chain rule ownership (`expandedImplications`) and pre-bound premises
/// before triggering lazy construction of @p knownIndex, then joins only over
/// the indexed predicate/arity bucket of each unbound premise while pruning
/// dead branches on newly closed premises. Every binding is collected before
/// the first build. Caller must already have verified shape and hypothesis/goal
/// demand eligibility.
///
/// @param memoryBlock    The owning block.
/// @param groundText     The demanded disjunct, ground text (caller-owned).
/// @param validityName   The demand's scope (caller-owned).
/// @param heldGatedRules Indices into `GatedOrCopyRegistry` held by @p memoryBlock,
///                       sorted by rule text.
/// @param heldGatedN     Count of @p heldGatedRules.
/// @param knownIndex     Lazy per-signature bucket index over `intKnownStatements`.
/// @return Nothing; writes the internal mail.
/// @invariant Heap-free (gen & string scratch arenas); `intKnownStatements`
///            is unmodified across all builds in a sweep.
/// @see buildGatedOrCaseInstances, buildWaitingInstances, IntegrationProcessor::wakeGoalDemandedParkedOrs.
void buildGatedOrCaseInstancesForHeld(Memory& memoryBlock, StrSpan groundText, StrSpan validityName,
            const int32_t* heldGatedRules, int32_t heldGatedN, GatedOrKnownIndex& knownIndex);

/// @brief Collect held `GatedOrCopyRegistry` rule indices for @p memoryBlock sorted by rule text.
/// @details Delegates to `collectSortedHeldRuleIndices` over `GatedOrCopyRegistry::instance()`.
/// @param memoryBlock Owning logical block filtering held rules.
/// @param genArena    General-tier scratch arena hosting the returned sorted array.
/// @param outCount    Receives the number of held gated rules.
/// @return Sorted index array on @p genArena, or null when @p outCount is zero.
/// @invariant Zero heap allocation; deterministic byte-lexicographic rule ordering.
/// @see buildWaitingInstances, buildGatedOrCaseInstances.
static int32_t* collectSortedHeldGatedRules(
        const Memory& memoryBlock, ScratchArena& genArena, int32_t& outCount);

/// @brief Build an instance of a rule the block holds, from its premise and
///        head instances, exactly as the rule's firing would.
///
/// @details
/// Nothing is built unless, on the demand scope's chain, the block holds the
/// rule (its installed-rule index; `NoRule`), no two premise instances are
/// one statement in a hash batch (`Diagonal`; a join batch may repeat one,
/// and reads a positive equality of one name by reflexivity at the chain's
/// root, D-864), every premise is known on the chain
/// (`Untyped`), no premise is beyond the generation cap
/// (`BeyondGeneration`), the head is not known at the firing scope or
/// above (`Known`), and outside compressor mode and mid-absorb rule staging
/// (`Memory::ruleStagingArmDepth == 0`) a positive OR-head or non-registry
/// OR/implication head is not already implied by a known disjunct
/// (`Implied`, via `CaseProcessor::compactStatementImplied`, preserving
/// `I-174` via `CaseProcessor::stageOrReleaseForRefusedDeposit` when the head
/// is minted). Otherwise the head is written as the firing record would
/// deposit it: at the deepest of the rule's scope and the premises' scopes,
/// with the union of their levels and the rule's (the carrier's; for an
/// equality introduction the block's own install levels,
/// `Memory::equalityIntroductionLevels`), witness generation one above the
/// premises', the `implication` history row (the rule, then the premises in
/// expression order) and the disintegration signals: an equality
/// introduction's those of its eager firing, then for every rule the
/// incubator disintegration gate (D-29). The head enters @p output, the
/// internal mail.
///
/// @param memoryBlock    The owning block.
/// @param rule           The rule's text as installed.
/// @param carrier        The statement whose expansion produced the rule
///                       (unread for an equality introduction).
/// @param premises       The premise instances, in the rule's chain order.
/// @param premiseN       Their number (at most sixteen; asserted).
/// @param head           The head instance.
/// @param validityName   The demand's scope.
/// @param output         The internal-mail channel the instance enters.
/// @param missingPremise Receives the first premise not known on the chain
///                       when the result is `Untyped`.
/// @param demandRule     The demand-built rule whose instance this is
///                       (`buildDemandedInstance`), or null for a rule outside
///                       the registry. An equality introduction among them
///                       takes its install levels and its eager firing's
///                       signals from it (D-815).
/// @return The outcome (`DemandBuildResult`).
/// @invariant Heap-free (stack buffers and the slot's scratch arena).
/// @see buildDemandedInstance.
DemandBuildResult buildRuleInstance(Memory& memoryBlock, StrSpan rule, StrSpan carrier, const StrSpan* premises,
            int32_t premiseN, StrSpan head, StrSpan validityName, ColdMail& output, int32_t& missingPremise,
            const DemandBuiltRule* demandRule = nullptr);


/// @brief Wake the parked integration sources a newly filed double-marker
        ///        key admits (D-492).
        ///
        /// @details
        /// The double-marker twin of the revival after a new
        /// `admissionMapIntegration` key. Candidates are the
        /// `rejectedMapIntegration` parks with the key's predicate whose scope
        /// is comparable to @p validityName. A park at that scope or below is
        /// revisited at its own scope; a park at a strict ancestor is revisited
        /// at the key's scope, which releases it into the key's scope
        /// (`releaseAncestorRejectedImpl<true>`). A candidate is revisited only
        /// when the route-5 probe (`AdmissionMemory::isAdmittedIntegrationDouble`)
        /// admits its marked text at the revisit scope. Revisits run in decoded
        /// (template, scope) order, each distinct pair once; the park texts are
        /// copied before any probe, since the class-aware match mints templates.
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param keyTemplate  The new key's template (`u_` form with
        ///                     `marker1` / `marker2`); only its predicate is read.
        /// @param validityName The key's scope.
        /// @return (void)
        /// @invariant Writes no admission or park record itself; every wake goes
        ///            through `revisitRejectedIntegration2`.
        /// @see AdmissionMemory::updateAdmissionMapIntegrationDouble,
        ///      revisitRejectedIntegration2.
void revisitRejectedIntegrationDouble(Memory& mb, StrSpan keyTemplate, StrSpan validityName);

/// @brief Wake the integration parks in the OR cases a scope that gained a
        ///        route-3 demand key serves (D-572).
        ///
        /// @details
        /// A route-3 demand is visible at its scope and at the OR cases it
        /// serves (`AdmissionMemory::ancestorDemandOwner`), so a source parked
        /// in such a case before the demand arrived can now be admitted there.
        /// Candidates are the `rejectedMapIntegration` parks at a scope whose
        /// serving owner is @p validityName and whose template has the key's
        /// predicate; each distinct (template, park scope) pair whose route-3
        /// probe at the park scope (`AdmissionMemory::isAdmittedIntegration`,
        /// no commit) succeeds is revisited at the park scope through
        /// `revisitRejectedIntegration2`, in decoded (template, scope) order.
        /// The key's own scope and its ancestors are the existing
        /// `revisitRejectedIntegration2` call's at the filing site. Park texts
        /// and scopes are copied before any probe, since the class-aware match
        /// mints templates.
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param bareKey      The new key's bare marker template (no `u_`
        ///                     prefixes); only its predicate is read.
        /// @param validityName The key's scope, registered.
        /// @return (void)
        /// @invariant Writes no admission or park record itself; every wake goes
        ///            through `revisitRejectedIntegration2`.
        /// @see IntegrationProcessor::prepareIntegrationCore2,
        ///      EquivalenceAdmissionRewriter::applyEquivalenceClassToAdmissionMapIntegration
        ///      — the filing sites; revisitRejectedIntegrationDouble — the
        ///      route-5 twin.
void wakeDescendantIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName);

/// @brief `wakeDescendantIntegrationParks` over a precollected candidate list.
        ///
        /// @details
        /// The same wakes in the same order as the three-argument form when
        /// @p served holds, in park order, exactly the parks whose serving owner
        /// (`AdmissionMemory::ancestorDemandOwner`) is @p validityName
        /// (`collectServedIntegrationParks`), all of them or only those whose
        /// template has the key's predicate: the head filter, the distinct
        /// (template, scope) pairs, the decoded sort and the probes are
        /// unchanged. A caller that files many keys at one scope in a canonical
        /// maintenance pass, whose wakes only queue and never change the parks,
        /// collects the list once.
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param bareKey      The new key's bare marker template; only its
        ///                     predicate is read.
        /// @param validityName The key's scope, registered.
        /// @param served       Packed park keys served by that scope, in park order.
        /// @return (void)
        /// @invariant Every listed key is a park whose owner is the key's scope
        ///            (asserted).
        /// @see collectServedIntegrationParks.
void wakeDescendantIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName,
                                    const PagedVector<int64_t>& served);

/// @brief Collect, in park order, the integration parks whose serving owner
        ///        is a scope.
        ///
        /// @details The candidate set of `wakeDescendantIntegrationParks`: every
        /// `rejectedMapIntegration` key whose scope's
        /// `AdmissionMemory::ancestorDemandOwner` is @p keyScope. It depends on the
        /// scope tree only, so it holds while the parks are unchanged. With a
        /// non-empty @p head only parks whose template starts with it are
        /// listed: the template is compared before the serving owner is derived
        /// from the park's scope name.
        /// @param mb       Owning block.
        /// @param keyScope The filing scope, a minted validity id.
        /// @param head     A predicate with its `[` that every listed template
        ///                 starts with, or an empty span for every predicate.
        /// @param out      Receives the packed park keys (appended).
        /// @return Nothing.
        /// @invariant Reads only; mints nothing.
        /// @see wakeDescendantIntegrationParks.
void collectServedIntegrationParks(const Memory& mb, NameId keyScope, StrSpan head, PagedVector<int64_t>& out) const;

/// @brief Collect, in park order, the integration parks at a scope or at a
        ///        strict ancestor of it.
        ///
        /// @details The candidate set of `wakeWildcardIntegrationParks`. It
        /// depends on the scope tree only, so it holds while the parks are
        /// unchanged.
        /// @param mb       Owning block.
        /// @param keyScope The filing scope, a minted validity id.
        /// @param out      Receives the packed park keys (appended).
        /// @return Nothing.
        /// @invariant Reads only; mints nothing.
        /// @see wakeWildcardIntegrationParks.
void collectVisibleIntegrationParks(const Memory& mb, NameId keyScope, PagedVector<int64_t>& out) const;

/// @brief Wake the parked integration sources a newly filed wildcard key
        ///        admits (D-586).
        ///
        /// @details
        /// The wildcard twin of the revival after a new
        /// `admissionMapIntegration` key. A wildcard key spells the other open
        /// argument of its part `pi_`, so its text names no park and the exact
        /// revival finds none. Candidates are the `rejectedMapIntegration`
        /// parks with the key's predicate owned at the key's scope or at a
        /// strict ancestor of it; each distinct park template whose route-3
        /// probe at the key's scope (`AdmissionMemory::isAdmittedIntegration`,
        /// no commit, the wildcard variants included) succeeds is revisited at
        /// the key's scope through `revisitRejectedIntegration2`, which also
        /// releases an ancestor's park into the scope. During a canonical
        /// maintenance pass the revisit only queues, as in
        /// `wakeDescendantIntegrationParks`. Revisits run in decoded template
        /// order; the park texts are copied before any probe, since the
        /// class-aware match mints templates. The parks in the OR cases the
        /// scope serves remain `wakeDescendantIntegrationParks`'s.
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param bareKey      The new key's bare template (no `u_` prefixes);
        ///                     only its predicate is read.
        /// @param validityName The key's scope, registered.
        /// @return (void)
        /// @invariant Writes no admission or park record itself; every wake goes
        ///            through `revisitRejectedIntegration2`.
        /// @see IntegrationProcessor::prepareIntegrationCore2 — the filing site;
        ///      revisitRejectedIntegrationDouble — the route-5 twin.
void wakeWildcardIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName);

/// @brief `wakeWildcardIntegrationParks` over a precollected candidate list.
        ///
        /// @details
        /// The same wakes in the same order as the three-argument form when
        /// @p visible holds, in park order, exactly the parks at
        /// @p validityName or at a strict ancestor of it
        /// (`collectVisibleIntegrationParks`).
        ///
        /// @param mb           Owning block (single-threaded seam).
        /// @param bareKey      The new key's bare template; only its predicate
        ///                     is read.
        /// @param validityName The key's scope, registered.
        /// @param visible      Packed park keys at that scope or above, in park order.
        /// @return (void)
        /// @invariant Every listed key is a park at or above the key's scope
        ///            (asserted).
        /// @see collectVisibleIntegrationParks.
void wakeWildcardIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName,
                                  const PagedVector<int64_t>& visible);

/// @brief Batch anchor predicate name.
/// @return Span over `anchorInfo.name`.
StrSpan batchAnchorName() const { return anchorInfo.nameSpan(); }

private:
/// @brief Classification bits describing whether a deferred-OR queue key is active.
/// @details Groups the four independent event roles evaluated inside `drainDeferredOrEvents`.
struct DeferredOrEventState {
    bool known = false;
    bool goal = false;
    bool requested = false;
    bool contraRequested = false;

    /// @brief Whether at least one event role is active.
    /// @details Returns logical disjunction across `known`, `goal`, `requested`, and `contraRequested`.
    /// @return `true` iff any event flag is set.
    /// @invariant Pure read; allocates and mutates nothing.
    bool any() const { return known || goal || requested || contraRequested; }
};

/// @brief Insert or overwrite @p value under @p key in a 64-bit-to-32-bit cold hash map.
/// @details Updates the existing slot in place when @p key is present, otherwise inserts a new entry.
/// @param targetMap Destination cold hash map.
/// @param key       64-bit key to upsert.
/// @param value     32-bit value stored under @p key.
/// @return Nothing.
/// @invariant Zero heap allocation; preserves existing map invariants.
static GL_FORCEINLINE void upsertInt64ToInt32(
        ColdHashMap<PodKeyStore<int64_t>, int32_t>& targetMap, int64_t key, int32_t value) {
    const int32_t slotId = targetMap.lookup(key);
    if (slotId != 0) targetMap.setValueAt(slotId, value);
    else targetMap.insert(key, value);
}

/// @brief Whether @p scopeId (or any ancestor) is ignored, closed, pending wipe, frozen, restricted, or hypothetical.
/// @details Combines `phase3IgnoresScope`, `ScopeSyntax::atOrBelowRestrictedScope`, and the ancestor walk
///          checking `intValidityNamesToFilter`, `pendingWipeScopes`, `frozenOrBranches`, and `"_hypo_"`.
/// @param memoryBlock Owning logical block.
/// @param scopeId     Validity scope identifier to classify.
/// @return `true` iff deferred-OR goal activation must skip @p scopeId.
/// @invariant Pure read; allocates and mints nothing.
/// @see classifyDeferredOrEvent, drainDeferredOrEvents.
static GL_FORCEINLINE bool scopeClosedOrIgnoredOrHypo(const Memory& memoryBlock, NameId scopeId) {
    if (memoryBlock.phase3IgnoresScope(scopeId)
        || ScopeSyntax::atOrBelowRestrictedScope(memoryBlock.nameMap, scopeId)) {
        return true;
    }
    for (NameId ancestor = scopeId; ancestor != 0; ancestor = memoryBlock.nameMap.parentOf(ancestor)) {
        if (memoryBlock.intValidityNamesToFilter.lookup(ancestor) != 0
            || memoryBlock.pendingWipeScopes.lookup(ancestor) != 0
            || memoryBlock.frozenOrBranches.lookup(ancestor) != 0
            || findSpanFrom(memoryBlock.nameMap.decodeView(ancestor), StrSpan("_hypo_", 6), 0) >= 0) {
            return true;
        }
    }
    return false;
}

/// @brief Classify a packed deferred-OR key's current event roles in @p memoryBlock.
/// @details Checks known-statement membership, direct or active-ancestor goal status (gated by
///          `scopeClosedOrIgnoredOrHypo`), equality-introduction request status, and negated-contrapositive
///          request status.
/// @param memoryBlock Owning logical block.
/// @param packedKey   Packed `(originalId, scopeId)` statement key.
/// @param originalId  Expression `NameId` unpacked from @p packedKey.
/// @param scopeId     Scope `NameId` unpacked from @p packedKey.
/// @return Populated `DeferredOrEventState`.
/// @invariant Pure read; allocates and mints nothing.
/// @see scopeClosedOrIgnoredOrHypo, drainDeferredOrEvents.
static GL_FORCEINLINE DeferredOrEventState classifyDeferredOrEvent(
        const Memory& memoryBlock, int64_t packedKey, NameId originalId, NameId scopeId) {
    assert(packedKey == packStatementKey(originalId, scopeId)
        && "classifyDeferredOrEvent: packedKey must match originalId and scopeId");
    DeferredOrEventState state;
    state.known = memoryBlock.intKnownStatements.find(StatementKey{ originalId, scopeId }) != nullptr;
    if (!scopeClosedOrIgnoredOrHypo(memoryBlock, scopeId)) {
        if (memoryBlock.intToBeProved.lookup(packedKey) != 0) {
            state.goal = true;
        } else {
            for (NameId ancestor = memoryBlock.nameMap.parentOf(scopeId);
                    ancestor != 0; ancestor = memoryBlock.nameMap.parentOf(ancestor)) {
                if (memoryBlock.intToBeProved.lookup(packStatementKey(originalId, ancestor)) != 0) {
                    state.goal = true;
                    break;
                }
            }
        }
    }
    state.requested = !memoryBlock.equalityIntroductionRequests.empty()
        && memoryBlock.equalityIntroductionRequests.lookup(packedKey) != 0;
    state.contraRequested = !memoryBlock.negatedContrapositiveRequests.empty()
        && memoryBlock.negatedContrapositiveRequests.lookup(packedKey) != 0;
    return state;
}

/// @brief Populate @p outScopes with @p validityName followed by owned copies of its strict ancestors.
/// @details Writes @p validityName at index 0 and appends strict ancestors from `ScopeSyntax::copyStrictAncestorSpans`.
/// @param memoryBlock  Owning logical block.
/// @param validityName Caller-stable scope spelling placed at `outScopes[0]`.
/// @param outScopes    Output array of length `ExecutionParameters::MAX_SCOPE_DEPTH + 1` (non-null, asserted).
/// @param stringArena  String-tier scratch arena hosting ancestor copies.
/// @return Total number of scopes written to @p outScopes (at least 1).
/// @invariant Zero heap allocation; mints nothing.
/// @see sourceParkedUnderKey, demandOnlyGoalBacktrack.
static GL_FORCEINLINE int32_t collectScopeAndAncestors(
        const Memory& memoryBlock, StrSpan validityName, StrSpan* outScopes, ScratchArena& stringArena) {
    assert(outScopes != nullptr && "collectScopeAndAncestors: output scope array required");
    outScopes[0] = validityName;
    return 1 + ScopeSyntax::copyStrictAncestorSpans(memoryBlock, validityName, outScopes + 1, stringArena);
}

/// @brief Record the validated install-level run for a held local demand-built rule.
/// @details Shared implementation of `recordEqualityIntroductionLevels` and `recordNegatedContrapositiveLevels`:
///          verifies registration, kind match, block ownership at @p scope, strips non-derived `{-1}`, asserts
///          ascending non-negative levels, writes the matching level map, and mints `heldNegatedContrapositiveRules`
///          for `NegatedContrapositive` rules.
/// @param memoryBlock  Owning logical block.
/// @param rule         Registered demand-built rule text.
/// @param scope        Scope at which the rule is held.
/// @param levels       Ascending level run (or `{-1}`).
/// @param levelCount   Length of @p levels.
/// @param expectedKind `DemandBuiltKind::EqualityIntroduction` or `DemandBuiltKind::NegatedContrapositive` (asserted).
/// @return Nothing.
/// @invariant Zero heap allocation; mints nothing in `nameMap`.
/// @see recordEqualityIntroductionLevels, recordNegatedContrapositiveLevels.
static void recordLocalDemandBuiltLevels(
        Memory& memoryBlock, StrSpan rule, StrSpan scope,
        const int* levels, int32_t levelCount, DemandBuiltKind expectedKind);

/// @brief Replay all `rejectedMap` (`!Integration`) or `rejectedMapIntegration`
///        (`Integration`) cohorts matching `visit.key` at @p parkValidity into
///        `visit.target`.
/// @details Resolves canonical template matches via `matchingCanonicalTemplates`
///          using the corresponding rejected map and canonical use index, snapshots
///          each matching run onto @p arena, and forwards every record to
///          `queueParkedExistence` with the caller's shared `ReplayVisit`.
/// @tparam Integration  True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param mb            Owning memory block.
/// @param arena         Scratch arena hosting temporary match vectors and snapshots.
/// @param parkValidity  Scope at which parked cohorts are stored.
/// @param visit         Shared per-visit replay state whose `key` and `target`
///                      name the demand key and target validity scope.
/// @return Nothing.
/// @invariant Never mutates the underlying rejected map (I-37); probes never mint (I-89).
/// @see revisitRejectedImpl, releaseAncestorRejectedImpl, queueParkedExistence.
template <bool Integration>
void replayParkedScopes(Memory& mb, ScratchArena& arena, StrSpan parkValidity, ReplayVisit& visit);

/// @brief Shared implementation of `revisitRejected2` (`Integration == false`) and
///        `revisitRejectedIntegration2` (`Integration == true`).
/// @details Defers during canonical maintenance (`queueCanonicalWake`), copies
///          @p key and @p validityName onto string scratch, initializes `ReplayVisit`
///          (wiring `route3Arena` when `Integration`), filters via
///          `hasPotentialParkedDemand` unless @p demandKnown, offers demand-built
///          instances, replays exact-scope parks, and releases compatible
///          ancestor parks via `releaseAncestorRejectedImpl<Integration>`. An
///          algebra key whose visible demand is only goal back tracking values
///          (`demandOnlyGoalBacktrack`) gets none of the three: its one replay
///          is the one `GoalBacktrack::fileAdmission` made.
/// @tparam Integration  True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param key           Bare marker-form admission template key.
/// @param mb            Owning memory block.
/// @param validityName  Target validity scope spelling.
/// @param demandKnown   True when caller already verified an admitting demand at @p validityName.
/// @return Nothing.
/// @invariant Probes never mint (I-89); consumes no admission entry.
/// @see revisitRejected2, revisitRejectedIntegration2, releaseAncestorRejectedImpl.
template <bool Integration>
void revisitRejectedImpl(StrSpan key, Memory& mb, StrSpan validityName, bool demandKnown);

/// @brief Shared ancestor-scope cohort release for algebra (`Integration == false`)
///        and integration (`Integration == true`) wakes.
/// @details Exits early if the selected rejected map is empty, copies @p key and
///          @p validityName onto string scratch, initializes or reuses `ReplayVisit`
///          (wiring `route3Arena` when `Integration`), and walks owned strict-ancestor
///          scopes from `ScopeSyntax::copyStrictAncestorSpans`, forwarding each to
///          `replayParkedScopes<Integration>`.
/// @tparam Integration  True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param key           Bare marker-form admission template key.
/// @param mb            Owning memory block.
/// @param validityName  Demanding target validity scope spelling.
/// @param sharedVisit   Optional caller `ReplayVisit` shared across exact and ancestor probes.
/// @return Nothing.
/// @invariant Never mutates `rejectedMap` or `rejectedMapIntegration` (I-37);
///            when `sharedVisit != nullptr && sharedVisit->route3Arena == &arena`
///            (caller owns the scratch frame), lazy `route3ExtraMatches`
///            allocations stay valid on return for `sharedVisit`.
/// @see revisitRejectedImpl, replayParkedScopes.
template <bool Integration>
void releaseAncestorRejectedImpl(StrSpan key, Memory& mb, StrSpan validityName, ReplayVisit* sharedVisit);

/// @brief Populate `visit.route3Matches` (or `route3ExtraMatches`) with visible
///        integration demands that are not served, filtered by
///        `strongStepKeyAdmits`, for @p key at @p target.
/// @details Sets `visit.route3MatchCount = 0` and returns 0 immediately if
///          @p key is ineligible or @p target == 0. Otherwise prefixes non-marker
///          arguments with `u_`, gathers visible demands via
///          `matchingVisibleIntegrationDemands`, drops every key whose every
///          instruction is served at @p target (`AdmissionMemory::route3ColdRunAdmits`
///          with every other gate off, an empty run counting; the served gate
///          `AdmissionMemory::instructionGoalServed`), compacts the rest by
///          `strongStepKeyAdmits`, and stores inline up to `kInlineRoute3Matches`,
///          on `visit.route3Arena`, or marks overflow (`-2`) when no overflow
///          arena is provided.
/// @param mb        Owning memory block.
/// @param key       Concrete bare marker-form demand key.
/// @param validity  Target validity scope spelling.
/// @param target    Registered NameMap identifier for @p validity.
/// @param visit     Visit cache receiving populated Route-3 matches and count.
/// @return The count of visible integration demands that are not served
///         (`rawCount`), before `strongStepKeyAdmits` filtering.
/// @invariant Rewinds temporary scratch allocations on return unless storing
///            overflow matches into `visit.route3Arena` when `visit.route3Arena == &arena`.
/// @see hasPotentialParkedDemand, queueParkedExistence.
inline int32_t populateRoute3Matches(Memory& mb, StrSpan key, StrSpan validity, NameId target, ReplayVisit& visit);

/// @brief Return the active replay internal-mail channel (`replayMailDuringAbsorb` if set, else `sameIterationInternalMail`).
/// @details Routes replayed deposits into the absorb output channel whenever an absorb pass is active.
/// @param mb Owning memory block.
/// @return Borrowed `ColdMail` reference.
/// @invariant Mints and allocates nothing.
static inline ColdMail& activeReplayMail(Memory& mb) {
    return mb.replayMailDuringAbsorb != nullptr
        ? *mb.replayMailDuringAbsorb : mb.sameIterationInternalMail;
}

/// @brief Return the per-expression history cap configured for the current prover mode.
/// @details Selects `compressor_max_origins_per_expr` under compressor mode, otherwise `max_origin_per_expr`.
/// @return Non-negative history citation cap.
/// @invariant Pure read; allocates and mints nothing.
int maxOriginsCap() const {
    return parameters.compressor_mode
        ? parameters.compressor_max_origins_per_expr : parameters.max_origin_per_expr;
}

/// @brief Select either the integration or algebra rejected park map from @p mb.
/// @details Uses compile-time `if constexpr` so callers share traversal templates across both maps.
/// @tparam Integration True for `rejectedMapIntegration`; false for `rejectedMap`.
/// @param mb Owning memory block.
/// @return Const reference to the selected rejected map.
/// @invariant Pure read; allocates and mints nothing.
template <bool Integration>
static inline const auto& selectRejectedMap(const Memory& mb) {
    if constexpr (Integration) return mb.overallHashMemory.rejectedMapIntegration;
    else return mb.overallHashMemory.rejectedMap;
}

/// @brief Visit @p count wake records in ascending decoded `(template, scope)` order with I-3-safe copies.
/// @details Sorts ordinals `[0, count)` via `ChunkSortedOrdinals` comparing `textAt(idx)` then `mb.nameMap.decodeView(scopeAt(idx))` under `compareSpans`, opens a per-row string `ScratchScope`, copies the text (optionally stripping `"u_"` prefixes when @p stripU is true) and scope onto @p strings, and invokes @p visit.
/// @tparam TextAtFn  Callable `StrSpan(int32_t idx)` returning the sortable template span.
/// @tparam ScopeAtFn Callable `NameId(int32_t idx)` returning the scope identifier.
/// @tparam VisitFn   Callable `void(int32_t idx, StrSpan text, StrSpan scope)` receiving owned copies.
/// @param mb      Owning logical block providing `nameMap`.
/// @param arena   General-tier scratch arena hosting sort ordinals (reclaimed on return).
/// @param strings String-tier scratch arena hosting per-row copies.
/// @param count   Number of wake records (`<= 0` is a no-op).
/// @param textAt  Accessor returning the unsorted template span at `idx`.
/// @param scopeAt Accessor returning the scope identifier at `idx`.
/// @param visit   Callback invoked once per record in canonical decoded order.
/// @param stripU  True to copy via `DefinitionExpansion::removeUPrefixScratch` instead of `copyFrom`.
/// @return Nothing.
/// @invariant Zero heap; deterministic `I-84` order; `arena` sort frame rewinds on return.
template <class TextAtFn, class ScopeAtFn, class VisitFn>
static inline void forEachSortedWake(const Memory& mb, ScratchArena& arena, ScratchArena& strings,
        int32_t count, TextAtFn&& textAt, ScopeAtFn&& scopeAt, VisitFn&& visit, bool stripU = false) {
    if (count <= 0) return;
    ScratchScope sortFrame(arena);
    const auto less = [&](int32_t a, int32_t b) {
        const int c = compareSpans(textAt(a), textAt(b));
        return c != 0 ? c < 0
            : compareSpans(mb.nameMap.decodeView(scopeAt(a)), mb.nameMap.decodeView(scopeAt(b))) < 0;
    };
    ChunkSortedOrdinals<decltype(less)> order(arena, count, 0, less);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t idx = order.next();
        ScratchScope rowFrame(strings);
        const StrSpan rawText = textAt(idx);
        const ScratchString text = stripU
            ? gl::DefinitionExpansion::removeUPrefixScratch(strings, rawText)
            : copySpanToScratch(strings, rawText);
        const ScratchString scope = copyDecodedNameToScratch(mb.nameMap, scopeAt(idx), strings);
        visit(idx, StrSpan(text), StrSpan(scope));
    }
}

/// @brief Collect and wake integration parks matching @p bareKey for either descendant-served or visible-scope mode.
/// @details Early-exits on empty `rejectedMapIntegration`, asserts that @p validityName is registered, collects matching packed park keys onto temporary general-tier scratch, and delegates to `wakeCollectedIntegrationParks`.
/// @param mb           Owning memory block.
/// @param bareKey      Key template in bare marker form whose predicate filters candidates.
/// @param validityName Filing scope spelling.
/// @param descendant   True for descendant-served mode; false for visible-ancestor/self wildcard mode.
/// @return Nothing.
/// @invariant Preserves distinct mode assertions verbatim; heap-free.
void wakeIntegrationParksForScope(Memory& mb, StrSpan bareKey, StrSpan validityName, bool descendant);

/// @brief Wake precollected @p candidates for either descendant-served or visible-scope wildcard mode.
/// @details Early-exits when @p candidates is empty, verifies mode-specific per-candidate scope invariants under `assert`, and forwards filtered candidates through `wakeIntegrationParksByPredicate`.
/// @param mb           Owning memory block.
/// @param bareKey      Key template in bare marker form whose predicate filters candidates.
/// @param validityName Filing scope spelling.
/// @param candidates   Packed candidate park keys in park order.
/// @param descendant   True for descendant-served mode; false for visible-ancestor/self wildcard mode.
/// @return Nothing.
/// @invariant Every candidate key passes the mode-appropriate ownership assertion.
void wakeCollectedIntegrationParks(Memory& mb, StrSpan bareKey, StrSpan validityName,
    const PagedVector<int64_t>& candidates, bool descendant);

/// @brief Collect, deduplicate, sort, probe, and revisit `rejectedMapIntegration`
///        parks matching the predicate head of @p keyTemplate.
/// @details Looks up and asserts @p validityName, locates `'['` in @p keyTemplate,
///          copies the predicate prefix head onto string scratch, invokes
///          @p collect to propose `(orig, revisitScope)` pairs accepted iff their
///          template begins with the predicate head, sorts unique pairs by
///          decoded `(text, scope)`, copies each pair onto string scratch, filters
///          by @p admit, and calls `revisitRejectedIntegration2(..., demandKnownOnWake)`.
/// @tparam CollectFn          Callable `(NameId keyScope, StrSpan head, AddWakeFn&& addWake)`.
/// @tparam AdmitFn            Callable `(StrSpan text, StrSpan scope) -> bool`.
/// @param mb                  Owning memory block.
/// @param keyTemplate         Key template whose predicate prefix filters candidate parks.
/// @param validityName        Registered scope spelling for @p keyTemplate.
/// @param demandKnownOnWake   Value forwarded to `revisitRejectedIntegration2`'s `demandKnown`.
/// @param collect             Collector yielding candidate `(orig, revisitScope)` pairs.
/// @param admit               Probe predicate deciding whether each sorted pair wakes.
/// @return Nothing.
/// @invariant Copies template and scope strings before invoking probes or revisits (I-3).
/// @see revisitRejectedIntegrationDouble, wakeDescendantIntegrationParks,
///      wakeWildcardIntegrationParks.
template <class CollectFn, class AdmitFn>
void wakeIntegrationParksByPredicate(Memory& mb, StrSpan keyTemplate,
            StrSpan validityName, bool demandKnownOnWake, CollectFn&& collect, AdmitFn&& admit) {
            const NameId keyScope = mb.nameMap.lookup(validityName);
            assert(keyScope != 0 && "wakeIntegrationParksByPredicate: expected a registered scope");
            const StrSpan prefix = CanonicalTemplateMatcher::shapePrefixSpan(keyTemplate);
            assert(prefix.len < keyTemplate.len && "wakeIntegrationParksByPredicate: a key without arguments");
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena), stringFrame(strings);
            const ScratchString head = copySpanToScratch(strings, StrSpan(keyTemplate.ptr, prefix.len + 1));
            const StrSpan headSpan(head);
            DirtyState dirty = DirtyState::Clean;
            struct Wake { NameId text; NameId scope; };
            PagedVector<Wake> wakes(&arena, &dirty);
            ColdHashSet<PodKeyStore<int64_t>> pairs(&arena, &dirty);
            const auto addWake = [&](NameId orig, NameId revisitScope) {
                if (!startsWithSpan(mb.templateInterner.decodeView(orig), headSpan.ptr, static_cast<std::size_t>(headSpan.len)))
                    return;
                if (mintSetKeyIfAbsent(pairs, packInt32Pair(orig, revisitScope)))
                    wakes.push_back(Wake{ orig, revisitScope });
            };
            collect(keyScope, headSpan, addWake);
            forEachSortedWake(mb, arena, strings, wakes.size(),
                [&](int32_t i) { return mb.templateInterner.decodeView(wakes[i].text); },
                [&](int32_t i) { return wakes[i].scope; },
                [&](int32_t, StrSpan text, StrSpan scope) {
                    if (admit(text, scope)) revisitRejectedIntegration2(text, mb, scope, demandKnownOnWake);
                });
        }

AdmissionPolicy& admissionPolicy;
const ce::AnchorInfo& anchorInfo;
CanonicalTemplateMatcher& canonicalTemplates;
Canonicalizer& canonicalizer;
const CompiledDefinitionRegistry& definitions;
const ProverParameters& parameters;
RejectedSourceMemory& rejectedSources;
AdmissionMemory& admissionMemory;
CaseLedger& caseLedger;
ProofHistory& proofHistory;
WatchProcessor& watchProcessor;
HashRuleClassifier& hashRuleClassifier;
CaseProcessor& caseProcessor;
/// @brief Whether equality introductions stay eager: false in every run.
/// @details The unit tests' eager reference world of
///          D-815 sets it through
///          `tests::RejectedSourceReplayFixture`; no run setting reaches it.
///          While it is set, `deferDemandBuiltRule` defers no equality
///          introduction, so the block installs it as before.
bool equalityIntroductionsEager = false;
};
}
#include "../logical_block/admission_memory.hpp"
namespace gl {

/// @brief Wake newly parked or rewritten sources against existing demand.
        /// @details A derived index maps prefix-stripped demand text to packed keys.
        /// Only matching keys enter the original decoded expression/scope sort;
        /// every wake retains the ordinary admission probe. An integration park
        /// is also woken at each double-marker key scope whose route-5 probe
        /// admits it (D-492), in decoded
        /// (template, scope) order.
        /// @param memoryBlock Owning memory block.
        /// @param algebraParks Concrete algebra keys to revisit.
        /// @param integrationParks Concrete integration keys to revisit.
        /// @param defer Whether an active canonical maintenance pass queues the parks.
        /// @return Void.
inline void RejectedSourceReplay::wakeParkedExistencesAtExistingDemands(Memory& memoryBlock,
            const ColdHashSet<BytesKeyStore>& algebraParks,
            const ColdHashSet<BytesKeyStore>& integrationParks, bool defer,
            ColdHashSet<BytesKeyStore>* sharedTexts,
            ColdHashSet<PodKeyStore<int64_t>>* visitedAlgebra,
            ColdHashSet<PodKeyStore<int64_t>>* visitedIntegration) {
            auto& pending = memoryBlock.lbMemory.canonicalUses;
            if (defer && pending.deferWakes) {
                for (int32_t i=1;i<=algebraParks.count();++i) pending.algebraWakeParks.mint(algebraParks.keyAt(i));
                for (int32_t i=1;i<=integrationParks.count();++i) pending.integrationWakeParks.mint(integrationParks.keyAt(i));
                return;
            }
            ScratchArena& arena = workerGenScratch();
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(arena);
            ScratchScope stringFrame(strings);
            DirtyState wakeDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> localSeenTexts(&arena, &wakeDirty);
            ColdHashSet<PodKeyStore<int64_t>> localVisitedAlg(&arena, &wakeDirty);
            ColdHashSet<PodKeyStore<int64_t>> localVisitedInt(&arena, &wakeDirty);
            ColdHashSet<BytesKeyStore>& seenTexts = sharedTexts != nullptr ? *sharedTexts : localSeenTexts;
            ColdHashSet<PodKeyStore<int64_t>>& algVisited =
                visitedAlgebra != nullptr ? *visitedAlgebra : localVisitedAlg;
            ColdHashSet<PodKeyStore<int64_t>>& intVisited =
                visitedIntegration != nullptr ? *visitedIntegration : localVisitedInt;
            const auto markWakeVisited = [&](ColdHashSet<PodKeyStore<int64_t>>& visited, StrSpan text, NameId scope) {
                return mintSetKeyIfAbsent(visited, packInt32Pair(seenTexts.mint(text), scope));
            };
            const auto wakeExisting = [&](const auto& demands, CanonicalTemplateIndex& lookup, bool integration, bool prefixed) {
                DirtyState dirty = DirtyState::Clean;
                PagedVector<int64_t> matches(&arena, &dirty);
                {
                    RT_SCOPE_HERE("SOURCE_DEMAND_FILTER");
                    const auto& parks = integration ? integrationParks : algebraParks;
                    if(demands.empty() || parks.empty()) return;
                    canonicalTemplates.ensureCanonicalTemplateIndex(memoryBlock,demands,lookup,arena);
                    TypedColdSet<int64_t> selected(&arena,&dirty);
                    for(int32_t i=1;i<=parks.count();++i) {
                        ScratchScope parkFrame(strings);
                        const StrSpan park=parks.keyAt(i);
                        const ScratchString query = prefixed
                            ? gl::DefinitionExpansion::prefixNonMarkerArgumentsWithUScratch(strings, park)
                            : copySpanToScratch(strings, park);

                        const StrSpan text(query);
                        const int32_t label = lookup.labels.lookup(CanonicalTemplateMatcher::shapePrefixSpan(text));
                        if(label==0) continue;
                        PagedVector<NameId> scopes(&arena,&dirty);
                        lookup.scopesByShape.forEach(label,[&](int64_t scope) { scopes.push_back(static_cast<NameId>(scope)); });
                        for(int32_t j=0;j<scopes.size();++j) {
                            PagedVector<int64_t> found(&arena,&dirty);
                            canonicalTemplates.matchingCanonicalTemplates(memoryBlock,demands,lookup,text,scopes[j],scopes[j],found,arena);
                            for(int32_t k=0;k<found.size();++k) selected.mint(found[k]);
                        }
                    }
                    for(int32_t i=1;i<=selected.count();++i) matches.push_back(selected.keyAt(i));
                }
                RT_SCOPE_HERE("SOURCE_DEMAND_ORDER_AND_WAKE");
                forEachSortedWake(memoryBlock, arena, strings, matches.size(),
                    [&](int32_t i) { return memoryBlock.templateInterner.decodeView(Codec<StatementKey>::decode(matches[i]).orig); },
                    [&](int32_t i) { return Codec<StatementKey>::decode(matches[i]).validity; },
                    [&](int32_t idx, StrSpan clean, StrSpan scope) {
                        if (!markWakeVisited(integration ? intVisited : algVisited, clean,
                                Codec<StatementKey>::decode(matches[idx]).validity)) return;
                        if (integration) revisitRejectedIntegration2(clean, memoryBlock, scope);
                        else revisitRejected2(clean, memoryBlock, scope);
                    }, /*stripU=*/true);
            };
            auto& indexes = memoryBlock.lbMemory.canonicalUses;
            if (!algebraParks.empty())
                wakeExisting(memoryBlock.overallHashMemory.admissionMap, indexes.algebraMatches, false, false);
            if (!integrationParks.empty()) {
                wakeExisting(memoryBlock.overallHashMemory.admissionMapIntegration, indexes.integrationMatches, true, true);
                wakeExisting(memoryBlock.overallHashMemory.admissionSetIntegration, indexes.integrationSetMatches, true, false);
            }
            // Double-marker keys (D-492): a park
            // wakes at every key scope whose route-5 probe admits it; the
            // revisit there releases the park's copies at that scope and its
            // ancestors. Park texts and key scopes are copied before any probe,
            // since the class-aware match mints templates.
            const TypedColdMap<int64_t, int64_t>& doubles = memoryBlock.overallHashMemory.admissionMapIntegrationDouble;
            if (integrationParks.empty() || doubles.empty()) return;
            RT_SCOPE_HERE("SOURCE_DOUBLE_DEMAND_WAKE");
            DirtyState doubleDirty = DirtyState::Clean;
            ColdHashSet<BytesKeyStore> texts(&arena, &doubleDirty);
            ColdHashSet<PodKeyStore<int64_t>> pairs(&arena, &doubleDirty);
            struct DoubleWake { int32_t text; NameId scope; };
            PagedVector<DoubleWake> wakes(&arena, &doubleDirty);
            for (int32_t i = 1; i <= integrationParks.count(); ++i) {
                ScratchScope parkFrame(strings);
                const ScratchString park = copySpanToScratch(strings, integrationParks.keyAt(i));
                const StrSpan parkSpan(park);
                const int32_t predicate = CanonicalTemplateMatcher::shapePrefixSpan(parkSpan).len;
                for (int32_t id = 1; id <= doubles.count(); ++id) {
                    const StatementKey key = Codec<StatementKey>::decode(doubles.keyAt(id));
                    const StrSpan keyText = memoryBlock.templateInterner.decodeView(key.orig);
                    if (keyText.len <= predicate || keyText.ptr[predicate] != '['
                        || !startsWithSpan(keyText, parkSpan.ptr, static_cast<std::size_t>(predicate)))
                        continue;
                    ScratchScope scopeFrame(strings);
                    const ScratchString scope = copyDecodedNameToScratch(memoryBlock.nameMap, key.validity, strings);
                    if (!admissionMemory.isAdmittedIntegrationDouble(memoryBlock, parkSpan, StrSpan(scope)))
                        continue;
                    const int32_t text = texts.mint(parkSpan);
                    if (mintSetKeyIfAbsent(pairs, packInt32Pair(text, key.validity)))
                        wakes.push_back(DoubleWake{ text, key.validity });
                }
            }
            forEachSortedWake(memoryBlock, arena, strings, wakes.size(),
                [&](int32_t i) { return texts.keyAt(wakes[i].text); },
                [&](int32_t i) { return wakes[i].scope; },
                [&](int32_t idx, StrSpan text, StrSpan scope) {
                    if (!markWakeVisited(intVisited, text, wakes[idx].scope)) return;
                    revisitRejectedIntegration2(text, memoryBlock, scope);
                });
        }

/// @brief Populate `visit.route3Matches` (or `route3ExtraMatches`) with visible
///        integration demands that are not served, filtered by
///        `strongStepKeyAdmits`, for @p key at @p target.
/// @details Sets `visit.route3MatchCount = 0` and returns 0 immediately if
///          @p key is ineligible or @p target == 0. Otherwise prefixes non-marker
///          arguments with `u_`, gathers visible demands via
///          `matchingVisibleIntegrationDemands`, drops every key whose every
///          instruction is served at @p target (`AdmissionMemory::route3ColdRunAdmits`
///          with every other gate off, an empty run counting; the served gate
///          `AdmissionMemory::instructionGoalServed`), compacts the rest by
///          `strongStepKeyAdmits`, and stores inline up to `kInlineRoute3Matches`,
///          on `visit.route3Arena`, or marks overflow (`-2`) when no overflow
///          arena is provided.
/// @param mb        Owning memory block.
/// @param key       Concrete bare marker-form demand key.
/// @param validity  Target validity scope spelling.
/// @param target    Registered NameMap identifier for @p validity.
/// @param visit     Visit cache receiving populated Route-3 matches and count.
/// @return The count of visible integration demands that are not served
///         (`rawCount`), before `strongStepKeyAdmits` filtering.
/// @invariant Rewinds temporary scratch allocations on return unless storing
///            overflow matches into `visit.route3Arena` when `visit.route3Arena == &arena`.
/// @see hasPotentialParkedDemand, queueParkedExistence.
inline int32_t RejectedSourceReplay::populateRoute3Matches(Memory& mb, StrSpan key,
            StrSpan validity, NameId target, ReplayVisit& visit) {
            if (target == 0) {
                visit.route3MatchCount = 0;
                return 0;
            }
            ScratchArena& arena = workerGenScratch();
            const ArenaOffset arenaMark = arena.cursor();
            DirtyState dirty = DirtyState::Clean;
            PagedVector<int64_t> matched(&arena, &dirty);
            if (admissionMemory.resolveVisibleIntegrationDemands(mb, key, validity,
                    /*checkEligible=*/true, /*assertRegistered=*/false, matched, arena, target) == 0) {
                arena.popTo(arenaMark);
                visit.route3MatchCount = 0;
                return 0;
            }
            const int32_t visibleCount = matched.size();
            // A key whose every instruction is served is no demand
            // (`AdmissionMemory::instructionGoalServed`, read through the
            // cold-run gate with every other gate off), nor in a block whose
            // hypothesis was retired one whose every instruction has a dead
            // goal (`CanonicalTemplateMatcher::retiredHypothesisGoal`, read by
            // the same gate): it is neither counted
            // nor kept.
            int32_t openCount = 0;
            int32_t kept = 0;
            for (int32_t m = 0; m < visibleCount; ++m) {
                if (!admissionMemory.route3ColdRunAdmits(mb, matched[m], target, /*markId=*/0,
                        /*checkCross=*/false, /*checkShared=*/false, /*checkCatch=*/false, nullptr, 0, nullptr,
                        /*emptyRunAdmits=*/true))
                    continue;
                ++openCount;
                if (admissionMemory.strongStepKeyAdmits(mb, matched[m], target))
                    matched.setAt(kept++, matched[m]);
            }
            if (kept <= ReplayVisit::kInlineRoute3Matches) {
                for (int32_t m = 0; m < kept; ++m) visit.route3Matches[m] = matched[m];
                visit.route3MatchCount = kept;
                arena.popTo(arenaMark);
            } else if (visit.route3Arena != nullptr) {
                int64_t* extra = gl::allocScratchArray<int64_t>(*visit.route3Arena, kept);
                for (int32_t m = 0; m < kept; ++m) extra[m] = matched[m];
                visit.route3ExtraMatches = extra;
                visit.route3MatchCount = kept;
                if (visit.route3Arena != &arena) arena.popTo(arenaMark);
            } else {
                visit.route3MatchCount = -2;
                arena.popTo(arenaMark);
            }
            return openCount;
        }

/// @brief Reject parked-source searches with no possible admission route.
        ///
        /// @details This is a conservative negative filter. Algebra reads local
        /// and ancestor demands at the target scope and preserves standalone
        /// single-input operator admission. Integration reads the prefixed
        /// instruction keys visible at the scope — owned there or at a strict
        /// ancestor (`AdmissionMemory::integrationDemandVisible`, or in an
        /// induction step block with a visit cache `populateRoute3Matches`;
        /// D-572), a key whose every instruction is served
        /// (`AdmissionMemory::instructionGoalServed`) counting as no demand in
        /// every block — and the exact-scope ordinary
        /// admission set, then the double-marker keys at the scope and its
        /// ancestors (route 5), then route 7, the value of a single-valued
        /// function at the weak step's index
        /// (`AdmissionMemory::stepFunctionValueAdmits`), which reads facts,
        /// not demands. A positive answer leaves every source-specific
        /// budget and replay check intact. Deferred canonical wakes are queued
        /// before this filter is called.
        /// @param mb Owning block and current demand indexes.
        /// @param key Caller-owned concrete marked key, stable across cache updates.
        /// @param validity Caller-owned interned target scope spelling.
        /// @param integration Select the integration rather than algebra route.
        /// @param visit Optional per-visit replay cache reused across exact and ancestor probes.
        /// @return False only when the existing replay predicate cannot admit a source.
        /// @invariant Ancestor demand is visible through the ordinary algebra
        ///            route and the double-marker route; the integration
        ///            instruction route reads, beyond its own scope, the
        ///            serving owner of an OR case
        ///            (`AdmissionMemory::ancestorDemandOwner`); the integration
        ///            admission set stays exact-scope.
        /// @see queueParkedExistence, revisitRejected2, revisitRejectedIntegration2.
inline bool RejectedSourceReplay::hasPotentialParkedDemand(Memory& mb, StrSpan key,
                StrSpan validity, bool integration, ReplayVisit* visit) {
            RT_SCOPE_HERE("PARK_DEMAND_PREFILTER");
            const NameId target = mb.nameMap.lookup(validity);
            assert(target != 0);
            ScratchArena& strings = workerStringScratch();
            ScratchScope frame(strings);
            if (integration) {
                if (!mb.overallHashMemory.admissionMapIntegration.empty()) {
                    if (visit != nullptr && mb.recursionAuxyImplId != 0) {
                        const int32_t rawCount = populateRoute3Matches(mb, key, validity, target, *visit);
                        if (visit->route3MatchCount != 0
                            || (rawCount > 0 && DemandBuiltRuleRegistry::instance().hasWitnessRules()))
                            return true;
                    } else {
                        const ScratchString prefixed =
                            gl::DefinitionExpansion::prefixNonMarkerArgumentsWithUScratch(strings, key);
                        if (admissionMemory.integrationDemandVisible(mb, StrSpan(prefixed), validity, target)) {
                            if (visit != nullptr) visit->route3PlainAdmitted = 1;
                            return true;
                        }
                        if (visit != nullptr) visit->route3PlainAdmitted = 0;
                    }
                } else if (visit != nullptr) {
                    visit->route3PlainAdmitted = 0;
                    visit->route3MatchCount = 0;
                }
                if (!mb.overallHashMemory.admissionSetIntegration.empty()) {
                    const bool r4 = admissionMemory.admissionSetIntegrationAdmits(mb, key, validity, target);
                    if (visit != nullptr) visit->route4Admitted = r4 ? int8_t{1} : int8_t{0};
                    if (r4) return true;
                } else if (visit != nullptr) {
                    visit->route4Admitted = 0;
                }
                // Route 5: a double-marker key at the scope or an ancestor
                // (D-492).
                const bool r5 = admissionMemory.isAdmittedIntegrationDouble(mb, key, validity);
                if (visit != nullptr) {
                    if (r5) visit->route5Admitted[1] = 1;
                    else { visit->route5Admitted[0] = 0; visit->route5Admitted[1] = 0; }
                }
                if (r5) return true;
                // Route 7 reads facts, not demands: the value of a single-valued
                // function at the weak step's induction variable or its successor
                // (D-887).
                const bool r7 = admissionMemory.stepFunctionValueAdmits(mb, key, StrSpan("marker", 6), validity);
                if (visit != nullptr) visit->route7Admitted = r7 ? int8_t{1} : int8_t{0};
                return r7;
            }
            if (admissionPolicy.extractMaxIterationNumber(key) > parameters.maxIterationNumberVariable) return false;
            const StrSpan core = extractExpressionSpan(key);
            if (this->definitions.staticImage().isOperator(core)) {
                const StaticCoreConfig* config = this->definitions.staticImage().coreConfig(core);
                if (config != nullptr && config->inputIndices.size() == 1 && !config->outputIndices.empty()) {
                    StrSpan arguments[ExecutionParameters::MAX_ARITY];
                    const int32_t count = getArgsSpans(key, arguments, ExecutionParameters::MAX_ARITY);
                    const int input = config->inputIndices[0];
                    if (input >= 0 && input < count && equalSpans(arguments[input], StrSpan("marker", 6)))
                        return true;
                }
            }
            if (mb.overallHashMemory.admissionMap.empty()) return false;
            const ScratchString query = canonicalTemplates.canonicalAdmissionText(mb, key, target, strings);
            if (canonicalTemplates.canonicalTemplatePresent(mb, mb.overallHashMemory.admissionMap,
                    mb.lbMemory.canonicalUses.algebraMatches, StrSpan(query), validity, target)) return true;
            StrSpan ancestors[ExecutionParameters::MAX_SCOPE_DEPTH];
            const int32_t count = gl::ScopeSyntax::copyStrictAncestorSpans(mb, validity, ancestors, strings);
            for (int32_t i = 0; i < count; ++i)
                if (canonicalTemplates.canonicalTemplatePresent(mb, mb.overallHashMemory.admissionMap,
                        mb.lbMemory.canonicalUses.algebraMatches, StrSpan(query), ancestors[i], target)) return true;
            return false;
        }

/// @brief Queue one demanded existence for ordinary internal-mail absorption.
        /// @details Admission is probed without effects. A target scope that
        /// mints no witness (`ScopeSyntax::mintsNoWitness`: at or below a
        /// restricted scope or the block's step-head scope) queues nothing, as
        /// the split there admits nothing. Completed source/scope
        /// constructions and already queued constructions are deduplicated. The
        /// ancestor record stays available to other demanding scopes. The
        /// algebra admission answer and the parked-record depth minimum are
        /// reused from @p visit for the same inputs; the depth scan skips a
        /// record that cannot lower the running minimum and stops at 0, the
        /// lower bound of every saved depth. The scan reads the canonical
        /// identities of the parked source and of the records it compares
        /// through `RejectedSourceMemory::parkedSourceIdentity` (the identity
        /// cache of D-814 when one is bound).
        /// @param mb Owning memory block.
        /// @param key Concrete marked demand key.
        /// @param source Parked source record.
        /// @param parkValidity Source scope.
        /// @param targetValidity Demanding scope.
        /// @param integration Whether this is an integration demand index.
        /// @param visit Probe results of this key, target scope and map.
        /// @return Whether new replay work was queued.
inline bool RejectedSourceReplay::queueParkedExistence(Memory& mb, StrSpan key,
            const RejectedValueBlobView& source, StrSpan parkValidity,
            StrSpan targetValidity, bool integration, ReplayVisit& visit) {
            RT_SCOPE_HERE("SOURCE_REPLAY_QUEUE");
            assert(equalSpans(visit.key, key) && equalSpans(visit.target, targetValidity)
                && visit.integration == integration
                && "queueParkedExistence: a visit reads one marked key at one target scope through one map");
            const StrSpan marker("marker", 6);
            if (!visit.initialized) {
                std::memset(visit.algebraAdmitted, -1, sizeof(visit.algebraAdmitted));
                visit.targetId = mb.nameMap.lookup(targetValidity);
                assert(visit.targetId != 0
                    && "queueParkedExistence: target scope must be interned before the visit");
                // An integration trial scope, the usefulness scope, the block's
                // step-head scope and the scopes below them mint no witness, so a
                // parked existence never replays into one (D-481, D-521,
                // D-1014); the split asks the same predicate
                // (G-89, I-384). The park stays available to the other demanding
                // scopes.
                visit.targetRestricted = gl::ScopeSyntax::mintsNoWitness(mb.nameMap, visit.targetId,
                    mb.stepHeadContradictionScope);
                if (!visit.targetRestricted) {
                    canonicalizer.initializeCanonicalScope(mb, visit.targetId);
                    StrSpan arguments[ExecutionParameters::MAX_ARITY];
                    const int32_t argumentCount = getArgsSpans(key, arguments, ExecutionParameters::MAX_ARITY);
                    int32_t markers = 0;
                    for (int32_t i = 0; i < argumentCount; ++i)
                        if (equalSpans(arguments[i], marker)) ++markers;
                    assert(markers != 0);
                    visit.markerOccurrences = markers;
                    visit.keyMaxIteration = admissionPolicy.extractMaxIterationNumber(key);
                    // The key's unknowns at the demanding scope it is read at
                    // (D-1040), plus its markers.
                    visit.keySecondaryCount =
                        admissionPolicy.countPatternOccurrences(key, mb, visit.targetId) + markers;
                }
                visit.initialized = true;
            }
            if (visit.targetRestricted) return false;
            if (!integration && (source.iteration() > parameters.maxIterationNumberVariable
                || visit.keyMaxIteration > parameters.maxIterationNumberVariable)) return false;
            const StrSpan existence = mb.valueInterner.decodeView(source.sourceExpressionId());
            const int32_t mask = source.flags() & 3;
            assert(mask != 0 && "queueParkedExistence: a replayed record holds a construction kind");
            // Non-minting pre-check: an existence whose construction kinds at
            // `targetValidity` are already complete (and not pending a lower
            // depth) skips the expensive `SRQ_DEMAND` admission probe altogether.
            NameId preCanonical = 0;
            int32_t preAggregate = 0;
            bool havePreState = false;
            if (!mb.existenceReplays.empty()) {
                preCanonical = rejectedSources.lookupCanonicalExistenceIdOfParked(
                    mb, source.sourceExpressionId(), existence, visit.targetId);
                if (preCanonical != 0) {
                    preAggregate = rejectedSources.existenceStateAt(mb, preCanonical, visit.targetId);
                    havePreState = true;
                    const int32_t preAvailable = mask & ~(preAggregate | (preAggregate >> 2));
                    if (preAvailable == 0 && ((preAggregate >> 2) & mask) == 0) return false;
                }
            }
            {
                RT_SCOPE_HERE("SRQ_DEMAND");
                const WitnessAdmissionMetrics metrics{source.iteration(), visit.keySecondaryCount};
                const OriginalInductionGates gates = admissionMemory.originalInductionGates(
                    mb, existence, visit.targetId);
                const bool doubleOnly = (source.flags() & kRejectedFlagDoubleMarkerOnly) != 0;
                const bool stepValueOnly = (source.flags() & kRejectedFlagStepValueOnly) != 0;
                const SlotRoutes routes = !integration ? SlotRoutes::algebra
                    : doubleOnly && stepValueOnly ? SlotRoutes::doubleMarkerOrStepValue
                    : doubleOnly ? SlotRoutes::doubleMarkerOnly
                    : stepValueOnly ? SlotRoutes::stepValueOnly
                    : SlotRoutes::integration;
                bool demanded = false;
                const auto cachedBool = [](int8_t& slot, auto&& eval) -> bool {
                    if (slot < 0) slot = eval() ? int8_t{1} : int8_t{0};
                    return slot != 0;
                };
                if (routes == SlotRoutes::algebra) {
                    const auto probeAlgebra = [&]() -> bool {
                        InstructionRoutesGate instructions;
                        instructions.parkedSource = &existence;
                        return admissionMemory.slotConstituentRoute(mb, routes, gates, key, marker, key,
                            targetValidity, &metrics, nullptr, instructions) != 0;
                    };
                    if (!gates.recursionValues) {
                        // D-782 (`chainHoldsOriginal`) depends on each parked source's
                        // own arguments, so never cache `!gates.recursionValues` across
                        // distinct parked sources or ancestor scopes.
                        demanded = probeAlgebra();
                    } else if (metrics.generation >= 0 && metrics.generation < ReplayVisit::kCachedGenCap) {
                        demanded = cachedBool(visit.algebraAdmitted[metrics.generation], probeAlgebra);
                        visit.generation = metrics.generation;
                        visit.secondary = metrics.secondaryCount;
                        visit.admitted = demanded;
                    } else {
                        if (visit.generation != metrics.generation || visit.secondary != metrics.secondaryCount) {
                            visit.admitted = probeAlgebra();
                            visit.generation = metrics.generation;
                            visit.secondary = metrics.secondaryCount;
                        }
                        demanded = visit.admitted;
                    }
                } else {
                    const auto evalRoute3 = [&]() -> bool {
                        if (mb.recursionAuxyImplId == 0) {
                            return cachedBool(visit.route3PlainAdmitted, [&]() {
                                return admissionMemory.integrationDemandOpen(mb, key, targetValidity, existence);
                            });
                        }
                        if (visit.route3MatchCount == -1)
                            populateRoute3Matches(mb, key, targetValidity, visit.targetId, visit);
                        if (visit.route3MatchCount == 0) return false;
                        const int64_t* matchesPtr = visit.route3MatchCount <= ReplayVisit::kInlineRoute3Matches
                            ? visit.route3Matches : visit.route3ExtraMatches;
                        return visit.route3MatchCount > 0
                            ? admissionMemory.integrationDemandOpen(
                                mb, key, targetValidity, existence, matchesPtr, visit.route3MatchCount)
                            : admissionMemory.integrationDemandOpen(mb, key, targetValidity, existence);
                    };
                    const auto evalRoute4 = [&]() -> bool {
                        return cachedBool(visit.route4Admitted, [&]() {
                            return admissionMemory.admissionSetIntegrationAdmits(
                                mb, key, targetValidity, visit.targetId);
                        });
                    };
                    const auto evalRoute5 = [&]() -> bool {
                        return cachedBool(visit.route5Admitted[gates.strongDemands ? 1 : 0], [&]() {
                            return admissionMemory.isAdmittedIntegrationDouble(
                                mb, key, targetValidity, gates.strongDemands, nullptr);
                        });
                    };
                    const auto evalRoute7 = [&]() -> bool {
                        return cachedBool(visit.route7Admitted, [&]() {
                            return admissionMemory.stepFunctionValueAdmits(mb, key, marker, targetValidity);
                        });
                    };
                    if (routes == SlotRoutes::doubleMarkerOnly) {
                        demanded = evalRoute5();
                    } else if (routes == SlotRoutes::stepValueOnly) {
                        demanded = evalRoute7();
                    } else if (routes == SlotRoutes::doubleMarkerOrStepValue) {
                        demanded = evalRoute5() || evalRoute7();
                    } else {
                        demanded = evalRoute3() || evalRoute4() || evalRoute5()
                            || admissionMemory.markedGroupAdmits(mb, existence, key, targetValidity, &visit.markedGroupCache)
                            || evalRoute7();
                    }
                }
                if (!demanded) return false;
            }
            // The replay's receipt identity, (source, target), is minted
            // before the canonical lookups; queueSourceReplay reads it.
            mb.nameMap.encode(existence);
            const NameId scopeId = visit.targetId;
            const NameId canonical = havePreState ? preCanonical
                : rejectedSources.canonicalExistenceIdOfParked(mb, source.sourceExpressionId(), existence, scopeId);
            const int32_t aggregate = havePreState ? preAggregate
                : rejectedSources.existenceStateAt(mb, canonical, scopeId);
            const int32_t available = mask & ~(aggregate | (aggregate >> 2));
            if (available == 0 && ((aggregate >> 2) & mask) == 0) return false;
            ScratchArena& replayArena = workerGenScratch();
            ScratchScope replayFrame(replayArena);
            const NameId parkScope = mb.nameMap.lookup(parkValidity);
            assert(parkScope != 0);
            const NameId parkedCanonical = rejectedSources.parkedSourceIdentity(mb, source.sourceExpressionId(),
                existence, parkScope);
            int32_t replayDepth = source.integrationDepth();
            // Saved depths are nonnegative (asserted by their readers): a
            // record at or above the running minimum cannot lower it, and 0
            // ends the scan. The visit's last minimum for the same canonical
            // source, park scope and construction mask is the full minimum of
            // that group, because the source that computed it is itself one of
            // the group's records; so it serves unchanged. A skipped record's
            // canonical identity was minted when its source-index entry was
            // written. Both rest on the source index staying current with the
            // park scope's classes (the park doors, refreshCanonicalSourceUses,
            // parks only at initialized scopes); a stale entry would skip a
            // mint that the full scan makes. Stopping at 0 and a cache hit also
            // skip the run != 0 check of the entries not visited. The records
            // of a posted key's run are mostly other sources parked under the
            // same key, compared again by every scan of the bound scope: their
            // identities come through parkedSourceIdentity, from the identity
            // cache when one is bound.
            const auto minimizeParkedDepth = [&](const auto& map, ExistenceSourceLookup& lookup) {
                rejectedSources.ensureExistenceSourceLookup(map, lookup, replayArena, mb);
                const int64_t sourceScope = packInt32Pair(parkedCanonical, parkScope);
                ReplayVisit::Depth& minimum = visit.minimum[mask - 1];
                if (minimum.sourceScope == sourceScope) {
                    replayDepth = std::min(replayDepth, minimum.value);
                    return;
                }
                if (replayDepth > 0) lookup.postings.forEach(sourceScope, [&](int64_t parkedKey) {
                    if (replayDepth == 0) return;
                    const int32_t run = map.lookup(parkedKey);
                    assert(run != 0);
                    for (int32_t r = 0; r < map.runLen(run) && replayDepth > 0; ++r) {
                        ScratchScope recordFrame(replayArena);
                        int32_t length = 0;
                        const char* bytes = map.peekRecordBytes(run, r, length, replayArena);
                        const RejectedValueBlobView candidate(bytes, length);
                        if ((candidate.flags() & mask) == 0) continue;
                        const int32_t depth = candidate.integrationDepth();
                        if (depth >= replayDepth) continue;
                        NameId identity = 0;
                        {
                            RT_SCOPE_HERE("SRQ_DEPTH_CANONICAL");
                            identity = rejectedSources.parkedSourceIdentity(mb, candidate.sourceExpressionId(),
                                mb.valueInterner.decodeView(candidate.sourceExpressionId()), parkScope);
                        }
                        if (identity == parkedCanonical) replayDepth = depth;
                    }
                });
                minimum = {sourceScope, replayDepth};
            };
            {
                RT_SCOPE_HERE("SRQ_DEPTH");
                if (integration) minimizeParkedDepth(mb.overallHashMemory.rejectedMapIntegration,
                    mb.lbMemory.existenceLookups.integrationSources);
                else minimizeParkedDepth(mb.overallHashMemory.rejectedMap,
                    mb.lbMemory.existenceLookups.algebraSources);
            }
            if (available == 0) {
                const int32_t pending = (aggregate >> 2) & mask;
                if (pending != 0) {
                    auto& carriers = mb.lbMemory.canonicalUses.pendingCarriers;
                    const int64_t group = packOriginKey(canonical, scopeId);
                    const auto forEachPendingCarrier = [&](bool stopAtZero, auto&& fn) {
                        carriers.forEach(group, [&](int64_t carrier) {
                            if (stopAtZero && replayDepth == 0) return;
                            const int32_t* receipt = mb.existenceReplays.find(carrier);
                            assert(receipt != nullptr);
                            if (((*receipt >> 2) & pending) != 0) fn(carrier);
                        });
                    };
                    // The lowering pass below visits every carrier and asserts
                    // its carried assignment, so the minimum may stop at 0.
                    if (replayDepth > 0) forEachPendingCarrier(true, [&](int64_t carrier) {
                        replayDepth = std::min(replayDepth, mb.pendingIntegrationDepth(carrier));
                    });
                    forEachPendingCarrier(false, [&](int64_t carrier) {
                        mb.lowerPendingIntegrationDepth(carrier, replayDepth);
                    });
                }
                return false;
            }
            {
                RT_SCOPE_HERE("SRQ_HISTORY_AND_QUEUE");
                int levels[256];
                assert(source.levelCount() <= 256);
                source.copyLevels(levels);
                if (parameters.trackHistory) {
                    const int cap = maxOriginsCap();
                    for (int32_t i = 0; i < source.rewriteCount(); i += 3) {
                        const StrSpan pre = mb.valueInterner.decodeView(source.rewriteId(i));
                        const StrSpan post = mb.valueInterner.decodeView(source.rewriteId(i + 1));
                        const StrSpan equality = mb.valueInterner.decodeView(source.rewriteId(i + 2));
                        const StrSpan equalityScope=proofHistory.findEqualityCiteScope(mb,equality,parkValidity);
                        const OriginDep dependencies[2] = {{pre, parkValidity}, {equality, equalityScope}};
                        addOriginEncoded(mb.exprOriginMap, mb.originInterner, post,
                            parkValidity, OriginTag::equality1, dependencies, 2, cap);
                        mb.addMailOutOrigin(post, parkValidity, OriginTag::equality1,
                            dependencies, 2, cap);
                    }
                }
                queueSourceReplay(mb, existence, parkValidity, targetValidity, available,
                    source.flags(), source.iteration(), levels, source.levelCount(), replayDepth);
            }
            return true;
        }

}
