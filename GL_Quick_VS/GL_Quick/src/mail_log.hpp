/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

#include "memory.hpp"

namespace gl {

    /// @brief Key of the statified mail cursor — the (recipient, ancestor) edge
    ///        whose count of already-ingested batches the cursor tracks.
    ///
    /// @details
    /// Both fields are the `uintptr_t` of a `const Memory*` — pure RUNTIME
    /// identity (the pointer is never dereferenced, Rule 12; `exprKey` is not
    /// unique, so the pointer is the only stable LB identity). The mail pool is
    /// never deloaded, so there is no canonical-bytes obligation and
    /// pointer-valued keys are sound — proof output stays content-deterministic
    /// via the downstream set-merge + absorb sort, independent of pointer values.
    /// A 16-byte POD with no padding, so `PodKeyStore<CursorKey>` accepts it
    /// (trivially copyable + unique object representation — its two `static_assert`s).
    ///
    /// @see Codec<CursorKey>, MailLog.
    struct CursorKey {
        /// @brief The pulling LB's identity (uintptr of its `const Memory*`).
        std::uint64_t recipient;
        /// @brief The ancestor LB's identity (uintptr of its `const Memory*`).
        std::uint64_t ancestor;

        /// @brief Value equality (tests + decoded-key comparisons).
        ///
        /// @param o The other key.
        /// @return `true` when both edge endpoints match.
        bool operator==(const CursorKey& o) const {
            return recipient == o.recipient && ancestor == o.ancestor;
        }
    };

    /// @brief Codec for `CursorKey` — the identity over `PodKeyStore<CursorKey>`.
    ///
    /// @details
    /// The 16-byte POD struct IS the engine's stored key (no packing to a
    /// scalar), so encode / decode / view are all the identity. The mail pool is
    /// never deloaded; the raw pointer-byte key needs no canonical form.
    ///
    /// @see CursorKey, IdentityKeyCodec.
    template <>
    struct Codec<CursorKey> : IdentityKeyCodec<CursorKey> {};

    /// @brief Merge one committed mail batch's deliverable content into a
    ///        receiver inbox, matching the retired `smashMail`'s field coverage.
    ///
    /// @details
    /// A stored batch in the [MailLog](#MailLog) carries only `statements` and
    /// `exprOriginMap` (the two fields the old push routing ever folded into a
    /// receiver's `mailIn`). This helper performs exactly the merge `smashMail`
    /// did for one box slot:
    /// - `statements` are set-inserted (commutative; duplicates collapse).
    /// - `exprOriginMap` is a dedup-append union: each origin line is appended to
    ///   the receiver's per-key vector only when not already present (linear
    ///   scan, mirroring `smashMail`'s `std::find` guard).
    ///
    /// `expandedImplications` and `disintegrationSignals` are intentionally NOT
    /// merged. `smashMail` dropped `expandedImplications` (it never reached any
    /// receiver's `mailIn` under the old routing), and `disintegrationSignals`
    /// is only ever written on the per-LB internal channel, never on `mailOut`.
    /// Propagating either here would deliver content cross-LB for the first time
    /// — a semantics change forbidden without approval (Rule 8).
    ///
    /// The per-key origin order produced here is not pinned, and deliberately so:
    /// the receiver's `standardProcessing` absorb sorts every origin vector before
    /// the capped `addOrigin` fold, so the surviving origin under the cap is a
    /// function of the sort, not of the merge order. Two pull orders therefore
    /// yield byte-identical persistent `exprOriginMap` state.
    ///
    /// @param batch  One stored batch (statements + exprOriginMap only).
    /// @param inbox  The receiver's `mailIn`, merged into in place.
    /// @see MailLog::pull — the sole caller in the prover path.
    inline void mergeBatchInto(const Mail& batch, Mail& inbox) {
        inbox.statements.insert(batch.statements.begin(), batch.statements.end());
        for (const std::pair<const ExpressionWithValidity,
                             std::vector<std::pair<std::string,
                                                   std::vector<ExpressionWithValidity>>>>& keyed
             : batch.exprOriginMap) {
            std::vector<std::pair<std::string, std::vector<ExpressionWithValidity>>>& dst =
                inbox.exprOriginMap[keyed.first];
            for (const std::pair<std::string, std::vector<ExpressionWithValidity>>& origin
                 : keyed.second) {
                if (std::find(dst.begin(), dst.end(), origin) == dst.end()) {
                    dst.push_back(origin);
                }
            }
        }
    }

    /// @brief Fold a decoded heap batch into one LB's deloadable `mailOut`.
    ///
    /// @details
    /// The heap-`Mail` deposit path into a producer's own outbox (the post-join
    /// `updateGlobal*` / compaction sends — single-threaded while the producer
    /// LB is claimed). Every string is minted into the mailbox's private
    /// deloadable interner through the `Memory` write doors. Statements keep set
    /// semantics; origins dedup-append with no cap. The receiver re-sorts origin
    /// runs before its capped fold, so merge order is irrelevant.
    ///
    /// @param batch One stored batch (statements + exprOriginMap only).
    /// @param producer The resident and claimed producing LB.
    inline void mergeBatchIntoMailOut(const Mail& batch, Memory& producer) {
        for (const std::pair<ExpressionWithValidity, std::set<int>>& st
             : batch.statements) {
            producer.insertMailOutStatement(st.first, st.second);
        }
        for (const std::pair<const ExpressionWithValidity,
                 std::vector<OriginLine>>& keyed : batch.exprOriginMap) {
            for (const OriginLine& origin : keyed.second) {
                producer.addMailOutOrigin(keyed.first, origin,
                    (std::numeric_limits<int>::max)());
            }
        }
    }

    /// @brief Fold a decoded heap batch into a routing `mailIn` (GLOBAL ids) —
    ///        statements + origins interned into the global `mailInterner`.
    ///
    /// @details
    /// The load-time broadcast self-inject into the root's inbox (single-threaded,
    /// so the `mailInterner` mint is safe). Both columns are global-id; the origin
    /// EWVs are packed directly through the global interner because mailIn owns
    /// no per-LB private id space.
    ///
    /// @param batch One stored batch (statements + exprOriginMap only).
    /// @param inbox The receiver's `mailIn` (a `RoutingColdMail`), merged in place.
    /// @see mergeBatchIntoMailOut, addMailOriginRecord, MailLog::pull.
    inline void mergeBatchIntoMailIn(const Mail& batch, RoutingColdMail& inbox) {
        inbox.ensureArena();
        const auto globalKey = [](const ExpressionWithValidity& e) {
            return packOriginKey(mailInterner().intern(e.original),
                                 mailInterner().intern(e.validityName));
        };
        for (const std::pair<ExpressionWithValidity, std::set<int>>& st
             : batch.statements) {
            inbox.insertStatement(mailInterner().intern(st.first.original),
                                  mailInterner().intern(st.first.validityName),
                                  st.second);
        }
        for (const std::pair<const ExpressionWithValidity,
                 std::vector<OriginLine>>& keyed : batch.exprOriginMap) {
            const int64_t key = globalKey(keyed.first);
            for (const OriginLine& origin : keyed.second) {
                IntMailOrigin record;
                record.tag =
                    static_cast<uint8_t>(originTagFromString(origin.first));
                record.deps.reserve(origin.second.size());
                for (const ExpressionWithValidity& dep : origin.second)
                    record.deps.push_back(globalKey(dep));
                addMailOriginRecord(inbox.origins_, key, record,
                                    (std::numeric_limits<int>::max)());
            }
        }
    }

    /// @brief One retained batch's location in the shared mail blob pool, plus a
    ///        back-link forming its producing LB's current retained chain.
    ///
    /// @details
    /// A trivially-copyable POD so a `PagedVector<BlobRef>` can hold all LBs' refs
    /// in one shared column. The `prev` back-link threads each LB's retained
    /// batches into an independent newest-first chain, so a commit never shifts
    /// another LB's bytes. Rolling retirement clears the column between windows.
    struct BlobRef {
        /// @brief Byte offset of the blob in `mailBlobChunks[chunk]`.
        std::uint32_t start;
        /// @brief Blob length in bytes.
        std::uint32_t len;
        /// @brief Index in `mailRefs` of this LB's previous batch, or -1 for its first.
        std::int32_t prev;
        /// @brief Chunk index in `mailBlobChunks`.
        std::int32_t chunk;
    };

    /// @brief The head of one LB's batch chain — its newest ref and its count.
    ///
    /// @details
    /// The value type of `mailHeads`; a commit reads then overwrites it
    /// single-threaded. Trivially copyable (a single-value cold map column).
    struct MailHead {
        /// @brief Index in `mailRefs` of the LB's newest batch, or -1 if none.
        std::int32_t lastRef;
        /// @brief Total batches the LB has committed this execution batch.
        std::int32_t count;
    };

    /// @brief Per-execution-batch store of each LB's outgoing mail, pulled by
    ///        its descendants — STATIFIED onto the dedicated mail pool.
    ///
    /// @details
    /// `MailLog` replaces the push routing `mailOut → sendMail → boxes →
    /// smashMail → every descendant's mailIn`. Each LB's per-cycle mail is stored
    /// ONCE; a receiver pulls from its ancestors' logs and ingests only the
    /// batches it has not seen, tracked by a per-(recipient, ancestor) cursor — a
    /// dormant LB stays at cursor 0 and catches up its ancestors' whole logs the
    /// moment it wakes. Delivery is the exact dual of the old routing: "pull from
    /// every ancestor on the `parentMemory` chain" reaches the identical
    /// sender→receiver set ([I-57]).
    ///
    /// All storage lives on the dedicated, NEVER-DELOADED mail pool — the
    /// `LbArena` + `DirtyState` handed to the constructor (the
    /// `Prover`-owned `mailArena{ &mailMemory() }`, the "local memory
    /// manager"). The five cold containers are pure RUNTIME containers: never
    /// enumerated by `LbMemory::visitContainers`, so never deloaded /
    /// dirty-tracked / reshuffled (the `intToBeProved` precedent); their
    /// `DirtyState` is never read.
    ///
    /// **Per-LB independent logs.** Each LB's batches grow INDEPENDENTLY, so a
    /// commit is O(1) and never touches another LB's bytes:
    /// - **`mailBlobPool`** — `PagedVector<char>`: every batch's `Codec<Mail>`
    ///   blob, append-only inside the current retained-history window.
    /// - **`mailRefs`** — `PagedVector<BlobRef>`: one ref per committed batch,
    ///   append-only inside that window; each LB's refs form a newest-first
    ///   back-linked chain.
    /// - **`mailHeads`** — `TypedColdMap<int64, MailHead>`: producing-LB key →
    ///   its chain head (newest ref + batch count). Written single-threaded at
    ///   commit; read at pull.
    ///
    /// The routing index is two more cold containers:
    /// - **`mailEdges`** — `ColdMultiMap<int64, int64>`: recipient key → its
    ///   ancestor-key list, set once at registration (it drives the pull — a hash
    ///   map cannot enumerate the cursor's keys by recipient prefix).
    /// - **`mailCursor`** — `TypedColdMap<CursorKey, int32>`: (recipient, ancestor)
    ///   edge → count of ingested batches; every cell pre-created at registration.
    ///
    /// Keys are the `uintptr_t` of a `const Memory*`, NEVER dereferenced (Rule 12;
    /// `exprKey` is not unique). The mail pool is never deloaded, so pointer-valued
    /// keys and grant-order layout carry NO canonical-bytes obligation — proof
    /// output stays content-deterministic via the downstream set-merge + the
    /// absorb's pre-fold origin sort, exactly as the heap prototype did.
    ///
    /// Lifecycle:
    /// - **Register** at grid build (single-threaded): set each recipient's
    ///   ancestor list (`mailEdges`) and pre-create each (recipient, ancestor)
    ///   cursor cell (`mailCursor`). No LB is born mid-run, so the parallel pull
    ///   only reads frozen state and advances pre-existing cells — never mints.
    /// - **Commit** at the post-join seam (single-threaded): the LB's `mailOut`
    ///   is serialized (`Codec<Mail>`), its bytes appended to `mailBlobPool`, a
    ///   `BlobRef` appended to `mailRefs`, and its `mailHeads` chain head bumped.
    /// - **Pull** in `performElemPhase1` (parallel, per-LB): for each ancestor the
    ///   receiver walks the new tail of that ancestor's ref chain, decodes each
    ///   blob, folds it into `mailIn`, and advances only its own cursor cells
    ///   (`setValueAtRelaxed` — disjoint, no shared dirty write). Race-free:
    ///   commits happen only at the seam (logs frozen), the mail arena is never
    ///   compacted/deloaded (vids resolve stably), every read is pure, and the one
    ///   write per edge is a disjoint no-dirty cursor advance.
    /// - **Retire** after phase 3 when the grid contained no initially dormant
    ///   LBs: release delivered blob/ref pages, preserve routing and cumulative
    ///   cursors/counts, and start each producer's next ref chain at `-1`. A grid
    ///   with any initially dormant LB retains full history for later catch-up.
    ///
    /// @invariant Commits run only at the single-threaded seam; the parallel
    ///            phase only READS the blob pool / refs / heads / ancestor lists
    ///            and writes the active LB's own (disjoint) cursor cells —
    ///            race-free without locks ([I-94]).
    /// @invariant Every cursor cell is pre-created at registration; the pull
    ///            asserts a found cell (an absent one means an unregistered LB
    ///            reached the pull — a bug, Rule 19).
    /// @see mergeBatchInto — the per-batch field-coverage contract.
    /// @see Codec<Mail> (memory.hpp) — the batch blob codec.
    /// @see docs/agentic_swdd/20_core_concepts/03_mail_system.md
    struct MailLog {
        /// @brief Default maximum byte capacity of one `mailBlobChunks` slab (1 GiB, strictly `< INT32_MAX`).
        static constexpr std::int32_t kDefaultMaxBlobChunkBytes = 1 << 30;

        /// @brief Bind the cold containers and chunked blob pool to the mail arena.
        ///
        /// @details
        /// All containers draw their pages from `arena` (the `Prover`-owned
        /// `mailArena` on the never-deloaded mail pool). `dirty` is the mail dirty
        /// flag, present only to satisfy the container constructors — it is NEVER
        /// read (these containers produce no deload image). Initializes
        /// `mailBlobChunks` with one empty chunk capped at @p maxBlobChunkBytes
        /// so full-history batches with dormant blocks never overflow
        /// `PagedVector`'s signed 32-bit element count.
        ///
        /// @param arena             The mail arena (on `mailMemory()`).
        /// @param dirty             The mail dirty flag (never consulted).
        /// @param maxBlobChunkBytes Maximum bytes allowed in a single blob chunk (`> 0`).
        explicit MailLog(LbArena* arena, DirtyState* dirty,
                         std::int32_t maxBlobChunkBytes = kDefaultMaxBlobChunkBytes)
            : blobArena_(arena),
              blobDirty_(dirty),
              maxBlobChunkBytes_(maxBlobChunkBytes),
              mailRefs(arena, dirty),
              mailHeads(arena, dirty),
              mailEdges(arena, dirty),
              mailCursor(arena, dirty),
              mailProducers(arena, dirty) {
            assert(arena != nullptr && dirty != nullptr && maxBlobChunkBytes > 0
                && "MailLog: invalid arena, dirty flag, or maxBlobChunkBytes");
            mailBlobChunks.emplace_back(blobArena_, blobDirty_);
        }

        /// Owning mail arena for dynamically appended blob chunks.
        LbArena* blobArena_ = nullptr;

        /// Owning mail dirty flag for dynamically appended blob chunks.
        DirtyState* blobDirty_ = nullptr;

        /// Per-chunk byte ceiling (strictly `< INT32_MAX` by default).
        std::int32_t maxBlobChunkBytes_ = kDefaultMaxBlobChunkBytes;

        /// Append-only chunks of the currently retained `Codec<Mail>` blobs.
        std::deque<PagedVector<char>> mailBlobChunks;

        /// Total logical blob bytes currently retained across all chunks.
        std::uint64_t retainedBlobBytes_ = 0;

        /// Refs for the retained window; each LB has a newest-first chain.
        PagedVector<BlobRef> mailRefs;

        /// Producing-LB key → its chain head (newest ref + batch count).
        TypedColdMap<int64_t, MailHead> mailHeads;

        /// Recipient key → its ancestor-key list (set once at registration).
        ColdMultiMap<PodKeyStore<int64_t>, int64_t> mailEdges;

        /// (recipient, ancestor) edge → count of batches already ingested.
        TypedColdMap<CursorKey, int32_t> mailCursor;

        /// Logic-block keys that appear as an ancestor in at least one registered edge.
        ColdHashSet<PodKeyStore<int64_t>> mailProducers;

        /// Total logical bytes committed during this execution batch. Counts
        /// each serialized mail blob plus its one `BlobRef`; routing indexes are
        /// reported separately through the mail pool's physical peak telemetry.
        std::uint64_t totalCommittedHistoryBytes = 0;

        /// Peak logical bytes simultaneously retained by `mailBlobPool` and
        /// `mailRefs`. In the full-history baseline this equals
        /// `totalCommittedHistoryBytes`; rolling retirement lowers it.
        std::uint64_t peakRetainedHistoryBytes = 0;

        /// @brief The runtime identity key of an LB — the `uintptr_t` of its
        ///        `const Memory*`, as an `int64_t` (the cold-map family's POD key).
        ///
        /// @details
        /// The pointer is pure identity, never dereferenced (Rule 12). The mail
        /// pool is never deloaded, so a pointer-valued key needs no canonical form.
        ///
        /// @param lb The LB (may be the root).
        /// @return Its identity key.
        static int64_t lbKey(const Memory* lb) {
            return static_cast<int64_t>(reinterpret_cast<std::uintptr_t>(lb));
        }

        /// @brief The cursor key of a (recipient, ancestor) edge.
        ///
        /// @param recipient The pulling LB.
        /// @param ancestor  An ancestor on the recipient's chain.
        /// @return The packed `CursorKey`.
        static CursorKey edgeKey(const Memory* recipient, const Memory* ancestor) {
            return CursorKey{
                static_cast<std::uint64_t>(
                    reinterpret_cast<std::uintptr_t>(recipient)),
                static_cast<std::uint64_t>(
                    reinterpret_cast<std::uintptr_t>(ancestor)) };
        }

        /// @brief Select or allocate the tail chunk that can hold a blob of @p blobLen bytes.
        ///
        /// @details
        /// Ensures every appended `Codec<Mail>` blob sits contiguously in the logical
        /// space of a single `PagedVector<char>` chunk whose total size never exceeds
        /// `maxBlobChunkBytes_`. Asserts that @p blobLen itself fits inside one chunk.
        ///
        /// @param blobLen  Serialized blob byte length.
        /// @param outChunk Receives the zero-based index into `mailBlobChunks`.
        /// @return Reference to the destination chunk.
        /// @invariant Called at single-threaded commit seams only.
        PagedVector<char>& blobChunkForAppend(std::size_t blobLen, std::int32_t& outChunk) {
            assert(blobLen <= static_cast<std::size_t>(maxBlobChunkBytes_)
                && "MailLog::blobChunkForAppend: single blob exceeds maxBlobChunkBytes_");
            if (mailBlobChunks.empty()
                || mailBlobChunks.back().size()
                       > maxBlobChunkBytes_ - static_cast<std::int32_t>(blobLen)) {
                mailBlobChunks.emplace_back(blobArena_, blobDirty_);
            }
            outChunk = static_cast<std::int32_t>(mailBlobChunks.size()) - 1;
            return mailBlobChunks.back();
        }

        /// @brief Query whether any registered recipient pulls from @p lb.
        ///
        /// @details
        /// Checks `mailProducers`, populated by `registerLb` for every ancestor edge.
        /// Because no logic block is born after `buildGrid`, a logic block with no
        /// registered readers can safely drop its outgoing mailbox without staging
        /// or committing it to `MailLog`.
        ///
        /// @param lb Candidate producing logic block.
        /// @return `true` iff @p lb appears as an ancestor of at least one registered block.
        bool hasReaders(const Memory* lb) const {
            return mailProducers.lookup(lbKey(lb)) != 0;
        }

        /// @brief Total live bytes across all chunks in `mailBlobChunks`.
        ///
        /// @details Sums `PagedVector::liveBytes()` over every allocated chunk for
        /// memory-census snapshots.
        ///
        /// @return Live bytes held by `mailBlobChunks`.
        std::int64_t blobPoolLiveBytes() const {
            std::int64_t total = 0;
            for (const PagedVector<char>& chunk : mailBlobChunks) {
                total += chunk.liveBytes();
            }
            return total;
        }

        /// @brief Query whether zero serialized blob bytes are currently retained.
        ///
        /// @details Reads `retainedBlobBytes_`, which tracks exact logical bytes across
        /// all chunks in `mailBlobChunks`.
        ///
        /// @return `true` iff no blob bytes are retained.
        bool blobPoolEmpty() const {
            return retainedBlobBytes_ == 0;
        }

        /// @brief Record an LB's ancestor list, mark each ancestor as having a
        ///        reader, and pre-create its cursor cells.
        ///
        /// @details
        /// Called once per LB at grid build, single-threaded. `mailEdges` gets the
        /// recipient's whole ancestor run (appended consecutively — `appendToTail`
        /// only ever sees this brand-new-or-current-last key), `mailProducers`
        /// records every ancestor key, and `mailCursor`
        /// gets a zeroed cell per (recipient, ancestor) edge. Pre-creating every
        /// cell is what lets the later parallel pull advance with a non-minting
        /// lookup + a disjoint no-dirty write — never an insert / rehash. The root
        /// passes an empty `ancestors`, so it gets no edges and no cursor cells.
        ///
        /// @param lb         The LB being registered (identity key).
        /// @param ancestors  Every ancestor on `lb`'s chain to root.
        /// @invariant The prover registers each LB exactly once per batch.
        void registerLb(const Memory* lb,
                        const std::vector<const Memory*>& ancestors) {
            const int64_t r = lbKey(lb);
            for (const Memory* anc : ancestors) {
                const int64_t ak = lbKey(anc);
                mailEdges.appendToTail(r, ak);
                mailProducers.mint(ak);
                mailCursor.insert(edgeKey(lb, anc), 0);
            }
        }

        /// @brief Serialize one LB's outgoing mail and append it to its chain.
        ///
        /// @details
        /// Called at the single-threaded post-join seam: once per LB per cycle in
        /// the commit sweep, and a second time for the root and the incubator
        /// anchor LB at the end of the drain window (their theorem mail).
        /// O(blob): `Codec<Mail>` serializes `src` (only `statements` +
        /// `exprOriginMap` — see mergeBatchInto), the bytes are APPENDED to
        /// `mailBlobPool` (never shifting another LB's bytes), one `BlobRef` is
        /// appended to `mailRefs` linking to this LB's previous batch, and the LB's
        /// `mailHeads` chain head is bumped (insert on the first commit, in-place
        /// overwrite after). No cross-LB interaction — the heap prototype's O(1)
        /// per-LB `push_back`, on the pool.
        ///
        /// @param lb   The producing LB.
        /// @param src  The LB's `mailOut` for this cycle (moved-from on return).
        void commit(const Memory* lb, Mail src) {
            commitBlob(lb, Codec<Mail>::serialize(src));
        }

        /// @brief Append one serialized batch to a block's chain.
        ///
        /// @details
        /// The chain bookkeeping of both `commit` overloads: the bytes are
        /// appended to `mailBlobPool`, one `BlobRef` links to the block's
        /// previous batch, and the block's chain head is bumped. Also the
        /// commit of a batch its caller serialized itself: the anchor block's
        /// remaining mail in a batch with shared anchor facts, whose blob
        /// carries its statement flags
        /// (D-868).
        ///
        /// @param lb    The producing LB.
        /// @param bytes The serialized batch (`Codec<Mail>::serialize`).
        /// @return Nothing.
        /// @invariant Called at single-threaded seams only.
        /// @see commit, appendDetachedBlob.
        void commitBlob(const Memory* lb, const std::vector<char>& bytes) {
            std::int32_t chunkIdx = 0;
            PagedVector<char>& pool = blobChunkForAppend(bytes.size(), chunkIdx);
            const std::uint32_t start = static_cast<std::uint32_t>(pool.size());
            pool.appendRun(bytes.data(), static_cast<std::int32_t>(bytes.size()));
            retainedBlobBytes_ += static_cast<std::uint64_t>(bytes.size());
            const int64_t k = lbKey(lb);
            const MailHead* h = mailHeads.find(k);
            const std::int32_t prev = (h != nullptr) ? h->lastRef : -1;
            const std::int32_t cnt = (h != nullptr) ? h->count : 0;
            const std::int32_t refIdx = mailRefs.size();
            mailRefs.push_back(BlobRef{
                start, static_cast<std::uint32_t>(bytes.size()), prev, chunkIdx });
            mailHeads.upsert(k, MailHead{ refIdx, cnt + 1 });
            totalCommittedHistoryBytes +=
                static_cast<std::uint64_t>(bytes.size()) + sizeof(BlobRef);
            const std::uint64_t retained =
                retainedBlobBytes_
                + static_cast<std::uint64_t>(mailRefs.size()) * sizeof(BlobRef);
            if (retained > peakRetainedHistoryBytes)
                peakRetainedHistoryBytes = retained;
        }

        /// @brief Serialize one LB's outgoing routing mailbox (`RoutingColdMail`) and
        ///        append it to its chain — the direct-from-`RoutingColdMail` twin of
        ///        `commit(const Memory*, Mail)`, with no transient heap `Mail`.
        ///
        /// @details Identical chain bookkeeping to the heap overload; only the
        /// serializer differs (`Codec<Mail>::serialize(const DeloadableMailOut&)`,
        /// which emits the same bytes as the equivalent heap `Mail`). Called at the
        /// single-threaded post-join commit barrier + the grid-build startup
        /// commit: once per LB per cycle in the sweep, plus the same-barrier
        /// theorem-mail commit of the root and the incubator anchor LB.
        ///
        /// @param lb   The producing LB.
        /// @param src  The LB's deloadable `mailOut` for this cycle.
        void commit(const Memory* lb, const DeloadableMailOut& src) {
            // The blob carries GLOBAL mailInterner ids; serialize decodes src's
            // private mailbox ids via lb->mailOutInterner and re-interns globally
            // (single-threaded commit seam, so the mint is race-free).
            commitBlob(lb, Codec<Mail>::serialize(src, lb->mailOutInterner));
        }

        /// @brief Append one serialized batch to the blob pool without linking
        ///        it into any block's chain.
        ///
        /// @details
        /// The blob is no block's mail: no pull finds it. Its reader names it
        /// by the returned location and decodes it with `readBlobInto`, like
        /// a pulled batch. The shared fact store keeps one such blob per
        /// anchor fact (the fact's statement and the history it rests on), so
        /// a block below the anchor takes a single fact in through the mail
        /// absorb (D-868). Called at the
        /// single-threaded commit seam only. The blob lives as long as the
        /// pool: a batch that keeps detached blobs does not roll its mail
        /// history (`retireDeliveredBatches` would drop them).
        ///
        /// @param bytes The serialized batch (`Codec<Mail>::serialize`).
        /// @return The blob's location; `prev` is -1 (no chain).
        /// @invariant Called single-threaded, between the parallel phases.
        /// @see readBlobInto, SharedFactStore::divert.
        BlobRef appendDetachedBlob(const std::vector<char>& bytes) {
            assert(!bytes.empty() && "MailLog::appendDetachedBlob: an empty blob");
            std::int32_t chunkIdx = 0;
            PagedVector<char>& pool = blobChunkForAppend(bytes.size(), chunkIdx);
            const std::uint32_t start = static_cast<std::uint32_t>(pool.size());
            pool.appendRun(bytes.data(), static_cast<std::int32_t>(bytes.size()));
            retainedBlobBytes_ += static_cast<std::uint64_t>(bytes.size());
            totalCommittedHistoryBytes += static_cast<std::uint64_t>(bytes.size());
            const std::uint64_t retained =
                retainedBlobBytes_
                + static_cast<std::uint64_t>(mailRefs.size()) * sizeof(BlobRef);
            if (retained > peakRetainedHistoryBytes)
                peakRetainedHistoryBytes = retained;
            return BlobRef{ start, static_cast<std::uint32_t>(bytes.size()), -1, chunkIdx };
        }

        /// @brief Reassemble and decode one blob from the specified (possibly
        ///        page-straddling) blob chunk.
        ///
        /// @details
        /// Reads from `mailBlobChunks[chunk]` span-by-span (`contiguousRun`)
        /// into a local buffer before `Codec<Mail>::deserialize`. A pure read of
        /// the frozen pool — safe to call concurrently from the parallel pull.
        ///
        /// @param chunk Chunk index in `mailBlobChunks`.
        /// @param start Byte offset of the blob in that chunk.
        /// @param len   Blob length in bytes.
        /// @return The decoded batch (statements + exprOriginMap only).
        Mail readBlob(std::int32_t chunk, std::uint32_t start, std::uint32_t len) const {
            assert(chunk >= 0 && static_cast<std::size_t>(chunk) < mailBlobChunks.size()
                && "MailLog::readBlob: chunk out of range");
            const PagedVector<char>& pool = mailBlobChunks[static_cast<std::size_t>(chunk)];
            assert(static_cast<std::int64_t>(start) + static_cast<std::int64_t>(len) <= pool.size()
                && "MailLog::readBlob: blob range out of bounds");
            std::vector<char> buf;
            buf.reserve(len);
            std::int32_t i = static_cast<std::int32_t>(start);
            const std::int32_t endByte = static_cast<std::int32_t>(start + len);
            while (i < endByte) {
                std::int32_t runLen = 0;
                const char* p = pool.contiguousRun(i, runLen);
                const std::int32_t take =
                    (runLen < endByte - i) ? runLen : (endByte - i);
                buf.insert(buf.end(), p, p + take);
                i += take;
            }
            return Codec<Mail>::deserialize(buf.data(),
                                            static_cast<int32_t>(buf.size()));
        }

        /// @brief Reassemble and decode one blob from chunk 0.
        ///
        /// @details Convenience overload forwarding to `readBlob(0, start, len)`.
        ///
        /// @param start Byte offset of the blob in chunk 0.
        /// @param len   Blob length in bytes.
        /// @return The decoded batch (statements + exprOriginMap only).
        Mail readBlob(std::uint32_t start, std::uint32_t len) const {
            return readBlob(0, start, len);
        }

        /// @brief Decode one blob from the specified chunk STRAIGHT into a
        ///        `RoutingColdMail` inbox, reading it pool-native (0% heap).
        ///
        /// @details Forwards to
        /// `Codec<Mail>::deserializeInto(mailBlobChunks[chunk], start, len, inbox)`.
        ///
        /// @param chunk Chunk index in `mailBlobChunks`.
        /// @param start Byte offset of the blob in that chunk.
        /// @param len   Blob length in bytes.
        /// @param inbox The receiver's `mailIn` (a `RoutingColdMail`), folded in place.
        void readBlobInto(std::int32_t chunk, std::uint32_t start, std::uint32_t len,
                          RoutingColdMail& inbox) const {
            assert(chunk >= 0 && static_cast<std::size_t>(chunk) < mailBlobChunks.size()
                && "MailLog::readBlobInto: chunk out of range");
            const PagedVector<char>& pool = mailBlobChunks[static_cast<std::size_t>(chunk)];
            assert(static_cast<std::int64_t>(start) + static_cast<std::int64_t>(len) <= pool.size()
                && "MailLog::readBlobInto: blob range out of bounds");
            Codec<Mail>::deserializeInto(pool, start, len, inbox);
        }

        /// @brief Decode one blob from chunk 0 straight into a `RoutingColdMail` inbox.
        ///
        /// @details Convenience overload forwarding to `readBlobInto(0, start, len, inbox)`.
        ///
        /// @param start Byte offset of the blob in chunk 0.
        /// @param len   Blob length in bytes.
        /// @param inbox The receiver's `mailIn` (a `RoutingColdMail`), folded in place.
        void readBlobInto(std::uint32_t start, std::uint32_t len,
                          RoutingColdMail& inbox) const {
            readBlobInto(0, start, len, inbox);
        }

        /// @brief Ingest every un-seen ancestor batch into a receiver's routing
        ///        inbox — the PRODUCTION pull, decoding pool-native (0% heap).
        ///
        /// @details
        /// Called in `performElemPhase1` before the pre-burst `mailIn` absorb. For
        /// each ancestor on the recipient's registered list it walks the NEW tail
        /// of that ancestor's ref chain — the `count − cursor` newest refs, the
        /// batches not yet ingested — newest-first via the `prev` back-link,
        /// decoding each blob STRAIGHT into `inbox` (`readBlobInto` →
        /// `Codec<Mail>::deserializeInto(mailBlobPool, ...)` via a `PoolMailSource`,
        /// no transient heap `Mail`), then advances the cursor cell to the
        /// ancestor's count with the disjoint no-dirty write. The walk is
        /// newest-first while the heap prototype merged oldest-first; the order is
        /// irrelevant — statements merge set-wise and the receiver's absorb sorts
        /// origin vectors before its capped fold. Every access is a pure read of
        /// frozen state except the one cursor write per edge, which touches only
        /// this recipient's own cell.
        ///
        /// The chain walk is DUPLICATED verbatim from the `Mail&` oracle overload
        /// (each self-contained, no shared templated helper), so that only this
        /// overload textually names `readBlobInto` — production reachability of the
        /// heap `readBlob` / `mergeBatchInto` oracle path is thereby severed, and
        /// they leave the `performElemPhase1` inventory tree.
        ///
        /// @param recipient  The pulling LB (must be registered).
        /// @param inbox      The receiver's `mailIn` (a `RoutingColdMail`), folded
        ///                   in place.
        /// @invariant `setValueAtRelaxed` writes only this recipient's disjoint
        ///            cursor cells (race-free across recipients — [I-94]).
        /// @see pull(const Memory*, Mail&) — the heap oracle / test twin;
        ///      readBlobInto; Codec<Mail>::deserializeInto.
        void pull(const Memory* recipient, RoutingColdMail& inbox) {
            const int64_t r = lbKey(recipient);
            const int32_t edgesId = mailEdges.lookup(r);
            if (edgesId == 0) return;   // no ancestors (e.g. the root)
            const int32_t ancCount = mailEdges.runLen(edgesId);
            for (int32_t k = 0; k < ancCount; ++k) {
                const int64_t a = mailEdges.valueAt(edgesId, k);
                const MailHead* h = mailHeads.find(a);
                const int32_t n = (h != nullptr) ? h->count : 0;
                const CursorKey ck{ static_cast<std::uint64_t>(r),
                                    static_cast<std::uint64_t>(a) };
                const int32_t* cp = mailCursor.find(ck);
                assert(cp != nullptr
                    && "MailLog::pull: cursor cell missing — every edge is "
                       "pre-created at registration (Rule 19)");
                const int32_t c = *cp;
                std::int32_t ref = (h != nullptr) ? h->lastRef : -1;
                for (int32_t step = 0; step < n - c; ++step) {
                    assert(ref >= 0
                        && "MailLog::pull: ref chain underran the batch count");
                    const BlobRef br = mailRefs[ref];
                    readBlobInto(br.chunk, br.start, br.len, inbox);
                    ref = br.prev;
                }
                if (n != c) mailCursor.setValueAtRelaxed(ck, n);
            }
        }

        /// @brief Ingest every un-seen ancestor batch into a heap `Mail` receiver —
        ///        the retained oracle / test twin (heap `readBlob` +
        ///        `mergeBatchInto`).
        ///
        /// @details
        /// Byte-identical chain walk to the `RoutingColdMail` production overload,
        /// duplicated verbatim (no shared templated helper), differing ONLY in the
        /// per-batch decode: each blob is decoded to a transient heap `Mail`
        /// (`readBlob`) and folded via `mergeBatchInto`. It has NO production
        /// caller — every prover pull passes a `RoutingColdMail` — so it stays out
        /// of the `performElemPhase1` tree; it survives as the differential-test
        /// oracle and the round-trip reference the unit tests build against.
        ///
        /// @param recipient  The pulling LB (must be registered).
        /// @param inbox      A heap `Mail`, merged into in place.
        /// @invariant `setValueAtRelaxed` writes only this recipient's disjoint
        ///            cursor cells (race-free across recipients — [I-94]).
        /// @see pull(const Memory*, RoutingColdMail&) — the production overload;
        ///      readBlob; mergeBatchInto.
        void pull(const Memory* recipient, Mail& inbox) {
            const int64_t r = lbKey(recipient);
            const int32_t edgesId = mailEdges.lookup(r);
            if (edgesId == 0) return;   // no ancestors (e.g. the root)
            const int32_t ancCount = mailEdges.runLen(edgesId);
            for (int32_t k = 0; k < ancCount; ++k) {
                const int64_t a = mailEdges.valueAt(edgesId, k);
                const MailHead* h = mailHeads.find(a);
                const int32_t n = (h != nullptr) ? h->count : 0;
                const CursorKey ck{ static_cast<std::uint64_t>(r),
                                    static_cast<std::uint64_t>(a) };
                const int32_t* cp = mailCursor.find(ck);
                assert(cp != nullptr
                    && "MailLog::pull: cursor cell missing — every edge is "
                       "pre-created at registration (Rule 19)");
                const int32_t c = *cp;
                std::int32_t ref = (h != nullptr) ? h->lastRef : -1;
                for (int32_t step = 0; step < n - c; ++step) {
                    assert(ref >= 0
                        && "MailLog::pull: ref chain underran the batch count");
                    const BlobRef br = mailRefs[ref];
                    const Mail batch = readBlob(br.chunk, br.start, br.len);
                    mergeBatchInto(batch, inbox);
                    ref = br.prev;
                }
                if (n != c) mailCursor.setValueAtRelaxed(ck, n);
            }
        }

        /// @brief Release the delivered blob/reference history while preserving
        ///        the routing graph and cumulative delivery positions.
        ///
        /// @details
        /// Called single-threaded after phase 3 has joined and before the next
        /// commit sweep, only for a grid whose every LB was active when the grid
        /// was built. `mailBlobPool` and `mailRefs` return their pages to the mail
        /// arena for reuse. `mailEdges`, `mailCursor`, and each `MailHead::count`
        /// remain unchanged; every `MailHead::lastRef` becomes `-1`, so the next
        /// commit opens a fresh retained chain while cumulative counts continue
        /// to advance against the preserved cursors.
        ///
        /// The caller owns the safety proof: an initially dormant LB may later
        /// activate and therefore forbids this operation for its entire execution
        /// batch. LBs that started active may deactivate permanently after their
        /// last pull and do not require future catch-up history.
        ///
        /// @return Exact logical bytes released: serialized blobs plus `BlobRef`
        ///         records. Routing/index storage is deliberately excluded.
        /// @invariant No parallel pull or commit is running while pages and chain
        ///            heads are changed.
        /// @see Prover::proveKernel for the post-phase-3 call site.
        std::uint64_t retireDeliveredBatches() {
            const std::uint64_t retiredBytes =
                retainedBlobBytes_
                + static_cast<std::uint64_t>(mailRefs.size()) * sizeof(BlobRef);
            for (PagedVector<char>& chunk : mailBlobChunks) {
                chunk.clear();
            }
            mailBlobChunks.clear();
            mailBlobChunks.emplace_back(blobArena_, blobDirty_);
            retainedBlobBytes_ = 0;
            mailRefs.clear();
            for (std::int32_t id = 1; id <= mailHeads.count(); ++id) {
                const MailHead head = mailHeads.valueAt(id);
                assert(head.count >= 0
                    && "MailLog::retireDeliveredBatches: negative head count");
                mailHeads.inner().setValueAt(
                    id, MailHead{ -1, head.count });
            }
            return retiredBytes;
        }

        /// @brief Poll whether a recipient has any un-ingested ancestor mail —
        ///        the fold-free twin of @ref pull, for the quiescence wake.
        ///
        /// @details
        /// Walks the recipient's registered ancestor list exactly as `pull` does,
        /// but performs NO decode / merge and advances NO cursor: it returns
        /// `true` the instant any ancestor's committed batch count exceeds the
        /// recipient's cursor for that edge — i.e. `pull` would deliver at least
        /// one batch. This is case B of the quiescent-burst skip predicate
        /// (D-194): a converged LB with pending mail must still
        /// be swept so its phase-1 pull runs and it absorbs the mail in the same
        /// iteration the reference would (I-55 latency preserved). Evaluated
        /// single-threaded at `proveKernel`'s active-build, reading ONLY the
        /// never-deloaded mail pool (`mailHeads` / `mailEdges` / `mailCursor`,
        /// I-94 / I-101) — so it never forces a reload of a cold recipient and
        /// never reads residency (the I-106 / I-108 determinism doctrine). A
        /// handful of integer comparisons per ancestor; the LB tree is shallow.
        ///
        /// @param recipient The LB to poll (must be registered; the root, with no
        ///                  ancestors, always polls `false`).
        /// @return `true` iff some registered ancestor has a batch the recipient
        ///         has not yet ingested.
        /// @invariant Every cursor cell is pre-created at registration; a present
        ///            ancestor head with an absent cursor cell asserts (Rule 19).
        /// @see pull — the ingesting walk this mirrors without the fold.
        bool mailPeek(const Memory* recipient) const {
            const int64_t r = lbKey(recipient);
            const int32_t edgesId = mailEdges.lookup(r);
            if (edgesId == 0) return false;   // no ancestors (e.g. the root)
            const int32_t ancCount = mailEdges.runLen(edgesId);
            for (int32_t k = 0; k < ancCount; ++k) {
                const int64_t a = mailEdges.valueAt(edgesId, k);
                const MailHead* h = mailHeads.find(a);
                const int32_t n = (h != nullptr) ? h->count : 0;
                const CursorKey ck{ static_cast<std::uint64_t>(r),
                                    static_cast<std::uint64_t>(a) };
                const int32_t* cp = mailCursor.find(ck);
                assert(cp != nullptr
                    && "MailLog::mailPeek: cursor cell missing — every edge is "
                       "pre-created at registration (Rule 19)");
                if (n > *cp) return true;
            }
            return false;
        }

        /// @brief Drop all batches, refs, heads, edges, and cursors at
        ///        execution-batch teardown (`destroyGrid`).
        ///
        /// @details
        /// Empties every cold container and returns its pages to the mail arena
        /// (the arena keeps its blocks for the next batch). The `Memory*` keys are
        /// about to be deleted, so this prevents a stale pointer-keyed entry from
        /// aliasing a reused address in the next batch's grid. The two telemetry
        /// counters deliberately survive so `run_modes::fullRun` can print the
        /// completed batch's measurement after grid teardown.
        void clear() {
            for (PagedVector<char>& chunk : mailBlobChunks) {
                chunk.clear();
            }
            mailBlobChunks.clear();
            mailBlobChunks.emplace_back(blobArena_, blobDirty_);
            retainedBlobBytes_ = 0;
            mailRefs.clear();
            mailHeads.resetToFresh();
            mailEdges.resetToFresh();
            mailCursor.resetToFresh();
            mailProducers.resetToFresh();
        }

        /// @brief Whether the log holds nothing — no blobs, refs, heads, edges,
        ///        cursors, or producers.
        ///
        /// @return `true` when all containers are empty (the
        ///         post-`clear` / pre-registration state).
        bool empty() const {
            return blobPoolEmpty() && mailRefs.empty()
                && mailHeads.empty() && mailEdges.empty()
                && mailCursor.empty() && mailProducers.empty();
        }
    };

}  // namespace gl
