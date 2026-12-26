/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include "dirty_state.hpp"
#include "global_memory_manager.hpp"
#include "lb_arena.hpp"
#include "paged_vector.hpp"
#include "scratch_string.hpp"
#include "typed_cold_map.hpp"
#include "../mail_log.hpp"
#include "../memory.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <vector>

namespace gl {

    /// @brief Per-worker-slot off-arena staging store for outgoing cross-LB
    ///        mail emitted during a burst (`Memory::mailOut`).
    ///
    /// @details
    /// Eliminates Barrier Seam Window A's logic-block reload sweep under forced
    /// SSD deloading. At the end of `Prover::performElemPhase3` — AFTER
    /// `hashburst_dump::dumpExit` has read any target trace (Rule 14) and WHILE
    /// the producing worker still holds `stewardClaim == WorkerOwned` —
    /// `stageBlock` extracts the logic block's canonical sorted `mailOut` payload
    /// with private per-block string identifiers into the calling worker slot's
    /// never-deloaded `LbArena` on the mail pool (`PoolPurpose::Sealed`), then
    /// clears `body.mailOut` (`body.clearMailOut()`) before the claim releases.
    ///
    /// At `ProofBarrier::finish` (single-threaded post-join seam), the barrier
    /// builds a temporary `TypedColdMap` index from logic-block key to
    /// `(slotIndex, entryIndex)` on the mail pool, iterates `bodies` in
    /// deterministic order, and calls `commitEntry` to re-intern private
    /// string identifiers into the global `mailInterner()` in exact emission
    /// order before appending to `MailLog`. Because the emitted wire order and
    /// global interning sequence match `Codec<Mail>::serialize(const
    /// DeloadableMailOut&, const ValueInterner&)`, the committed `Codec<Mail>`
    /// blobs and `mailInterner()` assignments are bit-identical without touching
    /// evicted logic blocks. Once committed, `closeAndRelease` returns every
    /// staging block to the pool before Barrier Seam Window B opens.
    ///
    /// @invariant No `gl::Memory` object layout field is added or modified.
    /// @invariant Worker threads write only to their disjoint `slotIndex`
    ///            during `open() .. closeAndRelease()`; all global interning
    ///            (`mailInterner()`) and `MailLog` appends execute
    ///            single-threaded at `ProofBarrier::finish`.
    /// @see MailLog, DeloadableMailOut, ProofBarrier::finish.
    class StagedMailOutStore {
    public:
        /// @brief Locator of one staged outgoing mailbox record inside its
        ///        worker slot's `entries` column.
        struct EntryLocation {
            /// @brief Worker slot index in `[0, slots_.size())`.
            int32_t slotIndex = -1;
            /// @brief Entry index inside `slots_[slotIndex].entries`.
            int32_t entryIndex = -1;
        };

        /// @brief Metadata record for one staged logic block's serialized record.
        struct StagedEntry {
            /// @brief Runtime logic-block identity key (`MailLog::lbKey(&body)`).
            int64_t lbKey = 0;
            /// @brief Byte offset of the staged record in the slot's `bytes`.
            int32_t offset = 0;
            /// @brief Byte length of the staged record in the slot's `bytes`.
            int32_t length = 0;
            /// @brief Source `body.mailOutLiveBytes` captured before clearing.
            int64_t sourceLiveBytes = 0;
        };

        /// @brief Reusable single-threaded scratch buffers for `commitEntry`
        ///        across a barrier mail-commit sweep.
        struct CommitScratch {
            /// @brief Private-string byte slice descriptor `(offset, len, hash)` inside
            ///        `recordBuf` for the staged record being committed.
            struct StringSlice {
                int32_t offset = 0;
                int32_t len = 0;
                uint64_t hash = 0;
            };
            /// @brief Private string table index reused across logic blocks.
            std::vector<StringSlice> slices;
            /// @brief Private-id -> global `mailInterner()` id map reused across
            ///        logic blocks.
            std::vector<int32_t> privToGlobal;
            /// @brief Reused serialized `Codec<Mail>` output buffer.
            std::vector<char> blobBuf;
            /// @brief Reused contiguous buffer holding one staged block record.
            std::vector<char> recordBuf;
        };

        /// @brief Bind the staging store to its backing pool (default
        ///        `&mailMemory()`).
        ///
        /// @details Stores only the pool pointer; no blocks are drawn until
        /// `open` / `stageBlock`.
        ///
        /// @param pool Backing `GlobalMemoryManager` (must remain valid while
        ///             this store is open).
        explicit StagedMailOutStore(GlobalMemoryManager* pool = &mailMemory())
            : pool_(pool) {
            assert(pool_ != nullptr && "StagedMailOutStore: pool must be non-null");
        }

        StagedMailOutStore(const StagedMailOutStore&) = delete;
        StagedMailOutStore& operator=(const StagedMailOutStore&) = delete;

        /// @brief Destroy the staging store, releasing any still-open staging
        ///        blocks back to the pool.
        ///
        /// @details Ensures destructor teardown never leaks pool blocks even if
        /// an early test teardown skips an explicit `closeAndRelease` call.
        ~StagedMailOutStore() {
            if (open_) {
                closeAndRelease();
            }
        }

        /// @brief Arm per-worker staging slots for a burst of @p workers
        ///        threads.
        ///
        /// @details Asserts that no prior staging window is still open and that
        /// any existing slot arenas start empty. Creates additional slots if
        /// @p workers exceeds the current slot count, and records an optional
        /// excluded logic block (such as `incubatorAnchorLb` under
        /// `shared_anchor_facts`) whose `mailOut` must remain unstaged for
        /// special barrier handling.
        ///
        /// @param workers    Worker slot count (`>= 1`).
        /// @param excludedLb Optional logic block excluded from off-arena
        ///                   staging (`nullptr` when none).
        /// @return Nothing.
        void open(unsigned workers, const Memory* excludedLb = nullptr) {
            assert(!open_ && "StagedMailOutStore::open: already open");
            assert(workers >= 1 && "StagedMailOutStore::open: requires >= 1 worker");
            while (slots_.size() < static_cast<std::size_t>(workers)) {
                slots_.emplace_back(pool_);
            }
            for (const Slot& s : slots_) {
                assert(s.entries.empty() && s.bytes.empty() && s.totalSourceLiveBytes == 0
                    && "StagedMailOutStore::open: un-released slot state");
            }
            excludedLb_ = excludedLb;
            open_ = true;
        }

        /// @brief Query whether a burst staging window is currently open.
        ///
        /// @details Reads the open flag managed by `open` and `closeAndRelease`.
        ///
        /// @return `true` between `open` and `closeAndRelease`.
        bool isOpen() const { return open_; }

        /// @brief Query whether @p lb is explicitly excluded from off-arena
        ///        staging for the current burst.
        ///
        /// @details Allows `Prover::performElemPhase3` to check anchor-block
        /// exclusion in O(1) without calling `BlockMailProcessor::incubatorAnchorLb`.
        ///
        /// @param lb Logic block candidate pointer.
        /// @return `true` when open and `@p lb` equals the excluded block.
        bool isExcluded(const Memory* lb) const {
            return open_ && excludedLb_ != nullptr && lb == excludedLb_;
        }

        /// @brief Serialize @p body's `mailOut` payload into worker slot
        ///        @p slotIndex using private string identifiers, then clear
        ///        @p body.mailOut before claim release (zero heap allocation).
        ///
        /// @details Emits the private string table (`1..internedCount()`) with
        /// each string's precomputed `coldKeyHash` alongside its length and bytes,
        /// and the exact canonical sort order used by `Codec<Mail>::serialize(const
        /// DeloadableMailOut&, const ValueInterner&)`: statements sorted by
        /// `(expression, validity, ascending unique levels)`, origins sorted by
        /// `(expression, validity)`, and statement flags sorted by
        /// `(expression, validity)`. Uses caller-supplied @p scratch (`ScratchArena`)
        /// with `ChunkSortedOrdinals` and zero-copy cold peeks so the Phase 3
        /// production path performs zero heap allocations (Rule 28, I-138). Does
        /// not touch the global `mailInterner()`.
        ///
        /// @param body      Claimed, resident logic block with pending mailOut.
        /// @param slotIndex Calling worker's slot index (`< workers`).
        /// @param scratch   Per-worker `ScratchArena` used for temporary sort
        ///                  indices and page-straddling origin peeks (rewound
        ///                  before return).
        /// @return Nothing.
        /// @invariant After return, `body.mailOut.empty() && !body.mailOutPending
        ///            && body.mailOutLiveBytes == 0`.
        void stageBlock(Memory& body, unsigned slotIndex, ScratchArena& scratch) {
            assert(open_ && "StagedMailOutStore::stageBlock: store is not open");
            assert(static_cast<std::size_t>(slotIndex) < slots_.size()
                && "StagedMailOutStore::stageBlock: slotIndex out of range");
            assert(body.mailOutPending && !body.mailOut.empty()
                && "StagedMailOutStore::stageBlock: block has no outgoing mail");
            assert(!isExcluded(&body)
                && "StagedMailOutStore::stageBlock: excluded logic block must stay unstaged");

            ScratchScope stageScope(scratch);
            Slot& slot = slots_[static_cast<std::size_t>(slotIndex)];
            const DeloadableMailOut& hm = body.mailOut;
            const ValueInterner& senderMi = body.mailOutInterner;
            const int32_t startOffset = slot.bytes.size();

            // 1. Copy sender's private string table (ids 1..stringCount) with
            // precomputed coldKeyHash digests so barrier commit mints without re-hashing.
            const int32_t stringCount = senderMi.internedCount();
            assert(stringCount >= 0
                && "StagedMailOutStore::stageBlock: negative stringCount");
            appendPod(slot.bytes, stringCount);
            for (int32_t id = 1; id <= stringCount; ++id) {
                const StrSpan sp = senderMi.decodeView(id);
                assert(sp.len >= 0 && "StagedMailOutStore::stageBlock: negative span length");
                const uint64_t hash = coldKeyHash(sp.len > 0 ? sp : StrSpan("", 0));
                appendPod(slot.bytes, sp.len);
                appendPod(slot.bytes, hash);
                if (sp.len > 0) {
                    slot.bytes.appendRun(sp.ptr, sp.len);
                }
            }

            const auto ewvCompare = [](StrSpan ae, StrSpan av, StrSpan be, StrSpan bv) {
                const int c = compareSpans(ae, be);
                return c != 0 ? c : compareSpans(av, bv);
            };
            const auto unpackOriginIds = [](int64_t pk, int32_t& exprId, int32_t& validId) {
                exprId = static_cast<int32_t>(static_cast<uint64_t>(pk) >> 32);
                validId = static_cast<int32_t>(pk & 0xFFFFFFFFLL);
            };

            // 2. Statements sorted canonically (0% heap via ChunkSortedOrdinals).
            const int32_t stCount = hm.statements_.count();
            appendPod(slot.bytes, stCount);
            if (stCount > 0) {
                ScratchScope stScope(scratch);
                const auto stmtLess = [&](int32_t a, int32_t b) {
                    const RawStatementKey ka = parseStatementKeySpan(hm.statements_.keyAt(a));
                    const RawStatementKey kb = parseStatementKeySpan(hm.statements_.keyAt(b));
                    const int c = ewvCompare(
                        senderMi.decodeView(ka.originalId),
                        senderMi.decodeView(ka.validityId),
                        senderMi.decodeView(kb.originalId),
                        senderMi.decodeView(kb.validityId));
                    if (c != 0) return c < 0;
                    ScratchScope cmpScope(scratch);
                    int32_t stackA[kStackLevelCap];
                    int32_t stackB[kStackLevelCap];
                    const int32_t* ptrA = nullptr;
                    const int32_t* ptrB = nullptr;
                    const int32_t nA = extractSortedUniqueLevels(ka, stackA, kStackLevelCap, scratch, ptrA);
                    const int32_t nB = extractSortedUniqueLevels(kb, stackB, kStackLevelCap, scratch, ptrB);
                    return std::lexicographical_compare(ptrA, ptrA + nA, ptrB, ptrB + nB);
                };
                ChunkSortedOrdinals<decltype(stmtLess)> stmtOrder(scratch, stCount, 1, stmtLess);
                for (int32_t si = 0; si < stCount; ++si) {
                    ScratchScope emitScope(scratch);
                    const int32_t id = stmtOrder.next();
                    const RawStatementKey k = parseStatementKeySpan(hm.statements_.keyAt(id));
                    int32_t stackLv[kStackLevelCap];
                    const int32_t* lvPtr = nullptr;
                    const int32_t lvCount = extractSortedUniqueLevels(k, stackLv, kStackLevelCap, scratch, lvPtr);
                    appendPod(slot.bytes, k.originalId);
                    appendPod(slot.bytes, k.validityId);
                    appendPod(slot.bytes, lvCount);
                    for (int32_t i = 0; i < lvCount; ++i) {
                        appendPod(slot.bytes, lvPtr[i]);
                    }
                }
            }

            // 3. Origins sorted canonically (0% heap via ChunkSortedOrdinals + peekRecordBytes).
            const int32_t originCount = hm.origins_.count();
            appendPod(slot.bytes, originCount);
            if (originCount > 0) {
                ScratchScope ogScope(scratch);
                const auto originLess = [&](int32_t a, int32_t b) {
                    int32_t ae = 0, av = 0, be = 0, bv = 0;
                    unpackOriginIds(hm.origins_.decodeKey(a), ae, av);
                    unpackOriginIds(hm.origins_.decodeKey(b), be, bv);
                    return ewvCompare(senderMi.decodeView(ae), senderMi.decodeView(av),
                                      senderMi.decodeView(be), senderMi.decodeView(bv)) < 0;
                };
                ChunkSortedOrdinals<decltype(originLess)> originOrder(scratch, originCount, 1, originLess);
                for (int32_t oi = 0; oi < originCount; ++oi) {
                    const int32_t rowId = originOrder.next();
                    int32_t keyOrigId = 0;
                    int32_t keyValidId = 0;
                    unpackOriginIds(hm.origins_.decodeKey(rowId), keyOrigId, keyValidId);
                    appendPod(slot.bytes, keyOrigId);
                    appendPod(slot.bytes, keyValidId);
                    const int32_t recCount = hm.origins_.runLen(rowId);
                    appendPod(slot.bytes, recCount);
                    for (int32_t rIdx = 0; rIdx < recCount; ++rIdx) {
                        ScratchScope recScope(scratch);
                        int32_t recLen = 0;
                        const char* rp = hm.origins_.peekRecordBytes(rowId, rIdx, recLen, scratch);
                        const MailOriginBlobView v = viewMailOriginBlob(rp, recLen);
                        assert(static_cast<std::size_t>(v.tag)
                                < static_cast<std::size_t>(OriginTag::COUNT)
                            && "StagedMailOutStore::stageBlock: history line with an unknown tag");
                        appendPod(slot.bytes, static_cast<int32_t>(static_cast<OriginTag>(v.tag)));
                        appendPod(slot.bytes, static_cast<int32_t>(v.depN));
                        for (int32_t d = 0; d < v.depN; ++d) {
                            int32_t depOrigId = 0;
                            int32_t depValidId = 0;
                            unpackOriginIds(mailOriginDepAt(v, d), depOrigId, depValidId);
                            appendPod(slot.bytes, depOrigId);
                            appendPod(slot.bytes, depValidId);
                        }
                    }
                }
            }

            // 4. Statement flags sorted canonically (0% heap via ChunkSortedOrdinals).
            const int32_t flagCount = hm.statementFlags_.count();
            appendPod(slot.bytes, flagCount);
            if (flagCount > 0) {
                ScratchScope flScope(scratch);
                const auto flagLess = [&](int32_t a, int32_t b) {
                    int32_t ae = 0, av = 0, be = 0, bv = 0;
                    unpackOriginIds(hm.statementFlags_.decodeKey(a), ae, av);
                    unpackOriginIds(hm.statementFlags_.decodeKey(b), be, bv);
                    return ewvCompare(senderMi.decodeView(ae), senderMi.decodeView(av),
                                      senderMi.decodeView(be), senderMi.decodeView(bv)) < 0;
                };
                ChunkSortedOrdinals<decltype(flagLess)> flagOrder(scratch, flagCount, 1, flagLess);
                for (int32_t fi = 0; fi < flagCount; ++fi) {
                    const int32_t rowId = flagOrder.next();
                    int32_t flOrigId = 0;
                    int32_t flValidId = 0;
                    unpackOriginIds(hm.statementFlags_.decodeKey(rowId), flOrigId, flValidId);
                    appendPod(slot.bytes, flOrigId);
                    appendPod(slot.bytes, flValidId);
                    appendPod(slot.bytes, hm.statementFlags_.valueAt(rowId));
                }
            }

            const int32_t endOffset = slot.bytes.size();
            const int64_t sourceBytes = body.mailOutLiveBytes;
            slot.entries.push_back(StagedEntry{
                MailLog::lbKey(&body),
                startOffset,
                endOffset - startOffset,
                sourceBytes });
            slot.totalSourceLiveBytes += sourceBytes;

            body.clearMailOut();
        }

        /// @brief Sum of source `mailOutLiveBytes` captured by `stageBlock`
        ///        across all worker slots in the current burst.
        ///
        /// @details Used to compute barrier telemetry `peakDeloadableMailOutBytes`
        /// after `body.clearMailOut()` zeroed the per-block live-byte counters.
        ///
        /// @return Total staged source live bytes (telemetry only).
        int64_t totalStagedSourceLiveBytes() const {
            int64_t sum = 0;
            for (const Slot& s : slots_) sum += s.totalSourceLiveBytes;
            return sum;
        }

        /// @brief Total number of logic-block entries currently staged across
        ///        all worker slots.
        ///
        /// @details Asserts that the store is open and sums each slot's entry count.
        ///
        /// @return Total staged logic-block count.
        int32_t totalStagedEntries() const {
            assert(open_ && "StagedMailOutStore::totalStagedEntries: store is not open");
            int32_t sum = 0;
            for (const Slot& s : slots_) sum += s.entries.size();
            return sum;
        }

        /// @brief Populate @p indexOut with `(lbKey -> EntryLocation)` for every
        ///        staged entry across all worker slots.
        ///
        /// @details Asserts that each logic block appears at most once in the
        /// staged set.
        ///
        /// @param indexOut Caller-owned `TypedColdMap` to populate.
        /// @return Nothing.
        void buildIndex(TypedColdMap<int64_t, EntryLocation>& indexOut) const {
            assert(open_ && "StagedMailOutStore::buildIndex: store is not open");
            for (std::size_t si = 0; si < slots_.size(); ++si) {
                const Slot& s = slots_[si];
                const int32_t n = s.entries.size();
                for (int32_t ei = 0; ei < n; ++ei) {
                    const StagedEntry e = s.entries[ei];
                    assert(indexOut.find(e.lbKey) == nullptr
                        && "StagedMailOutStore::buildIndex: duplicate staged lbKey");
                    indexOut.insert(e.lbKey, EntryLocation{
                        static_cast<int32_t>(si), ei });
                }
            }
        }

        /// @brief Re-intern one staged logic block's private strings globally in
        ///        emission order and commit the resulting `Codec<Mail>` blob
        ///        to @p log without reloading @p lb.
        ///
        /// @details Single-threaded seam only (mints into `mailInterner()` using
        /// the precomputed `coldKeyHash` stored by `stageBlock`). Copies the
        /// staged record once into `scratch.recordBuf`, copies the canonical
        /// payload suffix into `scratch.blobBuf`, and rewrites private string
        /// identifiers to global `mailInterner()` identifiers in place.
        /// Reuses caller-supplied @p scratch vectors (`slices`, `privToGlobal`,
        /// `blobBuf`, `recordBuf`) across all committed logic blocks in a burst.
        /// Emits the identical wire bytes and `mailInterner()` id assignments as
        /// `MailLog::commit(lb, lb->mailOut)`.
        ///
        /// @param lb      Logic block whose staged batch is committed.
        /// @param loc     Locator returned by `buildIndex`.
        /// @param log     Destination `MailLog` receiving the committed blob.
        /// @param scratch Reusable barrier-sweep buffers (`CommitScratch`).
        /// @return Nothing.
        void commitEntry(const Memory* lb,
                         const EntryLocation& loc,
                         MailLog& log,
                         CommitScratch& scratch) const {
            assert(open_ && "StagedMailOutStore::commitEntry: store is not open");
            assert(loc.slotIndex >= 0
                && static_cast<std::size_t>(loc.slotIndex) < slots_.size()
                && "StagedMailOutStore::commitEntry: slotIndex out of range");
            const Slot& slot = slots_[static_cast<std::size_t>(loc.slotIndex)];
            assert(loc.entryIndex >= 0 && loc.entryIndex < slot.entries.size()
                && "StagedMailOutStore::commitEntry: entryIndex out of range");
            const StagedEntry entry = slot.entries[loc.entryIndex];
            assert(entry.lbKey == MailLog::lbKey(lb)
                && "StagedMailOutStore::commitEntry: locator does not match lb");
            assert(entry.length >= static_cast<int32_t>(sizeof(int32_t))
                && "StagedMailOutStore::commitEntry: record shorter than stringCount");

            scratch.recordBuf.resize(static_cast<std::size_t>(entry.length));
            slot.bytes.copyRunTo(entry.offset, entry.length, scratch.recordBuf.data());
            const char* const base = scratch.recordBuf.data();
            const auto rdI32 = [](const char* p) -> int32_t {
                int32_t v = 0;
                std::memcpy(&v, p, sizeof(int32_t));
                return v;
            };
            const auto rdU64 = [](const char* p) -> uint64_t {
                uint64_t v = 0;
                std::memcpy(&v, p, sizeof(uint64_t));
                return v;
            };
            const auto wrI32 = [](char* p, int32_t v) {
                std::memcpy(p, &v, sizeof(int32_t));
            };

            int32_t cur = 0;
            const int32_t stringCount = rdI32(base + cur);
            cur += static_cast<int32_t>(sizeof(int32_t));
            assert(stringCount >= 0
                && "StagedMailOutStore::commitEntry: negative stringCount");
            scratch.slices.resize(static_cast<std::size_t>(stringCount) + 1);
            for (int32_t id = 1; id <= stringCount; ++id) {
                assert(entry.length - cur >= static_cast<int32_t>(sizeof(int32_t) + sizeof(uint64_t))
                    && "StagedMailOutStore::commitEntry: truncated string header");
                const int32_t len = rdI32(base + cur);
                const uint64_t hash = rdU64(base + cur + 4);
                cur += 12;
                assert(len >= 0 && "StagedMailOutStore::commitEntry: negative string len");
                assert(len <= entry.length - cur
                    && "StagedMailOutStore::commitEntry: truncated string payload");
                scratch.slices[static_cast<std::size_t>(id)] =
                    CommitScratch::StringSlice{ cur, len, hash };
                cur += len;
            }

            scratch.privToGlobal.assign(static_cast<std::size_t>(stringCount) + 1, 0);
            const auto resolveGlobal = [&](int32_t privId) -> int32_t {
                assert(privId >= 1 && privId <= stringCount
                    && "StagedMailOutStore::commitEntry: private id out of range");
                int32_t& mapped = scratch.privToGlobal[static_cast<std::size_t>(privId)];
                if (mapped != 0) return mapped;
                const CommitScratch::StringSlice sl = scratch.slices[static_cast<std::size_t>(privId)];
                mapped = mailInterner().mintHashed(
                    sl.len > 0 ? StrSpan(base + sl.offset, sl.len) : StrSpan("", 0),
                    sl.hash);
                return mapped;
            };

            const int32_t payloadBytes = entry.length - cur;
            assert(payloadBytes >= 3 * static_cast<int32_t>(sizeof(int32_t))
                && (payloadBytes % static_cast<int32_t>(sizeof(int32_t))) == 0
                && "StagedMailOutStore::commitEntry: invalid payload byte length");
            scratch.blobBuf.resize(static_cast<std::size_t>(payloadBytes));
            std::memcpy(scratch.blobBuf.data(), base + cur, static_cast<std::size_t>(payloadBytes));

            char* const out = scratch.blobBuf.data();
            const int32_t wordCount = payloadBytes / static_cast<int32_t>(sizeof(int32_t));
            int32_t pos = 0;
            const auto readWord = [&]() -> int32_t {
                assert(pos < wordCount && "StagedMailOutStore::commitEntry: truncated payload word");
                return rdI32(out + (pos++) * static_cast<int32_t>(sizeof(int32_t)));
            };
            const auto rewriteEwv = [&]() {
                assert(wordCount - pos >= 2 && "StagedMailOutStore::commitEntry: truncated EWV pair");
                char* const pOrig = out + pos * static_cast<int32_t>(sizeof(int32_t));
                char* const pValid = out + (pos + 1) * static_cast<int32_t>(sizeof(int32_t));
                wrI32(pOrig, resolveGlobal(rdI32(pOrig)));
                wrI32(pValid, resolveGlobal(rdI32(pValid)));
                pos += 2;
            };

            // 1. Statements
            const int32_t stCount = readWord();
            assert(stCount >= 0 && "StagedMailOutStore::commitEntry: negative stCount");
            for (int32_t i = 0; i < stCount; ++i) {
                rewriteEwv();
                const int32_t lvCount = readWord();
                assert(lvCount >= 0 && lvCount <= wordCount - pos
                    && "StagedMailOutStore::commitEntry: truncated level list");
                pos += lvCount;
            }

            // 2. Origins
            const int32_t originCount = readWord();
            assert(originCount >= 0 && "StagedMailOutStore::commitEntry: negative originCount");
            for (int32_t i = 0; i < originCount; ++i) {
                rewriteEwv();
                const int32_t recCount = readWord();
                assert(recCount >= 0 && "StagedMailOutStore::commitEntry: negative recCount");
                for (int32_t r = 0; r < recCount; ++r) {
                    assert(wordCount - pos >= 2
                        && "StagedMailOutStore::commitEntry: truncated origin header");
                    ++pos;  // tag
                    const int32_t depCount = readWord();
                    assert(depCount >= 0 && "StagedMailOutStore::commitEntry: negative depCount");
                    for (int32_t d = 0; d < depCount; ++d) {
                        rewriteEwv();
                    }
                }
            }

            // 3. Statement flags
            const int32_t flagCount = readWord();
            assert(flagCount >= 0 && "StagedMailOutStore::commitEntry: negative flagCount");
            for (int32_t i = 0; i < flagCount; ++i) {
                rewriteEwv();
                assert(pos < wordCount && "StagedMailOutStore::commitEntry: truncated flag value");
                ++pos;  // flagVal
            }

            assert(pos == wordCount && "StagedMailOutStore::commitEntry: trailing unconsumed bytes");
            log.commitBlob(lb, scratch.blobBuf);
        }

        /// @brief Release all staged bytes, entries, and slot arena blocks back
        ///        to the mail pool and close the staging window.
        ///
        /// @details Clears every slot's paged containers before calling
        /// `arena.releaseAll()`, zeroes source-live-byte counters, clears any
        /// excluded logic-block pointer, and marks the store closed.
        ///
        /// @return Nothing.
        void closeAndRelease() {
            assert(open_ && "StagedMailOutStore::closeAndRelease: store is not open");
            for (Slot& s : slots_) {
                s.bytes.clear();
                s.entries.clear();
                s.arena.releaseAll();
                s.totalSourceLiveBytes = 0;
            }
            excludedLb_ = nullptr;
            open_ = false;
        }

        /// @brief Report all slot arenas' resident block ranges for memory-census
        ///        snapshots.
        ///
        /// @details Walks each initialized slot arena inside a `peak_snapshot`
        /// owner scope to attribute staging pool blocks separately from `MailLog`.
        ///
        /// @return Nothing.
        void observeResidentRanges() const {
            for (const Slot& s : slots_) {
                s.arena.observeResidentRanges();
            }
        }

    private:
        static constexpr int32_t kStackLevelCap = 256;

        /// @brief Zero-copy header and packed level-bytes view over one raw
        ///        `Codec<IntMailStatementKey>` span.
        struct RawStatementKey {
            int32_t originalId = 0;
            int32_t validityId = 0;
            int32_t levelCount = 0;
            const char* levelBytes = nullptr;
        };

        /// @brief Decode `(originalId, validityId, levelCount, levelBytes)`
        ///        zero-copy from one `Codec<IntMailStatementKey>` key span.
        ///
        /// @details Reads fixed-width little-endian header scalars with
        /// `std::memcpy`, asserts the exact byte length (`12 + 4 * levelCount`),
        /// and exposes a pointer into the packed `int32_t` level run without
        /// heap allocation.
        ///
        /// @param raw Encoded byte span returned by `TypedColdKeySet::keyAt`.
        /// @return Parsed zero-copy view of the header ids and packed level bytes.
        static RawStatementKey parseStatementKeySpan(StrSpan raw) {
            assert(raw.len >= 3 * static_cast<int32_t>(sizeof(int32_t))
                && "StagedMailOutStore::parseStatementKeySpan: truncated header");
            RawStatementKey out;
            std::memcpy(&out.originalId, raw.ptr, sizeof(int32_t));
            std::memcpy(&out.validityId, raw.ptr + sizeof(int32_t), sizeof(int32_t));
            std::memcpy(&out.levelCount, raw.ptr + 2 * sizeof(int32_t), sizeof(int32_t));
            assert(out.levelCount >= 0
                && "StagedMailOutStore::parseStatementKeySpan: negative levelCount");
            const int64_t expectedLen = 3LL * static_cast<int64_t>(sizeof(int32_t))
                + static_cast<int64_t>(out.levelCount) * static_cast<int64_t>(sizeof(int32_t));
            assert(static_cast<int64_t>(raw.len) == expectedLen
                && "StagedMailOutStore::parseStatementKeySpan: byte length mismatch");
            out.levelBytes = raw.ptr + 3 * sizeof(int32_t);
            return out;
        }

        /// @brief Copy, sort, and deduplicate @p key's `int32_t` levels without
        ///        heap allocation.
        ///
        /// @details Writes into caller-provided @p stackBuf when
        /// `key.levelCount <= stackCap`, or allocates temporary storage from
        /// @p scratch otherwise, then sorts ascending and removes duplicates.
        ///
        /// @param key      Parsed zero-copy view of one statement key.
        /// @param stackBuf Caller stack buffer of length @p stackCap.
        /// @param stackCap Element capacity of @p stackBuf.
        /// @param scratch  Fallback scratch arena for level runs above @p stackCap.
        /// @param outPtr   [out] Resulting pointer to sorted unique levels.
        /// @return Number of sorted unique levels at @p outPtr.
        static int32_t extractSortedUniqueLevels(const RawStatementKey& key,
                                                 int32_t* stackBuf,
                                                 int32_t stackCap,
                                                 ScratchArena& scratch,
                                                 const int32_t*& outPtr) {
            if (key.levelCount == 0) {
                outPtr = stackBuf;
                return 0;
            }
            int32_t* dst = stackBuf;
            if (key.levelCount > stackCap) {
                dst = reinterpret_cast<int32_t*>(scratch.resolve(scratch.alloc(
                    key.levelCount * static_cast<int32_t>(sizeof(int32_t)),
                    static_cast<int32_t>(alignof(int32_t)))));
            }
            for (int32_t i = 0; i < key.levelCount; ++i) {
                std::memcpy(&dst[i],
                            key.levelBytes + i * static_cast<int32_t>(sizeof(int32_t)),
                            sizeof(int32_t));
            }
            std::sort(dst, dst + key.levelCount);
            const int32_t* uniqueEnd = std::unique(dst, dst + key.levelCount);
            outPtr = dst;
            return static_cast<int32_t>(uniqueEnd - dst);
        }

        struct Slot {
            LbArena arena;
            DirtyState dirty = DirtyState::Clean;
            PagedVector<char> bytes;
            PagedVector<StagedEntry> entries;
            int64_t totalSourceLiveBytes = 0;

            explicit Slot(GlobalMemoryManager* pool)
                : arena(pool),
                  dirty(DirtyState::Clean),
                  bytes(&arena, &dirty),
                  entries(&arena, &dirty) {
                arena.setPurpose(PoolPurpose::Sealed);
            }

            Slot(const Slot&) = delete;
            Slot& operator=(const Slot&) = delete;
        };

        /// @brief Append the raw little-endian bytes of POD scalar @p x to @p dst.
        ///
        /// @details Avoids manual byte shifts and pairs with `commitEntry`
        /// during single-threaded barrier commit.
        ///
        /// @tparam T Trivially copyable scalar type.
        /// @param dst Destination `PagedVector<char>` staging stream.
        /// @param x   Scalar value whose bytes are appended.
        /// @return Nothing.
        template <typename T>
        static void appendPod(PagedVector<char>& dst, const T& x) {
            dst.appendRun(reinterpret_cast<const char*>(&x),
                          static_cast<int32_t>(sizeof(T)));
        }

        GlobalMemoryManager* pool_ = nullptr;
        std::deque<Slot> slots_;
        const Memory* excludedLb_ = nullptr;
        bool open_ = false;
    };

}  // namespace gl
