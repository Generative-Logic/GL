/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "extent_file.hpp"
#include "deload_disk_budget.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <iterator>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace gl {

    namespace {
        /// @brief Hand out a PROCESS-GLOBAL-unique open generation.
        ///
        /// @details
        /// Stamped into `PositionedFile::openGeneration_` at every `open` so
        /// the per-thread handle cache's (file, generation) key never collides
        /// across an object-address reuse. Starts at 1 (0 is the never-opened
        /// sentinel).
        ///
        /// @return A monotonically increasing id, unique for the process.
        uint64_t nextOpenGeneration() {
            static std::atomic<uint64_t> counter{ 0 };
            return counter.fetch_add(1, std::memory_order_relaxed) + 1;
        }

    }

#ifdef _WIN32

    namespace {
        /// @brief Per-thread cache of open handles, keyed by the file object
        ///        and its open generation so a reused / reopened `PositionedFile`
        ///        never serves a stale (closed) handle.
        ///
        /// @details
        /// One entry per (file, generation) a thread has done I/O on. In
        /// practice a single extent file lives at a time, so this vector holds
        /// one element and the lookup is O(1). The handle is also registered
        /// in the owning file's `allHandles_` so `close` reaps it — this cache
        /// is only the lock-free fast path, not the ownership record.
        struct TlsHandleEntry {
            const PositionedFile* file;
            uint64_t generation;
            void* handle;
        };
        thread_local std::vector<TlsHandleEntry> g_tlsHandles;
    }

    void* PositionedFile::threadHandle() {
        assert(open_ && "positioned I/O on a closed extent file");
        for (const TlsHandleEntry& e : g_tlsHandles) {
            if (e.file == this && e.generation == openGeneration_) {
                assert(e.handle != INVALID_HANDLE_VALUE);
                return e.handle;
            }
        }
        // First I/O from this thread for this open-generation: open an
        // INDEPENDENT handle (own OS file object -> no shared file pointer,
        // no file-object serialization lock) and register it for close().
        HANDLE h = CreateFileW(
            path_.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        assert(h != INVALID_HANDLE_VALUE
            && "extent per-thread CreateFileW failed");
        {
            std::lock_guard<std::mutex> guard(mutex_);
            allHandles_.push_back(h);
        }
        g_tlsHandles.push_back(TlsHandleEntry{ this, openGeneration_, h });
        return h;
    }

    PositionedFile::~PositionedFile() {
        close();
    }

    void PositionedFile::open(const std::filesystem::path& path) {
        assert(!open_ && "extent file already open");
        HANDLE h = CreateFileW(
            path.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        assert(h != INVALID_HANDLE_VALUE && "extent CreateFileW failed");
        std::lock_guard<std::mutex> guard(mutex_);
        primaryHandle_ = h;
        path_ = path;
        fileSize_ = 0;
        openGeneration_ = nextOpenGeneration();
        open_ = true;
    }

    void PositionedFile::close() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!open_) return;
        for (void* h : allHandles_) {
            const BOOL ok = CloseHandle(static_cast<HANDLE>(h));
            assert(ok && "extent per-thread CloseHandle failed");
            (void)ok;
        }
        allHandles_.clear();
        // Truncate to zero: the transient contents leave no uncounted disk
        // space behind (DeloadDiskBudget counts a closed file as zero bytes).
        LARGE_INTEGER zero;
        zero.QuadPart = 0;
        const BOOL zk = SetFilePointerEx(
            static_cast<HANDLE>(primaryHandle_), zero, nullptr, FILE_BEGIN);
        assert(zk && "extent SetFilePointerEx failed");
        const BOOL tk = SetEndOfFile(static_cast<HANDLE>(primaryHandle_));
        assert(tk && "extent truncation at close failed");
        (void)zk;
        (void)tk;
        const BOOL ok = CloseHandle(static_cast<HANDLE>(primaryHandle_));
        assert(ok && "extent primary CloseHandle failed");
        (void)ok;
        primaryHandle_ = nullptr;
        deloadDiskBudget().accountResize(fileSize_, 0);
        fileSize_ = 0;
        // Leave openGeneration_ as-is: the next open draws a fresh global id,
        // so no stale thread-local (this, generation) entry can match.
        open_ = false;
    }

    void PositionedFile::preallocate(int64_t bytes) {
        assert(bytes >= 0);
        std::lock_guard<std::mutex> guard(mutex_);
        assert(open_ && "preallocate on a closed extent file");
        deloadDiskBudget().accountResize(fileSize_, bytes);
        LARGE_INTEGER li;
        li.QuadPart = bytes;
        const BOOL sk = SetFilePointerEx(
            static_cast<HANDLE>(primaryHandle_), li, nullptr, FILE_BEGIN);
        assert(sk && "extent SetFilePointerEx failed");
        (void)sk;
        const BOOL ek = SetEndOfFile(static_cast<HANDLE>(primaryHandle_));
        assert(ek && "extent preallocate SetEndOfFile failed — free disk space "
                     "on the project drive");
        (void)ek;
        fileSize_ = bytes;
    }

    void PositionedFile::grow(int64_t newSize) {
        std::lock_guard<std::mutex> guard(mutex_);
        assert(open_ && "grow on a closed extent file");
        assert(newSize >= fileSize_ && "extent grow must not shrink");
        deloadDiskBudget().accountResize(fileSize_, newSize);
        LARGE_INTEGER li;
        li.QuadPart = newSize;
        const BOOL sk = SetFilePointerEx(
            static_cast<HANDLE>(primaryHandle_), li, nullptr, FILE_BEGIN);
        assert(sk && "extent SetFilePointerEx failed");
        (void)sk;
        const BOOL ek = SetEndOfFile(static_cast<HANDLE>(primaryHandle_));
        assert(ek && "extent growth failed — free disk space or add a .deload "
                     "Defender exclusion");
        (void)ek;
        fileSize_ = newSize;
    }

    /// @brief Truncate the file's logical size down to `newSize`.
    ///
    /// @details
    /// Called after slab coalescing retracts the allocator's high-water below
    /// the chunk-rounded file end. Truncates the underlying OS file and credits
    /// the released bytes back to `DeloadDiskBudget`. Asserts
    /// `0 <= newSize <= fileSize()`, that the file is open, and that the OS
    /// truncation succeeded (Rule 19). Calling with `newSize == fileSize()` is a
    /// no-op. Under `mutex_`.
    ///
    /// @param newSize Target logical size in bytes; `0 <= newSize <= fileSize()`.
    /// @return Nothing.
    void PositionedFile::shrink(int64_t newSize) {
        assert(newSize >= 0 && "extent shrink size must be non-negative");
        std::lock_guard<std::mutex> guard(mutex_);
        assert(open_ && "shrink on a closed extent file");
        assert(newSize <= fileSize_ && "extent shrink must not grow");
        if (newSize == fileSize_) return;
        LARGE_INTEGER li;
        li.QuadPart = newSize;
        const BOOL sk = SetFilePointerEx(
            static_cast<HANDLE>(primaryHandle_), li, nullptr, FILE_BEGIN);
        assert(sk && "extent shrink SetFilePointerEx failed");
        (void)sk;
        const BOOL ek = SetEndOfFile(static_cast<HANDLE>(primaryHandle_));
        assert(ek && "extent shrink SetEndOfFile failed");
        (void)ek;
        deloadDiskBudget().accountResize(fileSize_, newSize);
        fileSize_ = newSize;
    }

    void PositionedFile::writeAt(int64_t offset, const void* buf, int64_t len) {
        assert(offset >= 0);
        assert(len >= 0);
        if (len > 0) deloadDiskBudget().markDataWritten();
        HANDLE h = static_cast<HANDLE>(threadHandle());
        const char* p = static_cast<const char*>(buf);
        int64_t pos = offset;
        int64_t remaining = len;
        while (remaining > 0) {
            const DWORD chunk = static_cast<DWORD>(
                remaining < kMaxIoChunkBytes ? remaining : kMaxIoChunkBytes);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(static_cast<uint64_t>(pos)
                & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(
                static_cast<uint64_t>(pos) >> 32);
            DWORD written = 0;
            const BOOL ok = WriteFile(h, p, chunk, &written, &ov);
            assert(ok && "extent WriteFile failed — free disk or check the "
                         ".deload path");
            assert(written == chunk && "extent WriteFile short write");
            (void)ok;
            pos += chunk;
            p += chunk;
            remaining -= chunk;
        }
    }

    void PositionedFile::readAt(int64_t offset, void* buf, int64_t len) {
        assert(offset >= 0);
        assert(len >= 0);
        HANDLE h = static_cast<HANDLE>(threadHandle());
        char* p = static_cast<char*>(buf);
        int64_t pos = offset;
        int64_t remaining = len;
        while (remaining > 0) {
            const DWORD chunk = static_cast<DWORD>(
                remaining < kMaxIoChunkBytes ? remaining : kMaxIoChunkBytes);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(static_cast<uint64_t>(pos)
                & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(
                static_cast<uint64_t>(pos) >> 32);
            DWORD got = 0;
            const BOOL ok = ReadFile(h, p, chunk, &got, &ov);
            assert(ok && "extent ReadFile failed");
            assert(got == chunk && "extent ReadFile short read — reading "
                                   "unwritten or foreign bytes");
            (void)ok;
            pos += chunk;
            p += chunk;
            remaining -= chunk;
        }
    }

#else   // POSIX

    int PositionedFile::threadHandle() {
        assert(open_ && "positioned I/O on a closed extent file");
        return fd_;   // pread/pwrite are safe from many threads at distinct offsets
    }

    PositionedFile::~PositionedFile() {
        close();
    }

    void PositionedFile::open(const std::filesystem::path& path) {
        assert(!open_ && "extent file already open");
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
        assert(fd >= 0 && "extent open() failed");
        std::lock_guard<std::mutex> guard(mutex_);
        fd_ = fd;
        path_ = path;
        fileSize_ = 0;
        openGeneration_ = nextOpenGeneration();
        open_ = true;
    }

    void PositionedFile::close() {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!open_) return;
        // Truncate to zero: the transient contents leave no uncounted disk
        // space behind (DeloadDiskBudget counts a closed file as zero bytes).
        const int t = ::ftruncate(fd_, 0);
        assert(t == 0 && "extent truncation at close failed");
        (void)t;
        const int r = ::close(fd_);
        assert(r == 0 && "extent close() failed");
        (void)r;
        fd_ = -1;
        deloadDiskBudget().accountResize(fileSize_, 0);
        fileSize_ = 0;
        // Next open draws a fresh global id; no stale TLS entry can match.
        open_ = false;
    }

    void PositionedFile::preallocate(int64_t bytes) {
        assert(bytes >= 0);
        std::lock_guard<std::mutex> guard(mutex_);
        assert(open_ && "preallocate on a closed extent file");
        deloadDiskBudget().accountResize(fileSize_, bytes);
        const int r = ::ftruncate(fd_, static_cast<off_t>(bytes));
        assert(r == 0 && "extent preallocate ftruncate failed — free disk space "
                         "on the project drive");
        (void)r;
        fileSize_ = bytes;
    }

    void PositionedFile::grow(int64_t newSize) {
        std::lock_guard<std::mutex> guard(mutex_);
        assert(open_ && "grow on a closed extent file");
        assert(newSize >= fileSize_ && "extent grow must not shrink");
        deloadDiskBudget().accountResize(fileSize_, newSize);
        const int r = ::ftruncate(fd_, static_cast<off_t>(newSize));
        assert(r == 0 && "extent growth ftruncate failed — free disk space or add "
                         "a .deload exclusion");
        (void)r;
        fileSize_ = newSize;
    }

    /// @brief Truncate the file's logical size down to `newSize`.
    ///
    /// @details
    /// Called after slab coalescing retracts the allocator's high-water below
    /// the chunk-rounded file end. Truncates the underlying OS file and credits
    /// the released bytes back to `DeloadDiskBudget`. Asserts
    /// `0 <= newSize <= fileSize()`, that the file is open, and that the OS
    /// truncation succeeded (Rule 19). Calling with `newSize == fileSize()` is a
    /// no-op. Under `mutex_`.
    ///
    /// @param newSize Target logical size in bytes; `0 <= newSize <= fileSize()`.
    /// @return Nothing.
    void PositionedFile::shrink(int64_t newSize) {
        assert(newSize >= 0 && "extent shrink size must be non-negative");
        std::lock_guard<std::mutex> guard(mutex_);
        assert(open_ && "shrink on a closed extent file");
        assert(newSize <= fileSize_ && "extent shrink must not grow");
        if (newSize == fileSize_) return;
        const int r = ::ftruncate(fd_, static_cast<off_t>(newSize));
        assert(r == 0 && "extent shrink ftruncate failed");
        (void)r;
        deloadDiskBudget().accountResize(fileSize_, newSize);
        fileSize_ = newSize;
    }

    void PositionedFile::writeAt(int64_t offset, const void* buf, int64_t len) {
        assert(offset >= 0);
        assert(len >= 0);
        if (len > 0) deloadDiskBudget().markDataWritten();
        const int fd = threadHandle();
        const char* p = static_cast<const char*>(buf);
        int64_t pos = offset;
        int64_t remaining = len;
        while (remaining > 0) {
            const int64_t chunk =
                remaining < kMaxIoChunkBytes ? remaining : kMaxIoChunkBytes;
            const ssize_t n = ::pwrite(fd, p, static_cast<size_t>(chunk),
                                       static_cast<off_t>(pos));
            assert(n > 0 && "extent pwrite failed — free disk or check the "
                            ".deload path");
            pos += n;
            p += n;
            remaining -= n;
        }
    }

    void PositionedFile::readAt(int64_t offset, void* buf, int64_t len) {
        assert(offset >= 0);
        assert(len >= 0);
        const int fd = threadHandle();
        char* p = static_cast<char*>(buf);
        int64_t pos = offset;
        int64_t remaining = len;
        while (remaining > 0) {
            const int64_t chunk =
                remaining < kMaxIoChunkBytes ? remaining : kMaxIoChunkBytes;
            const ssize_t n = ::pread(fd, p, static_cast<size_t>(chunk),
                                      static_cast<off_t>(pos));
            assert(n > 0 && "extent pread short read — reading unwritten or "
                            "foreign bytes");
            pos += n;
            p += n;
            remaining -= n;
        }
    }

#endif

    bool PositionedFile::isOpen() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return open_;
    }

    int64_t PositionedFile::fileSize() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return fileSize_;
    }

    // ---- ExtentAllocator ------------------------------------------------

    int ExtentAllocator::classIndexFor(int64_t bytes) const {
        assert(blockBytes_ > 0 && "ExtentAllocator not initialized");
        assert(bytes >= 0);
        int64_t blocks = (bytes + blockBytes_ - 1) / blockBytes_;   // ceil
        if (blocks < 1) blocks = 1;
        int k = 0;
        int64_t cap = 1;
        while (cap < blocks) { cap <<= 1; ++k; }
        return k;
    }

    int ExtentAllocator::indexForClassBytes(int64_t classBytes) const {
        assert(blockBytes_ > 0 && "ExtentAllocator not initialized");
        assert(classBytes >= blockBytes_ && classBytes % blockBytes_ == 0
            && "extent classBytes not a block multiple");
        const int64_t mult = classBytes / blockBytes_;
        assert((mult & (mult - 1)) == 0
            && "extent classBytes not a power-of-two block multiple");
        int k = 0;
        while ((static_cast<int64_t>(1) << k) < mult) ++k;
        return k;
    }

    void ExtentAllocator::init(int64_t blockBytes) {
        assert(blockBytes > 0 && "ExtentAllocator block size must be positive");
        std::lock_guard<std::mutex> guard(mutex_);
        blockBytes_ = blockBytes;
        highWater_ = 0;
        allocatedBytes_ = 0;
        freeByOffset_.clear();
        freeBySize_.clear();
    }

    int64_t ExtentAllocator::classBytesFor(int64_t bytes) const {
        std::lock_guard<std::mutex> guard(mutex_);
        const int k = classIndexFor(bytes);
        return blockBytes_ << k;
    }

    /// @brief Allocate the smallest slab that holds `bytes` (see the declaration).
    ///
    /// @param bytes The image size to hold (header + payload); >= 0.
    /// @return The slab's offset and its class capacity.
    SlabAllocation ExtentAllocator::allocSlab(int64_t bytes) {
        std::lock_guard<std::mutex> guard(mutex_);
        const int k = classIndexFor(bytes);
        const int64_t classBytes = blockBytes_ << k;
        int64_t offset = 0;
        auto it = freeBySize_.lower_bound(std::make_pair(classBytes, int64_t{ 0 }));
        if (it != freeBySize_.end()) {
            const int64_t spanBytes = it->first;
            offset = it->second;
            freeBySize_.erase(it);
            const std::size_t erased = freeByOffset_.erase(offset);
            assert(erased == 1 && "extent freeByOffset_ out of sync on alloc");
            (void)erased;
            if (spanBytes > classBytes) {
                const int64_t remOffset = offset + classBytes;
                const int64_t remBytes = spanBytes - classBytes;
                const bool insOff = freeByOffset_.emplace(remOffset, remBytes).second;
                const bool insSize = freeBySize_.emplace(remBytes, remOffset).second;
                assert(insOff && insSize && "extent remainder insertion conflict");
                (void)insOff;
                (void)insSize;
            }
        } else {
            offset = highWater_;
            highWater_ += classBytes;
        }
        allocatedBytes_ += classBytes;
        return SlabAllocation{ offset, classBytes };
    }

    /// @brief Return a slab, coalesce adjacent free spans, and retract the
    ///        trailing high-water when freed (see the declaration).
    ///
    /// @param offset     The slab offset returned by `allocSlab`.
    /// @param classBytes The slab's class capacity (from the allocation).
    /// @return Nothing.
    void ExtentAllocator::freeSlab(int64_t offset, int64_t classBytes) {
        std::lock_guard<std::mutex> guard(mutex_);
        assert(blockBytes_ > 0 && "ExtentAllocator not initialized");
        assert(offset >= 0 && offset % blockBytes_ == 0
            && "extent freeSlab offset invalid");
        (void)indexForClassBytes(classBytes);
        assert(classBytes <= highWater_ && offset <= highWater_ - classBytes
            && "extent freeSlab offset out of range");
        assert(allocatedBytes_ >= classBytes
            && "extent freeSlab double-free / accounting underflow");
        int64_t start = offset;
        int64_t end = offset + classBytes;
        auto next = freeByOffset_.lower_bound(start);
        if (next != freeByOffset_.end()) {
            assert(end <= next->first
                && "extent freeSlab double-free / overlap with right free span");
            if (end == next->first) {
                end += next->second;
                const std::size_t erased =
                    freeBySize_.erase(std::make_pair(next->second, next->first));
                assert(erased == 1 && "extent freeBySize_ out of sync on right merge");
                (void)erased;
                next = freeByOffset_.erase(next);
            }
        }
        if (next != freeByOffset_.begin()) {
            auto prev = std::prev(next);
            assert(prev->first + prev->second <= start
                && "extent freeSlab double-free / overlap with left free span");
            if (prev->first + prev->second == start) {
                start = prev->first;
                const std::size_t erased =
                    freeBySize_.erase(std::make_pair(prev->second, prev->first));
                assert(erased == 1 && "extent freeBySize_ out of sync on left merge");
                (void)erased;
                freeByOffset_.erase(prev);
            }
        }
        if (end == highWater_) {
            highWater_ = start;
        } else {
            const int64_t span = end - start;
            const bool insOff = freeByOffset_.emplace(start, span).second;
            const bool insSize = freeBySize_.emplace(span, start).second;
            assert(insOff && insSize && "extent free span insertion conflict");
            (void)insOff;
            (void)insSize;
        }
        allocatedBytes_ -= classBytes;
        assert(((allocatedBytes_ != 0)
                || (highWater_ == 0 && freeByOffset_.empty() && freeBySize_.empty()))
            && "extent accounting leak on zero allocatedBytes");
    }

    /// @brief Clear all free spans and reset the high-water to 0 (see the
    ///        declaration).
    ///
    /// @return Nothing.
    void ExtentAllocator::reset() {
        std::lock_guard<std::mutex> guard(mutex_);
        highWater_ = 0;
        allocatedBytes_ = 0;
        freeByOffset_.clear();
        freeBySize_.clear();
    }

    int64_t ExtentAllocator::allocatedBytes() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return allocatedBytes_;
    }

    int64_t ExtentAllocator::highWaterBytes() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return highWater_;
    }

}
