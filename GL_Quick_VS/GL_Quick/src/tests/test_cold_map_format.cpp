/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// The hashing of the cold maps (D-635): `cold_map_format.hpp` reproduces the
// digests the cold maps computed before the shared source.

#include "test_harness.hpp"

#include "../memory.hpp"
#include "../memory_infra/cold_hash_map.hpp"
#include "../memory_infra/cold_map_format.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace {
    // The byte-key hash as the cold maps computed it before the shared source
    // (MurmurHash64A, seed 0x8445d61a4e774912) — the oracle for the move.
    uint64_t referenceColdKeyHash(const char* bytes, int32_t n) {
        constexpr uint64_t m = 0xc6a4a7935bd1e995ULL;
        constexpr int r = 47;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(bytes);
        uint64_t h = 0x8445d61a4e774912ULL ^ (static_cast<uint64_t>(static_cast<uint32_t>(n)) * m);
        while (n >= 8) {
            uint64_t k;
            std::memcpy(&k, p, 8);
            k *= m; k ^= k >> r; k *= m;
            h ^= k; h *= m;
            p += 8; n -= 8;
        }
        if (n > 0) {
            uint64_t tail = 0;
            std::memcpy(&tail, p, static_cast<std::size_t>(n));
            h ^= tail; h *= m;
        }
        h ^= h >> r; h *= m; h ^= h >> r;
        return h;
    }

    uint64_t referenceFnv(const char* bytes, int32_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t i = 0; i < n; ++i) { h ^= static_cast<unsigned char>(bytes[i]); h *= 1099511628211ULL; }
        return h;
    }

    // Deterministic pseudo-random words.
    uint32_t mixWord(uint32_t x) {
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return x;
    }

    // A counted byte key: [count, payload length, payload words...].
    std::vector<int32_t> countedKeyWords(int32_t i) {
        const int32_t count = 1 + i % 3;
        const int32_t payload = 2 * count + 2 * (i % 4);
        std::vector<int32_t> words = { count, payload };
        for (int32_t w = 0; w < payload; ++w)
            words.push_back(static_cast<int32_t>(mixWord(static_cast<uint32_t>(i * 131 + w)) % 5000));
        return words;
    }

    gl::StrSpan wordBytes(const std::vector<int32_t>& words) {
        return gl::StrSpan(reinterpret_cast<const char*>(words.data()),
            static_cast<int32_t>(words.size() * sizeof(int32_t)));
    }
}

TEST(cold_map_format, digests_match_the_reference_hashes) {
    std::vector<char> bytes(96);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<char>(mixWord(static_cast<uint32_t>(i)));
    for (int32_t offset = 0; offset < 8; ++offset)
        for (int32_t length = 0; length <= 80; ++length) {
            const char* p = bytes.data() + offset;
            ASSERT_EQ(gl::coldKeyHashBytes(p, length), referenceColdKeyHash(p, length));
            ASSERT_EQ(gl::coldKeyHash(gl::StrSpan(p, length)), referenceColdKeyHash(p, length));
            ASSERT_EQ(gl::fnvHashBytes(p, length), referenceFnv(p, length));
            ASSERT_EQ(gl::hashSpan(gl::StrSpan(p, length)), referenceFnv(p, length));
        }
    for (int32_t i = 0; i < 64; ++i) {
        const std::vector<int32_t> words = countedKeyWords(i);
        const uint64_t joined = gl::coldKeyHashBytes(wordBytes(words).ptr, wordBytes(words).len);
        ASSERT_EQ(joined, referenceColdKeyHash(wordBytes(words).ptr, wordBytes(words).len));
        ASSERT_EQ(gl::coldTagOf(joined), gl::coldKeyTag(joined));
    }
}

TEST(cold_map_format, byte_loads_read_little_endian) {
    std::vector<char> bytes(24);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<char>(mixWord(static_cast<uint32_t>(i + 41)));
    for (int32_t offset = 0; offset < 8; ++offset) {
        const unsigned char* p = reinterpret_cast<const unsigned char*>(bytes.data() + offset);
        for (int32_t count = 0; count <= 8; ++count) {
            uint64_t expected = 0;
            for (int32_t i = 0; i < count; ++i) expected |= static_cast<uint64_t>(p[i]) << (8 * i);
            ASSERT_EQ(gl::coldLoadTail(p, count), expected);
        }
    }
}
