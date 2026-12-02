/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

// The hashing of the cold maps (D-635) as one source: the byte-key digest,
// its probe-rejection tag and the FNV-1a digest of the fixed-size keys. The
// cold maps (`cold_hash_map.hpp`) and `str_ops.hpp` hash with these
// functions. Standalone on purpose: it includes no other project header but
// the qualifier macros of `gl_portable.hpp`.

#include "gl_portable.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>


namespace gl {

    /// @brief MurmurHash64A multiplier shared by every cold-key hash step.
    ///
    /// @details The constant `m` of MurmurHash64A.
    GL_CONSTANT uint64_t kColdHashMultiplier = 0xc6a4a7935bd1e995ULL;

    /// @brief Initial MurmurHash64A state of a key of @p length bytes.
    ///
    /// @details
    /// The fixed seed `0x8445d61a4e774912` mixed with the byte length, the start
    /// of `coldKeyHash`.
    ///
    /// @param length Key length in bytes; `>= 0`.
    /// @return The seeded state.
    /// @see coldKeyHashBytes.
    GL_HD uint64_t coldHashSeed(int32_t length) {
        return 0x8445d61a4e774912ULL
            ^ (GL_CAST(uint64_t)(GL_CAST(uint32_t)(length)) * kColdHashMultiplier);
    }

    /// @brief Fold one little-endian 8-byte word into a MurmurHash64A state.
    ///
    /// @details The per-word step of `coldKeyHash`: scramble the word, then
    /// mix it into the state with one multiply.
    ///
    /// @param state Current state.
    /// @param word The next 8 key bytes read in host (little-endian) order.
    /// @return The new state.
    /// @see coldHashSeed, coldHashFinish.
    GL_HD uint64_t coldHashMixWord(uint64_t state, uint64_t word) {
        word *= kColdHashMultiplier;
        word ^= word >> 47;
        word *= kColdHashMultiplier;
        state ^= word;
        return state * kColdHashMultiplier;
    }

    /// @brief Fold the 1 to 7 tail bytes, held as one zero-extended word.
    ///
    /// @details The last step before the avalanche when the length is not a
    /// multiple of 8.
    ///
    /// @param state Current state.
    /// @param tail The tail bytes in the low bytes of a zeroed word.
    /// @return The new state.
    /// @see coldHashMixWord.
    GL_HD uint64_t coldHashMixTail(uint64_t state, uint64_t tail) {
        state ^= tail;
        return state * kColdHashMultiplier;
    }

    /// @brief Final avalanche of a MurmurHash64A state.
    ///
    /// @details Mixes the high bits into the low bits the masked probe uses.
    ///
    /// @param state State after the last word or tail.
    /// @return The digest.
    /// @see coldKeyHashBytes.
    GL_HD uint64_t coldHashFinish(uint64_t state) {
        state ^= state >> 47;
        state *= kColdHashMultiplier;
        return state ^ (state >> 47);
    }

    /// @brief Read 8 bytes at an arbitrary address as one little-endian word.
    ///
    /// @details A byte copy, so any alignment is allowed; every supported
    /// host is little-endian.
    ///
    /// @param bytes At least 8 readable bytes.
    /// @return The word.
    GL_HD uint64_t coldLoadWord(GL_CPTR(GL_UCHAR) bytes) {
        uint64_t word = 0;
        memcpy(&word, bytes, 8);
        return word;
    }

    /// @brief Read the 0 to 8 bytes at an arbitrary address as the low bytes
    ///        of one zero-extended little-endian word.
    ///
    /// @details The tail step of `coldKeyHashBytes`; a byte copy, so any
    /// alignment is allowed.
    ///
    /// @param bytes At least @p count readable bytes.
    /// @param count Byte count, 0 to 8.
    /// @return The word.
    GL_HD uint64_t coldLoadTail(GL_CPTR(GL_UCHAR) bytes, int32_t count) {
        uint64_t word = 0;
        memcpy(&word, bytes, static_cast<std::size_t>(count));
        return word;
    }

    /// @brief MurmurHash64A digest of a contiguous byte key — the placement
    ///        and probe hash of the byte-key cold maps (`coldKeyHash`).
    ///
    /// @details
    /// Seed with the length, fold every whole 8-byte word, fold the tail as one
    /// zero-extended word, avalanche.
    ///
    /// @param bytes Key bytes; may be null only when @p length is 0.
    /// @param length Key length; `>= 0`.
    /// @return The 64-bit digest.
    /// @see coldKeyHash.
    GL_HD uint64_t coldKeyHashBytes(GL_CPTR(GL_CHAR) bytes, int32_t length) {
        GL_CPTR(GL_UCHAR) p = GL_PTR_CAST(GL_CPTR(GL_UCHAR))(bytes);
        uint64_t state = coldHashSeed(length);
        int32_t left = length;
        while (left >= 8) {
            state = coldHashMixWord(state, coldLoadWord(p));
            p = p + 8;
            left -= 8;
        }
        if (left > 0) state = coldHashMixTail(state, coldLoadTail(p, left));
        return coldHashFinish(state);
    }

    /// @brief 64-bit FNV-1a digest of a byte span — the probe hash of the
    ///        fixed-size-key cold maps (`hashSpan`).
    ///
    /// @details One xor and one multiply per byte. Fixed-size keys keep it:
    /// its structure-following placement probes packed integer pairs tightly.
    ///
    /// @param bytes Bytes; may be null only when @p length is 0.
    /// @param length Byte count; `>= 0`.
    /// @return The digest.
    /// @see hashSpan.
    GL_HD uint64_t fnvHashBytes(GL_CPTR(GL_CHAR) bytes, int32_t length) {
        uint64_t state = 14695981039346656037ULL;
        for (int32_t i = 0; i < length; ++i) {
            state ^= GL_CAST(uint64_t)(GL_CAST(GL_UCHAR)(bytes[i]));
            state *= 1099511628211ULL;
        }
        return state;
    }

    /// @brief Probe-rejection tag of a byte-key digest: its top 18 bits.
    ///
    /// @details The index places keys by the low bits, so the tag takes the
    /// high bits, independent of the bucket (`coldKeyTag`).
    ///
    /// @param hash A `coldKeyHashBytes` digest.
    /// @return The tag, below 2^18.
    /// @see coldKeyTag.
    GL_HD_CONSTEXPR uint32_t coldTagOf(uint64_t hash) {
        return GL_CAST(uint32_t)(hash >> 46);
    }

}
