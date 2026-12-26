/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "scratch_string.hpp"
#include "str_ops.hpp"
#include "../parameters.hpp"
#include <cstdio>

namespace gl {

    /// @brief Store an ordered premise run as one interner-ready string.
    /// @details Newlines separate flat signed atoms and cannot occur in MPL.
    /// Unary runs retain their original atom spelling.
    /// @param arena String scratch owning the result.
    /// @param premises Ordered nonempty premise run.
    /// @param count Premise count, at most the storage cap of a rule (asserted).
    /// @return Complete ordered premise-chain bytes.
    inline ScratchString joinCompositionPremises(ScratchArena& arena,
        const StrSpan* premises, int count) {
        assert(count > 0 && count <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        int length = count - 1;
        for (int i = 0; i < count; ++i) length += premises[i].len;
        char* buffer = arena.allocBytes(length);
        int position = 0;
        for (int i = 0; i < count; ++i) {
            if (i) buffer[position++] = '\n';
            std::memcpy(buffer + position, premises[i].ptr, premises[i].len);
            position += premises[i].len;
        }
        assert(position == length);
        return ScratchString::wrap(arena, buffer, length);
    }

    /// @brief Normalize every bound name in a complete producer chain.
    /// @details First occurrence follows ordered premises then head. Fixed
    /// parameters and repeated argument identities retain their exact meaning.
    /// @param arena String scratch owning the outputs.
    /// @param premises Complete ordered input premises.
    /// @param count Number of premises, at most the storage cap of a rule (asserted).
    /// @param sourceHead Input head.
    /// @param chain Receives newline-separated normalized premises.
    /// @param head Receives the normalized head.
    /// @return Nothing.
    inline void normalizeCompositionChain(ScratchArena& arena, const StrSpan* premises,
        int count, StrSpan sourceHead, ScratchString& chain, ScratchString& head) {
        constexpr int capacity = ExecutionParameters::MAX_RULE_CHAIN_ELEMENTS * ExecutionParameters::MAX_ARITY;
        assert(count > 0 && count <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        StrReplacement mapping[capacity];
        char numbers[capacity][12];
        int size = 0;
        for (int atom = 0; atom <= count; ++atom) {
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int arity = getArgsSpans(atom == count ? sourceHead : premises[atom],
                arguments, ExecutionParameters::MAX_ARITY);
            for (int i = 0; i < arity; ++i) {
                if (startsWithSpan(arguments[i], "u_", 2)) continue;
                int found = 0;
                while (found < size && !equalSpans(mapping[found].key, arguments[i])) ++found;
                if (found < size) continue;
                assert(size < capacity);
                const int length = writeDecimalDigits(numbers[size], size + 1);
                assert(length > 0 && length < static_cast<int>(sizeof(numbers[size])));
                mapping[size] = {arguments[i], StrSpan(numbers[size], length)};
                ++size;
            }
        }
        StrSpan normalized[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        for (int i = 0; i < count; ++i)
            normalized[i] = replaceKeysScratch(arena, premises[i], mapping, size);
        chain = joinCompositionPremises(arena, normalized, count);
        head = replaceKeysScratch(arena, sourceHead, mapping, size);
    }

    /// @brief The two defined outcomes of a unary implication match.
    /// @details Incompatibility is an ordinary logical result, not an error.
    enum class UnaryCompositionMatch { incompatible, matched };

    /// @brief Compose a complete producer chain with one unary consumer.
    /// @details Intermediate ports must bijectively cover both complete source
    /// binder sets; fixed parameters cannot specialize a binder. Every producer
    /// premise survives in order and every binder occurs in the resulting chain.
    /// @param arena Caller-owned string scratch for successful outputs.
    /// @param premises Complete producer premise run.
    /// @param count Producer premise count.
    /// @param firstHead Producer terminal head.
    /// @param secondPremise Consumer's sole premise.
    /// @param secondHead Consumer terminal head.
    /// @param chain Receives the normalized result premise chain on a match.
    /// @param head Receives the normalized result head on a match.
    /// @return Matched or logically incompatible.
    inline UnaryCompositionMatch composeImplicationChain(ScratchArena& arena,
        const StrSpan* premises, int count, StrSpan firstHead, StrSpan secondPremise,
        StrSpan secondHead, ScratchString& chain, ScratchString& head) {
        assert(count > 0 && count <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
        if ((firstHead.ptr[0] == '!') != (secondPremise.ptr[0] == '!')
            || !equalSpans(extractExpressionUniversalSpan(firstHead), extractExpressionUniversalSpan(secondPremise)))
            return UnaryCompositionMatch::incompatible;
        StrSpan left[ExecutionParameters::MAX_ARITY], right[ExecutionParameters::MAX_ARITY];
        const int arity = getArgsSpans(firstHead, left, ExecutionParameters::MAX_ARITY);
        if (arity != getArgsSpans(secondPremise, right, ExecutionParameters::MAX_ARITY))
            return UnaryCompositionMatch::incompatible;
        StrReplacement mapping[ExecutionParameters::MAX_ARITY];
        int mappingCount = 0;
        for (int i = 0; i < arity; ++i) {
            const bool leftFixed = startsWithSpan(left[i], "u_", 2);
            const bool rightFixed = startsWithSpan(right[i], "u_", 2);
            if (leftFixed || rightFixed) {
                if (!(leftFixed && rightFixed && equalSpans(left[i], right[i])))
                    return UnaryCompositionMatch::incompatible;
                continue;
            }
            bool seen = false;
            for (int j = 0; j < mappingCount; ++j) {
                const bool sameLeft = equalSpans(mapping[j].value, left[i]);
                const bool sameRight = equalSpans(mapping[j].key, right[i]);
                if (sameLeft != sameRight) return UnaryCompositionMatch::incompatible;
                seen |= sameLeft;
            }
            if (!seen) mapping[mappingCount++] = {right[i], left[i]};
        }
        bool survives[ExecutionParameters::MAX_ARITY]{};
        for (int atom = 0; atom <= count; ++atom) {
            StrSpan arguments[ExecutionParameters::MAX_ARITY];
            const int n = getArgsSpans(atom == count ? secondHead : premises[atom],
                arguments, ExecutionParameters::MAX_ARITY);
            for (int i = 0; i < n; ++i) {
                if (startsWithSpan(arguments[i], "u_", 2)) continue;
                int match = 0;
                while (match < mappingCount && !equalSpans(arguments[i],
                    atom == count ? mapping[match].key : mapping[match].value)) ++match;
                if (match == mappingCount) return UnaryCompositionMatch::incompatible;
                survives[match] = true;
            }
        }
        for (int i = 0; i < mappingCount; ++i)
            if (!survives[i]) return UnaryCompositionMatch::incompatible;
        const ScratchString translatedHead = replaceKeysScratch(arena, secondHead, mapping, mappingCount);
        normalizeCompositionChain(arena, premises, count, translatedHead, chain, head);
        return UnaryCompositionMatch::matched;
    }
}
