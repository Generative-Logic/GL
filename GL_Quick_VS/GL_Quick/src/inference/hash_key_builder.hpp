/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"

namespace gl {
/// @brief Collect the remaining (fixed `u_`) arguments of a rule's premises.
/// @details Stateless: every operation is static and writes into caller-owned
/// output buffers; all construction operations retain their inline boundary.
class HashKeyBuilder {
public:

/// @brief Collect the distinct `u_`-stripped argument tails of an
        ///        admission key into a caller span buffer, sorted-unique — 0% heap.
        ///
        /// @details
        /// The span twin of the former `std::set<std::string>` collector: over
        /// every `key[i]`, `getArgsSpans` slices the flat `[...]` args; each arg
        /// that begins `u_` (asserted to contain exactly one `u_`) contributes
        /// its `u_`-stripped tail `StrSpan(arg.ptr+2, arg.len-2)` — a slice of
        /// `key[i]` (input lifetime). The gather buffer is `compareSpans`-sorted
        /// and adjacent-deduplicated, reproducing the former
        /// `std::set<std::string>` iteration order byte-for-byte, and the distinct
        /// run is copied into @p out. No arena is reached; @p key is a
        /// caller-owned container, so the function constructs nothing owning.
        ///
        /// @param key Admission-key elements.
        /// @param out Caller buffer receiving the distinct sorted stripped tails.
        /// @param cap Capacity of @p out (loud Rule-19 assert on overflow).
        /// @return The number of distinct stripped tails written to @p out.
        /// @invariant Allocates nothing; output spans alias @p key.
        /// @see getArgsSpans, compareSpans, equalSpans.
static int32_t getRemainingArgs(const std::vector<std::string>& key,
                                        StrSpan* out, int32_t cap) {
            // Gather each u_-stripped tail span (slice of key[i], input lifetime).
            StrSpan buf[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t bufN = 0;
            for (std::size_t i = 0; i < key.size(); ++i) {
                StrSpan sp[ExecutionParameters::MAX_ARITY];
                const int32_t n = getArgsSpans(StrSpan(key[i]), sp,
                                               ExecutionParameters::MAX_ARITY);
                for (int32_t j = 0; j < n; ++j) {
                    // Only process arguments starting with "u_"
                    if (sp[j].len >= 2 && sp[j].ptr[0] == 'u' && sp[j].ptr[1] == '_') {
                        // Count "u_" occurrences to ensure exactly one (at the start).
                        int uCount = 0;
                        for (int32_t p = 0; p + 1 < sp[j].len; ++p)
                            if (sp[j].ptr[p] == 'u' && sp[j].ptr[p + 1] == '_') ++uCount;
                        assert(uCount == 1 && "Argument starting with 'u_' must not contain additional 'u_' substrings");

                        assert(bufN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                            && "getRemainingArgs: stripped-arg count exceeds cap");
                        buf[bufN++] = StrSpan(sp[j].ptr + 2, sp[j].len - 2);  // strip u_
                    }
                }
            }

            // Sort + adjacent-dedup -> the former std::set<std::string> order.
            std::sort(buf, buf + bufN, [](const StrSpan& a, const StrSpan& b) {
                return compareSpans(a, b) < 0;
            });
            int32_t outN = 0;
            for (int32_t i = 0; i < bufN; ++i) {
                if (i == 0 || !equalSpans(buf[i], buf[i - 1])) {
                    assert(outN < cap
                        && "getRemainingArgs: distinct arg count exceeds out cap");
                    out[outN++] = buf[i];
                }
            }
            return outN;
        }

/// @brief Span-run overload of @ref getRemainingArgs — @p key as a
        ///        `StrSpan` run, no owning `std::vector<std::string>`.
        ///
        /// @details Byte-identical to the `std::vector<std::string>` form: reads
        /// each element only through `getArgsSpans`, gathers the `u_`-stripped
        /// tails (slices of @p key, input lifetime), `compareSpans`-sorts and
        /// adjacent-dedups into @p out. Allocates nothing.
        ///
        /// @param key  Admission-key element spans.
        /// @param keyN The element count.
        /// @param out  Caller buffer receiving the distinct sorted stripped tails.
        /// @param cap  Capacity of @p out (loud Rule-19 assert on overflow).
        /// @return The number of distinct stripped tails written to @p out.
        /// @see getRemainingArgs(const std::vector<std::string>&, StrSpan*, int32_t).
static int32_t getRemainingArgs(const StrSpan* key, int32_t keyN,
                                        StrSpan* out, int32_t cap) {
            StrSpan buf[ExecutionParameters::MAX_ADMISSION_REM_ARGS];
            int32_t bufN = 0;
            for (int32_t i = 0; i < keyN; ++i) {
                StrSpan sp[ExecutionParameters::MAX_ARITY];
                const int32_t n = getArgsSpans(key[i], sp,
                                               ExecutionParameters::MAX_ARITY);
                for (int32_t j = 0; j < n; ++j) {
                    if (sp[j].len >= 2 && sp[j].ptr[0] == 'u' && sp[j].ptr[1] == '_') {
                        int uCount = 0;
                        for (int32_t p = 0; p + 1 < sp[j].len; ++p)
                            if (sp[j].ptr[p] == 'u' && sp[j].ptr[p + 1] == '_') ++uCount;
                        assert(uCount == 1 && "Argument starting with 'u_' must not contain additional 'u_' substrings");
                        assert(bufN < ExecutionParameters::MAX_ADMISSION_REM_ARGS
                            && "getRemainingArgs: stripped-arg count exceeds cap");
                        buf[bufN++] = StrSpan(sp[j].ptr + 2, sp[j].len - 2);
                    }
                }
            }
            std::sort(buf, buf + bufN, [](const StrSpan& a, const StrSpan& b) {
                return compareSpans(a, b) < 0;
            });
            int32_t outN = 0;
            for (int32_t i = 0; i < bufN; ++i) {
                if (i == 0 || !equalSpans(buf[i], buf[i - 1])) {
                    assert(outN < cap
                        && "getRemainingArgs: distinct arg count exceeds out cap");
                    out[outN++] = buf[i];
                }
            }
            return outN;
        }
};
} // namespace gl
