/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)
 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
/// @file
/// @brief Tests for the rule install's per-copy premise encode memo
///        (`KeyEncodeMemo`) and the name-sorted premise walks the install
///        loops run on it.
///
/// @details
/// 1. `KeyEncodeMemo::at` encodes a premise exactly once: the first read
///    equals a direct `encodeExpression` of the same text byte for byte, a
///    later read returns the same stored row and mints nothing, and the fill
///    order is the read order (the lazy fill is the first-touch order).
/// 2. The first sorted ordering of a premise list (`sortedPremiseOrdering`)
///    is the first permutation of the permutation table whose names never
///    decrease.
///
/// The corpus comes from a fixed-seed linear congruential sequence, so the
/// test is byte-reproducible across hosts and runs.

#include "test_harness.hpp"

#include "../memory.hpp"
#include "../compiler.hpp"
#include "../inference/join_rules.hpp"

#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

namespace {

    /// Standalone-NameMap rig: a NameMap is a facade over two cold string
    /// tables; this binds one to private tables on the harness pool
    /// (declaration order: manager first, so the tables destruct before it).
    struct NameMapRig {
        gl::LbArena lb{ &gl::staticMemory() };
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdStringTable names{ &lb, &dirty };
        gl::ColdStringTable subs{ &lb, &dirty };
        gl::PagedVector<gl::ValidityNode> nodes{ &lb, &dirty };
        gl::NameMap nm;
        NameMapRig() { nm.bind(&names, &subs, &nodes); }
    };

    // Deterministic 32-bit source (high bits — an LCG's low bits cycle fast).
    uint32_t nextRandom(uint32_t& s) {
        s = s * 1664525u + 1013904223u;
        return s >> 16;
    }

}  // namespace

// The first read encodes (and mints the premise's names); a direct encode of
// the same text afterwards is byte-identical and mints nothing more; a second
// read returns the same stored row; premises fill in the order they are read.
TEST(key_encode_memo, at_encodes_once_and_matches_encodeExpression) {
    NameMapRig rig;
    gl::NameMap& nm = rig.nm;
    const char* texts[3] = {
        "(in3[a,b,c])", "(in2[u_a,it_0_lev_1_3])", "!(in3[c,a,a])" };
    gl::StrSpan key[3];
    for (int i = 0; i < 3; ++i)
        key[i] = gl::StrSpan(texts[i], static_cast<int32_t>(std::strlen(texts[i])));

    gl::KeyEncodeMemo memo;
    memo.bind(key, 3);
    ASSERT_FALSE(memo.filled[0]);
    ASSERT_FALSE(memo.filled[1]);
    ASSERT_FALSE(memo.filled[2]);

    const gl::IntEncodedExpr& e1 = memo.at(1, nm);
    ASSERT_TRUE(memo.filled[1]);
    ASSERT_FALSE(memo.filled[0]);
    ASSERT_FALSE(memo.filled[2]);
    const int32_t namesAfterFirst = nm.nameCount();
    ASSERT_TRUE(namesAfterFirst > 0);

    // A direct re-encode sees the same ids: identical bytes, no new mint.
    const gl::IntEncodedExpr direct =
        gl::encodeExpression(key[1], gl::StrSpan("main", 4), nm);
    ASSERT_EQ(nm.nameCount(), namesAfterFirst);
    ASSERT_EQ(std::memcmp(&e1, &direct, sizeof(gl::IntEncodedExpr)), 0);
    ASSERT_EQ(e1.arity, 2);
    ASSERT_EQ(e1.argUnchangeable[0], 1);
    ASSERT_EQ(e1.argIteration[1], 0);
    ASSERT_EQ(e1.argLevPlus1[1], 2);

    // A second memo read: the same row, nothing minted.
    const gl::IntEncodedExpr& e1Again = memo.at(1, nm);
    ASSERT_TRUE(&e1Again == &e1);
    ASSERT_EQ(nm.nameCount(), namesAfterFirst);

    // Premises 2 then 0 fill on demand in that order: premise 2's original
    // text is minted before premise 0's — the lazy fill IS the first-touch
    // order the install relies on.
    const gl::IntEncodedExpr& e2 = memo.at(2, nm);
    const gl::IntEncodedExpr& e0 = memo.at(0, nm);
    ASSERT_TRUE(memo.filled[0]);
    ASSERT_TRUE(memo.filled[2]);
    ASSERT_EQ(e2.negation, 1);
    ASSERT_EQ(e0.negation, 0);
    ASSERT_TRUE(e2.originalId < e0.originalId);
    ASSERT_EQ(e2.nameId, e0.nameId);   // both "in3"
    ASSERT_TRUE(nm.nameCount() > namesAfterFirst);

    // Re-binding forgets every row.
    memo.bind(key, 2);
    ASSERT_EQ(memo.keyN, 2);
    ASSERT_FALSE(memo.filled[0]);
    ASSERT_FALSE(memo.filled[1]);
}

// The first sorted ordering of a rule's premises against a scan of the
// permutation table: the first permutation in table order whose names never
// decrease. Names repeat (equal names keep their given order); zero premises
// give an empty ordering.
TEST(key_encode_memo, sorted_premise_ordering_is_the_first_sorted_permutation) {
    const auto table = ce::generateAllPermutations(8);
    const char* alphabet[5] = { "=", "in", "in3", "in3", "fXY" };
    uint32_t seed = 20261015u;
    int checked = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const int32_t n = static_cast<int32_t>(nextRandom(seed) % 9u);
        gl::StrSpan names[8];
        for (int32_t i = 0; i < n; ++i) {
            const char* text = alphabet[nextRandom(seed) % 5u];
            names[i] = gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
        }
        int32_t ordering[8] = {};
        gl::sortedPremiseOrdering(names, n, ordering);
        if (n == 0) continue;
        const std::vector<int>* first = nullptr;
        for (const auto& p : table.at(n)) {
            bool sorted = true;
            for (std::size_t k = 0; k + 1 < p.size() && sorted; ++k)
                sorted = gl::compareSpans(names[p[k]], names[p[k + 1]]) <= 0;
            if (sorted) { first = &p; break; }
        }
        ASSERT_TRUE(first != nullptr);
        for (int32_t k = 0; k < n; ++k) ASSERT_EQ(ordering[k], (*first)[static_cast<std::size_t>(k)]);
        ++checked;
    }
    ASSERT_TRUE(checked > 300);
}

