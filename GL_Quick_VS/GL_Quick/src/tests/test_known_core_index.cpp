/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for `KnownCoreIndex` (D-729): the index of a block's
///        known statements by signed core that the gated OR rules' case join
///        reads.
///
/// @details
/// Each signed core's range, filtered by the checks the join applies, must
/// give exactly the ids a walk over every known statement gives, in the same
/// ascending order.

#include "../logical_block/known_core_index.hpp"
#include "../memory.hpp"
#include "test_harness.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace {

gl::StrSpan sp(const char* text) {
    return gl::StrSpan(text, static_cast<int32_t>(std::strlen(text)));
}

/// Register @p text as known at @p scope; return its known-statement id.
int32_t know(gl::Memory& m, const std::string& text, gl::NameId scope) {
    const gl::NameId id = m.nameMap.encode(text);
    m.intKnownStatements.insert(gl::StatementKey{ id, scope }, gl::StatementFlags{ true, false });
    return m.intKnownStatements.count();
}

/// The statement of known id @p id with its negation sign removed, or false
/// when the join skips it; @p negated receives its polarity.
bool joinRow(const gl::Memory& m, int32_t id, gl::StrSpan& statement, bool& negated) {
    statement = m.nameMap.decodeView(m.intKnownStatements.decodeKey(id).orig);
    negated = statement.len > 0 && statement.ptr[0] == '!';
    if (negated) statement = gl::StrSpan(statement.ptr + 1, statement.len - 1);
    return !(statement.len < 3 || statement.ptr[0] != '(');
}

/// The ids a walk over every known statement accepts for a signed core.
std::vector<int32_t> walkIds(const gl::Memory& m, gl::StrSpan core, bool negated) {
    std::vector<int32_t> ids;
    for (int32_t id = 1; id <= m.intKnownStatements.count(); ++id) {
        gl::StrSpan statement;
        bool statementNegated = false;
        if (!joinRow(m, id, statement, statementNegated)) continue;
        if (statementNegated != negated) continue;
        if (!gl::equalSpans(gl::extractExpressionSpan(statement), core)) continue;
        ids.push_back(id);
    }
    return ids;
}

/// The ids the index's range accepts for a signed core under the same
/// checks; asserts the range's ids ascend.
std::vector<int32_t> indexIds(const gl::Memory& m, const gl::KnownCoreIndex& index, gl::StrSpan core,
                              bool negated, bool& ascending) {
    std::vector<int32_t> ids;
    int32_t first = -1;
    int32_t end = -1;
    index.range(core, negated, first, end);
    ascending = first >= 0 && first <= end && end <= index.count;
    int32_t previous = 0;
    for (int32_t i = first; i < end && ascending; ++i) {
        const int32_t id = index.idAt(i);
        ascending = id > previous;
        previous = id;
        gl::StrSpan statement;
        bool statementNegated = false;
        if (!joinRow(m, id, statement, statementNegated)) continue;
        if (statementNegated != negated) continue;
        if (!gl::equalSpans(gl::extractExpressionSpan(statement), core)) continue;
        ids.push_back(id);
    }
    return ids;
}

}

TEST(known_core_index, each_signed_core_range_gives_the_walk_ids_in_order) {
    gl::Memory m;
    ASSERT_EQ(m.nameMap.encode("main"), gl::NameMap::MAIN_ID);
    const gl::NameId main = gl::NameMap::MAIN_ID;
    const gl::NameId inner = m.nameMap.encodePush(main, std::string("is_(in3[marker,5,1,4])_9"));
    // Two cores, the same core in both polarities, one signed core at
    // several scopes, and two rows that are no parenthesised expression.
    const int32_t sumMain = know(m, "(in2[a,b,3])", main);
    const int32_t productMain = know(m, "(in3[a,b,c,4])", main);
    const int32_t notSumMain = know(m, "!(in2[a,c,3])", main);
    know(m, "x", main);
    const int32_t sumInner = know(m, "(in2[b,c,3])", inner);
    const int32_t productInner = know(m, "(in3[x,y,z,4])", inner);
    const int32_t notProductInner = know(m, "!(in3[a,b,c,4])", inner);
    know(m, "ab", inner);
    const int32_t sumAgainInner = know(m, "(in2[a,b,3])", inner);
    ASSERT_EQ(m.intKnownStatements.count(), 9);

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::KnownCoreIndex index = gl::KnownCoreIndex::build(m, arena);
    ASSERT_EQ(index.knownN, 9);
    ASSERT_EQ(index.count, 7);

    const struct { const char* core; bool negated; std::vector<int32_t> expected; } cases[] = {
        { "in2", false, { sumMain, sumInner, sumAgainInner } },
        { "in2", true, { notSumMain } },
        { "in3", false, { productMain, productInner } },
        { "in3", true, { notProductInner } },
        { "in4", false, {} },
        { "preorder", true, {} },
    };
    for (const auto& c : cases) {
        ASSERT_EQ(walkIds(m, sp(c.core), c.negated), c.expected);
        bool ascending = false;
        ASSERT_EQ(indexIds(m, index, sp(c.core), c.negated, ascending), c.expected);
        ASSERT_TRUE(ascending);
    }
    // The polarity always changes the hash.
    ASSERT_NE(gl::KnownCoreIndex::signedCoreHash(sp("in2"), false),
              gl::KnownCoreIndex::signedCoreHash(sp("in2"), true));
    // Every entry sits in its own signed core's range.
    for (int32_t i = 0; i < index.count; ++i) {
        gl::StrSpan statement;
        bool negated = false;
        ASSERT_TRUE(joinRow(m, index.idAt(i), statement, negated));
        int32_t first = 0;
        int32_t end = 0;
        index.range(gl::extractExpressionSpan(statement), negated, first, end);
        ASSERT_TRUE(first <= i && i < end);
    }
}

TEST(known_core_index, an_empty_block_gives_an_empty_index) {
    gl::Memory m;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::KnownCoreIndex index = gl::KnownCoreIndex::build(m, arena);
    ASSERT_EQ(index.knownN, 0);
    ASSERT_EQ(index.count, 0);
    ASSERT_TRUE(index.entries == nullptr);
    int32_t first = -1;
    int32_t end = -1;
    index.range(sp("in2"), false, first, end);
    ASSERT_EQ(first, end);
}
