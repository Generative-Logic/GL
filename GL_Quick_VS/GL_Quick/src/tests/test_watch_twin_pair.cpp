/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief The canonical twin writer keeps the negated-equality pair (I-12):
///        `WatchProcessor::writeWatchTwinCanonical` registers a negated
///        equality twin together with its mirror through
///        `WatchProcessor::commitNegatedEqualityMirror`, so the gateway
///        `EquivalenceProcessor::addNegatedEquality` never meets a lone
///        mirror when the other spelling arrives at the same scope.

#include "../logical_block/statement_registry_operations.hpp"
#include "../memory.hpp"
#include <cstddef>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "canonical_test_helpers.hpp"
#include "watch_processor_fixture.hpp"

#include "../prover.hpp"

namespace {

// One raw class at a scope, its canonical view rebuilt, and (with history)
// the equality rows the ingestion path would have written for its pairs.
void putClassWithEvidence(gl::Memory& mb, gl::NameId vid,
                          const std::set<std::string>& names, bool evidence) {
    gl::EquivalenceClass cls;
    cls.setMembersFromNames(names, mb.nameMap);
    const std::vector<char> blob = gl::serializeEquivalenceClass(cls);
    const int32_t lens[1] = { static_cast<int32_t>(blob.size()) };
    mb.equivalenceClassesMap.inner().assignRun(vid, blob.data(), lens, 1);
    seedFixtureCanonicalClasses(mb);
    if (evidence) {
        const std::string scope = mb.nameMap.decode(vid);
        seedFixtureClassEvidence(mb, cls, gl::StrSpan(scope));
    }
}

// The level run of a row known at a scope; empty when it has no levels row.
std::vector<int> levelsOf(gl::Memory& mb, const char* text, gl::NameId scope) {
    const gl::NameId id = mb.nameMap.lookup(text);
    if (id == 0) return {};
    const int32_t lvId = mb.intStatementLevelsMap.lookup(gl::packStatementKey(id, scope));
    if (lvId == 0) return {};
    int lv[256];
    const int32_t n = gl::coldIntRunAt(mb.intStatementLevelsMap, lvId, lv, 256);
    return std::vector<int>(lv, lv + n);
}

// Whether a row is known at exactly this scope.
bool knownAt(gl::Memory& mb, const char* text, gl::NameId scope) {
    const gl::NameId id = mb.nameMap.lookup(text);
    return id != 0 && mb.intKnownStatements.find(gl::StatementKey{ id, scope }) != nullptr;
}

}  // namespace

// A negated equality known at main, a class {a,c} at a child scope: the twin
// `!(=[a,d])` at the child comes with its mirror `!(=[d,a])`, which carries
// the twin's levels and the gateway's mirror history. The gateway, called for
// the mirror spelling at the child afterwards, finds its row and adds
// nothing. Without the pair, that call reaches the gateway's mirror assert.
TEST(watch_twin_pair, negated_equality_twin_registers_its_mirror) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = { 3 };
    ana.statementMemory.addStatement(gl::StrSpan("!(=[c,d])", 9), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    ASSERT_TRUE(knownAt(mb, "!(=[c,d])", gl::NameMap::MAIN_ID));
    ASSERT_TRUE(knownAt(mb, "!(=[d,c])", gl::NameMap::MAIN_ID));

    ana.parameters.trackHistory = true;
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "child");
    const std::string childName = mb.nameMap.decode(child);
    putClassWithEvidence(mb, child, { "a", "c" }, true);

    const gl::NameId src = mb.nameMap.lookup("!(=[c,d])");
    ASSERT_TRUE(ana.watchProcessor.writeWatchTwinCanonical(mb, src,
        gl::NameMap::MAIN_ID, child, /*rewriteEqualities=*/true));

    ASSERT_TRUE(knownAt(mb, "!(=[a,d])", child));
    ASSERT_TRUE(knownAt(mb, "!(=[d,a])", child));
    const std::vector<int> twinLevels = levelsOf(mb, "!(=[a,d])", child);
    ASSERT_FALSE(twinLevels.empty());
    ASSERT_TRUE(levelsOf(mb, "!(=[d,a])", child) == twinLevels);

    int64_t opk = 0;
    ASSERT_TRUE(gl::lookupOriginKey(mb.originInterner, "!(=[d,a])", childName, opk));
    const std::vector<gl::IdOrigin> rows =
        mb.exprOriginMap.recordsAt(mb.exprOriginMap.lookup(opk));
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(1));
    const auto line = gl::decodeOrigin(rows[0], mb.originInterner);
    ASSERT_TRUE(line.first == "symmetry of inequality");
    ASSERT_EQ(line.second.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(line.second[0].original == "!(=[a,d])");
    ASSERT_TRUE(line.second[0].validityName == childName);

    const int32_t before = mb.intEncodedStatements.size();
    ana.equivalenceProcessor.addNegatedEquality(gl::StrSpan("!(=[d,a])", 9), mb, true,
        levels, 1, gl::TransientOrigin{}, gl::StrSpan(childName));
    ASSERT_EQ(mb.intEncodedStatements.size(), before);
}

// A twin that is not a negated equality is one row, as before: no mirror
// spelling is minted or registered.
TEST(watch_twin_pair, non_negated_equality_twin_commits_one_row) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const int levels[] = { 0 };
    ana.statementMemory.addStatement(gl::StrSpan("(p[c,d])", 8), mb, true, levels, 1,
        gl::TransientOrigin{}, gl::StrSpan("main", 4), out);
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "child");
    putClassWithEvidence(mb, child, { "a", "c" }, false);

    const int32_t before = mb.intEncodedStatements.size();
    const gl::NameId src = mb.nameMap.lookup("(p[c,d])");
    ASSERT_TRUE(ana.watchProcessor.writeWatchTwinCanonical(mb, src,
        gl::NameMap::MAIN_ID, child, /*rewriteEqualities=*/true));
    ASSERT_EQ(mb.intEncodedStatements.size(), before + 1);
    ASSERT_TRUE(knownAt(mb, "(p[a,d])", child));
    ASSERT_EQ(mb.nameMap.lookup("(p[d,a])"), static_cast<gl::NameId>(0));
}

// The mirror commit itself: a reflexive negation and a mirror already known
// at the scope are defined no-ops; otherwise the mirror is registered with
// the given level run, and without history it gets no history line.
TEST(watch_twin_pair, commit_negated_equality_mirror_completes_the_pair) {
    gl::tests::ProverFixture ana("Peano");
    ana.parameters.trackHistory = false;
    gl::Memory& mb = ana.body;
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::PagedVector<gl::IntEncodedExpr> out(&gl::genScratchArenas().forSlot(0), &dirty);
    const gl::NameId child = mb.nameMap.encodePush(gl::NameMap::MAIN_ID, "child");
    const std::string childName = mb.nameMap.decode(child);
    const int one[] = { 0 };
    const int run[] = { 2, 5 };

    int32_t before = mb.intEncodedStatements.size();
    gl::tests::WatchProcessorFixture::commitNegatedEqualityMirror(ana.watchProcessor, mb,
        gl::StrSpan("!(=[e,e])", 9), child, one, 1);
    ASSERT_EQ(mb.intEncodedStatements.size(), before);

    ana.statementMemory.addStatement(gl::StrSpan("!(=[x,y])", 9), mb, true, one, 1,
        gl::TransientOrigin{}, gl::StrSpan(childName), out);
    ASSERT_TRUE(knownAt(mb, "!(=[y,x])", child));
    before = mb.intEncodedStatements.size();
    gl::tests::WatchProcessorFixture::commitNegatedEqualityMirror(ana.watchProcessor, mb,
        gl::StrSpan("!(=[x,y])", 9), child, one, 1);
    ASSERT_EQ(mb.intEncodedStatements.size(), before);

    ASSERT_FALSE(knownAt(mb, "!(=[v,u])", child));
    before = mb.intEncodedStatements.size();
    gl::tests::WatchProcessorFixture::commitNegatedEqualityMirror(ana.watchProcessor, mb,
        gl::StrSpan("!(=[u,v])", 9), child, run, 2);
    ASSERT_EQ(mb.intEncodedStatements.size(), before + 1);
    ASSERT_TRUE(knownAt(mb, "!(=[v,u])", child));
    ASSERT_TRUE(levelsOf(mb, "!(=[v,u])", child) == std::vector<int>({ 2, 5 }));
    int64_t opk = 0;
    ASSERT_FALSE(gl::lookupOriginKey(mb.originInterner, "!(=[v,u])", childName, opk));
}
