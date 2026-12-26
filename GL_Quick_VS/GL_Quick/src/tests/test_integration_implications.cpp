/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "compact_rule_processor_fixture.hpp"
#include "demand_built_rule_registry_fixture.hpp"
#include "../compiler/integration_rule_compiler.hpp"
#include "../compiler/implication_builder.hpp"
#include "../logical_block/flat_integration_walk.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {

std::string coreName(const std::string& expression) {
    const gl::StrSpan core = gl::extractExpressionUniversalSpan(gl::StrSpan(expression));
    return std::string(core.ptr, static_cast<std::size_t>(core.len));
}

int countOccurrences(const std::string& text, const std::string& needle) {
    int n = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
    return n;
}

std::vector<gl::IntegrationRuleKind> kindsOf(const std::vector<gl::IntegrationImplication>& family) {
    std::vector<gl::IntegrationRuleKind> kinds;
    for (const gl::IntegrationImplication& record : family) kinds.push_back(record.kind);
    return kinds;
}

// A standalone entity table on its own pool block (the FlatVariantFixture
// shape of the run-time flat-variant tests).
struct TableFixture {
    gl::GlobalMemoryManager g;
    gl::LbArena lb;
    gl::WorkInstruction wi;
    TableFixture()
        : g(), lb((g.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 }), &g)), wi(&lb) {}
    void addEntity(const char* category, const char* signature,
                   const std::initializer_list<const char*>& elements) {
        const int32_t mark = wi.elemMark();
        for (const char* element : elements)
            wi.addElement(gl::StrSpan(element, static_cast<int32_t>(std::strlen(element))));
        wi.commitEntity(gl::StrSpan(category, static_cast<int32_t>(std::strlen(category))),
            gl::StrSpan(signature, static_cast<int32_t>(std::strlen(signature))),
            gl::StrSpan(), static_cast<int32_t>(elements.size()), mark);
    }
};

} // namespace

TEST(integration_implications, rule_kind_names_round_trip) {
    for (const gl::IntegrationRuleKind kind : { gl::IntegrationRuleKind::OneLevel, gl::IntegrationRuleKind::Occupied,
             gl::IntegrationRuleKind::Flat, gl::IntegrationRuleKind::OrIntroduction,
             gl::IntegrationRuleKind::DisjunctFlat }) {
        ASSERT_TRUE(gl::integrationRuleKindFromName(gl::integrationRuleKindName(kind)) == kind);
    }
    ASSERT_EQ(std::string(gl::integrationRuleKindName(gl::IntegrationRuleKind::OneLevel)), std::string("one_level"));
    ASSERT_EQ(std::string(gl::integrationRuleKindName(gl::IntegrationRuleKind::DisjunctFlat)), std::string("disjunct_flat"));
}

// The block-free core builds the same table as the block door and advances
// the counter it is given exactly as the door advances the block's.
TEST(integration_implications, block_free_core_matches_block_door) {
    gl::tests::ProverFixture analyzer("FTA");
    const std::string signature = "(preorder[u_1,u_2,u_3,u_4])";
    gl::Memory memory;
    memory.level = 3;
    memory.startIntPi = 5;
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::WorkInstruction viaBlock(&arena);
    gl::WorkInstruction viaCore(&arena);
    analyzer.integrationBuilder.prepareIntegrationCore(gl::StrSpan(signature), viaBlock, memory,
        gl::StrSpan("goal", 4));
    int counter = 5;
    analyzer.integrationBuilder.prepareIntegrationCore(gl::StrSpan(signature), viaCore, 3, counter,
        gl::StrSpan("goal", 4));
    ASSERT_EQ(memory.startIntPi, counter);
    ASSERT_TRUE(counter > 5);
    ASSERT_EQ(viaBlock.entityCount(), viaCore.entityCount());
    for (int32_t e = 0; e < viaBlock.entityCount(); ++e) {
        ASSERT_TRUE(gl::equalSpans(viaBlock.signature(e), viaCore.signature(e)));
        ASSERT_TRUE(gl::equalSpans(viaBlock.category(e), viaCore.category(e)));
        ASSERT_EQ(viaBlock.elemCount(e), viaCore.elemCount(e));
        for (int32_t j = 0; j < viaBlock.elemCount(e); ++j)
            ASSERT_TRUE(gl::equalSpans(viaBlock.elemAt(e, j), viaCore.elemAt(e, j)));
    }
    ASSERT_EQ(viaCore.elemAt(0, 0).toStdString(), std::string("(in[pi_lev_3_5,u_1])"));
}

// The shared walk visits the three deeper premise lists of the D1 goal once
// each (strictOrder intact, preorder intact, fully flat), never the one-level
// list.
TEST(integration_implications, flat_walk_visits_each_deeper_list_once) {
    gl::tests::ProverFixture analyzer("FTA");
    TableFixture f;
    f.addEntity("existence", "(existence4[u_1,u_4,u_5,u_9,u_10])",
        { "(in[pi_lev_0_1,u_1])", "(remainder[u_1,u_4,u_5,u_9,u_10,pi_lev_0_1])" });
    f.addEntity("atomic", "(in[pi_lev_0_1,u_1])", {});
    f.addEntity("existence", "(remainder[u_1,u_4,u_5,u_9,u_10,pi_lev_0_1])",
        { "(in[pi_lev_0_2,u_1])", "(existence3[u_1,pi_lev_0_2,u_10,u_5,pi_lev_0_1,u_9,u_4])" });
    f.addEntity("existence", "(existence3[u_1,pi_lev_0_2,u_10,u_5,pi_lev_0_1,u_9,u_4])",
        { "(in[pi_lev_0_3,u_1])", "(and1[pi_lev_0_2,u_10,pi_lev_0_3,u_5,pi_lev_0_1,u_9,u_4,u_1])" });
    f.addEntity("and", "(and1[pi_lev_0_2,u_10,pi_lev_0_3,u_5,pi_lev_0_1,u_9,u_4,u_1])",
        { "(in3[pi_lev_0_2,u_10,pi_lev_0_3,u_5])", "(in3[pi_lev_0_3,pi_lev_0_1,u_9,u_4])",
          "(strictOrder[u_1,u_4,pi_lev_0_1,u_10])" });
    f.addEntity("and", "(strictOrder[u_1,u_4,pi_lev_0_1,u_10])",
        { "(preorder[u_1,u_4,pi_lev_0_1,u_10])", "!(=[pi_lev_0_1,u_10])" });
    f.addEntity("existence", "(preorder[u_1,u_4,pi_lev_0_1,u_10])",
        { "(in[pi_lev_0_4,u_1])", "(in3[pi_lev_0_1,pi_lev_0_4,u_10,u_4])" });

    std::vector<std::vector<std::string>> visited;
    gl::forEachFlatIntegrationVariant(f.wi, 0, analyzer.definitions.configuredNames(),
        [&](const gl::StrSpan* premises, int32_t n) {
            std::vector<std::string> list;
            for (int32_t i = 0; i < n; ++i) list.push_back(premises[i].toStdString());
            visited.push_back(list);
        });
    const std::string inR = "(in[pi_lev_0_1,u_1])", inQ = "(in[pi_lev_0_2,u_1])", inT = "(in[pi_lev_0_3,u_1])";
    const std::string inP = "(in[pi_lev_0_4,u_1])";
    const std::string prod = "(in3[pi_lev_0_2,u_10,pi_lev_0_3,u_5])", sum = "(in3[pi_lev_0_3,pi_lev_0_1,u_9,u_4])";
    const std::string lt = "(strictOrder[u_1,u_4,pi_lev_0_1,u_10])", le = "(preorder[u_1,u_4,pi_lev_0_1,u_10])";
    const std::string neq = "!(=[pi_lev_0_1,u_10])", sumP = "(in3[pi_lev_0_1,pi_lev_0_4,u_10,u_4])";
    const std::set<std::vector<std::string>> expected = {
        { inR, inQ, inT, prod, sum, lt },
        { inR, inQ, inT, prod, sum, le, neq },
        { inR, inQ, inT, prod, sum, inP, sumP, neq } };
    ASSERT_EQ(visited.size(), static_cast<std::size_t>(3));
    ASSERT_TRUE(std::set<std::vector<std::string>>(visited.begin(), visited.end()) == expected);
}

// An expression reached through two branches of the definition tree is a
// premise once: the inner existence's binder premise is also the first
// conjunct of the configured bundle it binds (the hasPrimeFactorization /
// primeFactorSeq shape, here with strictOrder as the bundle). Extending the
// bundle keeps one copy; the intact list is unchanged.
TEST(integration_implications, flat_walk_names_a_shared_premise_once) {
    gl::tests::ProverFixture analyzer("FTA");
    TableFixture f;
    f.addEntity("existence", "(existence900[u_1,u_4,u_10])",
        { "(in[pi_lev_0_1,u_1])", "(existence901[u_1,u_4,pi_lev_0_1,u_10])" });
    f.addEntity("existence", "(existence901[u_1,u_4,pi_lev_0_1,u_10])",
        { "(preorder[u_1,u_4,pi_lev_0_1,u_10])", "(strictOrder[u_1,u_4,pi_lev_0_1,u_10])" });
    f.addEntity("and", "(strictOrder[u_1,u_4,pi_lev_0_1,u_10])",
        { "(preorder[u_1,u_4,pi_lev_0_1,u_10])", "!(=[pi_lev_0_1,u_10])" });

    std::vector<std::vector<std::string>> visited;
    gl::forEachFlatIntegrationVariant(f.wi, 0, analyzer.definitions.configuredNames(),
        [&](const gl::StrSpan* premises, int32_t n) {
            std::vector<std::string> list;
            for (int32_t i = 0; i < n; ++i) list.push_back(premises[i].toStdString());
            visited.push_back(list);
        });
    const std::string in = "(in[pi_lev_0_1,u_1])", le = "(preorder[u_1,u_4,pi_lev_0_1,u_10])";
    const std::string lt = "(strictOrder[u_1,u_4,pi_lev_0_1,u_10])", neq = "!(=[pi_lev_0_1,u_10])";
    const std::vector<std::vector<std::string>> expected = { { in, le, lt }, { in, le, neq } };
    ASSERT_TRUE(visited == expected);
    for (const std::vector<std::string>& list : visited)
        ASSERT_EQ(std::set<std::string>(list.begin(), list.end()).size(), list.size());
}

TEST(integration_implications, same_up_to_bound_names) {
    using C = gl::IntegrationRuleCompiler;
    ASSERT_TRUE(C::sameUpToBoundNames("(>[x](in[x,u_1])(>[y](in3[x,y,u_2,u_3])(p[u_1,u_2])))",
                                      "(>[1](in[1,u_1])(>[2](in3[1,2,u_2,u_3])(p[u_1,u_2])))"));
    ASSERT_TRUE(C::sameUpToBoundNames("(>[](a[u_1])(b[u_1]))", "(>[](a[u_1])(b[u_1]))"));
    // Premise order, binder placement and free arguments must agree.
    ASSERT_FALSE(C::sameUpToBoundNames("(>[x](in[x,u_1])(>[](q[x])(p[u_1])))",
                                       "(>[x](q[x])(>[](in[x,u_1])(p[u_1])))"));
    ASSERT_FALSE(C::sameUpToBoundNames("(>[x](in[x,u_1])(p[u_1]))", "(>[x](in[x,u_2])(p[u_1]))"));
    ASSERT_FALSE(C::sameUpToBoundNames("(>[x,y](r[x,y])(p[u_1]))", "(>[x,y](r[y,x])(p[u_1]))"));
}

// An existence's set starts with its one-level rule (witness bound) and its
// occupied form (witness as the extra token); a reuse leaves it unchanged.
TEST(integration_implications, existence_family_one_level_and_occupied) {
    gl::tests::ProverFixture analyzer("Peano");
    std::string text = "!(>[x](in[x,a])!(in2[b,x,c]))";
    analyzer.structuralCompiler.precompileStructuralOperators(text);
    const std::string name = coreName(text);
    const gl::LogicalEntity* entity = analyzer.definitions.compiledEntity(gl::StrSpan(name));
    ASSERT_TRUE(entity != nullptr);
    const std::vector<gl::IntegrationImplication> family = entity->integrationImplications;
    ASSERT_TRUE(family.size() >= 2);
    ASSERT_TRUE(family[0].kind == gl::IntegrationRuleKind::OneLevel);
    ASSERT_TRUE(family[1].kind == gl::IntegrationRuleKind::Occupied);
    ASSERT_EQ(family[0].cites, -1);

    const std::string oneLevel = gl::ImplicationBuilder::reconstructImplicationFullBind(
        entity->elements, entity->signature);
    ASSERT_TRUE(gl::IntegrationRuleCompiler::sameUpToBoundNames(
        analyzer.integrationRuleCompiler.expandIntegrationCompact(family[0].compact), oneLevel));

    std::vector<std::string> occupiedElements;
    const std::string token = "u_" + std::to_string(entity->arity + 1);
    for (const std::string& element : entity->elements)
        occupiedElements.push_back(ce::replaceKeysInString(element, { { "1", token } }));
    const std::string occupied = gl::ImplicationBuilder::reconstructImplicationFullBind(
        occupiedElements, entity->signature);
    ASSERT_TRUE(analyzer.integrationRuleCompiler.expandIntegrationCompact(family[1].compact) == occupied);
    ASSERT_TRUE(family[1].compact.find(token) != std::string::npos);

    // Idempotent: a reuse or a second call leaves the set as it is.
    std::string again = "!(>[y](in[y,a])!(in2[b,y,c]))";
    analyzer.structuralCompiler.precompileStructuralOperators(again);
    ASSERT_EQ(coreName(again), name);
    analyzer.integrationRuleCompiler.compileIntegrationImplications(name);
    ASSERT_TRUE(analyzer.definitions.compiledEntity(gl::StrSpan(name))->integrationImplications == family);
}

// bez1 (FTA row 121's goal): the one-level rule and its occupied form, the
// one flat variant in[x], in[y], or(a,x,b,y), the OR premise's two
// introductions citing that variant, and each bezEq disjunct's flat rule
// in[u], in[v], a*x = u, b*y = v, v + 1 = u.
TEST(integration_implications, bez1_family_holds_or_introductions_and_disjunct_rules) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    const std::vector<gl::IntegrationImplication>& family = bez1->integrationImplications;
    const std::vector<gl::IntegrationRuleKind> expectedKinds = {
        gl::IntegrationRuleKind::OneLevel, gl::IntegrationRuleKind::Occupied, gl::IntegrationRuleKind::Flat,
        gl::IntegrationRuleKind::OrIntroduction, gl::IntegrationRuleKind::OrIntroduction,
        gl::IntegrationRuleKind::DisjunctFlat, gl::IntegrationRuleKind::DisjunctFlat };
    ASSERT_TRUE(kindsOf(family) == expectedKinds);
    ASSERT_EQ(family[3].cites, 2);
    ASSERT_EQ(family[4].cites, 2);

    const std::string flat = analyzer.integrationRuleCompiler.expandIntegrationCompact(family[2].compact);
    ASSERT_EQ(countOccurrences(flat, "(in["), 2);
    ASSERT_EQ(countOccurrences(flat, "(bez1["), 1);
    for (int i = 5; i <= 6; ++i) {
        const std::string rule = analyzer.integrationRuleCompiler.expandIntegrationCompact(family[i].compact);
        ASSERT_EQ(countOccurrences(rule, "(in["), 2);
        ASSERT_EQ(countOccurrences(rule, "(in3["), 3);
        ASSERT_EQ(countOccurrences(rule, "(bezEq["), 1);
    }
    // Every compact names only bez1's own tokens (the witnesses are bound).
    for (const gl::IntegrationImplication& record : family) {
        for (const std::string& argument : ce::getArgs(record.compact))
            ASSERT_TRUE(argument.rfind("u_", 0) == 0);
    }
}

// The integration set is written for every and and existence and read back
// verbatim.
TEST(integration_implications, binary_round_trip_keeps_the_integration_set) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture analyzer("FTA");
    const std::vector<gl::IntegrationImplication> expected =
        analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4))->integrationImplications;
    ASSERT_TRUE(!expected.empty());
    const fs::path dir = fs::temp_directory_path() / "gl_integration_implications_test";
    fs::create_directories(dir);
    analyzer.compilationPersistence.exportCompiledExpressionsJSON(dir);
    const fs::path binPath = dir / "GL_binary_FTA.json";
    ASSERT_TRUE(fs::exists(binPath));

    gl::tests::ProverFixture restored("FTA");
    restored.compilationPersistence.loadGlBinary(binPath);
    const gl::LogicalEntity* bez1 = restored.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    ASSERT_TRUE(bez1->integrationImplications == expected);
    fs::remove(binPath);
    fs::remove(dir / "GL_compilation_state_FTA.json");
}

// A batch seeded from the shared binary, which holds the compound definitions
// but no atomic one, mints a compound whose definition tree reaches an atomic
// definition through a loaded compound: the atomic definitions register before
// any compound, so its integration set compiles.
TEST(integration_implications, seeded_registry_registers_atomic_definitions_first) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "gl_integration_seeded_registry_test";
    fs::create_directories(dir);
    {
        gl::tests::ProverFixture first("IncubatorPeano1");
        first.compilationPersistence.exportCompiledExpressionsJSON(dir);
    }
    nlohmann::json shared;
    {
        std::ifstream input(dir / "GL_binary_IncubatorPeano1.json");
        ASSERT_TRUE(input.is_open());
        input >> shared;
    }
    ASSERT_TRUE(shared.contains("in") && shared.contains("NaturalNumbers"));
    for (auto it = shared.begin(); it != shared.end();) {
        if (it.value().value("category", std::string()) == "atomic") it = shared.erase(it);
        else ++it;
    }
    ASSERT_FALSE(shared.contains("in"));
    const fs::path seeded = dir / "GL_binary_IncubatorPeano2.json";
    {
        std::ofstream output(seeded);
        output << shared.dump();
    }
    fs::copy_file(dir / "GL_compilation_state_IncubatorPeano1.json",
        dir / "GL_compilation_state_IncubatorPeano2.json", fs::copy_options::overwrite_existing);

    gl::tests::ProverFixture second("IncubatorPeano2", seeded);
    const gl::LogicalEntity* in = second.definitions.compiledEntity(gl::StrSpan("in", 2));
    ASSERT_TRUE(in != nullptr && in->category == "atomic");
    const gl::LogicalEntity* anchor = second.definitions.compiledEntity(
        gl::StrSpan("AnchorIncubator3", 16));
    ASSERT_TRUE(anchor != nullptr && !anchor->integrationImplications.empty());
    fs::remove_all(dir);
}

// The extensionality entity of a set type carries its one-level rule:
// both subset implications imply the equality.
// A rule at the storage cap compiles: an and of 63 or 64 elements gives a
// one-level rule of that many premises, compiled through `compactOf` into an
// implication entity of 64 or 65 elements (premises and head) whose compact
// expands back to the rule (D-1107).
TEST(integration_implications, a_one_level_rule_of_sixty_four_premises_compiles) {
    for (const int32_t premiseN : { 63, 64 }) {
        gl::tests::ProverFixture analyzer("FTA");
        gl::LogicalEntity entity;
        entity.category = "and";
        entity.signature = "(in2[u_1,u_2,u_3])";
        entity.arity = 3;
        for (int32_t k = 0; k < premiseN; ++k)
            entity.elements.push_back("(in2[u_1,x" + std::to_string(k) + ",u_3])");
        const std::vector<gl::IntegrationImplication> family =
            analyzer.integrationRuleCompiler.compileIntegrationFamily(entity, false);
        ASSERT_TRUE(!family.empty() && family[0].kind == gl::IntegrationRuleKind::OneLevel);
        const std::string rule = gl::ImplicationBuilder::reconstructImplicationFullBind(entity.elements,
            entity.signature);
        ASSERT_TRUE(gl::IntegrationRuleCompiler::sameUpToBoundNames(
            analyzer.integrationRuleCompiler.expandIntegrationCompact(family[0].compact), rule));
        const gl::LogicalEntity* implication = analyzer.definitions.compiledEntity(
            gl::extractExpressionUniversalSpan(gl::StrSpan(family[0].compact)));
        ASSERT_TRUE(implication != nullptr && implication->category == "implication");
        ASSERT_EQ(implication->elements.size(), static_cast<std::size_t>(premiseN + 1));
    }
}

TEST(integration_implications, typed_equality_entity_carries_its_extensionality_rule) {
    gl::tests::ProverFixture analyzer("FTA");
    analyzer.structuralCompiler.ensureTypedEqualityEntity(gl::StrSpan(std::string("P(1)")));
    const gl::LogicalEntity* typed = analyzer.definitions.typedEqualityEntity(gl::StrSpan(std::string("P(1)")));
    ASSERT_TRUE(typed != nullptr);
    ASSERT_EQ(typed->integrationImplications.size(), static_cast<std::size_t>(1));
    ASSERT_TRUE(typed->integrationImplications[0].kind == gl::IntegrationRuleKind::OneLevel);
    const std::string rule = gl::ImplicationBuilder::reconstructImplicationFullBind(typed->elements, typed->signature);
    ASSERT_TRUE(analyzer.integrationRuleCompiler.expandIntegrationCompact(typed->integrationImplications[0].compact)
        == rule);
}

// ---------------------------------------------------------------------------
// Run time: the compiled compacts are filled, expanded and installed with
// their carriers (D-503).
// ---------------------------------------------------------------------------
namespace {

// The owner tokens of an entity's signature as spans (the identity filling:
// run-time names `u_1..u_k`).
std::vector<gl::StrSpan> signatureOwners(const gl::LogicalEntity& entity, std::vector<std::string>& storage) {
    storage = ce::getArgs(entity.signature);
    std::vector<gl::StrSpan> owners;
    for (const std::string& token : storage) owners.emplace_back(token);
    return owners;
}

// Every rule chain (premises then head) of the overall `originals` registry.
std::vector<std::vector<std::string>> originalChains(gl::Memory& m) {
    std::vector<std::vector<std::string>> out;
    auto& originals = m.overallHashMemory.originals;
    for (int32_t id = 1; id <= originals.count(); ++id) {
        const gl::IdVecKeyView kv = gl::viewIdVecKey(originals.inner().keyAt(id));
        std::vector<std::string> chain;
        for (int32_t k = 0; k < kv.count(); ++k) chain.push_back(m.ruleInterner.decode(kv.idAt(k)));
        out.push_back(std::move(chain));
    }
    return out;
}

// Whether some history row of @p m carries @p tag citing @p cited at main.
bool rowCites(gl::Memory& m, const std::string& tag, const std::string& cited) {
    for (int32_t id = 1; id <= m.exprOriginMap.count(); ++id)
        for (const gl::IdOrigin& o : m.exprOriginMap.recordsAt(id)) {
            const auto line = gl::decodeOrigin(o, m.originInterner);
            if (line.first != tag) continue;
            for (const auto& dep : line.second)
                if (dep.original == cited && dep.validityName == "main") return true;
        }
    return false;
}

// The carrier index as `text@scope -> install kinds`.
std::vector<std::pair<std::string, std::vector<gl::RuleInstallKind>>> carriers(gl::Memory& m) {
    std::vector<std::pair<std::string, std::vector<gl::RuleInstallKind>>> out;
    auto& index = m.compactExpansions;
    for (int32_t id = 1; id <= index.count(); ++id) {
        const int64_t key = index.keyAt(id);
        const int32_t live = index.lookup(key);
        if (live == 0) continue;
        const gl::StatementKey sk = gl::Codec<gl::StatementKey>::decode(key);
        std::vector<gl::RuleInstallKind> kinds;
        for (int32_t j = 0; j < index.runLen(live); ++j) kinds.push_back(index.recordAt(live, j).kind);
        out.emplace_back(m.nameMap.decode(sk.orig) + "@" + m.nameMap.decode(sk.validity), kinds);
    }
    return out;
}

// The original implications the join records in one pool of a block's store
// cite, read from their rule data, in record order.
std::vector<int32_t> poolOriginals(const gl::JoinRuleStore& store, int32_t pool) {
    std::vector<int32_t> out;
    for (int32_t i = 0; i < store.rules.size(); ++i) {
        const gl::JoinRuleRecord r = store.rules[i];
        if (!store.inPool(r, pool)) continue;
        std::vector<char> bytes(static_cast<std::size_t>(r.dataLength));
        store.copyData(r, bytes.data());
        out.push_back(gl::LmvBlobView(bytes.data(), r.dataLength).originalImplicationId());
    }
    return out;
}

} // namespace

// One token-boundary pass: an owner value that itself reads `u_<j>` is never
// replaced again.
TEST(integration_implications, fill_replaces_each_owner_token_once) {
    gl::tests::ProverFixture analyzer("FTA");
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::StrSpan owners[3] = { gl::StrSpan("u_12", 4), gl::StrSpan("u_1", 3), gl::StrSpan("u_marker", 8) };
    const gl::ScratchString filled = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan("(implication5[u_2,u_1,u_3,u_2])", 31), owners, 3);
    ASSERT_EQ(gl::StrSpan(filled).toStdString(), std::string("(implication5[u_1,u_12,u_marker,u_1])"));
}

// Expansion fills the formals positionally and names every bound placeholder
// with a fresh `pi_lev_<level>_<n>` from the block counter.
TEST(integration_implications, expand_names_bound_placeholders_fresh) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr && bez1->integrationImplications.size() == 7u);
    std::vector<std::string> storage;
    const std::vector<gl::StrSpan> owners = signatureOwners(*bez1, storage);
    gl::Memory memory;
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(bez1->integrationImplications[5].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const int counterBefore = memory.startIntPi;
    gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    gl::StrSpan head;
    const int32_t premiseN = analyzer.integrationBuilder.expandIntegrationCompactScratch(arena, gl::StrSpan(compact),
        memory, premises, gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, head);
    ASSERT_EQ(premiseN, 5);
    ASSERT_TRUE(head.toStdString().rfind("(bezEq[", 0) == 0);
    // The disjunct's open variables and the two products are bound: four
    // placeholders, four fresh names.
    ASSERT_EQ(memory.startIntPi - counterBefore, 4);
    std::set<std::string> fresh;
    for (int32_t p = 0; p < premiseN; ++p)
        for (const std::string& argument : ce::getArgs(premises[p].toStdString())) {
            ASSERT_TRUE(argument.rfind("u_", 0) == 0 || argument.rfind("pi_lev_", 0) == 0);
            if (argument.rfind("pi_lev_", 0) == 0) fresh.insert(argument);
        }
    ASSERT_EQ(fresh.size(), 4u);
}

// The unchangeables of a rule: the distinct u_-stripped arguments of head and
// premises, byte-lex sorted.
TEST(integration_implications, collect_unchangeables_sorted_unique) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::StrSpan head("(bez1[u_1,u_4,u_5,u_6,u_12,u_9])", 32);
    const gl::StrSpan premises[2] = {
        gl::StrSpan("(in[pi_lev_3_12,u_1])", 21),
        gl::StrSpan("(in3[u_9,pi_lev_3_12,u_12,u_4])", 31) };
    gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    const int32_t n = analyzer.integrationBuilder.collectUnchangeables(head, premises, 2, out,
        gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
    std::vector<std::string> got;
    for (int32_t i = 0; i < n; ++i) got.emplace_back(out[i].ptr, static_cast<std::size_t>(out[i].len));
    ASSERT_TRUE(got == std::vector<std::string>({ "1", "12", "4", "5", "6", "9" }));
    const gl::StrSpan bare("(in[pi_lev_3_12,pi_lev_3_13])", 29);
    ASSERT_EQ(analyzer.integrationBuilder.collectUnchangeables(bare, nullptr, 0, out,
        gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS), 0);
}

// One install: the compact cites its antecedent, the rule cites the compact,
// the carrier records an Integration rule and the rule records the goal it
// serves; a repeat at the scope installs nothing and keeps the first goal; the
// removal takes the integration route and drops the rule, the carrier and the
// goal (D-777).
TEST(integration_implications, install_once_per_scope_and_remove_through_the_integration_route) {
    gl::tests::ProverFixture analyzer("FTA");
    analyzer.parameters.trackHistory = true;
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    std::vector<std::string> storage;
    const std::vector<gl::StrSpan> owners = signatureOwners(*bez1, storage);
    gl::Memory memory;
    const gl::StrSpan mainScope("main", 4);
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const std::string clean = gl::DefinitionExpansion::removeUPrefixFromArguments(gl::StrSpan(compact).toStdString());
    const std::string cited = "(cited)_integration_goal";
    const gl::OriginDep deps[1] = { { gl::StrSpan(cited), mainScope } };
    const std::string goal = "(served[x])";
    const std::string otherGoal = "(other[y])";
    gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t premiseN = 0;
    gl::StrSpan head;
    ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact), mainScope,
        gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound, deps, 1, arena, premises,
        gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    ASSERT_EQ(premiseN, 2);
    ASSERT_EQ(head.toStdString(), bez1->signature);
    const gl::CompactRuleProcessor::CarrierKinds kinds =
        gl::CompactRuleProcessor::carrierKinds(memory, gl::StrSpan(clean), mainScope);
    ASSERT_TRUE(kinds.integration && !kinds.statement);
    ASSERT_TRUE(rowCites(memory, "reformulation for integration >[bound]", cited));
    ASSERT_TRUE(rowCites(memory, "expansion", clean));

    const int32_t originals = memory.overallHashMemory.originals.count();
    ASSERT_TRUE(originals > 0);
    ASSERT_FALSE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact), mainScope,
        gl::StrSpan(otherGoal), gl::OriginTag::reformulationForIntegrationBound, deps, 1, arena, premises,
        gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    ASSERT_EQ(memory.overallHashMemory.originals.count(), originals);

    const int64_t carrierKey = gl::packStatementKey(memory.nameMap.lookup(gl::StrSpan(clean)),
        memory.nameMap.lookup(mainScope));
    const int32_t carrierId = memory.compactExpansions.lookup(carrierKey);
    ASSERT_TRUE(carrierId != 0);
    const auto record = memory.compactExpansions.recordAt(carrierId, 0);
    ASSERT_TRUE(record.kind == gl::RuleInstallKind::Integration);
    const int32_t ruleId = memory.ruleInterner.lookup(memory.lbStateInterner.decodeView(record.implTextId));
    ASSERT_TRUE(ruleId != 0);
    // The rule serves the first installer's goal; the carrier reads it.
    const gl::RuleOwner ruleOwner = gl::packRuleOwner(ruleId, memory.nameMap.lookup(mainScope));
    const int32_t* served = memory.lbMemory.integrationRuleGoals.find(ruleOwner);
    ASSERT_TRUE(served != nullptr);
    ASSERT_EQ(memory.valueInterner.decodeView(*served).toStdString(), goal);
    ASSERT_EQ(memory.lbMemory.integrationRuleGoals.count(), 1);
    ASSERT_EQ(gl::CompactRuleProcessor::integrationCarrierGoal(memory, carrierKey), *served);
    {
        gl::ScratchArena& sets = gl::genScratchArenas().forSlot(0);
        gl::DirtyState dirty = gl::DirtyState::Clean;
        gl::ColdHashSet<gl::BytesKeyStore> visited(&sets, &dirty);
        gl::ColdHashSet<gl::PodKeyStore<int64_t>> removed(&sets, &dirty);
        gl::tests::CompactRuleProcessorFixture::removeCompactExpansion(analyzer.compactRuleProcessor, memory,
            carrierKey, visited, removed);
        gl::CompactRuleProcessor::finishCompactRemovals(memory, removed, sets);
    }
    ASSERT_EQ(memory.compactExpansions.lookup(carrierKey), 0);
    ASSERT_FALSE(memory.lbMemory.integrationRuleGoals.contains(ruleOwner));
    for (const int32_t pool : { gl::JoinRuleStore::kPoolAll, gl::JoinRuleStore::kPoolLocal,
                                gl::JoinRuleStore::kPoolNewLocal })
        for (const int32_t original : poolOriginals(memory.joinRules, pool))
            ASSERT_TRUE(original != ruleId);
}

// The goal an integration rule serves leaves with the rule's install scope:
// a wipe of a child scope erases the child install's goal and keeps the
// install at main (D-777).
TEST(integration_implications, rule_goal_leaves_with_its_install_scope) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    std::vector<std::string> storage;
    const std::vector<gl::StrSpan> owners = signatureOwners(*bez1, storage);
    gl::Memory memory;
    const gl::StrSpan mainScope("main", 4);
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("child", 5));
    const std::string childScope = memory.nameMap.decodeView(child).toStdString();
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const std::string goal = "(served[x])";
    gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t premiseN = 0;
    gl::StrSpan head;
    ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact), mainScope,
        gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
        gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    ASSERT_EQ(memory.lbMemory.integrationRuleGoals.count(), 1);
    const int64_t mainGoalKey = memory.lbMemory.integrationRuleGoals.keyAt(1);
    ASSERT_EQ(static_cast<gl::NameId>(mainGoalKey), gl::NameMap::MAIN_ID);
    ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact),
        gl::StrSpan(childScope), gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0,
        arena, premises, gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    ASSERT_EQ(memory.lbMemory.integrationRuleGoals.count(), 2);
    memory.wipeSubtrees(&child, 1);
    ASSERT_EQ(memory.lbMemory.integrationRuleGoals.count(), 1);
    ASSERT_TRUE(memory.lbMemory.integrationRuleGoals.contains(mainGoalKey));
}

// A marker firing names a copy of a rule: the copy's owning integration rule
// gives the goal it serves at the install scope and below; a copy no
// integration rule owns gives none (D-777).
TEST(integration_implications, rule_goal_reaches_the_copies_of_the_rule) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    std::vector<std::string> storage;
    const std::vector<gl::StrSpan> owners = signatureOwners(*bez1, storage);
    gl::Memory memory;
    const gl::StrSpan mainScope("main", 4);
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("child", 5));
    const std::string childScope = memory.nameMap.decodeView(child).toStdString();
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const std::string goal = "(served[x])";
    gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t premiseN = 0;
    gl::StrSpan head;
    ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact), mainScope,
        gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
        gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    // Every installed record cites one of the rule's copies.
    const std::vector<int32_t> originals = poolOriginals(memory.joinRules, gl::JoinRuleStore::kPoolAll);
    ASSERT_FALSE(originals.empty());
    const std::set<int32_t> copies(originals.begin(), originals.end());
    for (const int32_t copy : copies) {
        for (const gl::StrSpan scope : { mainScope, gl::StrSpan(childScope) }) {
            const int32_t served = gl::IntegrationProcessor::integrationRuleGoalOf(memory, copy, scope);
            ASSERT_TRUE(served != 0);
            ASSERT_EQ(memory.valueInterner.decodeView(served).toStdString(), goal);
        }
    }
    const int32_t unowned = memory.ruleInterner.encode(std::string("(unownedCopy)"));
    ASSERT_EQ(gl::IntegrationProcessor::integrationRuleGoalOf(memory, unowned, gl::StrSpan(childScope)), 0);
}

// The goal lookup passes over a scope that lists the copy only under an
// ordinary rule: the same rule text installed as an ordinary implication at a
// child scope owns the copies there, and the lookup from the child still finds
// the goal of the integration install at main
// (D-777).
TEST(integration_implications, rule_goal_lookup_passes_over_scopes_without_an_integration_owner) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    std::vector<std::string> storage;
    const std::vector<gl::StrSpan> owners = signatureOwners(*bez1, storage);
    gl::Memory memory;
    const gl::StrSpan mainScope("main", 4);
    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const std::string goal = "(served[x])";
    gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t premiseN = 0;
    gl::StrSpan head;
    ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact), mainScope,
        gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound, nullptr, 0, arena, premises,
        gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
    const std::vector<int32_t> installed = poolOriginals(memory.joinRules, gl::JoinRuleStore::kPoolAll);
    ASSERT_FALSE(installed.empty());
    const int32_t copy = installed.front();
    const std::string clean = gl::DefinitionExpansion::removeUPrefixFromArguments(gl::StrSpan(compact).toStdString());
    const int64_t carrierKey = gl::packStatementKey(memory.nameMap.lookup(gl::StrSpan(clean)),
        memory.nameMap.lookup(mainScope));
    const auto record = memory.compactExpansions.recordAt(memory.compactExpansions.lookup(carrierKey), 0);
    const std::string rule = memory.lbStateInterner.decodeView(record.implTextId).toStdString();

    // The same rule as an ordinary implication at a child scope.
    const gl::NameId child = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("child", 5));
    const std::string childScope = memory.nameMap.decodeView(child).toStdString();
    const int levels[1] = { 0 };
    analyzer.hashRuleInstaller.addToHashMemory(premises, premiseN, head, nullptr, 0, memory,
        gl::JoinRuleStore::kPoolAll, levels, 1, gl::StrSpan(rule), analyzer.parameters.maxIterationNumberVariable,
        analyzer.parameters.standardMaxSecondaryNumber, false, analyzer.parameters.minNumOperatorsKey,
        gl::StrSpan("implication", 11), false, gl::StrSpan(rule), gl::StrSpan(childScope));
    const gl::RuleOwner childCopy = gl::packRuleOwner(copy, child);
    int64_t childOwners[4] = {};
    ASSERT_TRUE(memory.joinRules.copyRuleOwners(childCopy, gl::JoinRuleStore::kPoolAll, childOwners, 4) != 0);
    ASSERT_FALSE(memory.lbMemory.integrationRuleGoals.contains(
        gl::packRuleOwner(memory.ruleInterner.lookup(gl::StrSpan(rule)), child)));

    const int32_t served = gl::IntegrationProcessor::integrationRuleGoalOf(memory, copy, gl::StrSpan(childScope));
    ASSERT_TRUE(served != 0);
    ASSERT_EQ(memory.valueInterner.decodeView(served).toStdString(), goal);
}

// The drain prepares a premise that a marker firing of an integration rule's
// copy queued under the goal that rule serves: the rules the premise's
// instruction installs (bez1's one-level rule and root family, Case B) serve
// that goal too. A copy no integration rule owns queues a root, whose rules
// serve the premise itself (D-777).
TEST(integration_implications, drain_prepares_a_marker_premise_under_its_rule_goal) {
    for (const bool owned : { true, false }) {
        gl::tests::ProverFixture analyzer("FTA");
        analyzer.parameters.trackHistory = true;
        const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
        ASSERT_TRUE(bez1 != nullptr);
        gl::Memory memory;
        memory.level = 2;
        memory.nameMap.encode(gl::StrSpan("main", 4));
        const std::string goal = "(served[x])";
        int32_t copy = memory.ruleInterner.encode(std::string("(unownedCopy)"));
        if (owned) {
            // An integration rule of another entity serves the goal; one of
            // its copies fires.
            const gl::LogicalEntity* bez0 = nullptr;
            for (const auto& entry : analyzer.definitions.entries())
                if (entry.first != "bez1" && !entry.second.integrationImplications.empty()) {
                    bez0 = &entry.second;
                    break;
                }
            ASSERT_TRUE(bez0 != nullptr);
            std::vector<std::string> storage;
            const std::vector<gl::StrSpan> owners = signatureOwners(*bez0, storage);
            gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
            gl::ScratchScope frame(arena);
            const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
                gl::StrSpan(bez0->integrationImplications[0].compact), owners.data(),
                static_cast<int32_t>(owners.size()));
            gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
            int32_t premiseN = 0;
            gl::StrSpan head;
            ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact),
                gl::StrSpan("main", 4), gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound,
                nullptr, 0, arena, premises, gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));
            const std::vector<int32_t> installed = poolOriginals(memory.joinRules, gl::JoinRuleStore::kPoolAll);
            ASSERT_FALSE(installed.empty());
            copy = installed.front();
        }
        const int32_t goalsBefore = memory.lbMemory.integrationRuleGoals.count();

        // The queued premise: bez1 over fixed arguments.
        const std::string premise = gl::DefinitionExpansion::removeUPrefixFromArguments(bez1->signature);
        gl::StrSpan argSpans[gl::ExecutionParameters::MAX_ARITY];
        const int32_t argN = gl::getArgsSpans(gl::StrSpan(premise), argSpans, gl::ExecutionParameters::MAX_ARITY);
        std::set<std::string> fixed;
        for (int32_t a = 0; a < argN; ++a) fixed.insert(argSpans[a].toStdString());
        gl::SealedPageSet pages;
        pages.bind(&gl::staticMemory());
        const auto s = [&pages](const std::string& v) {
            return gl::SealedString::copyFrom(pages, v.data(), static_cast<int32_t>(v.size()));
        };
        std::vector<gl::SealedString> argRun;
        for (const std::string& a : fixed) argRun.push_back(s(a));
        memory.deferredIntegrationPreps.push_back(gl::DeferredIntegrationPrep{ s(premise),
            gl::SealedSpan<gl::SealedString>::copyFrom(pages, argRun.data(), static_cast<int32_t>(argRun.size())),
            s("main"), copy });
        analyzer.admissionMemory.drainDeferredIntegrationPreps(memory);
        memory.deferredIntegrationPreps.clear();
        pages.seal();
        pages.freePages();

        // The premise's rules serve the expected goal and none serves the
        // other one; no filed instruction serves the other one either.
        const std::string expected = owned ? goal : premise;
        const std::string other = owned ? premise : goal;
        const auto& goals = memory.lbMemory.integrationRuleGoals;
        ASSERT_TRUE(goals.count() > goalsBefore);
        int32_t servesExpected = 0;
        for (int32_t id = 1; id <= goals.count(); ++id) {
            const std::string served = memory.valueInterner.decodeView(goals.valueAt(id)).toStdString();
            ASSERT_TRUE(served != other);
            if (served == expected) ++servesExpected;
        }
        ASSERT_TRUE(servesExpected > goalsBefore);
        auto& map = memory.overallHashMemory.admissionMapIntegration;
        gl::ScratchArena& entryArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        for (int32_t id = 1; id <= map.count(); ++id) {
            gl::ScratchScope entryFrame(entryArena);
            gl::ArenaIntegrationMap entries(&entryArena, &memory.valueInterner);
            entries.buildFromCold(map, map.decodeKey(id));
            for (int32_t i = 0; i < entries.entries.size(); ++i)
                ASSERT_TRUE(memory.valueInterner.decodeView(entries.entries[i].goalId).toStdString() != other);
        }
    }
}

// Case B over the bez1 table: the one-level compact and the root family —
// the flat variant, the OR premise's two introductions with their double
// keys, each disjunct's flat rule citing the disjunct's integration goal —
// each installed with its carrier; the root's flat variant is the one carrier
// of the flat kind (D-574). A marked goal
// that is not the root takes the one-level compact only.
TEST(integration_implications, case_b_installs_the_compiled_family_with_carriers) {
    for (const bool root : { true, false }) {
        gl::tests::ProverFixture analyzer("FTA");
        analyzer.parameters.trackHistory = true;
        const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
        ASSERT_TRUE(bez1 != nullptr);
        const std::string goal = gl::DefinitionExpansion::removeUPrefixFromArguments(bez1->signature);
        gl::Memory memory;
        TableFixture f;
        analyzer.integrationBuilder.prepareIntegrationCore(gl::StrSpan(bez1->signature), f.wi, memory, gl::StrSpan(goal));
        f.wi.setGoal(gl::StrSpan(goal));
        if (!root) {
            std::string other = goal;
            other.replace(other.rfind(','), std::string::npos, ",marker])");
            f.wi.setMarkedGoal(gl::StrSpan(other));
            f.wi.setGoal(gl::StrSpan(other));
        }
        analyzer.integrationProcessor.prepareIntegrationCore2(f.wi, nullptr, 0, memory,
            gl::StrSpan("main", 4), gl::StrSpan());

        const auto index = carriers(memory);
        ASSERT_EQ(index.size(), root ? 6u : 1u);
        int flatCarriers = 0;
        for (const auto& carrier : index) {
            ASSERT_TRUE(carrier.first.rfind("(implication", 0) == 0);
            ASSERT_EQ(carrier.second.size(), static_cast<std::size_t>(1));
            ASSERT_TRUE(gl::isIntegrationInstallKind(carrier.second[0]));
            if (carrier.second[0] == gl::RuleInstallKind::IntegrationFlat) ++flatCarriers;
        }
        ASSERT_EQ(flatCarriers, root ? 1 : 0);
        const auto& keys = memory.overallHashMemory.admissionMapIntegrationDouble;
        ASSERT_EQ(keys.count(), root ? 2 : 0);
        if (!root) continue;
        ASSERT_TRUE(rowCites(memory, "reformulation for integration flattened", goal + "_integration_goal"));
        // Each disjunct's flat rule: in[u], in[v], three sums and products, the disjunct as head.
        int disjunctRules = 0;
        for (const auto& chain : originalChains(memory)) {
            if (chain.back().rfind("(bezEq[", 0) != 0 || chain.size() != 6) continue;
            int ins = 0, in3s = 0;
            for (std::size_t p = 0; p + 1 < chain.size(); ++p) {
                if (chain[p].rfind("(in[", 0) == 0) ++ins;
                if (chain[p].rfind("(in3[", 0) == 0) ++in3s;
            }
            if (ins == 2 && in3s == 3) ++disjunctRules;
        }
        ASSERT_TRUE(disjunctRules >= 2);
        int disjunctGoals = 0;
        for (int32_t id = 1; id <= memory.exprOriginMap.count(); ++id)
            for (const gl::IdOrigin& o : memory.exprOriginMap.recordsAt(id)) {
                const auto line = gl::decodeOrigin(o, memory.originInterner);
                if (line.first != "reformulation for integration flattened") continue;
                for (const auto& dep : line.second)
                    if (dep.original.rfind("(bezEq[", 0) == 0) ++disjunctGoals;
            }
        ASSERT_EQ(disjunctGoals, 2);
    }
}

// Direct check of IntegrationProcessor::integrationCompactInstalledAtScope across
// unminted names, exact scope hits, ancestor propagation (includeAncestors),
// and sibling isolation (D-1003).
TEST(integration_implications, integration_compact_installed_at_scope) {
    gl::tests::ProverFixture analyzer("FTA");
    const gl::LogicalEntity* bez1 = analyzer.definitions.compiledEntity(gl::StrSpan("bez1", 4));
    ASSERT_TRUE(bez1 != nullptr);
    std::vector<std::string> storage;
    const std::vector<gl::StrSpan> owners = signatureOwners(*bez1, storage);
    gl::Memory memory;
    const gl::StrSpan mainScope("main", 4);
    const gl::NameId childId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("child", 5));
    const std::string childScope = memory.nameMap.decodeView(childId).toStdString();
    const gl::NameId siblingId = memory.nameMap.encodePush(childId, gl::StrSpan("leaf", 4));
    const std::string leafScope = memory.nameMap.decodeView(siblingId).toStdString();

    gl::ScratchArena& arena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope frame(arena);
    const gl::ScratchString compact = analyzer.integrationBuilder.fillIntegrationCompactScratch(arena,
        gl::StrSpan(bez1->integrationImplications[0].compact), owners.data(), static_cast<int32_t>(owners.size()));
    const std::string clean = gl::DefinitionExpansion::removeUPrefixFromArguments(gl::StrSpan(compact).toStdString());
    const gl::StrSpan cleanSpan(clean);

    // Unminted compact / scope returns false.
    ASSERT_FALSE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, mainScope, false));
    ASSERT_FALSE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, gl::StrSpan("unminted_scope", 14), true));

    // Install only at childScope (NOT main, NOT leaf directly).
    const std::string goal = "(served[x])";
    gl::StrSpan premises[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS];
    int32_t premiseN = 0;
    gl::StrSpan head;
    ASSERT_TRUE(analyzer.compactRuleProcessor.installIntegrationCompact(memory, gl::StrSpan(compact),
        gl::StrSpan(childScope), gl::StrSpan(goal), gl::OriginTag::reformulationForIntegrationBound,
        nullptr, 0, arena, premises, gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS, premiseN, head));

    ASSERT_FALSE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, mainScope, true));
    ASSERT_TRUE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, gl::StrSpan(childScope), false));
    ASSERT_FALSE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, gl::StrSpan(leafScope), false));
    ASSERT_TRUE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, gl::StrSpan(leafScope), true));

    // Another sibling under main must not see childScope's install.
    const gl::NameId otherId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("other", 5));
    const std::string otherScope = memory.nameMap.decodeView(otherId).toStdString();
    ASSERT_FALSE(gl::IntegrationProcessor::integrationCompactInstalledAtScope(
        memory, cleanSpan, gl::StrSpan(otherScope), true));
}

// Occupied-witness existence continuations install one occupied introduction
// compact per distinct witness while staying blocked by an installed universal
// OneLevel compact, duplicate witnesses, or D-746 known existences
// (D-1003).
TEST(integration_implications, case_b_occupied_existence_installs_distinct_witnesses) {
    gl::tests::ProverFixture analyzer("FTA");
    analyzer.parameters.trackHistory = false;
    const gl::LogicalEntity* seq = analyzer.definitions.compiledEntity(gl::StrSpan("sequence", 8));
    ASSERT_TRUE(seq != nullptr && seq->category == "existence");
    ASSERT_TRUE(seq->integrationImplications.size() >= 2);
    ASSERT_TRUE(seq->integrationImplications[0].kind == gl::IntegrationRuleKind::OneLevel);
    ASSERT_TRUE(seq->integrationImplications[1].kind == gl::IntegrationRuleKind::Occupied);

    const std::string markedGoal = "(sequence[1,4,2,9,marker])";
    const gl::StrSpan mainScope("main", 4);
    const std::string elem0PrefixStr("(interval[u_1,u_4,u_2,u_9,");
    const gl::StrSpan elem0Prefix(elem0PrefixStr);
    (void)elem0Prefix;

    // 1. Two occupied continuations with distinct witnesses install two carriers,
    //    without duplicating mb.integrationPrepared or reinstalling at a child.
    {
        gl::Memory memory;
        const gl::NameId childId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("child", 5));
        const std::string childScope = memory.nameMap.decodeView(childId).toStdString();

        auto runOccupied = [&](const char* e0, const char* e1, const std::string& scope, bool cont) {
            TableFixture f;
            f.addEntity("existence", "(sequence[u_1,u_4,u_2,u_9,u_10])", { e0, e1 });
            f.wi.setMarkedGoal(gl::StrSpan(markedGoal));
            f.wi.setGoal(gl::StrSpan(markedGoal));
            analyzer.integrationProcessor.prepareIntegrationCore2(
                f.wi, nullptr, 0, memory, gl::StrSpan(scope), gl::StrSpan(), cont);
        };

        runOccupied("(interval[u_1,u_4,u_2,u_9,u_w1])", "(fXY[u_10,u_w1,u_1])", "main", false);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(1));
        ASSERT_EQ(memory.integrationPrepared.count(), 1);

        runOccupied("(interval[u_1,u_4,u_2,u_9,u_w2])", "(fXY[u_10,u_w2,u_1])", "main", true);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(2));
        ASSERT_EQ(memory.integrationPrepared.count(), 1);

        // Duplicate witness on main or child continuation adds nothing.
        runOccupied("(interval[u_1,u_4,u_2,u_9,u_w2])", "(fXY[u_10,u_w2,u_1])", "main", true);
        runOccupied("(interval[u_1,u_4,u_2,u_9,u_w2])", "(fXY[u_10,u_w2,u_1])", childScope, true);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(2));
    }

    // 2. Bound (OneLevel) preparation covers all witnesses: subsequent occupied
    //    continuations install nothing on main or child scopes.
    {
        gl::Memory memory;
        const gl::NameId childId = memory.nameMap.encodePush(gl::NameMap::MAIN_ID, gl::StrSpan("child", 5));
        const std::string childScope = memory.nameMap.decodeView(childId).toStdString();

        auto runCaseB = [&](const char* e0, const char* e1, const std::string& scope, bool cont) {
            TableFixture f;
            f.addEntity("existence", "(sequence[u_1,u_4,u_2,u_9,u_10])", { e0, e1 });
            f.wi.setMarkedGoal(gl::StrSpan(markedGoal));
            f.wi.setGoal(gl::StrSpan(markedGoal));
            analyzer.integrationProcessor.prepareIntegrationCore2(
                f.wi, nullptr, 0, memory, gl::StrSpan(scope), gl::StrSpan(), cont);
        };

        runCaseB("(interval[u_1,u_4,u_2,u_9,pi_lev_0_0])", "(fXY[u_10,pi_lev_0_0,u_1])", "main", false);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(1));

        runCaseB("(interval[u_1,u_4,u_2,u_9,u_w3])", "(fXY[u_10,u_w3,u_1])", "main", true);
        runCaseB("(interval[u_1,u_4,u_2,u_9,u_w3])", "(fXY[u_10,u_w3,u_1])", childScope, true);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(1));
    }

    // 3. D-746 guard: once the existence is known at main, an occupied
    //    continuation installs no additional witness compact.
    {
        gl::Memory memory;
        memory.level = 0;
        const auto runOccupied = [&](const char* e0, const char* e1, bool cont) {
            TableFixture f;
            f.addEntity("existence", "(sequence[u_1,u_4,u_2,u_9,u_10])", { e0, e1 });
            f.wi.setMarkedGoal(gl::StrSpan(markedGoal));
            f.wi.setGoal(gl::StrSpan(markedGoal));
            analyzer.integrationProcessor.prepareIntegrationCore2(
                f.wi, nullptr, 0, memory, mainScope, gl::StrSpan(), cont);
        };

        runOccupied("(interval[u_1,u_4,u_2,u_9,u_w1])", "(fXY[u_10,u_w1,u_1])", false);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(1));

        const std::string knownSeq = "(sequence[1,4,2,9,10])";
        gl::upsertStatementKey(memory.intKnownStatements,
            gl::packStatementKey(memory.nameMap.encode(gl::StrSpan(knownSeq)), gl::NameMap::MAIN_ID),
            /*local=*/true, /*external=*/false);
        runOccupied("(interval[u_1,u_4,u_2,u_9,u_w4])", "(fXY[u_10,u_w4,u_1])", true);
        ASSERT_EQ(carriers(memory).size(), static_cast<std::size_t>(1));
    }
}

// Direct Rule-18 unit tests for Cluster 6A CompactRuleProcessor helpers covering
// record decoding, level loading, carrier argument detection, origin capacity,
// scratch copies surviving NameMap mints, ownerless assertions, limit checks,
// and scope presence checks.
TEST(integration_implications, cluster6a_record_level_scratch_and_limit_helpers) {
    using Fixture = gl::tests::CompactRuleProcessorFixture;
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId childId = memory.nameMap.encodePush(mainId, gl::StrSpan("c6a_child", 9));
    gl::ScratchArena& generalArena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::ScratchArena& stringArena = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);

    // 1. readCompactExpansionRecord decodes stored bytes and rewinds generalArena.
    const int64_t carrierKey = gl::packStatementKey(
        memory.nameMap.encode(gl::StrSpan("(implication77[a])", 18)), mainId);
    const int32_t ruleStateId = memory.lbStateInterner.encode(gl::StrSpan("(>[](p[a])(q[a]))", 17));
    const int32_t scopeStateId = memory.lbStateInterner.encode(gl::StrSpan("main", 4));
    Fixture::appendCompactExpansionByIds(memory, carrierKey, ruleStateId, scopeStateId, gl::RuleInstallKind::Local);
    const int32_t runId = memory.compactExpansions.lookup(carrierKey);
    ASSERT_TRUE(runId != 0);
    const gl::ArenaOffset readMark = generalArena.cursor();
    const gl::CompactExpansionRec decoded = Fixture::readCompactExpansionRecord(memory, runId, 0, generalArena);
    ASSERT_EQ(generalArena.cursor(), readMark);
    ASSERT_EQ(decoded.implTextId, ruleStateId);
    ASSERT_EQ(decoded.scopeId, scopeStateId);
    ASSERT_TRUE(decoded.kind == gl::RuleInstallKind::Local);

    // 2. loadStatementLevelRun handles absent key, singleton -1 sentinel, and normal level runs.
    int levelBuffer[16] = {};
    ASSERT_EQ(Fixture::loadStatementLevelRun(memory, carrierKey, levelBuffer, 16), 0);
    const int sentinelLevel = -1;
    const gl::NameId sentinelExpr = memory.nameMap.encode(gl::StrSpan("(implication78[a])", 18));
    memory.intStatementLevelsMap.assignSet(gl::StatementKey{ sentinelExpr, mainId }, &sentinelLevel, 1);
    ASSERT_EQ(Fixture::loadStatementLevelRun(memory, gl::packStatementKey(sentinelExpr, mainId), levelBuffer, 16), 0);
    const int normalLevels[2] = { 1, 4 };
    const gl::NameId normalExpr = memory.nameMap.encode(gl::StrSpan("(implication79[a])", 18));
    memory.intStatementLevelsMap.assignSet(gl::StatementKey{ normalExpr, mainId }, normalLevels, 2);
    ASSERT_EQ(Fixture::loadStatementLevelRun(memory, gl::packStatementKey(normalExpr, mainId), levelBuffer, 16), 2);
    ASSERT_EQ(levelBuffer[0], 1);
    ASSERT_EQ(levelBuffer[1], 4);

    // 3. carrierHasArguments distinguishes closed zero-argument carriers from argument-bearing carriers.
    ASSERT_FALSE(Fixture::carrierHasArguments(gl::StrSpan("(implication1[])", 16)));
    ASSERT_TRUE(Fixture::carrierHasArguments(gl::StrSpan("(implication1[a])", 17)));
    ASSERT_TRUE(Fixture::carrierHasArguments(gl::StrSpan("(a)", 3)));

    // 4. originHistoryCapacity follows compressor_mode.
    const bool savedCompressorMode = analyzer.parameters.compressor_mode;
    const int savedCompressorCap = analyzer.parameters.compressor_max_origins_per_expr;
    const int savedNormalCap = analyzer.parameters.max_origin_per_expr;
    analyzer.parameters.compressor_mode = false;
    analyzer.parameters.max_origin_per_expr = 7;
    analyzer.parameters.compressor_max_origins_per_expr = 13;
    ASSERT_EQ(Fixture::originHistoryCapacity(analyzer.compactRuleProcessor), 7);
    analyzer.parameters.compressor_mode = true;
    ASSERT_EQ(Fixture::originHistoryCapacity(analyzer.compactRuleProcessor), 13);
    analyzer.parameters.compressor_mode = savedCompressorMode;
    analyzer.parameters.max_origin_per_expr = savedNormalCap;
    analyzer.parameters.compressor_max_origins_per_expr = savedCompressorCap;

    // 5. copyNameToScratch survives subsequent NameMap mints (I-3).
    {
        gl::ScratchScope copyFrame(stringArena);
        const gl::NameId originalNameId = memory.nameMap.encode(gl::StrSpan("cluster6aStableToken", 20));
        const gl::ScratchString copied = Fixture::copyNameToScratch(memory.nameMap, originalNameId, stringArena);
        for (int idx = 0; idx < 32; ++idx) {
            const std::string extra = "cluster6aMintPadding_" + std::to_string(idx);
            (void)memory.nameMap.encode(gl::StrSpan(extra));
        }
        ASSERT_TRUE(gl::equalSpans(gl::StrSpan(copied), gl::StrSpan("cluster6aStableToken", 20)));
    }

    // 6. assertNoOwnerlessRuleRemovalsPending succeeds on clean block state.
    Fixture::assertNoOwnerlessRuleRemovalsPending(memory);

    // 7. canonicalCompactWithinLimits covers no-"it_", iteration-limit pass/fail, and secondary-limit pass/fail.
    const int savedMaxIter = analyzer.parameters.maxIterationNumberVariable;
    const int savedMaxSecondary = analyzer.parameters.maxNumberSecondaryVariables;
    ASSERT_TRUE(Fixture::canonicalCompactWithinLimits(analyzer.compactRuleProcessor, memory,
        gl::StrSpan("(implication80[a,b])", 20), mainId));
    const std::string iterCompact = "(implication80[it_3_lev_1_1,a])";
    const int32_t measuredPatterns = gl::AdmissionPolicy::countPatternOccurrences(
        gl::StrSpan(iterCompact), memory, mainId);
    analyzer.parameters.maxIterationNumberVariable = 2;
    analyzer.parameters.maxNumberSecondaryVariables = measuredPatterns + 1;
    ASSERT_FALSE(Fixture::canonicalCompactWithinLimits(analyzer.compactRuleProcessor, memory,
        gl::StrSpan(iterCompact), mainId));
    analyzer.parameters.maxIterationNumberVariable = 3;
    ASSERT_TRUE(Fixture::canonicalCompactWithinLimits(analyzer.compactRuleProcessor, memory,
        gl::StrSpan(iterCompact), mainId));
    ASSERT_EQ(measuredPatterns, 1);
    analyzer.parameters.maxNumberSecondaryVariables = measuredPatterns - 1;
    ASSERT_FALSE(Fixture::canonicalCompactWithinLimits(analyzer.compactRuleProcessor, memory,
        gl::StrSpan(iterCompact), mainId));
    analyzer.parameters.maxIterationNumberVariable = savedMaxIter;
    analyzer.parameters.maxNumberSecondaryVariables = savedMaxSecondary;

    // 8. statementCanonicalPresentAtScope covers id 0, absent, self statement carrier, and ancestor-known.
    ASSERT_FALSE(Fixture::statementCanonicalPresentAtScope(memory, 0, childId));
    const gl::NameId absentId = memory.nameMap.encode(gl::StrSpan("(implication81[a])", 18));
    ASSERT_FALSE(Fixture::statementCanonicalPresentAtScope(memory, absentId, childId));
    const int64_t selfCarrierKey = gl::packStatementKey(absentId, childId);
    Fixture::appendCompactExpansionByIds(memory, selfCarrierKey, ruleStateId, scopeStateId, gl::RuleInstallKind::Local);
    ASSERT_TRUE(Fixture::statementCanonicalPresentAtScope(memory, absentId, childId));
    const gl::NameId ancestorId = memory.nameMap.encode(gl::StrSpan("(implication82[a])", 18));
    memory.intKnownStatements.insert(gl::StatementKey{ ancestorId, mainId }, gl::StatementFlags{ true, false });
    ASSERT_TRUE(Fixture::statementCanonicalPresentAtScope(memory, ancestorId, childId));
    ASSERT_FALSE(Fixture::statementCanonicalPresentAtScope(memory, ancestorId, mainId));
}

// Direct Rule-18 unit tests for Cluster 6A CompactRuleProcessor helpers covering
// pending carrier sorting/skipping across set and map containers, demand-built
// newly-held callbacks, copy hold-and-record, and origin plus mail-out writes.
TEST(integration_implications, cluster6a_carrier_loop_copy_and_origin_helpers) {
    using Fixture = gl::tests::CompactRuleProcessorFixture;
    gl::tests::DemandBuiltRuleRegistryFixture::clear();
    gl::tests::ProverFixture analyzer("Peano");
    gl::Memory memory;
    const gl::NameId mainId = gl::NameMap::MAIN_ID;
    const gl::NameId scopeAlpha = memory.nameMap.encodePush(mainId, gl::StrSpan("c6a_alpha", 9));
    const gl::NameId scopeIgnored = memory.nameMap.encodePush(mainId, gl::StrSpan("c6a_ignored", 11));
    gl::ScratchArena& generalArena = gl::workerGenScratch();

    // 1. drainPendingCanonicalCarriers handles empty no-ops, Phase-3-ignored skipping,
    //    regular pendingNoDemand drain, and integration carrier drain with container resets.
    gl::DirtyState dirty = gl::DirtyState::Clean;
    gl::ColdHashSet<gl::PodKeyStore<gl::NameId>> ignoredRoots(&generalArena, &dirty);
    ignoredRoots.mint(scopeIgnored);
    memory.phase3IgnoredOrRoots = &ignoredRoots;

    const gl::NameId exprB = memory.nameMap.encode(gl::StrSpan("(implicationB[1])", 17));
    const gl::NameId exprA = memory.nameMap.encode(gl::StrSpan("(implicationA[1])", 17));
    const int64_t keyBMain = gl::packStatementKey(exprB, mainId);
    const int64_t keyAAlpha = gl::packStatementKey(exprA, scopeAlpha);
    const int64_t keyAMain = gl::packStatementKey(exprA, mainId);
    const int64_t keyAIgnored = gl::packStatementKey(exprA, scopeIgnored);

    // Pre-mark non-ignored regular carriers as expanded so expandCanonicalCompact fast-returns cleanly.
    const gl::StrSpan stubRule("(>[](x[1])(y[1]))", 17);
    const gl::StrSpan mainText("main", 4);
    const gl::StrSpan alphaText = memory.nameMap.decodeView(scopeAlpha);
    Fixture::appendCompactExpansion(memory, gl::StrSpan("(implicationA[1])", 17), mainText,
        stubRule, mainText, gl::RuleInstallKind::Local);
    Fixture::appendCompactExpansion(memory, gl::StrSpan("(implicationA[1])", 17), alphaText,
        stubRule, mainText, gl::RuleInstallKind::Local);
    Fixture::appendCompactExpansion(memory, gl::StrSpan("(implicationB[1])", 17), mainText,
        stubRule, mainText, gl::RuleInstallKind::Local);

    gl::TypedColdSet<int64_t> pendingSet(&generalArena, &dirty);
    gl::TypedColdSet<int64_t> pendingNoDemand(&generalArena, &dirty);
    // Empty no-op check.
    Fixture::drainPendingCanonicalCarriers<false>(analyzer.compactRuleProcessor, memory, pendingSet, &pendingNoDemand);
    ASSERT_TRUE(pendingSet.empty());

    pendingSet.mint(keyBMain);
    pendingSet.mint(keyAAlpha);
    pendingSet.mint(keyAMain);
    pendingSet.mint(keyAIgnored);
    pendingNoDemand.mint(keyAAlpha);
    Fixture::drainPendingCanonicalCarriers<false>(analyzer.compactRuleProcessor, memory, pendingSet, &pendingNoDemand);
    ASSERT_TRUE(pendingSet.empty());
    ASSERT_TRUE(pendingNoDemand.contains(keyAAlpha));

    // Integration drain: rewrite b -> a at main; pre-mark (implication1[a]) as Integration so expand returns.
    gl::TypedColdMap<int64_t, int64_t> pendingMap(&generalArena, &dirty);
    // Empty no-op check.
    Fixture::drainPendingCanonicalCarriers<true>(analyzer.compactRuleProcessor, memory, pendingMap, nullptr);
    ASSERT_TRUE(pendingMap.empty());

    gl::EquivalenceClass eqClass;
    eqClass.setMembersFromNames({ "a", "b" }, memory.nameMap);
    memory.canonicalEquivalenceClassesMap.assignRun(mainId, { eqClass });
    const gl::NameId intExprRaw = memory.nameMap.encode(gl::StrSpan("(implication1[b])", 17));
    const int64_t keyIntMain = gl::packStatementKey(intExprRaw, mainId);
    const int64_t keyIntIgnored = gl::packStatementKey(intExprRaw, scopeIgnored);
    const int32_t goalId = memory.valueInterner.encode(gl::StrSpan("(goalC6a[a])", 12));
    Fixture::appendCompactExpansion(memory, gl::StrSpan("(implication1[a])", 17), mainText,
        stubRule, mainText, gl::RuleInstallKind::Integration);
    pendingMap.upsert(keyIntMain, gl::packInt32Pair(goalId, static_cast<int32_t>(gl::RuleInstallKind::Integration)));
    pendingMap.upsert(keyIntIgnored, gl::packInt32Pair(goalId, static_cast<int32_t>(gl::RuleInstallKind::Integration)));
    Fixture::drainPendingCanonicalCarriers<true>(analyzer.compactRuleProcessor, memory, pendingMap, nullptr);
    memory.phase3IgnoredOrRoots = nullptr;
    ASSERT_TRUE(pendingMap.empty());

    // 2. recordNewlyHeldDemandBuiltRule writes equality-introduction levels in exact order.
    static const char kEqIntroText[] = "(>[1,2](=[1,2])(or[1,2]))";
    gl::DemandBuiltRule eqIntro;
    eqIntro.kind = gl::DemandBuiltKind::EqualityIntroduction;
    eqIntro.textLength = static_cast<int32_t>(std::strlen(kEqIntroText));
    std::memcpy(eqIntro.text, kEqIntroText, static_cast<std::size_t>(eqIntro.textLength));
    eqIntro.head = gl::DemandBuiltSlice{ 15, 9 };
    eqIntro.boundCount = 2;
    eqIntro.bound[0] = gl::DemandBuiltSlice{ 3, 1 };
    eqIntro.bound[1] = gl::DemandBuiltSlice{ 5, 1 };
    ASSERT_TRUE(gl::DemandBuiltRuleRegistry::instance().add(eqIntro));
    const int32_t eqIntroStateId = memory.lbStateInterner.encode(gl::StrSpan(kEqIntroText, eqIntro.textLength));
    const int32_t mainStateId = memory.lbStateInterner.encode(gl::StrSpan("main", 4));
    memory.expandedImplications.mint(gl::LbStatePairKey{ eqIntroStateId, mainStateId });
    const int introLevels[2] = { 2, 5 };
    Fixture::recordNewlyHeldDemandBuiltRule(analyzer.compactRuleProcessor, memory,
        gl::StrSpan(kEqIntroText, eqIntro.textLength), gl::StrSpan("main", 4), introLevels, 2);
    const int64_t packedEqIntroKey = gl::packInt32Pair(eqIntroStateId, mainStateId);
    const int32_t levelRow = memory.equalityIntroductionLevels.lookup(packedEqIntroKey);
    ASSERT_TRUE(levelRow != 0);
    ASSERT_EQ(memory.equalityIntroductionLevels.runLen(levelRow), 2);
    ASSERT_EQ(memory.equalityIntroductionLevels.valueAt(levelRow, 0), 2);
    ASSERT_EQ(memory.equalityIntroductionLevels.valueAt(levelRow, 1), 5);
    gl::tests::DemandBuiltRuleRegistryFixture::clear();

    // 3. holdAndRecordCompactCopy updates both expandedImplications and compactExpansions.
    const int64_t keyCopyMain = gl::packStatementKey(
        memory.nameMap.encode(gl::StrSpan("(implicationCopy[1])", 20)), mainId);
    const gl::StrSpan copyRule("(>[](a[1])(b[1]))", 17);
    Fixture::holdAndRecordCompactCopy(memory, keyCopyMain, copyRule, mainStateId, gl::RuleInstallKind::StrongCopyLocal);
    const int32_t copyStateId = memory.lbStateInterner.encode(copyRule);
    ASSERT_TRUE(memory.expandedImplications.lookup(gl::LbStatePairKey{ copyStateId, mainStateId }) != 0);
    const int32_t runId = memory.compactExpansions.lookup(keyCopyMain);
    ASSERT_TRUE(runId != 0);
    const gl::CompactExpansionRec recorded = Fixture::readCompactExpansionRecord(memory, runId, 0, generalArena);
    ASSERT_EQ(recorded.implTextId, copyStateId);
    ASSERT_EQ(recorded.scopeId, mainStateId);
    ASSERT_TRUE(recorded.kind == gl::RuleInstallKind::StrongCopyLocal);

    // 4. recordOriginAndMailOut records the origin row in both exprOriginMap and mailOut.
    const gl::StrSpan exprText("(c6aOriginExpr[1])", 18);
    const gl::StrSpan depText("(c6aOriginDep[1])", 17);
    const gl::StrSpan mainSpan("main", 4);
    const gl::OriginDep dependencies[1] = { { depText, mainSpan } };
    const int32_t exprBefore = memory.exprOriginMap.count();
    const int32_t mailBefore = memory.mailOut.origins_.count();
    Fixture::recordOriginAndMailOut(memory, exprText, mainSpan, gl::OriginTag::expansion, dependencies, 1, 8);
    ASSERT_EQ(memory.exprOriginMap.count(), exprBefore + 1);
    ASSERT_EQ(memory.mailOut.origins_.count(), mailBefore + 1);
    ASSERT_TRUE(memory.mailOutPending);
}
