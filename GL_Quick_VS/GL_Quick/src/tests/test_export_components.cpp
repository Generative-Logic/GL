/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "test_harness.hpp"
#include "compiled_definition_fixture.hpp"
#include "isolated_test_directory.hpp"
#include "prover_fixture.hpp"
#include "proof_reconstructor_fixture.hpp"
#include "../prover.hpp"
#include "../project_paths.hpp"
#include "../infra/history_mode.hpp"
#include <fstream>
#include <iterator>
#include <chrono>

TEST(export_components, constructs_explicit_operation_interfaces) {
    gl::tests::ProverFixture engine(std::string("Peano"));
    const auto initialTheoremCount = engine.globalTheoremList.size();
    [[maybe_unused]] gl::ProofReconstructor proofReconstructor{engine.simpleMapStore, engine.exportTheoremUsage, engine.exportCurrentChapterTheorem};
    [[maybe_unused]] gl::ProofGraphWriter proofGraphWriter{engine.body, engine.globalTheoremList, engine.globalTheoremStrings, engine.globalTheoremProducers, engine.definitions, engine.simpleMapStore, engine.cachedProofStacks, engine.exportTheoremUsage, engine.exportCurrentChapterTheorem, engine.orElimCitedOrByMerged, engine.compilationPersistence, engine.theoremPublisher, engine.proofReconstructor};
    ASSERT_EQ(engine.globalTheoremList.size(), initialTheoremCount);
}

TEST(export_components, reconstruction_state_boundaries) {
    using R = gl::ProofReconstructor;
    using F = gl::tests::ProofReconstructorFixture;
    const gl::ExpressionWithValidity goal("(goal)", "main");
    R::clearChapterGoals();
    ASSERT_FALSE(F::goalsContain(goal));
    R::enterChapterGoal(goal);
    ASSERT_TRUE(F::goalsContain(goal));
    R::leaveChapterGoal(goal);
    ASSERT_FALSE(F::goalsContain(goal));
    R::enterChapterGoal(goal);
    R::clearChapterGoals();
    ASSERT_FALSE(F::goalsContain(goal));
}

TEST(export_components, sorts_expression_weights_and_rejects_mismatch) {
    gl::tests::ProverFixture engine("Peano");
    const std::vector<gl::ExpressionWithValidity> values = {
        {"(a)", "main"}, {"(b)", "main"}, {"(c)", "main"}};
    const auto ordered = engine.proofReconstructor.sortByValuesDesc(values, {2, 5, 1});
    ASSERT_EQ(ordered[0].original, std::string("(b)"));
    ASSERT_EQ(ordered[1].original, std::string("(a)"));
    ASSERT_EQ(ordered[2].original, std::string("(c)"));
    bool rejected = false;
    try { engine.proofReconstructor.sortByValuesDesc(values, {1}); }
    catch (const std::invalid_argument&) { rejected = true; }
    ASSERT_TRUE(rejected);
}

TEST(export_components, writes_synthetic_chapter_and_empty_debug_mapping) {
    const auto selected = gl::tests::testEnvironment("GL_UNIT_TEST_ONLY");
    const auto isolatedRoot = gl::tests::testEnvironment("GL_ISOLATED_EXPORT_ROOT");
    if (!isolatedRoot) {
        gl::tests::runInIsolatedProject("export_components.writes_synthetic_chapter_and_empty_debug_mapping");
        return;
    }
    ASSERT_TRUE(std::filesystem::equivalent(*isolatedRoot, gl::projectRoot()));
    ASSERT_TRUE(selected.has_value());
    ASSERT_EQ(*selected, std::string("export_components.writes_synthetic_chapter_and_empty_debug_mapping"));
    gl::tests::ProverFixture engine("Peano");
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::path(".debug") /
        ("export_component_" + std::to_string(stamp));
    engine.proofGraphWriter.findEnds({}, directory / "debug");
    ASSERT_TRUE(std::filesystem::exists(directory / "debug" / "global_theorem_list.txt"));
    ASSERT_TRUE(engine.globalTheoremList.empty());
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>> rows = {
        {"(T)", "reformulated statement", "(U)", ""}};
    // Both compiler-state output and chapter output belong to this child tree.
    engine.anchorID_ = "UnitTestExport_" + std::to_string(stamp);
    engine.proofGraphWriter.generateRawProofGraph(rows, directory / "chapters");
    std::ifstream chapter(directory / "chapters" / "0_reformulated_statement.txt");
    ASSERT_TRUE(chapter.is_open());
    const std::string bytes{std::istreambuf_iterator<char>(chapter), std::istreambuf_iterator<char>()};
    ASSERT_EQ(bytes, std::string("(T)\tmain\treformulated from\t(U)\tmain\n"));
    ASSERT_EQ(engine.exportTheoremUsage.theoremsReaching("(U)").count("(T)"), std::size_t{1});
    ASSERT_EQ(engine.exportTheoremUsage.theoremsReaching("(T)").count("(U)"), std::size_t{0});
}

TEST(export_components, theorem_list_only_writes_one_row_per_theorem_and_no_chapter) {
    // A batch proving without history (trackHistory off) writes its theorem
    // list rows exactly as the chapter writer does, and no chapter file.
    const auto selected = gl::tests::testEnvironment("GL_UNIT_TEST_ONLY");
    const auto isolatedRoot = gl::tests::testEnvironment("GL_ISOLATED_EXPORT_ROOT");
    if (!isolatedRoot) {
        gl::tests::runInIsolatedProject("export_components.theorem_list_only_writes_one_row_per_theorem_and_no_chapter");
        return;
    }
    ASSERT_TRUE(std::filesystem::equivalent(*isolatedRoot, gl::projectRoot()));
    ASSERT_TRUE(selected.has_value());
    ASSERT_EQ(*selected, std::string("export_components.theorem_list_only_writes_one_row_per_theorem_and_no_chapter"));
    gl::tests::ProverFixture engine("Peano");
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::path(".debug") /
        ("export_list_only_" + std::to_string(stamp));
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>> rows = {
        {"(T)", "single chapter proof", "-1", "-1"}, {"(U)", "induction", "x", "0"}};
    engine.anchorID_ = "UnitTestListOnly_" + std::to_string(stamp);
    gl::history_mode::setEnabled(false);
    engine.proofGraphWriter.writeTheoremListOnly(rows, directory / "list");
    gl::history_mode::setEnabled(true);
    std::ifstream list(directory / "list" / "global_theorem_list.txt");
    ASSERT_TRUE(list.is_open());
    const std::string bytes{std::istreambuf_iterator<char>(list), std::istreambuf_iterator<char>()};
    ASSERT_EQ(bytes, std::string("(T)\tsingle chapter proof\t-1\n(U)\tinduction\tx\n"));
    int files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory / "list")) {
        (void)entry;
        ++files;
    }
    ASSERT_EQ(files, 1);
}

TEST(export_components, vacuous_truth_history_at_main_marks_the_closing_block) {
    gl::tests::ProverFixture engine("Peano");
    gl::Memory& mb = engine.body;
    const int maxOrigins = engine.parameters.max_origin_per_expr;
    ASSERT_TRUE(maxOrigins >= 2);
    const std::string goal("(=[vt_goal,vt_zero])");
    const std::string other("(=[vt_other,vt_zero])");
    const gl::StrSpan main("main", 4);
    const gl::OriginDep deps[3] = {
        { gl::StrSpan("(=[vt_n,vt_zero])", 17), main },
        { gl::StrSpan("!(=[vt_n,vt_zero])", 18), main },
        { gl::StrSpan("(=[vt_n,vt_zero])", 17), main } };
    using W = gl::ProofGraphWriter;
    ASSERT_FALSE(W::hasVacuousTruthAtMain(mb, goal));
    // A vacuous-truth line below main does not mark the block.
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan(goal),
        gl::StrSpan("main_boundary_vt_scope", 22), gl::OriginTag::vacuousTruth, deps, 3, maxOrigins);
    ASSERT_FALSE(W::hasVacuousTruthAtMain(mb, goal));
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan(goal), main,
        gl::OriginTag::vacuousTruth, deps, 3, maxOrigins);
    ASSERT_TRUE(W::hasVacuousTruthAtMain(mb, goal));
    // Another tag at main does not mark it; a vacuous-truth record after it does.
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan(other), main,
        gl::OriginTag::broadcast, nullptr, 0, maxOrigins);
    ASSERT_FALSE(W::hasVacuousTruthAtMain(mb, other));
    gl::addOriginEncoded(mb.exprOriginMap, mb.originInterner, gl::StrSpan(other), main,
        gl::OriginTag::vacuousTruth, deps, 3, maxOrigins);
    ASSERT_TRUE(W::hasVacuousTruthAtMain(mb, other));
}

TEST(export_components, binary_json_round_trip_matches_nlohmann_dump_and_guards_bad_inputs) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto directory = std::filesystem::path(".debug") /
        ("export_binary_rt_" + std::to_string(stamp));
    std::filesystem::create_directories(directory);

    gl::tests::ProverFixture writer("Peano");
    writer.anchorID_ = "RoundTrip_" + std::to_string(stamp);
    auto& writerEntries = gl::CompiledDefinitionFixture::compiledExpressions(writer.definitions);
    writerEntries.clear();

    gl::LogicalEntity orEnt("or", { "(in[u_1,u_2])", "(in[u_2,u_1])" },
                            "(or77[u_1,u_2])", 2, "N");
    orEnt.implications = { "(in[u_1,u_2])" };
    orEnt.caseTable = true;
    orEnt.supportingImplicationsPrepared = true;
    orEnt.supportingImplicationAuxiliary = false;
    orEnt.supportingImplications = { "(in[u_1,u_2])" };
    orEnt.composedSupportingImplications = { "(in[u_1,u_2])" };
    writerEntries["or77"] = orEnt;

    gl::LogicalEntity existEnt("existence", { "(in[1,u_1])" }, "(existence88[u_1])", 1, "");
    existEnt.implications = {};
    existEnt.integrationImplications = {
        { "(in[u_1,u_1])", gl::IntegrationRuleKind::OneLevel, 3 }
    };
    existEnt.conjunctionRefutationsPrepared = true;
    existEnt.conjunctionRefutations = { { "(in[1,2])", "!(in[1,2])" } };
    gl::ContrapositionTemplate contra;
    contra.sources = { "(in[a,b])", "(in[b,c])" };
    contra.sourceRule = "(and1[a,b])";
    contra.reverseRule = "!(and1[b,a])";
    existEnt.contrapositionPrepared = true;
    existEnt.contrapositionAuxiliary = true;
    existEnt.contrapositives = { contra };
    writerEntries["existence88"] = existEnt;

    gl::LogicalEntity andEnt("and", { "(in[u_1,u_2])", "(in[u_2,u_1])" }, "(and99[u_1,u_2])", 2, "");
    writerEntries["and99"] = andEnt;

    gl::LogicalEntity atomEnt("atomic", { "\"quoted\"\n\t\\raw\x07\xC3\xA4" }, "(atom0[])", 0, "");
    writerEntries["atom0"] = atomEnt;

    writer.compilationPersistence.exportCompiledExpressionsJSON(directory);
    const std::filesystem::path binPath =
        directory / ("GL_binary_" + writer.anchorID_ + ".json");
    std::ifstream ifs(binPath);
    ASSERT_TRUE(ifs.is_open());
    const std::string exported{
        std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>() };
    ASSERT_EQ(exported, nlohmann::json::parse(exported).dump(2));

    gl::tests::ProverFixture reader("Peano");
    reader.anchorID_ = writer.anchorID_;
    auto& readerMutable = gl::CompiledDefinitionFixture::compiledExpressions(reader.definitions);
    readerMutable.clear();
    reader.compilationPersistence.loadGlBinary(binPath);
    ASSERT_EQ(reader.definitions.entries().size(), std::size_t{ 4 });
    const auto& readAtom = reader.definitions.entries().at("atom0");
    ASSERT_EQ(readAtom.elements, atomEnt.elements);
    const auto& readOr = reader.definitions.entries().at("or77");
    ASSERT_EQ(readOr.elements, orEnt.elements);
    ASSERT_EQ(readOr.caseTable, true);
    ASSERT_EQ(readOr.supportingImplicationsPrepared, true);
    ASSERT_EQ(readOr.composedSupportingImplications, orEnt.composedSupportingImplications);
    const auto& readExist = reader.definitions.entries().at("existence88");
    ASSERT_EQ(readExist.conjunctionRefutations, existEnt.conjunctionRefutations);
    ASSERT_EQ(readExist.contrapositives.size(), std::size_t{ 1 });
    ASSERT_EQ(readExist.contrapositives[0].sources, contra.sources);
    ASSERT_EQ(readExist.integrationImplications.size(), std::size_t{ 1 });
    ASSERT_EQ(readExist.integrationImplications[0].cites, 3);

    // Unsorted JSON object restores identical entries.
    const std::filesystem::path unsortedPath = directory / "GL_binary_unsorted.json";
    {
        std::ofstream u(unsortedPath);
        u << "{\"z_atom\":{\"category\":\"atomic\",\"elements\":[]},"
             "\"a_atom\":{\"arity\":1,\"category\":\"atomic\",\"definedSet\":\"N\","
             "\"elements\":[\"(x)\"],\"signature\":\"(a_atom[u_1])\"}}";
    }
    readerMutable.clear();
    reader.compilationPersistence.loadGlBinary(unsortedPath);
    ASSERT_EQ(reader.definitions.entries().size(), std::size_t{ 2 });
    ASSERT_TRUE(reader.definitions.entries().count("a_atom") == 1);
    ASSERT_TRUE(reader.definitions.entries().count("z_atom") == 1);

    // Non-object root and invalid JSON leave definitions untouched.
    const std::filesystem::path arrayPath = directory / "GL_binary_array.json";
    { std::ofstream a(arrayPath); a << "[1, 2, 3]"; }
    reader.compilationPersistence.loadGlBinary(arrayPath);
    ASSERT_EQ(reader.definitions.entries().size(), std::size_t{ 2 });

    const std::filesystem::path badPath = directory / "GL_binary_bad.json";
    { std::ofstream b(badPath); b << "{bad json"; }
    reader.compilationPersistence.loadGlBinary(badPath);
    ASSERT_EQ(reader.definitions.entries().size(), std::size_t{ 2 });

    // Empty 0-byte file logs parse error and leaves definitions untouched.
    const std::filesystem::path zeroPath = directory / "GL_binary_empty_file.json";
    { std::ofstream z(zeroPath); }
    reader.compilationPersistence.loadGlBinary(zeroPath);
    ASSERT_EQ(reader.definitions.entries().size(), std::size_t{ 2 });

    // Duplicate top-level keys keep last value matching DOM semantics, and negative ints round-trip.
    const std::filesystem::path dupPath = directory / "GL_binary_dup.json";
    {
        std::ofstream d(dupPath);
        d << "{\"dup\":{\"arity\":-1,\"category\":\"atomic\",\"elements\":[]},"
             "\"dup\":{\"arity\":-2,\"category\":\"existence\",\"elements\":[\"(in[1,u_1])\"],"
             "\"implications\":[],\"integration_implications\":[{\"cites\":-3,\"compact\":\"(in[u_1,u_1])\",\"kind\":\"one_level\"}],\"signature\":\"(dup[u_1])\"}}";
    }
    gl::tests::ProverFixture dupReader("Peano");
    gl::CompiledDefinitionFixture::compiledExpressions(dupReader.definitions).clear();
    dupReader.compilationPersistence.loadGlBinary(dupPath);
    ASSERT_EQ(dupReader.definitions.entries().size(), std::size_t{ 1 });
    const auto& dupEnt = dupReader.definitions.entries().at("dup");
    ASSERT_EQ(dupEnt.arity, -2);
    ASSERT_EQ(dupEnt.category, std::string("existence"));
    ASSERT_EQ(dupEnt.integrationImplications[0].cites, -3);

    // Export of empty registry emits exact "{}" and reloads to 0 entries.
    const std::filesystem::path emptyDir = directory / "empty_export";
    writerEntries.clear();
    writer.compilationPersistence.exportCompiledExpressionsJSON(emptyDir);
    const std::filesystem::path emptyBin = emptyDir / ("GL_binary_" + writer.anchorID_ + ".json");
    std::ifstream efs(emptyBin);
    ASSERT_TRUE(efs.is_open());
    const std::string emptyBytes{
        std::istreambuf_iterator<char>(efs), std::istreambuf_iterator<char>() };
    ASSERT_EQ(emptyBytes, std::string("{}"));
    gl::tests::ProverFixture emptyReader("Peano");
    emptyReader.anchorID_ = writer.anchorID_;
    gl::CompiledDefinitionFixture::compiledExpressions(emptyReader.definitions).clear();
    emptyReader.compilationPersistence.loadGlBinary(emptyBin);
    ASSERT_EQ(emptyReader.definitions.entries().size(), std::size_t{ 0 });

    std::error_code cleanupEc;
    std::filesystem::remove_all(directory, cleanupEc);
}

TEST(export_components, parse_scope_lift_spans_and_cites_at_own_scope_tag) {
    using F = gl::tests::ProofReconstructorFixture;
    std::vector<gl::StrSpan> ancestors;
    std::size_t orBarrier = 0;
    std::vector<std::size_t> contra;

    // Plain "main", empty, and non-main_boundary_ scopes yield only {"main"} with no barriers.
    F::parseScopeLiftSpans(gl::StrSpan("main", 4), ancestors, orBarrier, contra);
    ASSERT_EQ(ancestors.size(), std::size_t{ 1 });
    ASSERT_EQ(std::string(ancestors[0].ptr, static_cast<std::size_t>(ancestors[0].len)), std::string("main"));
    ASSERT_EQ(orBarrier, std::size_t{ 0 });
    ASSERT_TRUE(contra.empty());

    F::parseScopeLiftSpans(gl::StrSpan("", 0), ancestors, orBarrier, contra);
    ASSERT_EQ(ancestors.size(), std::size_t{ 1 });
    ASSERT_EQ(orBarrier, std::size_t{ 0 });
    ASSERT_TRUE(contra.empty());

    F::parseScopeLiftSpans(gl::StrSpan("other_boundary_ordis_x", 22), ancestors, orBarrier, contra);
    ASSERT_EQ(ancestors.size(), std::size_t{ 1 });
    ASSERT_EQ(orBarrier, std::size_t{ 0 });
    ASSERT_TRUE(contra.empty());

    // Goal-carrying OR branch + nested contradiction scope detect both barriers accurately.
    const std::string nested =
        "main_boundary_(g[a])_subproof_orint_(or1[a])_((p[a]))_boundary_contradiction_!(q[a])";
    F::parseScopeLiftSpans(gl::StrSpan(nested), ancestors, orBarrier, contra);
    ASSERT_EQ(ancestors.size(), std::size_t{ 3 });
    ASSERT_EQ(orBarrier, std::size_t{ 1 });
    ASSERT_EQ(contra.size(), std::size_t{ 1 });
    ASSERT_EQ(contra[0], std::size_t{ 2 });

    // `ordis_` sets the OR barrier; bare "contradiction_" does not match a contradiction scope.
    const std::string ordisScope = "main_boundary_ordis_(or1[a])_((p[a]))";
    F::parseScopeLiftSpans(gl::StrSpan(ordisScope), ancestors, orBarrier, contra);
    ASSERT_EQ(ancestors.size(), std::size_t{ 2 });
    ASSERT_EQ(orBarrier, std::size_t{ 1 });
    ASSERT_TRUE(contra.empty());

    const std::string bareContra = "main_boundary_contradiction_";
    F::parseScopeLiftSpans(gl::StrSpan(bareContra), ancestors, orBarrier, contra);
    ASSERT_EQ(ancestors.size(), std::size_t{ 2 });
    ASSERT_EQ(orBarrier, std::size_t{ 0 });
    ASSERT_TRUE(contra.empty());

    // Direct positive and negative coverage for zero-copy citesAtOwnScopeTag.
    gl::tests::ProverFixture engine("Peano");
    gl::Memory& mb = engine.body;
    const std::string prodExpr = "(p[a])";
    const std::string prodVal = "main";
    const std::string matchingContra = "main_boundary_contradiction_(p[a])";
    const int64_t depMatch = gl::mintOriginKey(mb.originInterner, "(x[a])", matchingContra);
    const int64_t depWrong = gl::mintOriginKey(mb.originInterner, "(x[a])", "main_boundary_other");
    const int64_t depsMatch[2] = { depMatch, depWrong };
    const int64_t depsWrong[2] = { depWrong, depMatch };

    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::zoomIn, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 1, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::inductionScope, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 1, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::intScope, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 0, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::expansion, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 0, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::expansionForIntegration, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 1, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::orDisintegration, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::orDisintegration, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 1, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::orConvergence, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 0, mb.originInterner));
    const int64_t depSameScope = gl::mintOriginKey(mb.originInterner, "(x[a])", prodVal);
    const int64_t depsSameScope[1] = { depSameScope };
    const int64_t depsCrossScope[1] = { depWrong };
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::compilation, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsSameScope, 1, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::compilation, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsCrossScope, 1, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::compilation, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsMatch, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::implication, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsMatch, 2, 0, mb.originInterner));
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsMatch, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsMatch, 2, 1, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsWrong, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(prodExpr),
        gl::StrSpan(prodVal), depsMatch, 1, 0, mb.originInterner));
    // Empty default-constructed StrSpan operands must compare cleanly without undefined memcmp.
    const int64_t depEmpty = gl::mintOriginKey(mb.originInterner, "(x[a])", "_boundary_contradiction_");
    const int64_t depsEmpty[2] = { depEmpty, depWrong };
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(),
        gl::StrSpan(), depsEmpty, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(),
        gl::StrSpan(prodVal), depsEmpty, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(prodExpr),
        gl::StrSpan(), depsEmpty, 2, 0, mb.originInterner));
}

TEST(export_components, subproof_premise_cache_multi_block_and_clear_caches) {
    using F = gl::tests::ProofReconstructorFixture;
    gl::tests::ProverFixture ea1("Peano");
    gl::tests::ProverFixture ea2("Peano");
    const std::string scope = "main_boundary_subproof_multi";
    const std::string tmpl1 = "(>[](p1[a])(r1[a]))_integration_goal";
    const std::string tmpl2 = "(>[](p2[a])(r2[a]))_integration_goal";

    const int64_t t1Key = gl::mintOriginKey(ea1.body.originInterner, tmpl1, scope);
    const int64_t p1Key = gl::mintOriginKey(ea1.body.originInterner, "(p1[a])", scope);
    ea1.body.exprOriginMap.assignRun(p1Key, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::premiseElement, { t1Key }) });

    const int64_t t2Key = gl::mintOriginKey(ea2.body.originInterner, tmpl2, scope);
    const int64_t p2Key = gl::mintOriginKey(ea2.body.originInterner, "(p2[a])", scope);
    ea2.body.exprOriginMap.assignRun(p2Key, std::vector<gl::IdOrigin>{
        gl::IdOrigin(gl::OriginTag::premiseElement, { t2Key }) });

    std::string outTmpl1, outTmpl2, outTmpl1Again;
    const auto r1 = F::subproofPremiseElementsCached(
        ea1.proofReconstructor, ea1.body, gl::ExpressionWithValidity("(r1[a])", scope), &outTmpl1);
    const auto r2 = F::subproofPremiseElementsCached(
        ea1.proofReconstructor, ea2.body, gl::ExpressionWithValidity("(r2[a])", scope), &outTmpl2);
    const auto r1Again = F::subproofPremiseElementsCached(
        ea1.proofReconstructor, ea1.body, gl::ExpressionWithValidity("(r1[a])", scope), &outTmpl1Again);
    ASSERT_EQ(r1.size(), std::size_t{ 1 });
    ASSERT_EQ(r2.size(), std::size_t{ 1 });
    ASSERT_TRUE(r1[0].original == "(p1[a])" && outTmpl1 == tmpl1);
    ASSERT_TRUE(r2[0].original == "(p2[a])" && outTmpl2 == tmpl2);
    ASSERT_TRUE(r1Again == r1 && outTmpl1Again == tmpl1);
    ASSERT_EQ(F::subproofPremiseCacheSize(ea1.proofReconstructor), std::size_t{ 2 });

    // clearCaches() drops cached entries cleanly without affecting subsequent exact results.
    ea1.proofReconstructor.clearCaches();
    ASSERT_EQ(F::subproofPremiseCacheSize(ea1.proofReconstructor), std::size_t{ 0 });
    std::string outAfterClear;
    const auto r1Post = F::subproofPremiseElementsCached(
        ea1.proofReconstructor, ea1.body, gl::ExpressionWithValidity("(r1[a])", scope), &outAfterClear);
    ASSERT_TRUE(r1Post == r1 && outAfterClear == tmpl1);
    ASSERT_EQ(F::subproofPremiseCacheSize(ea1.proofReconstructor), std::size_t{ 1 });

    // Exercise the 64-block eviction boundary (`kMaxSubproofPremiseCacheBlocks`).
    ea1.proofReconstructor.clearCaches();
    ASSERT_EQ(ea1.simpleMapStore.clearEpoch(), std::uint64_t{ 0 });
    for (int i = 0; i < 65; ++i) {
        gl::Memory* child = ea1.lbStore.create<gl::Memory>();
        child->parentMemory = &ea1.body;
        const std::string key = "cap_child_" + std::to_string(i);
        child->setExprKey(key);
        ea1.simpleMapStore.linkChild(&ea1.body, key, child);
        const std::string premExpr = "(pc" + std::to_string(i) + "[a])";
        const int64_t tKey = gl::mintOriginKey(child->originInterner, tmpl1, scope);
        const int64_t pKey = gl::mintOriginKey(child->originInterner, premExpr, scope);
        child->exprOriginMap.assignRun(pKey, std::vector<gl::IdOrigin>{
            gl::IdOrigin(gl::OriginTag::premiseElement, { tKey }) });
        std::string outTmpl;
        const auto res = F::subproofPremiseElementsCached(
            ea1.proofReconstructor, *child, gl::ExpressionWithValidity("(r1[a])", scope), &outTmpl);
        ASSERT_EQ(res.size(), std::size_t{ 1 });
        ASSERT_EQ(res[0].original, premExpr);
        ASSERT_EQ(outTmpl, tmpl1);
        if (i < 64) {
            ASSERT_EQ(F::subproofPremiseCacheSize(ea1.proofReconstructor), static_cast<std::size_t>(i + 1));
        } else {
            ASSERT_EQ(F::subproofPremiseCacheSize(ea1.proofReconstructor), std::size_t{ 1 });
        }
    }
    ASSERT_EQ(ea1.simpleMapStore.clearEpoch(), std::uint64_t{ 0 });

    // destroyGrid() bumps SimpleMapStore::clearEpoch() and invalidates recycled Memory* addresses.
    ea1.proofGridBuilder.destroyGrid();
    ASSERT_EQ(ea1.simpleMapStore.clearEpoch(), std::uint64_t{ 1 });

    ea1.proofReconstructor.clearCaches();
    gl::Memory* oldChild = ea1.lbStore.create<gl::Memory>();
    oldChild->parentMemory = &ea1.body;
    oldChild->setExprKey("aba_old");
    ea1.simpleMapStore.linkChild(&ea1.body, "aba_old", oldChild);
    {
        const int64_t tKey = gl::mintOriginKey(oldChild->originInterner, tmpl1, scope);
        const int64_t pKey = gl::mintOriginKey(oldChild->originInterner, "(p_old[a])", scope);
        oldChild->exprOriginMap.assignRun(pKey, std::vector<gl::IdOrigin>{
            gl::IdOrigin(gl::OriginTag::premiseElement, { tKey }) });
        std::string outOld;
        const auto resOld = F::subproofPremiseElementsCached(
            ea1.proofReconstructor, *oldChild, gl::ExpressionWithValidity("(r1[a])", scope), &outOld);
        ASSERT_EQ(resOld.size(), std::size_t{ 1 });
        ASSERT_EQ(resOld[0].original, std::string("(p_old[a])"));
        ASSERT_EQ(outOld, tmpl1);
    }
    ea1.proofGridBuilder.destroyGrid();
    ASSERT_EQ(ea1.simpleMapStore.clearEpoch(), std::uint64_t{ 2 });

    gl::Memory* recycled = ea1.lbStore.create<gl::Memory>();
    ASSERT_EQ(recycled, oldChild);
    recycled->parentMemory = &ea1.body;
    recycled->setExprKey("aba_new");
    ea1.simpleMapStore.linkChild(&ea1.body, "aba_new", recycled);
    {
        const int64_t tKey = gl::mintOriginKey(recycled->originInterner, tmpl1, scope);
        const int64_t pKey = gl::mintOriginKey(recycled->originInterner, "(p_new[a])", scope);
        recycled->exprOriginMap.assignRun(pKey, std::vector<gl::IdOrigin>{
            gl::IdOrigin(gl::OriginTag::premiseElement, { tKey }) });
        std::string outNew;
        const auto resNew = F::subproofPremiseElementsCached(
            ea1.proofReconstructor, *recycled, gl::ExpressionWithValidity("(r1[a])", scope), &outNew);
        ASSERT_EQ(resNew.size(), std::size_t{ 1 });
        ASSERT_EQ(resNew[0].original, std::string("(p_new[a])"));
        ASSERT_EQ(outNew, tmpl1);
    }
    ea1.proofGridBuilder.destroyGrid();
}

TEST(export_components, bucketed_multiphase_settle_and_lift_fast_paths) {
    using F = gl::tests::ProofReconstructorFixture;
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    const auto rec = [&](const std::string& expr, const std::string& val,
                         std::vector<gl::IdOrigin> run) {
        const int64_t k = gl::mintOriginKey(mb.originInterner, expr, val);
        mb.exprOriginMap.assignRun(k, std::move(run));
        return k;
    };

    // Uninterned expression and "main" return immediately from liftToShallowestOriginAncestor.
    ASSERT_TRUE(F::liftToShallowestOriginAncestor(mb, gl::ExpressionWithValidity("(u[x])", "main"))
        == gl::ExpressionWithValidity("(u[x])", "main"));
    ASSERT_TRUE(F::liftToShallowestOriginAncestor(mb, gl::ExpressionWithValidity("(never)", "main_boundary_s"))
        == gl::ExpressionWithValidity("(never)", "main_boundary_s"));

    // Multi-phase settle (phases >= 3): (A) has 2 failing lines then line 2 (index 2)
    // citing (B) (broadcast, rowless), plus a skipped hypothesis line before line 0.
    const int64_t kDead = gl::mintOriginKey(mb.originInterner, "(Dead)", "main");
    const int64_t kB = rec("(B)", "main", {
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    rec("(A)", "main", {
        gl::IdOrigin(gl::OriginTag::hypothesis, {}),
        gl::IdOrigin(gl::OriginTag::implication, { kDead }),
        gl::IdOrigin(gl::OriginTag::implication, { kDead }),
        gl::IdOrigin(gl::OriginTag::implication, { kB }) });
    const int64_t kA = gl::mintOriginKey(mb.originInterner, "(A)", "main");
    rec("(Top)", "main", {
        gl::IdOrigin(gl::OriginTag::equality1, { kA }) });

    gl::ProofReconstructor::clearChapterGoals();
    const gl::ExpressionWithValidity top("(Top)", "main");
    const auto settled = F::settle(ea.proofReconstructor, mb, top, false);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(B)", "main")), 0);
    ASSERT_EQ(F::round(settled, gl::ExpressionWithValidity("(A)", "main")), 1);
    ASSERT_EQ(F::chosenTag(settled, gl::ExpressionWithValidity("(A)", "main")), std::string("implication"));
    ASSERT_EQ(F::round(settled, top), 2);
    ASSERT_EQ(F::chosenTag(settled, top), std::string("equality1"));

    std::vector<std::vector<std::string>> stack;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ea.proofReconstructor.buildStack(mb, top, stack, covered));
    ASSERT_EQ(stack.size(), std::size_t{ 2 });
    ASSERT_EQ(stack[0][0], std::string("(Top)"));
    ASSERT_EQ(stack[1][0], std::string("(A)"));
    ASSERT_EQ(stack[1][2], std::string("implication"));
    ASSERT_EQ(stack[1][3], std::string("(B)"));
}

TEST(export_components, prefix_packed_origin_interner_reconstruction_and_subproof_cache) {
    using F = gl::tests::ProofReconstructorFixture;
    gl::tests::ProverFixture ea("Peano");
    gl::Memory& mb = ea.body;
    for (int i = 0; i < 1200; ++i) {
        mb.originInterner.encode(std::string(300, 'p') + std::to_string(i));
    }
    const std::string sub = "main_boundary_sub_pk";
    const std::string deeper = sub + "_boundary_inner_pk";
    const std::string contraExpr = "(c[a])";
    const std::string contraScope = "main_boundary_contradiction_(c[a])";
    const std::string tmpl = "(>[](p[a])(q[a]))_integration_goal";

    const auto rec = [&](const std::string& expr, const std::string& val,
                         std::vector<gl::IdOrigin> run) {
        const int64_t k = gl::mintOriginKey(mb.originInterner, expr, val);
        mb.exprOriginMap.assignRun(k, std::move(run));
        return k;
    };

    const int64_t kTmpl = gl::mintOriginKey(mb.originInterner, tmpl, sub);
    const int64_t kPrem = rec("(p[a])", sub, {
        gl::IdOrigin(gl::OriginTag::premiseElement, { kTmpl }) });
    const int64_t kClosed = rec("(q[a])", sub, {
        gl::IdOrigin(gl::OriginTag::implication, { kPrem }) });
    const int64_t kValClose = rec("(v[a])", "main", {
        gl::IdOrigin(gl::OriginTag::validityName, { kClosed }) });
    const int64_t kContraA = rec("(a[a])", contraScope, {
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    const int64_t kContraB = rec("!(a[a])", "main", {
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    const int64_t kContra = rec(contraExpr, "main", {
        gl::IdOrigin(gl::OriginTag::contradiction, { kContraA, kContraB }) });
    rec("(shared[a])", "main", {
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    const int64_t kSharedSub = rec("(shared[a])", sub, {
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    const int64_t kSharedDeeper = rec("(shared[a])", deeper, {
        gl::IdOrigin(gl::OriginTag::broadcast, {}) });
    rec("(root[a])", "main", {
        gl::IdOrigin(gl::OriginTag::implication, { kValClose, kContra, kSharedDeeper }) });

    // Force prefix packing on originInterner so any raw decodeView() asserts.
    gl::LbArena packScratch(&gl::staticMemory());
    mb.lbMemory.originStrings.keyStore().packPrefixes(packScratch);
    ASSERT_TRUE(mb.originInterner.prefixPacked());

    // Direct checks on every helper that reads interned origin bytes.
    std::string closedTmpl;
    const auto premises = F::subproofPremiseElementsCached(
        ea.proofReconstructor, mb, gl::ExpressionWithValidity("(q[a])", sub), &closedTmpl);
    ASSERT_EQ(premises.size(), std::size_t{ 1 });
    ASSERT_EQ(premises[0].original, std::string("(p[a])"));
    ASSERT_EQ(closedTmpl, tmpl);

    const int64_t contraDeps[2] = { kContraA, kContraB };
    ASSERT_TRUE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(contraExpr),
        gl::StrSpan("main", 4), contraDeps, 2, 0, mb.originInterner));
    ASSERT_FALSE(F::citesAtOwnScopeTag(gl::OriginTag::contradiction, gl::StrSpan(contraExpr),
        gl::StrSpan("main", 4), contraDeps, 2, 1, mb.originInterner));

    ASSERT_TRUE(F::liftToShallowestOriginAncestor(mb, gl::ExpressionWithValidity("(shared[a])", deeper))
        == gl::ExpressionWithValidity("(shared[a])", "main"));
    const auto alts = F::originScopeAlternatives(mb, gl::ExpressionWithValidity("(shared[a])", deeper));
    ASSERT_EQ(alts.size(), std::size_t{ 3 });
    ASSERT_TRUE(alts[0].validityName == "main" && alts[1].validityName == sub && alts[2].validityName == deeper);
    (void)kSharedSub;

    gl::ProofReconstructor::clearChapterGoals();
    const gl::ExpressionWithValidity root("(root[a])", "main");
    const gl::ExpressionWithValidity valClose("(v[a])", "main");
    const gl::ExpressionWithValidity contra(contraExpr, "main");
    const auto sShallow = F::settle(ea.proofReconstructor, mb, root, false);
    const auto sDeep = F::settle(ea.proofReconstructor, mb, root, true);
    ASSERT_EQ(F::round(sShallow, contra), 1);
    ASSERT_EQ(F::round(sShallow, valClose), 3);
    ASSERT_EQ(F::round(sShallow, root), 4);
    ASSERT_EQ(F::round(sDeep, root), 4);

    std::vector<std::vector<std::string>> stack;
    std::set<gl::ExpressionWithValidity> covered;
    ASSERT_TRUE(ea.proofReconstructor.buildChapterStack(mb, root, stack, covered));
    ASSERT_TRUE(!stack.empty());
    ASSERT_EQ(stack[0][0], std::string("(root[a])"));

    packScratch.releaseAll();
    const unsigned scratchSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : gl::genScratchArenas().slotCount() - 1;
    gl::genScratchArenas().forSlot(scratchSlot).releaseAll();
}
