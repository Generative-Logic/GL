/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// Counterexample-filter value types, mirror pairs and selected output routing.

#include "test_harness.hpp"
#include "prover_fixture.hpp"

#include "../filter.hpp"
#include "../prover.hpp"
#include "../compressor.hpp"
#include "../parameters.hpp"
#include "../compiler/implication_builder.hpp"
#include "../proof/parked_worker_pool.hpp"
#include "../infra/diagnostics_log.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

TEST(filter, contradictionitem_default_is_unsuccessful) {
    gl::ContradictionItem ci;
    ASSERT_TRUE(ci.expr.empty());
    ASSERT_FALSE(ci.successful);
}

TEST(filter, contradictionitem_parameterized_construction) {
    gl::ContradictionItem ci("(=[a,b])", 1);
    ASSERT_EQ(ci.expr, std::string("(=[a,b])"));
    ASSERT_TRUE(ci.successful);
}

TEST(filter, contradictionitem_int_to_bool_zero_is_false) {
    // The parameterized constructor accepts int (legacy contract) and
    // converts non-zero to true, zero to false.
    gl::ContradictionItem ci_zero("expr",  0);
    gl::ContradictionItem ci_one ("expr",  1);
    gl::ContradictionItem ci_neg ("expr", -1);
    ASSERT_FALSE(ci_zero.successful);
    ASSERT_TRUE(ci_one.successful);
    ASSERT_TRUE(ci_neg.successful);  // any non-zero is truthy
}

// =============================================================================
// Round 2 — two more tests per documented function.
// =============================================================================

// ---------- ContradictionItem default ctor ----------
TEST(filter, contradictionitem_default_assignable_to_default) {
    // A default-constructed item compares-equal to another default
    // (no ordering operator declared, so we check fields directly).
    gl::ContradictionItem a;
    gl::ContradictionItem b;
    ASSERT_EQ(a.expr,       b.expr);
    ASSERT_EQ(a.successful, b.successful);
}

TEST(filter, contradictionitem_default_in_vector) {
    // Default-constructable means resize() works on a vector — the
    // type gl::tests::ProverFixture holds in `contradictionTable`.
    std::vector<gl::ContradictionItem> v;
    v.resize(3);
    ASSERT_EQ(v.size(), static_cast<std::size_t>(3));
    for (const auto& ci : v) {
        ASSERT_TRUE(ci.expr.empty());
        ASSERT_FALSE(ci.successful);
    }
}

// ---------- ContradictionItem parameterized ctor ----------
TEST(filter, contradictionitem_param_with_empty_expr) {
    // Empty expression text is legal — the parameterized ctor does not
    // require non-empty content.
    gl::ContradictionItem ci("", 1);
    ASSERT_TRUE(ci.expr.empty());
    ASSERT_TRUE(ci.successful);
}

TEST(filter, contradictionitem_param_long_expression_text) {
    // No length cap on the expression slot.
    const std::string longExpr =
        "(>[1,2,3,4,5,6,7,8,9,10](AnchorPeano[1,2,3,4,5,6])(in3[7,8,9,4]))";
    gl::ContradictionItem ci(longExpr, 0);
    ASSERT_EQ(ci.expr, longExpr);
    ASSERT_FALSE(ci.successful);
}

// ---------- ContradictionItem int-to-bool conversion ----------
TEST(filter, contradictionitem_int_max_is_truthy) {
    gl::ContradictionItem ci("expr", std::numeric_limits<int>::max());
    ASSERT_TRUE(ci.successful);
}

TEST(filter, contradictionitem_int_min_is_truthy) {
    gl::ContradictionItem ci("expr", std::numeric_limits<int>::min());
    ASSERT_TRUE(ci.successful);   // INT_MIN != 0
}

// =============================================================================
// Mirror refutation (D-229) — the free
// functions loadMirrorPairs / applyMirrorRefutations, plus the config
// default. The flip's call-site gating on parameters.mirror_refutation
// lives in filterConjecturesWithCE, which needs a full gl::tests::ProverFixture;
// it is pinned here indirectly by the default-value test and the Doxygen
// contract.
// =============================================================================

namespace {

    std::vector<gl::ContradictionItem> makeTable(
        const std::vector<std::string>& conjectures,
        const std::vector<int>& refuted) {
        std::vector<gl::ContradictionItem> table;
        for (std::size_t i = 0; i < conjectures.size(); ++i) {
            table.emplace_back(conjectures[i], 0);
        }
        for (int idx : refuted) table[idx].successful = true;
        return table;
    }

    gl::MirrorPartnerMap makePartners(const std::string& a, const std::string& b) {
        gl::MirrorPartnerMap partners;
        partners[a].push_back(b);
        partners[b].push_back(a);
        return partners;
    }

} // namespace

TEST(filter, parameters_default_mirror_refutation_true) {
    gl::ProverParameters p;
    ASSERT_TRUE(p.mirror_refutation);
}

TEST(filter, apply_mirror_refutations_flips_partner_of_refuted_source) {
    const std::vector<std::string> conjectures = {"srcA", "mirA", "other"};
    auto table = makeTable(conjectures, {0});
    const auto partners = makePartners("srcA", "mirA");
    const int flipped = gl::applyMirrorRefutations(table, conjectures, partners);
    ASSERT_EQ(flipped, 1);
    ASSERT_TRUE(table[0].successful);
    ASSERT_TRUE(table[1].successful);
    ASSERT_FALSE(table[2].successful);
}

TEST(filter, apply_mirror_refutations_symmetric_mirror_to_source) {
    // Refuting the MIRROR member dooms the source: the map carries both
    // directions.
    const std::vector<std::string> conjectures = {"srcA", "mirA"};
    auto table = makeTable(conjectures, {1});
    const auto partners = makePartners("srcA", "mirA");
    const int flipped = gl::applyMirrorRefutations(table, conjectures, partners);
    ASSERT_EQ(flipped, 1);
    ASSERT_TRUE(table[0].successful);
    ASSERT_TRUE(table[1].successful);
}

TEST(filter, apply_mirror_refutations_no_flip_when_pair_absent) {
    const std::vector<std::string> conjectures = {"srcA", "mirA"};
    auto table = makeTable(conjectures, {0});
    const gl::MirrorPartnerMap empty;
    const int flipped = gl::applyMirrorRefutations(table, conjectures, empty);
    ASSERT_EQ(flipped, 0);
    ASSERT_TRUE(table[0].successful);
    ASSERT_FALSE(table[1].successful);
}

TEST(filter, apply_mirror_refutations_partner_missing_from_batch_is_noop) {
    // The partner was refuted in an earlier fact-file pass and is no longer
    // in this pass's conjecture list — a defined no-op, not a failure.
    const std::vector<std::string> conjectures = {"srcA", "other"};
    auto table = makeTable(conjectures, {0});
    const auto partners = makePartners("srcA", "mirA");
    const int flipped = gl::applyMirrorRefutations(table, conjectures, partners);
    ASSERT_EQ(flipped, 0);
    ASSERT_TRUE(table[0].successful);
    ASSERT_FALSE(table[1].successful);
}

TEST(filter, apply_mirror_refutations_no_cascade_from_flipped_rows) {
    // Chain srcA↔mirA and mirA↔srcB: refuting srcA flips mirA, but the
    // flipped mirA must NOT seed a second-generation flip of srcB — only
    // CE-confirmed refutations seed.
    const std::vector<std::string> conjectures = {"srcA", "mirA", "srcB"};
    auto table = makeTable(conjectures, {0});
    gl::MirrorPartnerMap partners;
    partners["srcA"].push_back("mirA");
    partners["mirA"].push_back("srcA");
    partners["mirA"].push_back("srcB");
    partners["srcB"].push_back("mirA");
    const int flipped = gl::applyMirrorRefutations(table, conjectures, partners);
    ASSERT_EQ(flipped, 1);
    ASSERT_TRUE(table[1].successful);
    ASSERT_FALSE(table[2].successful);
}

TEST(filter, apply_mirror_refutations_already_refuted_partner_not_recounted) {
    // Both members CE-refuted independently: the pass flips nothing and
    // reports zero.
    const std::vector<std::string> conjectures = {"srcA", "mirA"};
    auto table = makeTable(conjectures, {0, 1});
    const auto partners = makePartners("srcA", "mirA");
    const int flipped = gl::applyMirrorRefutations(table, conjectures, partners);
    ASSERT_EQ(flipped, 0);
}

TEST(filter, load_mirror_pairs_parses_both_directions) {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / "gl_test_mirror_pairs_bidir.txt";
    {
        std::ofstream out(path);
        out << "srcA\tmirA\n";
        out << "srcB\tmirB\n";
    }
    const auto partners = gl::loadMirrorPairs(path);
    std::remove(path.string().c_str());
    ASSERT_EQ(partners.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(partners.at("srcA").size(), static_cast<std::size_t>(1));
    ASSERT_EQ(partners.at("srcA")[0], std::string("mirA"));
    ASSERT_EQ(partners.at("mirA")[0], std::string("srcA"));
    ASSERT_EQ(partners.at("mirB")[0], std::string("srcB"));
}

TEST(filter, load_mirror_pairs_strips_cr_and_skips_empty_lines) {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / "gl_test_mirror_pairs_crlf.txt";
    {
        std::ofstream out(path, std::ios::binary);
        out << "srcA\tmirA\r\n";
        out << "\r\n";
        out << "\n";
    }
    const auto partners = gl::loadMirrorPairs(path);
    std::remove(path.string().c_str());
    ASSERT_EQ(partners.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(partners.at("srcA")[0], std::string("mirA"));
}

TEST(filter, load_mirror_pairs_empty_file_yields_empty_map) {
    // The incubator-mode contract: the file exists but carries no rows.
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / "gl_test_mirror_pairs_empty.txt";
    { std::ofstream out(path); }
    const auto partners = gl::loadMirrorPairs(path);
    std::remove(path.string().c_str());
    ASSERT_TRUE(partners.empty());
}

TEST(filter, load_mirror_pairs_duplicate_rows_deduplicated) {
    namespace fs = std::filesystem;
    const fs::path path =
        fs::temp_directory_path() / "gl_test_mirror_pairs_dup.txt";
    {
        std::ofstream out(path);
        out << "srcA\tmirA\n";
        out << "srcA\tmirA\n";
    }
    const auto partners = gl::loadMirrorPairs(path);
    std::remove(path.string().c_str());
    ASSERT_EQ(partners.at("srcA").size(), static_cast<std::size_t>(1));
    ASSERT_EQ(partners.at("mirA").size(), static_cast<std::size_t>(1));
}

TEST(filter, filtered_conjectures_follow_selected_output_directory) {
    namespace fs = std::filesystem;
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    const auto readBytes = [](const fs::path& path) {
        std::ifstream input(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(input),
                           std::istreambuf_iterator<char>());
    };
    // Two test-owned directories: the save lands in the one selected at the
    // time of the call and nowhere else. The live files/theorems output is
    // never read or written by a unit test.
    const fs::path firstDir = fs::temp_directory_path()
        / "gl_test_filtered_conjectures_output";
    const fs::path secondDir = fs::temp_directory_path()
        / "gl_test_filtered_conjectures_output_second";
    analyzer.filteredConjecturesDirectory = firstDir;
    analyzer.counterexampleFilter.saveFilteredConjectures({"(first)", "(second)"});
    std::ifstream output(firstDir / "filtered_conjectures.txt");
    std::string first, second, extra;
    ASSERT_TRUE(static_cast<bool>(std::getline(output, first)));
    ASSERT_TRUE(static_cast<bool>(std::getline(output, second)));
    ASSERT_EQ(first, std::string("(first)"));
    ASSERT_EQ(second, std::string("(second)"));
    ASSERT_FALSE(static_cast<bool>(std::getline(output, extra)));
    output.close();
    const std::string firstBefore = readBytes(firstDir / "filtered_conjectures.txt");
    analyzer.filteredConjecturesDirectory = secondDir;
    analyzer.counterexampleFilter.saveFilteredConjectures({});
    ASSERT_EQ(fs::file_size(secondDir / "filtered_conjectures.txt"),
              static_cast<uintmax_t>(0));
    ASSERT_EQ(readBytes(firstDir / "filtered_conjectures.txt"), firstBefore);
}

TEST(filter, mirror_pairs_load_from_the_selected_filter_folder) {
    // The shortcut points the filter's folder at its own tree, where its
    // capture and its batch preparation put each batch's mirror_pairs.txt; a
    // full run keeps the default files/theorems. The load reads the selected
    // folder and nothing else: a test-owned folder with two pairs gives four
    // partner keys, whatever a run left in files/theorems.
    namespace fs = std::filesystem;
    gl::tests::ProverFixture analyzer(std::string("Peano"));
    const fs::path folder = fs::temp_directory_path() / "gl_test_mirror_pairs_batch_folder";
    fs::create_directories(folder);
    {
        std::ofstream out(folder / "mirror_pairs.txt", std::ios::binary);
        out << "srcA\tmirA\n";
        out << "srcB\tmirB\n";
    }
    analyzer.filteredConjecturesDirectory = folder;
    analyzer.loadMirrorPartners();
    fs::remove(folder / "mirror_pairs.txt");
    ASSERT_EQ(analyzer.mirrorPartnerMap.size(), static_cast<std::size_t>(4));
    ASSERT_EQ(analyzer.mirrorPartnerMap.at("srcA")[0], std::string("mirA"));
    ASSERT_EQ(analyzer.mirrorPartnerMap.at("mirB")[0], std::string("srcB"));
}

// ---------------------------------------------------------------------------
// Counterexample-filter census lines ([CE-CLONE] / [CE-PASS]).
// ---------------------------------------------------------------------------

// The pass line holds the counts and walls in a fixed order.
TEST(filter, ce_pass_line_has_its_fields_in_a_fixed_order) {
    gl::CePassCensus pass;
    pass.batch = "Peano";
    pass.pass = 1;
    pass.conjectures = 1002;
    pass.facts = 2314;
    pass.refutedByFilter = 720;
    pass.mirrorFlipped = 66;
    pass.survivors = 216;
    pass.loadSeconds = 0.01;
    pass.mainSeconds = 3.0;
    pass.releaseSeconds = 0.002;
    pass.mirrorSeconds = 0.003;
    pass.collectSeconds = 0.0001;
    pass.totalSeconds = 3.1;
    ASSERT_EQ(gl::formatCePassLine(pass),
        std::string("[CE-PASS] batch=Peano pass=1 conjectures=1002 facts=2314"
                    " refuted_by_filter=720 mirror_flipped=66 deferred=0 skipped=0 survivors=216"
                    " load_seconds=0.010000 main_seconds=3.000000 release_seconds=0.002000"
                    " mirror_seconds=0.003000 collect_seconds=0.000100 total_seconds=3.100000"
                    " joined=0 join_seconds=0.000000 unread=0 inline_rounds=0"
                    " pool_rounds=0"));
}

// Mirror rounds: only one-to-one pairs defer their higher member.
TEST(filter, mirror_rounds_defer_the_higher_member_of_one_to_one_pairs) {
    const std::vector<std::string> conjectures = { "(a)", "(b)", "(c)", "(d)", "(e)", "(f)" };
    gl::MirrorPartnerMap partners;
    partners["(a)"] = { "(d)" };            // a <-> d: one to one
    partners["(d)"] = { "(a)" };
    partners["(b)"] = { "(e)", "(f)" };     // b has two partners present
    partners["(e)"] = { "(b)" };
    partners["(f)"] = { "(b)" };
    partners["(c)"] = { "(z)" };            // partner absent from the pass
    const gl::MirrorRoundPlan plan = gl::planMirrorRounds(conjectures, partners);
    ASSERT_EQ(plan.first, (std::vector<std::size_t>{ 0, 1, 2, 4, 5 }));
    ASSERT_EQ(plan.deferred.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(plan.deferred[0].first, static_cast<std::size_t>(3));
    ASSERT_EQ(plan.deferred[0].second, static_cast<std::size_t>(0));
}

TEST(filter, mirror_rounds_keep_self_partners_and_empty_maps_in_the_first_round) {
    const std::vector<std::string> conjectures = { "(s)", "(t)" };
    gl::MirrorPartnerMap partners;
    partners["(s)"] = { "(s)" };            // a symmetric conjecture is its own mirror
    gl::MirrorRoundPlan plan = gl::planMirrorRounds(conjectures, partners);
    ASSERT_EQ(plan.first, (std::vector<std::size_t>{ 0, 1 }));
    ASSERT_TRUE(plan.deferred.empty());
    plan = gl::planMirrorRounds(conjectures, gl::MirrorPartnerMap{});
    ASSERT_EQ(plan.first, (std::vector<std::size_t>{ 0, 1 }));
    ASSERT_TRUE(plan.deferred.empty());
}

TEST(filter, ce_clone_line_reports_the_firings) {
    gl::CeCloneCensus clone;
    clone.index = 3;
    clone.firings = 300;
    ASSERT_EQ(gl::formatCeCloneLine("FTA1", 1, clone),
              std::string("[CE-CLONE] batch=FTA1 pass=1 index=3 refuted=0 firings=300"));
}

namespace {
// A small batch: the anchor (a set, a number, an operation), an operator, two
// relations, an equality and a typing, with the definition sets of the run
// configurator ("(1)" numbers, "P(1)" sets of numbers).
ce::CoreExpressionMap neverFiredConfigurations() {
    ce::CoreExpressionMap configs;
    ce::CoreExpressionConfig anchor(3, std::string(), "(AnchorT[1,2,3])");
    anchor.definitionSets = {{"1", {"P(1)", false}}, {"2", {"(1)", false}}, {"3", {"P(x(1)(x(1)(1)))", false}}};
    configs["AnchorT"] = anchor;
    ce::CoreExpressionConfig in3(4, std::string(), "(in3[1,2,3,4])");
    in3.definitionSets = {{"1", {"(1)", true}}, {"2", {"(1)", true}}, {"3", {"(1)", true}},
                          {"4", {"P(x(1)(x(1)(1)))", false}}};
    configs["in3"] = in3;
    ce::CoreExpressionConfig preorder(4, std::string(), "(preorder[1,2,3,4])");
    preorder.definitionSets = {{"1", {"P(1)", false}}, {"2", {"P(x(1)(x(1)(1)))", false}},
                               {"3", {"(1)", true}}, {"4", {"(1)", true}}};
    configs["preorder"] = preorder;
    ce::CoreExpressionConfig equality(2, std::string(), "(=[1,2])");
    equality.definitionSets = {{"1", {"(1)", true}}, {"2", {"(1)", true}}};
    configs["="] = equality;
    ce::CoreExpressionConfig membership(2, std::string(), "(in[1,2])");
    membership.definitionSets = {{"1", {"(1)", true}}, {"2", {"P(1)", true}}};
    configs["in"] = membership;
    return configs;
}

gl::ProverParameters numbersOnly() {
    gl::ProverParameters parameters;
    parameters.addNeverFiredDefinitionSet("(1)");
    return parameters;
}
}

TEST(filter, never_fired_parameters_list_their_definition_sets) {
    gl::ProverParameters parameters;
    ASSERT_EQ(parameters.neverFiredDefinitionSetCount, 0);
    ASSERT_FALSE(parameters.judgesNeverFired("(1)"));
    parameters.addNeverFiredDefinitionSet("(1)");
    parameters.addNeverFiredDefinitionSet("P(1)");
    ASSERT_EQ(parameters.neverFiredDefinitionSetCount, 2);
    ASSERT_TRUE(parameters.judgesNeverFired("(1)"));
    ASSERT_TRUE(parameters.judgesNeverFired("P(1)"));
    ASSERT_FALSE(parameters.judgesNeverFired("P(x(1)(1))"));
    ASSERT_FALSE(parameters.judgesNeverFired("(1"));
}

TEST(filter, never_fired_judges_a_conjecture_over_numbers) {
    const ce::CoreExpressionMap configs = neverFiredConfigurations();
    const gl::ProverParameters parameters = numbersOnly();
    // a + b = c => a <= c: three numbers besides the anchor's arguments.
    ASSERT_TRUE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4,5,6](in3[4,5,6,3])(preorder[1,3,4,6])))", parameters, configs));
    // A negated premise and a negated conclusion stay atoms.
    ASSERT_TRUE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4,5]!(preorder[1,3,2,4])(>[]!(=[4,5])(preorder[1,3,5,4]))))", parameters, configs));
    // A variable only equalities mention takes the equality's definition set.
    ASSERT_TRUE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4](=[4,2])(=[2,4])))", parameters, configs));
}

TEST(filter, never_fired_leaves_other_conjectures_unjudged) {
    const ce::CoreExpressionMap configs = neverFiredConfigurations();
    const gl::ProverParameters parameters = numbersOnly();
    // A set variable: the facts hold numbers only.
    ASSERT_FALSE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4,7](in[4,7])(=[4,2])))", parameters, configs));
    // A conclusion that is not an atom.
    ASSERT_FALSE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4](in3[4,4,4,3])!(>[5](in3[4,5,5,3])(=[4,5]))))", parameters, configs));
    // The anchor as conclusion.
    ASSERT_FALSE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4](in3[4,4,4,3])(AnchorT[1,4,3])))", parameters, configs));
    // No definition set listed: nothing is judged.
    ASSERT_FALSE(gl::neverFiredJudgeable(
        "(>[1,2,3](AnchorT[1,2,3])(>[4,5,6](in3[4,5,6,3])(preorder[1,3,4,6])))", gl::ProverParameters{}, configs));
}

TEST(filter, drop_never_fired_survivors_keeps_the_order) {
    const ce::CoreExpressionMap configs = neverFiredConfigurations();
    const gl::ProverParameters parameters = numbersOnly();
    const std::string vacuous = "(>[1,2,3](AnchorT[1,2,3])(>[4,5]!(preorder[1,3,2,4])(=[4,5])))";
    const std::string fired = "(>[1,2,3](AnchorT[1,2,3])(>[4,5,6](in3[4,5,6,3])(preorder[1,3,4,6])))";
    const std::string overSets = "(>[1,2,3](AnchorT[1,2,3])(>[4,7](in[4,7])(=[4,2])))";
    const std::unordered_map<std::string, int64_t> firings = {{vacuous, 0}, {fired, 3}, {overSets, 0}};
    std::vector<std::string> dropped;
    const std::vector<std::string> kept = gl::dropNeverFiredSurvivors(
        {vacuous, fired, overSets}, firings, {}, parameters, configs, dropped);
    ASSERT_EQ(kept, (std::vector<std::string>{fired, overSets}));
    ASSERT_EQ(dropped, (std::vector<std::string>{vacuous}));
}

// A conjecture the fact join held out (one the join does not read) fired
// nothing because it was never judged: the never-fired filter keeps it,
// judgeable as it is, and drops the other never-fired survivor.
TEST(filter, drop_never_fired_survivors_keeps_held_out_conjectures) {
    const ce::CoreExpressionMap configs = neverFiredConfigurations();
    const gl::ProverParameters parameters = numbersOnly();
    const std::string vacuous = "(>[1,2,3](AnchorT[1,2,3])(>[4,5]!(preorder[1,3,2,4])(=[4,5])))";
    const std::string heldOut = "(>[1,2,3](AnchorT[1,2,3])(>[4,5,6](in3[4,5,6,3])(preorder[1,3,4,6])))";
    ASSERT_TRUE(gl::neverFiredJudgeable(heldOut, parameters, configs));
    const std::unordered_set<std::string> held = {heldOut};
    std::unordered_map<std::string, int64_t> firings = {{vacuous, 0}, {heldOut, 0}};
    std::vector<std::string> dropped;
    const std::vector<std::string> kept = gl::dropNeverFiredSurvivors(
        {vacuous, heldOut}, firings, held, parameters, configs, dropped);
    ASSERT_EQ(kept, (std::vector<std::string>{heldOut}));
    ASSERT_EQ(dropped, (std::vector<std::string>{vacuous}));
}

namespace {

// A Peano fact table over the numbers 0 to 3 with one name per number: the
// anchor's fact and the membership, equality, successor and addition rows,
// true and negated.
std::vector<std::string> oneNameFactTable() {
    std::vector<std::string> rows;
    rows.push_back("(AnchorPeano[N,i0,s,+,*,i1])");
    const auto number = [](int value) { return "i" + std::to_string(value); };
    for (int a = 0; a < 4; ++a) {
        rows.push_back("(in[" + number(a) + ",N])");
        for (int b = 0; b < 4; ++b) {
            rows.push_back(std::string(a == b ? "" : "!") + "(=[" + number(a) + "," + number(b) + "])");
            rows.push_back(std::string(b == a + 1 ? "" : "!")
                + "(in2[" + number(a) + "," + number(b) + ",s])");
            for (int c = 0; c < 4; ++c)
                rows.push_back(std::string(a + b == c ? "" : "!")
                    + "(in3[" + number(a) + "," + number(b) + "," + number(c) + ",+])");
        }
    }
    return rows;
}

// A conjecture under the Peano anchor.
std::string underPeano(const std::string& body) {
    return "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])" + body + ")";
}

} // namespace

// A whole filter pass over a fact table that names every number once. The rule
// copies alone give two variables, or a variable and a number the conjecture
// names, one value, and a variable takes an anchor number the conjecture does
// not name.
// A whole pass over a table that names every number once: the fact join
// refutes exactly the false conjectures, says which true ones fired, and
// keeps a conjecture it does not read without judging it.
TEST(filter, ce_pass_over_a_one_name_table_decides_by_the_fact_join) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.logicalCores = 1;
    const std::vector<std::string> conjectures = {
        // 0: x + y = z => y + x = z. True.
        underPeano("(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4]))"),
        // 1: x + y = z => x != z. False only where x and z share a value (y = 0).
        underPeano("(>[7,8,9](in3[7,8,9,4])!(=[7,9]))"),
        // 2: x + y = x => x = y. False at x = 1, y = 0; the rule does not name 0.
        underPeano("(>[7,8](in3[7,8,7,4])(=[7,8]))"),
        // 3: x + 0 = y => x != 0. False only at x = y = 0.
        underPeano("(>[7,8](in3[7,2,8,4])!(=[7,2]))"),
        // 4: x + 0 = y => x = y. True; false if the named 0 matched any number.
        underPeano("(>[7,8](in3[7,2,8,4])(=[7,8]))"),
        // 5: s(x) = x => x = 0. No fact row matches its premise.
        underPeano("(>[7](in2[7,7,3])(=[7,2]))"),
        // 6: 0 + 0 = 0. True, no premise after the anchor.
        underPeano("(in3[2,2,2,4])"),
        // 7: 0 + 1 = 0. False, no premise after the anchor.
        underPeano("(in3[2,6,2,4])"),
        // 8: x + 1 = y => x = 0. False at x = 1.
        underPeano("(>[7,8](in3[7,6,8,4])(=[7,2]))"),
        // 9: x + 1 = y => s(x) = y. True; false if the named 1 matched the 1
        //    of 1 + 2 = 3 at another slot.
        underPeano("(>[7,8](in3[7,6,8,4])(in2[7,8,3]))"),
        // 10: x + y = z, u + v = z => x = u. Five variables; false where they
        //     take two values (0, 1).
        underPeano("(>[7,8,9](in3[7,8,9,4])(>[10,11](in3[10,11,9,4])(=[7,10])))"),
        // 11: s(x) = y, s(y) = z, x + u = w => w = x. Five variables; x, y, z
        //     differ. False at x = 0, u = 1.
        underPeano("(>[7,8](in2[7,8,3])(>[9](in2[8,9,3])(>[10,11](in3[7,10,11,4])(=[11,7]))))"),
        // 12: x + y = z, u + v = w => y + x = z. Six variables, true.
        underPeano("(>[7,8,9](in3[7,8,9,4])(>[10,11,12](in3[10,11,12,4])(in3[8,7,9,4])))"),
        // 13: a premise with an expression nested in it. The join does not
        //     read it: it is kept and not judged.
        underPeano("(>[7]!(>[8](in3[7,8,7,4])(=[7,8]))(=[7,7]))"),
    };
    const std::vector<std::string> survivors =
        analyzer.filterConjecturesWithCE(conjectures, oneNameFactTable());
    const std::vector<std::string> expected = {
        conjectures[0], conjectures[4], conjectures[5], conjectures[6], conjectures[9],
        conjectures[12], conjectures[13] };
    ASSERT_EQ(survivors, expected);
    ASSERT_EQ(analyzer.contradictionTable.size(), conjectures.size());
    ASSERT_TRUE(analyzer.contradictionTable[0].firings > 0);
    ASSERT_TRUE(analyzer.contradictionTable[4].firings > 0);
    ASSERT_EQ(analyzer.contradictionTable[5].firings, static_cast<int64_t>(0));
    ASSERT_TRUE(analyzer.contradictionTable[6].firings > 0);
    // The join counts the assignments it visits, and it stops a conjecture
    // no assignment can refute at its first firing.
    ASSERT_TRUE(analyzer.contradictionTable[9].firings > 0);
    ASSERT_TRUE(analyzer.contradictionTable[12].firings > 0);
    // The unread conjecture fired nothing and is held out of the never-fired
    // judgment.
    ASSERT_EQ(analyzer.contradictionTable[13].firings, static_cast<int64_t>(0));
    ASSERT_TRUE(analyzer.ceHeldOutConjectures.count(conjectures[13]) == 1);
    ASSERT_TRUE(analyzer.ceHeldOutConjectures.count(conjectures[5]) == 0);
}

// The fact join: a conjecture is refuted exactly when some assignment makes
// every premise a row and the conclusion's negation a row. Two variables may
// take one value; a fixed name matches at its own slot only.
TEST(filter, ce_fact_join_decides_by_joining_premises_over_the_rows) {
    // The anchor AnchorX[N, i0, s, +] names its third slot s: the rows carry it
    // where a conjecture writes slot 3.
    const std::vector<std::string> facts = {
        "(in3[i1,i2,i3,s])",
        "(in3[i1,i1,i2,s])",
        "(in3[i0,i0,i0,s])",
        "(in3[i0,i0,i0,s])",          // a repeated row counts once
        "(preorder[N,s,i1,i3])",
        "!(preorder[N,s,i1,i2])",
        "(preorder[N,s,i0,i0])",
    };
    gl::CeFactJoin join;
    ASSERT_FALSE(join.active);
    join.build(facts);
    ASSERT_TRUE(join.active);
    ASSERT_EQ(join.table.rowCount, 6);
    const auto id = [&join](const char* name) {
        return join.names.lookup(gl::StrSpan(name, static_cast<int32_t>(std::strlen(name))));
    };
    // A name's id is the order of its first appearance, the predicate before
    // its arguments.
    ASSERT_EQ(id("in3"), 1);
    ASSERT_EQ(id("i1"), 2);
    ASSERT_EQ(id("i2"), 3);
    ASSERT_EQ(id("i3"), 4);
    ASSERT_EQ(id("s"), 5);
    ASSERT_EQ(id("i0"), 6);
    ASSERT_EQ(id("preorder"), 7);
    ASSERT_EQ(id("N"), 8);
    ASSERT_EQ(join.names.count(), 8);
    // The rows of a predicate, sign and arity, narrowed by leading arguments.
    gl::JoinRow probe;
    probe.nameId = id("in3");
    probe.negation = 0;
    probe.arity = 4;
    const std::pair<int32_t, int32_t> sums = join.table.rowsLike(probe, 0);
    ASSERT_EQ(sums.second - sums.first, 3);
    probe.arg[0] = id("i1");
    const std::pair<int32_t, int32_t> sumsOfOne = join.table.rowsLike(probe, 1);
    ASSERT_EQ(sumsOfOne.second - sumsOfOne.first, 2);
    probe.arg[1] = id("i1");
    const std::pair<int32_t, int32_t> onePlusOne = join.table.rowsLike(probe, 2);
    ASSERT_EQ(onePlusOne.second - onePlusOne.first, 1);
    probe.negation = 1;
    ASSERT_EQ(join.table.rowsLike(probe, 0).first, join.table.rowsLike(probe, 0).second);
    // The negated row keeps its sign.
    gl::JoinRow negated;
    negated.nameId = id("preorder");
    negated.negation = 1;
    negated.arity = 4;
    negated.arg[0] = id("N");
    negated.arg[1] = id("s");
    negated.arg[2] = id("i1");
    negated.arg[3] = id("i2");
    ASSERT_TRUE(join.table.holds(negated));
    negated.negation = 0;
    ASSERT_FALSE(join.table.holds(negated));

    const auto read = [&join](const char* body, gl::CeJoinRule& into) {
        const std::string conjecture = std::string("(>[1,2,3,4](AnchorX[1,2,3,4])") + body + ")";
        return gl::ceReadJoinRule(gl::StrSpan(conjecture), join.names, into);
    };
    // The verdict of a conjecture the join reads; -1 firings for one it cannot.
    const auto judge = [&](const char* body) {
        gl::CeJoinRule into;
        gl::CeJoinVerdict verdict;
        if (read(body, into)) verdict = join.judge(into);
        else verdict.firings = -1;
        return verdict;
    };
    // x + y = z => x <= z. 1 + 1 = 2 has x = y, and !(1 <= 2) is a row.
    gl::CeJoinRule rule;
    ASSERT_TRUE(read("(>[5,6,7](in3[5,6,7,3])(preorder[1,3,5,7]))", rule));
    ASSERT_EQ(rule.premiseCount, 1);
    ASSERT_EQ(rule.variableCount, 3);
    ASSERT_EQ(rule.premises[0].variable[0], 0);
    ASSERT_EQ(rule.premises[0].variable[2], 2);
    ASSERT_EQ(rule.premises[0].variable[3], -1);
    ASSERT_EQ(rule.premises[0].fixedId[3], id("s"));
    ASSERT_EQ(rule.head.fixedId[0], id("N"));
    ASSERT_EQ(rule.head.variable[3], 2);
    ASSERT_TRUE(join.judge(rule).refuted);
    // x + x = x => x <= x: only 0 + 0 = 0, and 0 <= 0 holds.
    const gl::CeJoinVerdict reflexive = judge("(>[5](in3[5,5,5,3])(preorder[1,3,5,5]))");
    ASSERT_FALSE(reflexive.refuted);
    ASSERT_EQ(reflexive.firings, static_cast<int64_t>(1));
    // x + y = z, x + y = w => z <= w: both premises take the same row.
    const gl::CeJoinVerdict twice = judge("(>[5,6,7](in3[5,6,7,3])(>[8](in3[5,6,8,3])(preorder[1,3,7,8])))");
    ASSERT_FALSE(twice.refuted);
    ASSERT_EQ(twice.firings, static_cast<int64_t>(3));
    // The fixed name of slot 2 (i0) at the operation's place matches no row.
    ASSERT_EQ(judge("(>[5,6,7](in3[5,6,7,2])(preorder[1,3,5,7]))").firings, static_cast<int64_t>(0));
    // No premise after the anchor: one firing and a ground conclusion.
    const gl::CeJoinVerdict ground = judge("(preorder[1,3,2,2])");
    ASSERT_FALSE(ground.refuted);
    ASSERT_EQ(ground.firings, static_cast<int64_t>(1));
    ASSERT_TRUE(judge("!(preorder[1,3,2,2])").refuted);
    // A conclusion with a name the fact block does not hold refutes nothing.
    ASSERT_FALSE(judge("(>[5,6,7](in3[5,6,7,3])(preorder[1,3,5,4]))").refuted);
    // Three premises: z <= w, x + y = z, u + v = w => x <= w. The premise
    // with the fewest candidate rows is taken first at every step. Of
    // 0 <= 0 and 1 <= 3 only the first has sums of its values: one firing.
    const gl::CeJoinVerdict reordered =
        judge("(>[7,8](preorder[1,3,7,8])(>[5,6](in3[5,6,7,3])(>[9,10](in3[9,10,8,3])(preorder[1,3,5,8]))))");
    ASSERT_FALSE(reordered.refuted);
    ASSERT_EQ(reordered.firings, static_cast<int64_t>(1));
    // No row negates a sum, so nothing can refute x + y = z => y + x = z: the
    // join stops at its first firing, though three assignments fit.
    gl::CeJoinRule commuted;
    ASSERT_TRUE(read("(>[5,6,7](in3[5,6,7,3])(in3[6,5,7,3]))", commuted));
    // The pre-check reads the variables unbound, as the join starts.
    const std::vector<gl::NameId> none(static_cast<std::size_t>(gl::CeJoinRule::kMaxVariables), 0);
    ASSERT_FALSE(join.refutable(commuted, none.data()));
    ASSERT_TRUE(join.refutable(rule, none.data()));
    const gl::CeJoinVerdict commutedVerdict = join.judge(commuted);
    ASSERT_FALSE(commutedVerdict.refuted);
    ASSERT_EQ(commutedVerdict.firings, static_cast<int64_t>(1));
    // A conclusion with a variable no premise binds cannot be refuted either.
    gl::CeJoinRule unbound;
    ASSERT_TRUE(read("(>[5,6,7,8](in3[5,6,7,3])(preorder[1,3,5,8]))", unbound));
    ASSERT_FALSE(join.refutable(unbound, none.data()));
    // What the join does not read goes to a block: an expression nested in a
    // premise or in the conclusion, an argument that is neither a variable
    // nor an anchor slot, and a text that is no conjecture.
    gl::CeJoinRule unread;
    ASSERT_FALSE(read("(>[5]!(>[6](in3[5,6,5,3])(preorder[1,3,5,6]))(preorder[1,3,5,5]))", unread));
    ASSERT_FALSE(read("(>[5](in3[5,5,5,3])!(>[6](in3[5,6,5,3])(preorder[1,3,5,6])))", unread));
    ASSERT_FALSE(read("(>[5](in3[5,5,9,3])(preorder[1,3,5,5]))", unread));
    ASSERT_FALSE(gl::ceReadJoinRule(gl::StrSpan(std::string("(in3[1,2,3,4])")), join.names, unread));
    ASSERT_EQ(gl::ceBalancedExpressionLength(gl::StrSpan(std::string("!(a[1])(b[2])")), 0), 7);
    ASSERT_EQ(gl::ceBalancedExpressionLength(gl::StrSpan(std::string("!(a[1])(b[2])")), 7), 6);
    ASSERT_EQ(gl::ceBalancedExpressionLength(gl::StrSpan(std::string("a[1]")), 0), 0);
    ASSERT_EQ(gl::ceBalancedExpressionLength(gl::StrSpan(std::string("(a[1]")), 0), 0);
    join.reset();
    ASSERT_FALSE(join.active);
    ASSERT_EQ(join.table.rowCount, 0);
    ASSERT_TRUE(join.table.rows == nullptr);
    ASSERT_EQ(join.names.count(), 0);
    // The next pass reads its own table: its names count from 1 again.
    join.build({ "!(preorder[N,s,i0,i1])", "(in3[i0,i0,i0,s])" });
    ASSERT_EQ(join.table.rowCount, 2);
    ASSERT_EQ(id("preorder"), 1);
    ASSERT_EQ(id("N"), 2);
    ASSERT_EQ(id("in3"), 6);
    ASSERT_EQ(id("i3"), 0);
    join.reset();
    // A pass without facts holds no row.
    join.build({});
    ASSERT_TRUE(join.active);
    ASSERT_EQ(join.table.rowCount, 0);
    join.reset();
}

// The visitor of the fact join's descent: every complete binding is one
// firing; a firing whose conclusion, with the opposite sign, is a row refutes
// the conjecture and ends the walk; any other firing lets the walk go on
// unless the first firing ends it. A conclusion argument without a value
// refutes nothing.
TEST(filter, ce_join_visitor_counts_firings_and_stops_at_a_refutation) {
    gl::CeFactJoin join;
    join.build({ "(preorder[N,s,i0,i1])", "!(preorder[N,s,i1,i0])" });
    const auto id = [&join](const char* name) {
        return join.names.lookup(gl::StrSpan(name, static_cast<int32_t>(std::strlen(name))));
    };
    // The conclusion preorder[N, s, x, y] over the variables x (0) and y (1).
    gl::JoinAtom head;
    head.nameId = id("preorder");
    head.negation = 0;
    head.arity = 4;
    head.variable[0] = -1;
    head.fixedId[0] = id("N");
    head.variable[1] = -1;
    head.fixedId[1] = id("s");
    head.variable[2] = 0;
    head.variable[3] = 1;
    const int32_t rowOf[1] = { 0 };
    gl::CeJoinVisitor walk{ join.table, head, false, gl::CeJoinVerdict{} };
    // Every fitting row may stand at a premise.
    ASSERT_TRUE(walk.accept(0, 0, 0));
    // x = 0, y = 1: !(preorder[N,s,i0,i1]) is no row, so the walk goes on.
    gl::NameId binding[2] = { id("i0"), id("i1") };
    ASSERT_TRUE(walk.complete(binding, rowOf));
    ASSERT_FALSE(walk.verdict.refuted);
    ASSERT_EQ(walk.verdict.firings, static_cast<int64_t>(1));
    // y without a value: no row carries id 0, so nothing is refuted.
    binding[0] = id("i1");
    binding[1] = 0;
    ASSERT_TRUE(walk.complete(binding, rowOf));
    ASSERT_FALSE(walk.verdict.refuted);
    ASSERT_EQ(walk.verdict.firings, static_cast<int64_t>(2));
    // x = 1, y = 0: !(preorder[N,s,i1,i0]) is a row; refuted, the walk ends.
    binding[1] = id("i0");
    ASSERT_FALSE(walk.complete(binding, rowOf));
    ASSERT_TRUE(walk.verdict.refuted);
    ASSERT_EQ(walk.verdict.firings, static_cast<int64_t>(3));
    // The first firing ends the walk of a conjecture nothing can refute.
    gl::CeJoinVisitor first{ join.table, head, true, gl::CeJoinVerdict{} };
    binding[0] = id("i0");
    binding[1] = id("i1");
    ASSERT_FALSE(first.complete(binding, rowOf));
    ASSERT_FALSE(first.verdict.refuted);
    ASSERT_EQ(first.verdict.firings, static_cast<int64_t>(1));
    // A negated conclusion is refuted by its positive row.
    gl::JoinAtom negatedHead = head;
    negatedHead.negation = 1;
    gl::CeJoinVisitor negated{ join.table, negatedHead, false, gl::CeJoinVerdict{} };
    ASSERT_FALSE(negated.complete(binding, rowOf));
    ASSERT_TRUE(negated.verdict.refuted);
    ASSERT_EQ(negated.verdict.firings, static_cast<int64_t>(1));
    join.reset();
}

// The guarded preconditions of the fact reader, one per mode of
// GL_TEST_CE_FACT_JOIN_PROBE; `.scripts/tests/test_ce_fact_join.py` runs each
// mode alone and expects its assert. Without the variable the test does
// nothing.
TEST(filter, ce_fact_join_assertion_probe) {
    const std::string mode = gl::tests::testEnvironment("GL_TEST_CE_FACT_JOIN_PROBE").value_or("");
    if (mode.empty()) return;
    gl::CeFactJoin join;
    if (mode == "nested") {
        join.build({ "(in3[i0,(s[i0]),i1,+])" });
    } else if (mode == "unbalanced") {
        join.build({ "(in3[i0,i0,i0,+]" });
    } else if (mode == "unnamed") {
        join.build({ "([i0,i1])" });
    } else if (mode == "two_names_one_value") {
        join.build({ "(=[i0,i1])" });
    } else if (mode == "twice") {
        join.build({ "(=[i0,i0])" });
        join.build({ "(=[i0,i0])" });
    }
    ASSERT_TRUE(false);
}

// The pass census line names the conjectures the fact join judged, its wall
// and how its rounds ran: alone on the pass's thread or with pool workers.
TEST(filter, ce_pass_line_reports_the_fact_join) {
    gl::CePassCensus pass;
    pass.batch = "FTA1";
    pass.pass = 2;
    pass.joined = 3625;
    pass.joinSeconds = 0.25;
    pass.unread = 2;
    pass.inlineRounds = 1;
    pass.poolRounds = 3;
    const std::string line = gl::formatCePassLine(pass);
    const std::string tail =
        " joined=3625 join_seconds=0.250000 unread=2 inline_rounds=1 pool_rounds=3";
    ASSERT_TRUE(line.size() > tail.size());
    ASSERT_EQ(line.substr(line.size() - tail.size()), tail);
}

// One round of the fact join: workers judge, the calling thread applies the
// outcomes. A refuted conjecture is marked, a true one counts its firings, a
// conjecture the join does not read is held out and counted as unread, and a
// round of no conjecture changes nothing.
TEST(filter, ce_fact_join_round_judges_and_holds_out_the_unread) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.logicalCores = 2;
    const std::vector<std::string> facts = { "(in3[i1,i1,i2,+])", "(=[i1,i1])" };
    const std::vector<std::string> conjectures = {
        // x + y = z => x != y. False at 1 + 1 = 2.
        underPeano("(>[7,8,9](in3[7,8,9,4])!(=[7,8]))"),
        // x + y = z => x = y. No row negates an equality: it fires and stays.
        underPeano("(>[7,8,9](in3[7,8,9,4])(=[7,8]))"),
        // A nested premise: not read.
        underPeano("(>[7]!(>[8](in3[7,8,7,4])(=[7,8]))(=[7,7]))"),
        // x * y = z => x = y. The table holds no product: it never fires.
        underPeano("(>[7,8,9](in3[7,8,9,5])(=[7,8]))"),
    };
    analyzer.contradictionTable.clear();
    for (const std::string& conjecture : conjectures)
        analyzer.contradictionTable.push_back(gl::ContradictionItem(conjecture, false));
    analyzer.ceFactJoin.build(facts);
    ASSERT_EQ(analyzer.ceFactJoin.table.rowCount, 2);
    const std::size_t indices[4] = { 0, 1, 2, 3 };
    std::vector<int64_t> firings(conjectures.size(), -1);
    std::vector<char> heldOut(conjectures.size(), 0);
    gl::CePassCensus census;
    census.batch = "Peano";
    census.pass = 1;
    analyzer.runCeFactJoinRound(conjectures, indices, 0, firings.data(), heldOut.data(), census);
    ASSERT_EQ(census.joined, static_cast<std::size_t>(0));
    ASSERT_EQ(firings[0], static_cast<int64_t>(-1));
    analyzer.runCeFactJoinRound(conjectures, indices, 4, firings.data(), heldOut.data(), census);
    ASSERT_TRUE(analyzer.contradictionTable[0].successful);
    ASSERT_FALSE(analyzer.contradictionTable[1].successful);
    ASSERT_FALSE(analyzer.contradictionTable[2].successful);
    ASSERT_FALSE(analyzer.contradictionTable[3].successful);
    ASSERT_EQ(firings[0], static_cast<int64_t>(1));
    ASSERT_EQ(firings[1], static_cast<int64_t>(1));
    ASSERT_EQ(firings[2], static_cast<int64_t>(0));
    ASSERT_EQ(firings[3], static_cast<int64_t>(0));
    ASSERT_EQ(static_cast<int>(heldOut[0]), 0);
    ASSERT_EQ(static_cast<int>(heldOut[2]), 1);
    ASSERT_EQ(static_cast<int>(heldOut[3]), 0);
    ASSERT_EQ(census.joined, static_cast<std::size_t>(3));
    ASSERT_EQ(census.unread, static_cast<std::size_t>(1));
    ASSERT_TRUE(census.joinSeconds >= 0.0);
    // Four conjectures are one chunk: judged on the calling thread alone.
    ASSERT_EQ(census.inlineRounds, static_cast<std::size_t>(1));
    ASSERT_EQ(census.poolRounds, static_cast<std::size_t>(0));

    // A round of several chunks gives the same verdicts, judged by the
    // calling thread and a worker of the fact join's pool (logicalCores 2
    // allows one); the round creates no thread.
    std::vector<std::string> many;
    for (int copy = 0; copy < 10; ++copy)
        for (const std::string& conjecture : conjectures) many.push_back(conjecture);
    analyzer.contradictionTable.clear();
    for (const std::string& conjecture : many)
        analyzer.contradictionTable.push_back(gl::ContradictionItem(conjecture, false));
    std::vector<std::size_t> all(many.size());
    for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
    std::vector<int64_t> manyFirings(many.size(), -1);
    std::vector<char> manyHeldOut(many.size(), 0);
    gl::CePassCensus manyCensus;
    manyCensus.batch = "Peano";
    manyCensus.pass = 2;
    // The participants format the [CE-CLONE] lines; the calling thread writes
    // them in index order: the same bytes as one line per conjecture formatted
    // from its row after the round.
    std::ostream& diagnostics = gl::diagnosticsLog();
    std::stringbuf captured;
    std::streambuf* const logBuffer = diagnostics.rdbuf(&captured);
    analyzer.runCeFactJoinRound(many, all.data(), all.size(), manyFirings.data(),
                                manyHeldOut.data(), manyCensus);
    diagnostics.rdbuf(logBuffer);
    const std::string appended = captured.str();
    std::string expectedLines;
    for (std::size_t i = 0; i < many.size(); ++i) {
        gl::CeCloneCensus clone;
        clone.index = i;
        clone.firings = analyzer.contradictionTable[i].firings;
        clone.refuted = analyzer.contradictionTable[i].successful;
        expectedLines += gl::formatCeCloneLine("Peano", 2, clone) + "\n";
    }
    ASSERT_EQ(appended, expectedLines);
    for (std::size_t i = 0; i < many.size(); ++i) {
        ASSERT_EQ(analyzer.contradictionTable[i].successful, i % 4 == 0);
        ASSERT_EQ(manyFirings[i], static_cast<int64_t>(i % 4 < 2 ? 1 : 0));
        ASSERT_EQ(static_cast<int>(manyHeldOut[i]), i % 4 == 2 ? 1 : 0);
    }
    ASSERT_EQ(manyCensus.joined, static_cast<std::size_t>(30));
    ASSERT_EQ(manyCensus.unread, static_cast<std::size_t>(10));
    if (gl::ceJoinWorkerPool().workerCount() >= 1) {
        ASSERT_EQ(manyCensus.poolRounds, static_cast<std::size_t>(1));
        ASSERT_EQ(manyCensus.inlineRounds, static_cast<std::size_t>(0));
    } else {
        ASSERT_EQ(manyCensus.inlineRounds, static_cast<std::size_t>(1));
    }
    analyzer.ceFactJoin.reset();
    ASSERT_FALSE(analyzer.ceFactJoin.active);
}

// The buffer form of the clone line writes the same bytes as the string form.
TEST(filter, ce_clone_line_to_a_buffer_equals_the_string_form) {
    gl::CeCloneCensus clone;
    clone.index = 7;
    clone.refuted = true;
    clone.firings = 3;
    char line[512];
    const std::string batch = "Peano";
    const int length = gl::formatCeCloneLineTo(line, static_cast<int>(sizeof(line)), batch, 2, clone);
    ASSERT_EQ(std::string(line, static_cast<std::size_t>(length)), gl::formatCeCloneLine(batch, 2, clone));
}

// ---------------------------------------------------------------------------
// The conjecture filter's test that every premise is needed
// (D-987)
// ---------------------------------------------------------------------------

// The fact join outside the counterexample passes: every fact file is built,
// every conjecture read and judged, and the rows released; a tally counts the
// files that read a conjecture, records a refutation in any file and sums the
// firings. No fact file leaves every tally zero.
TEST(filter, judge_by_fact_join_tallies_every_fact_file) {
    const std::vector<std::string> conjectures = {
        // 0: x + y = z => y + x = z. True on the first table; the second
        //    holds 1 + 0 = 1 and denies 0 + 1 = 1, so it refutes it there.
        underPeano("(>[7,8,9](in3[7,8,9,4])(in3[8,7,9,4]))"),
        // 1: x + 0 = y => x = y. True and fired on both tables.
        underPeano("(>[7,8](in3[7,2,8,4])(=[7,8]))"),
        // 2: x + y = z => x = z. Refuted on the first table.
        underPeano("(>[7,8,9](in3[7,8,9,4])(=[7,9]))"),
        // 3: a nested premise: read by neither table.
        underPeano("(>[7]!(>[8](in3[7,8,7,4])(=[7,8]))(=[7,7]))"),
        // 4: s(x) = x => x = 0. Read by both tables, fired by neither.
        underPeano("(>[7](in2[7,7,3])(=[7,2]))"),
    };
    const std::vector<std::vector<std::string>> factFiles = {
        oneNameFactTable(), { "(in3[i1,i0,i1,+])", "!(in3[i0,i1,i1,+])" } };
    gl::CeFactJoin join;
    const std::vector<gl::CeFactJoinTally> tallies = gl::judgeByFactJoin(join, factFiles, conjectures);
    ASSERT_FALSE(join.active);
    ASSERT_EQ(join.names.count(), 0);
    ASSERT_EQ(tallies.size(), conjectures.size());
    ASSERT_EQ(tallies[0].passesRead, 2);
    ASSERT_TRUE(tallies[0].refuted);
    ASSERT_TRUE(tallies[0].firings > 1);
    ASSERT_EQ(tallies[1].passesRead, 2);
    ASSERT_FALSE(tallies[1].refuted);
    ASSERT_TRUE(tallies[1].firings >= 2);
    ASSERT_EQ(tallies[2].passesRead, 2);
    ASSERT_TRUE(tallies[2].refuted);
    ASSERT_EQ(tallies[3].passesRead, 0);
    ASSERT_FALSE(tallies[3].refuted);
    ASSERT_EQ(tallies[3].firings, static_cast<int64_t>(0));
    ASSERT_EQ(tallies[4].passesRead, 2);
    ASSERT_FALSE(tallies[4].refuted);
    ASSERT_EQ(tallies[4].firings, static_cast<int64_t>(0));

    // No fact file: nothing is read, refuted or fired.
    const std::vector<gl::CeFactJoinTally> none = gl::judgeByFactJoin(join, {}, conjectures);
    ASSERT_EQ(none.size(), conjectures.size());
    for (const gl::CeFactJoinTally& tally : none) {
        ASSERT_EQ(tally.passesRead, 0);
        ASSERT_FALSE(tally.refuted);
        ASSERT_EQ(tally.firings, static_cast<int64_t>(0));
    }
    ASSERT_FALSE(join.active);
}

// Above the parallel threshold (128 conjectures), judgeByFactJoin matches
// exact per-conjecture tallies with skipDecided=false, skips already-refuted
// or missed conjectures on subsequent passes with skipDecided=true, and
// preserves dropUnneededPremiseConjectures kept/dropped output identically.
TEST(filter, judge_by_fact_join_parallel_and_skip_decided) {
    const std::vector<std::string> base = {
        underPeano("(>[7](in3[7,2,7,4])(=[7,2]))"),
        underPeano("(>[7,8](in3[7,2,8,4])(=[7,8]))"),
        underPeano("(>[7,8,9](in3[7,8,9,4])(=[7,9]))"),
        underPeano("(>[7]!(>[8](in3[7,8,7,4])(=[7,8]))(=[7,7]))"),
        underPeano("(>[7](in2[7,7,3])(=[7,2]))"),
    };
    std::vector<std::string> conjectures;
    conjectures.reserve(200);
    for (int k = 0; k < 40; ++k) {
        for (const std::string& row : base) conjectures.push_back(row);
    }
    const std::vector<std::vector<std::string>> factFiles = {
        oneNameFactTable(), { "(in3[i1,i0,i1,+])", "!(in3[i0,i1,i1,+])" } };
    gl::CeFactJoin join;
    const std::vector<gl::CeFactJoinTally> full =
        gl::judgeByFactJoin(join, factFiles, conjectures, false);
    ASSERT_FALSE(join.active);
    ASSERT_EQ(join.names.count(), 0);
    ASSERT_EQ(full.size(), conjectures.size());
    const std::vector<gl::CeFactJoinTally> skipped =
        gl::judgeByFactJoin(join, factFiles, conjectures, true);
    ASSERT_FALSE(join.active);
    ASSERT_EQ(join.names.count(), 0);
    ASSERT_EQ(skipped.size(), conjectures.size());
    for (std::size_t i = 0; i < conjectures.size(); ++i) {
        const std::size_t kind = i % 5;
        ASSERT_EQ(full[i].passesRead, full[kind].passesRead);
        ASSERT_EQ(full[i].refuted, full[kind].refuted);
        ASSERT_EQ(full[i].firings, full[kind].firings);
        if (kind == 0 || kind == 2) {
            ASSERT_TRUE(full[i].refuted);
            ASSERT_EQ(full[i].passesRead, 2);
            ASSERT_TRUE(skipped[i].refuted);
            ASSERT_EQ(skipped[i].passesRead, 1);
        } else {
            ASSERT_EQ(skipped[i].passesRead, full[i].passesRead);
            ASSERT_EQ(skipped[i].refuted, full[i].refuted);
            ASSERT_EQ(skipped[i].firings, full[i].firings);
        }
    }

    gl::tests::ProverFixture analyzer("Peano");
    const auto& configurations = analyzer.definitionRegistry().configurations();
    std::vector<std::string> many;
    for (int k = 0; k < 40; ++k) {
        many.push_back(underPeano("(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,8,3])(in3[8,7,9,4])))"));
        many.push_back(underPeano("(>[7,8](in3[7,7,8,4])(>[](in3[7,6,8,4])(=[7,6])))"));
        many.push_back(underPeano("(>[7](in[7,1])(>[8](in3[7,2,8,4])(=[7,8])))"));
        many.push_back(underPeano("(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,8,3])(>[11](in2[11,7,3])(in3[8,7,9,4]))))"));
    }
    std::vector<gl::RedundantConjecture> droppedOne;
    const std::vector<std::string> keptOne = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { oneNameFactTable() }, many, {}, configurations, droppedOne);
    ASSERT_EQ(keptOne.size(), static_cast<std::size_t>(80));
    ASSERT_EQ(droppedOne.size(), static_cast<std::size_t>(80));
    ASSERT_EQ(droppedOne.front().reason, std::string("unneeded premise (in2[10,8,3])"));
    std::vector<gl::RedundantConjecture> droppedTwo;
    const std::vector<std::string> keptTwo = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, factFiles, many, {}, configurations, droppedTwo);
    // On table 1, kUnneededSuccessor is refuted without s(u)=y (kept), while
    // kTwoUnneeded still has s(v)=x with no in2 rows (0 firings, unrefuted), so
    // total firings stay positive across both tables and kTwoUnneeded is dropped.
    ASSERT_EQ(keptTwo.size(), static_cast<std::size_t>(120));
    ASSERT_EQ(droppedTwo.size(), static_cast<std::size_t>(40));
    ASSERT_EQ(droppedTwo.front().reason, std::string("unneeded premise (in2[10,8,3])"));
    ASSERT_FALSE(analyzer.ceFactJoin.active);
}

namespace {
// Rows of the tests that every premise is needed, on the Peano anchor
// (slot 2 is 0, slot 3 the successor, slot 4 the sum, slot 6 is 1).
// x + y = z, s(u) = y => y + x = z: without s(u) = y it still holds.
const std::string kUnneededSuccessor =
    underPeano("(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,8,3])(in3[8,7,9,4])))");
// x + y = z, s(u) = y, s(v) = x => y + x = z: two unneeded premises; the
// first in premise order is the reason.
const std::string kTwoUnneeded =
    underPeano("(>[7,8,9](in3[7,8,9,4])(>[10](in2[10,8,3])(>[11](in2[11,7,3])(in3[8,7,9,4]))))");
// x + x = z, x + 1 = z => x = 1: without either premise it is refuted (x = 0).
const std::string kEveryPremiseNeeded = underPeano("(>[7,8](in3[7,7,8,4])(>[](in3[7,6,8,4])(=[7,6])))");
// x in N, x + 0 = y => x = y: the typing is never tested, and without
// x + 0 = y the conclusion's y is held by no premise.
const std::string kTyped = underPeano("(>[7](in[7,1])(>[8](in3[7,2,8,4])(=[7,8])))");
// s(x) = y, x + 1 = z => y = z: either removal leaves a variable of the
// conclusion held by no premise; the join could not refute such a reduced
// conjecture, so testing it would drop a needed premise.
const std::string kHeadNeedsBoth = underPeano("(>[7,8](in2[7,8,3])(>[9](in3[7,6,9,4])(=[8,9])))");
// s(x) = y, s(y) = x, x + 0 = y => x = y: no reduced conjecture fires.
const std::string kNeverFires =
    underPeano("(>[7,8](in2[7,8,3])(>[](in2[8,7,3])(>[](in3[7,2,8,4])(=[7,8]))))");
// A nested premise and a conjecture without a premise after its anchor: no
// chains of atoms.
const std::string kNested = underPeano("(>[7]!(>[8](in3[7,8,7,4])(=[7,8]))(=[7,7]))");
const std::string kGround = underPeano("(in3[2,2,2,4])");
} // namespace

// A conjecture goes when the facts confirm it without one of its premises:
// the reduced conjecture is read on every fact file, refuted on none and
// fires. The reason is the first such premise. A typing is never tested, a
// premise whose removal leaves a variable of the conclusion held by no premise
// is skipped, a reduced conjecture that never fires leaves its premise
// needed, and a conjecture that is no chain of atoms takes no part.
TEST(filter, unneeded_premise_test_drops_a_conjecture_the_facts_confirm_without_a_premise) {
    gl::tests::ProverFixture analyzer("Peano");
    const auto& configurations = analyzer.definitionRegistry().configurations();
    const std::vector<std::string> conjectures = { kUnneededSuccessor, kEveryPremiseNeeded, kTyped,
        kHeadNeedsBoth, kNeverFires, kTwoUnneeded, kNested, kGround };
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropUnneededPremiseConjectures(analyzer.ceFactJoin,
        { oneNameFactTable() }, conjectures, {}, configurations, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ kEveryPremiseNeeded, kTyped, kHeadNeedsBoth, kNeverFires,
        kNested, kGround }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, kUnneededSuccessor);
    ASSERT_EQ(dropped[0].reason, std::string("unneeded premise (in2[10,8,3])"));
    ASSERT_EQ(dropped[1].conjecture, kTwoUnneeded);
    ASSERT_EQ(dropped[1].reason, std::string("unneeded premise (in2[10,8,3])"));
    ASSERT_FALSE(analyzer.ceFactJoin.active);

    // A supplied or protected row is not judged; without a fact file no
    // premise shows itself unneeded.
    std::vector<gl::RedundantConjecture> spared;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(analyzer.ceFactJoin, { oneNameFactTable() },
        { kUnneededSuccessor, kTwoUnneeded }, { kUnneededSuccessor }, configurations, spared)
        == std::vector<std::string>{ kUnneededSuccessor }));
    ASSERT_EQ(spared.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(spared[0].conjecture, kTwoUnneeded);
    std::vector<gl::RedundantConjecture> noFacts;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(analyzer.ceFactJoin, {}, { kUnneededSuccessor },
        {}, configurations, noFacts) == std::vector<std::string>{ kUnneededSuccessor }));
    ASSERT_TRUE(noFacts.empty());

    // A premise refuted on one fact file is needed though another file
    // confirms the conjecture without it: on the second table 0 + 1 = 1 is
    // denied while 1 + 0 = 1 holds, so y + x = z is refuted there.
    std::vector<gl::RedundantConjecture> twoFiles;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(analyzer.ceFactJoin,
        { oneNameFactTable(), { "(in3[i1,i0,i1,+])", "!(in3[i0,i1,i1,+])" } },
        { kUnneededSuccessor }, {}, configurations, twoFiles) == std::vector<std::string>{ kUnneededSuccessor }));
    ASSERT_TRUE(twoFiles.empty());

    // Negative coverage, run by hand: a result list that is not empty
    // asserts.
    const auto invalid = gl::tests::testEnvironment("GL_TEST_UNNEEDED_PREMISE");
    if (invalid && *invalid == "dropped")
        (void)gl::dropUnneededPremiseConjectures(analyzer.ceFactJoin, { oneNameFactTable() },
            conjectures, {}, configurations, dropped);
}

// The prover's step runs the test on its own fact join and leaves the batch's
// filter state (the firing and held-out records, the contradiction table, the
// pass count) as it was.
TEST(filter, unneeded_premise_test_leaves_the_batch_filter_state_unchanged) {
    gl::tests::ProverFixture analyzer("Peano");
    analyzer.ceFiringsByConjecture = { { kEveryPremiseNeeded, 3 }, { kUnneededSuccessor, 10 } };
    analyzer.ceHeldOutConjectures = { kNested };
    analyzer.contradictionTable.clear();
    analyzer.contradictionTable.push_back(gl::ContradictionItem(kEveryPremiseNeeded, false));
    analyzer.contradictionTable.back().firings = 3;
    analyzer.contradictionTable.push_back(gl::ContradictionItem(kUnneededSuccessor, true));
    analyzer.cePassCount = 4;
    const std::unordered_map<std::string, int64_t> firings = analyzer.ceFiringsByConjecture;
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = analyzer.runUnneededPremiseTest({ oneNameFactTable() },
        { kUnneededSuccessor, kEveryPremiseNeeded, kNested }, {}, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ kEveryPremiseNeeded, kNested }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped[0].reason, std::string("unneeded premise (in2[10,8,3])"));
    ASSERT_TRUE(analyzer.ceFiringsByConjecture == firings);
    ASSERT_EQ(analyzer.ceHeldOutConjectures.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(analyzer.ceHeldOutConjectures.count(kNested), static_cast<std::size_t>(1));
    ASSERT_EQ(analyzer.contradictionTable.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(analyzer.contradictionTable[0].expr, kEveryPremiseNeeded);
    ASSERT_FALSE(analyzer.contradictionTable[0].successful);
    ASSERT_EQ(analyzer.contradictionTable[0].firings, static_cast<int64_t>(3));
    ASSERT_TRUE(analyzer.contradictionTable[1].successful);
    ASSERT_EQ(analyzer.cePassCount, 4);
    ASSERT_FALSE(analyzer.ceFactJoin.active);
}

TEST(filter, ce_pass_resolves_compiled_existence_heads_read_only) {
    gl::tests::ProverFixture analyzer("FTA");
    analyzer.logicalCores = 1;
    analyzer.parameters.mirror_refutation = false;

    const std::string compiledHead =
        analyzer.structuralCompiler.compileExpression("!(>[11](in[11,1])!(remainder[1,4,5,9,10,11]))");
    const std::string exName =
        gl::extractExpressionUniversalSpan(gl::StrSpan(compiledHead)).toStdString();
    const std::vector<std::string> compiledArgs = ce::getArgs(compiledHead);
    ASSERT_EQ(compiledArgs.size(), static_cast<std::size_t>(5));
    const std::size_t compiledCountBefore = analyzer.definitions.entries().size();

    std::vector<std::string> facts;
    facts.push_back("(AnchorFTA[N,i0,s,+,*,i1,i2,id])");
    for (int a = 0; a < 4; ++a) {
        const std::string ia = "i" + std::to_string(a);
        facts.push_back("(in[" + ia + ",N])");
        for (int d = 0; d < 4; ++d) {
            const std::string id = "i" + std::to_string(d);
            if (d >= 1) facts.push_back("(preorder[N,+,i1," + id + "])");
            std::string fact = std::string(d == 0 ? "!" : "") + "(" + exName + "[";
            for (std::size_t k = 0; k < compiledArgs.size(); ++k) {
                if (k > 0) fact += ',';
                if (compiledArgs[k] == "1") fact += "N";
                else if (compiledArgs[k] == "4") fact += "+";
                else if (compiledArgs[k] == "5") fact += "*";
                else if (compiledArgs[k] == "9") fact += ia;
                else if (compiledArgs[k] == "10") fact += id;
                else ASSERT_TRUE(false);
            }
            fact += "])";
            facts.push_back(std::move(fact));
        }
    }

    const std::string falseConj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in[10,1])"
        "!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";
    const std::string trueConj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](preorder[1,4,6,10])"
        "!(>[11](in[11,1])!(remainder[1,4,5,9,10,11])))))";
    const std::string unregisteredEx =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])"
        "!(>[11](in[11,1])!(in3[9,11,9,4]))))";

    const std::vector<std::string> survivors =
        analyzer.filterConjecturesWithCE({ falseConj, trueConj, unregisteredEx }, facts);
    ASSERT_TRUE((survivors == std::vector<std::string>{ trueConj, unregisteredEx }));
    ASSERT_TRUE(analyzer.contradictionTable[0].successful);
    ASSERT_FALSE(analyzer.contradictionTable[1].successful);
    ASSERT_TRUE(analyzer.ceFiringsByConjecture.at(trueConj) > 0);
    ASSERT_EQ(analyzer.ceHeldOutConjectures.count(trueConj), static_cast<std::size_t>(0));
    ASSERT_EQ(analyzer.ceHeldOutConjectures.count(unregisteredEx), static_cast<std::size_t>(1));
    ASSERT_EQ(analyzer.definitions.entries().size(), compiledCountBefore);
}

TEST(filter, is_required_domain_premise_and_unneeded_premise_protection) {
    gl::tests::ProverFixture analyzer("FTA");
    const auto& configurations = analyzer.definitionRegistry().configurations();
    const std::vector<gl::RequiredPremiseRule> rules = {
        { "fold", "sequence", { { 5, 5 }, { 6, 3 }, { 7, 4 } } }
    };

    const std::vector<std::string> pairedPremises = {
        "(in2[9,10,11])",
        "(sequence[1,4,2,9,11])",
        "(fold[1,3,4,5,11,2,9,12])",
        "(preorder[1,4,6,9])",
        "(primeseq[1,4,5,6,7,11])",
    };
    std::vector<std::vector<std::string>> pairedArgs;
    for (const auto& p : pairedPremises) pairedArgs.push_back(ce::getArgs(p));
    ASSERT_FALSE(gl::isRequiredDomainPremise(pairedPremises, pairedArgs, 0, rules));
    ASSERT_TRUE(gl::isRequiredDomainPremise(pairedPremises, pairedArgs, 1, rules));
    ASSERT_FALSE(gl::isRequiredDomainPremise(pairedPremises, pairedArgs, 2, rules));
    ASSERT_FALSE(gl::isRequiredDomainPremise(pairedPremises, pairedArgs, 3, rules));

    // Mismatched shared slot or backup sequence premise releases protection.
    const std::vector<std::string> mismatchedPremises = {
        "(sequence[1,4,2,13,11])",
        "(fold[1,3,4,5,11,2,9,12])",
    };
    std::vector<std::vector<std::string>> mismatchedArgs;
    for (const auto& p : mismatchedPremises) mismatchedArgs.push_back(ce::getArgs(p));
    ASSERT_FALSE(gl::isRequiredDomainPremise(mismatchedPremises, mismatchedArgs, 0, rules));

    const std::vector<std::string> duplicateSeqPremises = {
        "(sequence[1,4,2,9,11])",
        "(sequence[1,4,2,9,11])",
        "(fold[1,3,4,5,11,2,9,12])",
    };
    std::vector<std::vector<std::string>> duplicateArgs;
    for (const auto& p : duplicateSeqPremises) duplicateArgs.push_back(ce::getArgs(p));
    ASSERT_FALSE(gl::isRequiredDomainPremise(duplicateSeqPremises, duplicateArgs, 0, rules));

    // Negated requires or negated premise atoms never participate in positive domain coupling.
    const std::vector<std::string> negRequiresPremises = {
        "!(sequence[1,4,2,9,11])",
        "(fold[1,3,4,5,11,2,9,12])",
    };
    std::vector<std::vector<std::string>> negRequiresArgs;
    for (const auto& p : negRequiresPremises) negRequiresArgs.push_back(ce::getArgs(p));
    ASSERT_FALSE(gl::isRequiredDomainPremise(negRequiresPremises, negRequiresArgs, 0, rules));

    const std::vector<std::string> negCoupledPremises = {
        "(sequence[1,4,2,9,11])",
        "!(fold[1,3,4,5,11,2,9,12])",
    };
    std::vector<std::vector<std::string>> negCoupledArgs;
    for (const auto& p : negCoupledPremises) negCoupledArgs.push_back(ce::getArgs(p));
    ASSERT_FALSE(gl::isRequiredDomainPremise(negCoupledPremises, negCoupledArgs, 0, rules));

    // Full dropUnneededPremiseConjectures integration: sequence stays protected even when
    // facts hold on non-sequence gapped relations; unneeded extra premise beside it still drops.
    const std::string row11Shape =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in2[9,10,11])"
        "(>[](sequence[1,4,2,9,11])"
        "(>[12](fold[1,3,4,5,11,2,9,12])"
        "(>[](primeseq[1,4,5,6,7,11])(preorder[1,4,10,12]))))))";
    const std::string extraUnneeded =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in2[9,10,11])"
        "(>[](sequence[1,4,2,9,11])"
        "(>[12](fold[1,3,4,5,11,2,9,12])"
        "(>[](primeseq[1,4,5,6,7,11])"
        "(>[](in2[9,6,3])(preorder[1,4,10,12])))))))";

    const std::vector<std::string> facts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in2[i0,i1,s])",
        "(in2[i0,i1,rel_1])",
        "(sequence[N,+,i0,i0,rel_1])",
        "(fold[N,s,+,*,rel_1,i0,i0,i2])",
        "(primeseq[N,+,*,i1,i2,rel_1])",
        "(preorder[N,+,i1,i2])",
        "(in2[i0,i1,rel_gapped])",
        "!(sequence[N,+,i0,i0,rel_gapped])",
        "(fold[N,s,+,*,rel_gapped,i0,i0,i2])",
        "(primeseq[N,+,*,i1,i2,rel_gapped])",
        "(in2[i0,i2,rel_0])",
        "(sequence[N,+,i0,i0,rel_0])",
        "(fold[N,s,+,*,rel_0,i0,i0,i1])",
        "!(primeseq[N,+,*,i1,i2,rel_0])",
        "!(preorder[N,+,i2,i1])",
    };

    // Without rules, row11Shape is dropped because rel_gapped refutes/fires without sequence;
    // with rules, sequence is protected so row11Shape stays while extraUnneeded still drops on in2[9,6,3].
    std::vector<gl::RedundantConjecture> noRuleDropped;
    const auto keptNoRule = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { facts }, { row11Shape }, {}, configurations, noRuleDropped);
    ASSERT_TRUE(keptNoRule.empty());
    ASSERT_EQ(noRuleDropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(noRuleDropped[0].reason, std::string("unneeded premise (sequence[1,4,2,9,11])"));

    std::vector<gl::RedundantConjecture> withRuleDropped;
    const auto keptWithRule = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { facts }, { row11Shape, extraUnneeded }, {}, configurations, withRuleDropped, rules);
    ASSERT_TRUE((keptWithRule == std::vector<std::string>{ row11Shape }));
    ASSERT_EQ(withRuleDropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(withRuleDropped[0].conjecture, extraUnneeded);
    ASSERT_EQ(withRuleDropped[0].reason, std::string("unneeded premise (in2[9,6,3])"));
}

TEST(filter, drop_unneeded_premise_exempts_anchor_subset_typing_only) {
    gl::tests::ProverFixture analyzer("FTA");
    const auto& configurations = analyzer.definitionRegistry().configurations();

    // Positive: Row 17 (`subset(A, N), a in A => hasMinimum(A)`). Even though
    // every finite fact set is a subset of N and has a minimum, `subset[9,1]`
    // targets the anchor domain N (`1`, not in `variables`) and stays exempt.
    const std::string row17 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";

    // Negative 1: `subset[9,10]` whose second argument `10` IS a bound chain
    // variable (`variables.count("10") != 0`) is NOT exempt and drops as unneeded.
    const std::string varSubsetRedundant =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](subset[10,1])(>[](subset[9,1])(>[](subset[9,10])"
        "(>[11](in[11,9])(hasMinimum[1,4,9]))))))";

    // Negative 2: negated anchor-domain `!(subset[9,1])` (`premise[0] == '!'`)
    // is NOT exempt and drops when a non-subset fact satisfies the reduced premise.
    const std::string negAnchorSubsetRedundant =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9]!(subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";

    const std::vector<std::string> facts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(subset[set_0,N])",
        "(subset[set_0,set_0])",
        "(in[i0,set_0])",
        "(hasMinimum[N,+,set_0])",
        "!(subset[set_other,N])",
        "(in[i0,set_other])",
        "(hasMinimum[N,+,set_other])",
    };

    std::vector<gl::RedundantConjecture> dropped;
    const auto kept = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { facts }, { row17, varSubsetRedundant, negAnchorSubsetRedundant },
        {}, configurations, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ row17 }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, varSubsetRedundant);
    ASSERT_EQ(dropped[0].reason, std::string("unneeded premise (subset[9,10])"));
    ASSERT_EQ(dropped[1].conjecture, negAnchorSubsetRedundant);
    ASSERT_EQ(dropped[1].reason, std::string("unneeded premise !(subset[9,1])"));
}

TEST(filter, fact_files_have_empty_set_witness_checks_in_and_subset_completeness) {
    ASSERT_FALSE(gl::factFilesHaveEmptySetWitness({}));

    const std::vector<std::string> noEmptySet = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i0,set_0])",
        "!(in[i1,set_0])",
    };
    ASSERT_FALSE(gl::factFilesHaveEmptySetWitness({ noEmptySet }));

    const std::vector<std::string> emptyNoSubset = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,set_0])",
        "!(in[i0,set_empty])",
    };
    ASSERT_TRUE(gl::factFilesHaveEmptySetWitness({ emptyNoSubset }));

    const std::vector<std::string> emptyMissingReflexiveSubset = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,set_0])",
        "!(in[i0,set_empty])",
        "(subset[set_0,set_0])",
        "(subset[set_empty,N])",
    };
    ASSERT_FALSE(gl::factFilesHaveEmptySetWitness({ emptyMissingReflexiveSubset }));

    std::vector<std::string> emptyWithReflexiveSubset = emptyMissingReflexiveSubset;
    emptyWithReflexiveSubset.push_back("(subset[set_empty,set_empty])");
    emptyWithReflexiveSubset.push_back("(subset[set_empty,set_0])");
    ASSERT_TRUE(gl::factFilesHaveEmptySetWitness({ emptyWithReflexiveSubset }));
    ASSERT_FALSE(gl::factFilesHaveEmptySetWitness({ emptyWithReflexiveSubset, noEmptySet }));
    ASSERT_TRUE(gl::factFilesHaveEmptySetWitness({ emptyNoSubset, emptyWithReflexiveSubset }));

    // Negative test: (subset[set_empty,set_empty]) present, but (subset[set_empty,N]) missing
    // while (subset[set_0,N]) exists -> incomplete subset target coverage -> false.
    std::vector<std::string> emptyMissingAnchorTarget;
    for (const std::string& row : emptyWithReflexiveSubset) {
        if (row != "(subset[set_empty,N])") emptyMissingAnchorTarget.push_back(row);
    }
    emptyMissingAnchorTarget.push_back("(subset[set_0,N])");
    ASSERT_FALSE(gl::factFilesHaveEmptySetWitness({ emptyMissingAnchorTarget }));

    const auto invalid = gl::tests::testEnvironment("GL_TEST_EMPTY_SET_WITNESS");
    if (invalid && *invalid == "bad_in")
        (void)gl::factFilesHaveEmptySetWitness({ { "(in[i0])" } });
    if (invalid && *invalid == "bad_subset")
        (void)gl::factFilesHaveEmptySetWitness({ { "(subset[set_empty])" } });
}

TEST(filter, drop_unneeded_premise_tests_bound_set_in_only_with_empty_set_witness) {
    gl::tests::ProverFixture analyzer("FTA");
    const auto& configurations = analyzer.definitionRegistry().configurations();

    // T = S U {a} ^ U = {a} ^ b in S => U subset T: bound-set in[13,9] is dead.
    const std::string deadBoundIn =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](addToSet[9,10,11])(>[12](EnumerationSet1[10,12])"
        "(>[13](in[13,9])(subset[12,11])))))";
    // S subset N ^ a in S => hasMinimum(S): b in S protects against empty set.
    const std::string row17 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](subset[9,1])(>[10](in[10,9])(hasMinimum[1,4,9]))))";
    // S subset T ^ T = divSet(a) ^ b in S => 2 <= a: needs (subset[set_empty,set_empty]) to keep.
    const std::string subsetDivSet =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](subset[9,10])(>[11](divisorSet[1,4,5,7,11,10])"
        "(>[12](in[12,9])(preorder[1,4,7,11])))))";
    // a in N ^ f = {(0,a)} => sequence(0,0,f): anchor-domain in[9,1] stays exempt.
    const std::string anchorTypingInN =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](in[9,1])(>[10](EnumerationRelationSet1[2,9,10])(sequence[1,4,2,2,10]))))";
    // S subset T ^ a in S => a in T: removing a in S would leave conclusion variable `a` unbound.
    const std::string headBoundIn =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](subset[9,10])(>[11](in[11,9])(in[11,10]))))";

    const std::vector<std::string> allConjectures = {
        deadBoundIn, row17, subsetDivSet, anchorTypingInN, headBoundIn
    };

    const std::vector<std::string> facts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])",
        "(in[i2,N])",
        "!(in[i0,set_empty])",
        "(in[i0,set_0])",
        "(in[i2,set_2])",
        "(EnumerationSet1[i0,set_0])",
        "(addToSet[set_empty,i0,set_0])",
        "(addToSet[set_0,i0,set_0])",
        "(subset[set_empty,N])",
        "(subset[set_0,N])",
        "(subset[set_2,N])",
        "(subset[set_empty,set_empty])",
        "(subset[set_empty,set_0])",
        "(subset[set_empty,set_2])",
        "(subset[set_0,set_0])",
        "(subset[set_2,set_2])",
        "(hasMinimum[N,+,set_0])",
        "(hasMinimum[N,+,set_2])",
        "!(hasMinimum[N,+,set_empty])",
        "(divisorSet[N,+,*,i2,i0,set_empty])",
        "(divisorSet[N,+,*,i2,i2,set_2])",
        "!(preorder[N,+,i2,i0])",
        "(preorder[N,+,i2,i2])",
        "(EnumerationRelationSet1[i0,i0,rel_0_0])",
        "(sequence[N,+,i0,i0,rel_0_0])",
    };

    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { facts }, allConjectures, {}, configurations, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{ row17, subsetDivSet, anchorTypingInN, headBoundIn }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(dropped[0].conjecture, deadBoundIn);
    ASSERT_EQ(dropped[0].reason, std::string("unneeded premise (in[13,9])"));

    // Without set_empty in facts, bound-set in[x, S] stays skipped -> all 5 kept.
    std::vector<std::string> noEmptyFacts;
    for (const std::string& row : facts) {
        if (row.find("set_empty") == std::string::npos) noEmptyFacts.push_back(row);
    }
    noEmptyFacts.push_back("(in[i1,set_1])");
    noEmptyFacts.push_back("(subset[set_1,N])");
    noEmptyFacts.push_back("(subset[set_1,set_1])");
    noEmptyFacts.push_back("(divisorSet[N,+,*,i2,i1,set_1])");
    noEmptyFacts.push_back("!(preorder[N,+,i2,i1])");
    std::vector<gl::RedundantConjecture> noEmptyDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { noEmptyFacts }, allConjectures, {}, configurations, noEmptyDropped)
        == allConjectures));
    ASSERT_TRUE(noEmptyDropped.empty());

    // Without reflexive (subset[set_empty,set_empty]), witness check refuses -> all 5 kept.
    std::vector<std::string> missingReflFacts;
    for (const std::string& row : facts) {
        if (row != "(subset[set_empty,set_empty])") missingReflFacts.push_back(row);
    }
    std::vector<gl::RedundantConjecture> missingReflDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { missingReflFacts }, allConjectures, {}, configurations, missingReflDropped)
        == allConjectures));
    ASSERT_TRUE(missingReflDropped.empty());

    // Without (subset[set_empty,N]) while (subset[set_empty,set_empty]) stays -> all 5 (incl. row17) kept.
    std::vector<std::string> missingTargetFacts;
    for (const std::string& row : facts) {
        if (row != "(subset[set_empty,N])") missingTargetFacts.push_back(row);
    }
    std::vector<gl::RedundantConjecture> missingTargetDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { missingTargetFacts }, allConjectures, {}, configurations, missingTargetDropped)
        == allConjectures));
    ASSERT_TRUE(missingTargetDropped.empty());
}

TEST(filter, ce_join_judges_nested_existential_special_shape) {
    const std::string twoBinderConj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])"
        "!(>[10](in[10,1])(>[11](sequence[1,4,2,10,11])!(primeFactorSeq[1,2,3,4,5,6,7,11,9])))))";
    const std::string oneBinderConj =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])"
        "!(>[10](in[10,1])!(op1[1,10,9]))))";

    const std::vector<std::string> baseFacts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])",
        "(preorder[N,+,i2,i2])",
        "(preorder[N,+,i2,i3])",
        "(sequence[N,+,i0,i0,seqA])",
        "(sequence[N,+,i0,i1,seqB])",
        "(op1[N,i0,i3])",
        "!(op1[N,i1,i3])",
        "(primeFactorSeq[N,i0,s,+,*,i1,i2,seqA,i3])",
        "!(primeFactorSeq[N,i0,s,+,*,i1,i2,seqB,i3])"
    };

    // 1. All matching existential tuples explicitly negated for `i2` -> refuted.
    {
        auto facts = baseFacts;
        facts.push_back("!(op1[N,i0,i2])");
        facts.push_back("!(op1[N,i1,i2])");
        facts.push_back("!(primeFactorSeq[N,i0,s,+,*,i1,i2,seqA,i2])");
        facts.push_back("!(primeFactorSeq[N,i0,s,+,*,i1,i2,seqB,i2])");

        gl::CeFactJoin join;
        join.build(facts);
        gl::CeJoinRule r1;
        gl::CeJoinRule r2;
        ASSERT_FALSE(gl::ceReadJoinRule(gl::StrSpan(oneBinderConj), join.names, r1));

        ASSERT_TRUE(gl::ceReadJoinRule(gl::StrSpan(twoBinderConj), join.names, r2));
        ASSERT_EQ(r2.exPremiseCount, 2);
        const gl::CeJoinVerdict v2 = join.judge(r2);
        ASSERT_TRUE(v2.refuted);
        ASSERT_GE(v2.firings, static_cast<int64_t>(1));
        join.reset();
    }

    // 2. Witness present for both `i2` and `i3` -> survives (`!refuted`).
    {
        auto facts = baseFacts;
        facts.push_back("(op1[N,i0,i2])");
        facts.push_back("!(op1[N,i1,i2])");
        facts.push_back("!(primeFactorSeq[N,i0,s,+,*,i1,i2,seqA,i2])");
        facts.push_back("(primeFactorSeq[N,i0,s,+,*,i1,i2,seqB,i2])");

        gl::CeFactJoin join;
        join.build(facts);
        gl::CeJoinRule r2;
        ASSERT_TRUE(gl::ceReadJoinRule(gl::StrSpan(twoBinderConj), join.names, r2));
        ASSERT_FALSE(join.judge(r2).refuted);
        join.reset();
    }

    // 3. One domain tuple `(i1, seqB)` unknown (neither positive nor negated) -> survives.
    {
        auto facts = baseFacts;
        facts.push_back("!(op1[N,i0,i2])");
        facts.push_back("!(primeFactorSeq[N,i0,s,+,*,i1,i2,seqA,i2])");

        gl::CeFactJoin join;
        join.build(facts);
        gl::CeJoinRule r2;
        ASSERT_TRUE(gl::ceReadJoinRule(gl::StrSpan(twoBinderConj), join.names, r2));
        ASSERT_FALSE(join.judge(r2).refuted);

        // Shadowed existential variable name `9` collides with outer `9` -> unread.
        gl::CeJoinRule bad;
        const std::string shadowed =
            "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])"
            "!(>[9](in[9,1])(>[10](sequence[1,4,2,9,10])!(primeFactorSeq[1,2,3,4,5,6,7,10,9])))))";
        ASSERT_FALSE(gl::ceReadJoinRule(gl::StrSpan(shadowed), join.names, bad));
        join.reset();
    }
}

TEST(filter, drop_unneeded_premise_domain_typed_replacement) {
    gl::tests::ProverFixture analyzer("FTA");
    const auto& configurations = analyzer.definitionRegistry().configurations();

    // 1. nm1 negated-premise leak: dropping prime(12) lets 12=nm1 refute via
    // !(preorder[N,*,nm1,i0]); replacing with (in[12,1]) confirms prime(12) is unneeded.
    const std::string primeTypeGuard =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in3[9,10,11,5])(>[12]!(preorder[1,5,12,11])"
        "(>[](prime[1,4,5,6,7,12])(preorder[1,4,6,10])))))";
    // 2. nm1 set-theory leak: dropping 1<=9 lets 9=nm1 refute via EnumerationRelationSet1.
    const std::string enumRelTypeGuard =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](EnumerationRelationSet1[9,10,11])"
        "(>[](preorder[1,4,6,9])(inSequence[1,10,11]))))";
    // 3. Tautology guards: must never drop by turning into H => H (including headBound == true).
    const std::string hasMinSubsetN =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](hasMinimum[1,4,9])(subset[9,1])))";
    const std::string divSetSubsetN =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](divisorSet[1,4,5,7,9,10])(subset[10,1])))";
    const std::string primeInN =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](prime[1,4,5,6,7,9])(in[9,1])))";
    // 4. Genuine premise needed even over N: prime(9) => 2<=9 (refuted on i0).
    const std::string genuinePrime =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](prime[1,4,5,6,7,9])(preorder[1,4,7,9])))";

    const std::vector<std::string> facts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])",
        "(in[i2,N])",
        "!(in[nm1,N])",
        "!(in[i0,set_empty])",
        "(in[i0,set_0])",
        "(subset[set_empty,N])",
        "(subset[set_0,N])",
        "(subset[set_empty,set_empty])",
        "(subset[set_empty,set_0])",
        "(subset[set_0,set_0])",
        "(hasMinimum[N,+,set_0])",
        "(divisorSet[N,+,*,i2,i0,set_empty])",
        "(in3[i0,i0,i0,*])",
        "(in3[i1,i2,i2,*])",
        "(preorder[N,*,i0,i0])",
        "(preorder[N,*,i1,i0])",
        "(preorder[N,*,i2,i0])",
        "!(preorder[N,*,nm1,i0])",
        "(preorder[N,*,i1,i2])",
        "(preorder[N,*,i2,i2])",
        "!(preorder[N,*,i0,i2])",
        "(prime[N,+,*,i1,i2,i2])",
        "!(prime[N,+,*,i1,i2,nm1])",
        "(preorder[N,+,i1,i2])",
        "!(preorder[N,+,i1,i0])",
        "!(preorder[N,+,i2,i0])",
        "(preorder[N,+,i2,i2])",
        "(preorder[N,+,i1,i1])",
        "(EnumerationRelationSet1[nm1,i0,rel_nm1_0])",
        "!(inSequence[N,i0,rel_nm1_0])",
        "(EnumerationRelationSet1[i0,i2,rel_0_2])",
        "(inSequence[N,i2,rel_0_2])",
        "(EnumerationRelationSet1[i1,i2,rel_1_2])",
        "(inSequence[N,i2,rel_1_2])",
    };

    const std::vector<std::string> batch = {
        primeTypeGuard, enumRelTypeGuard, hasMinSubsetN, divSetSubsetN, primeInN, genuinePrime
    };
    std::vector<gl::RedundantConjecture> dropped;
    const std::vector<std::string> kept = gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { facts }, batch, {}, configurations, dropped);
    ASSERT_TRUE((kept == std::vector<std::string>{
        hasMinSubsetN, divSetSubsetN, primeInN, genuinePrime }));
    ASSERT_EQ(dropped.size(), static_cast<std::size_t>(2));
    ASSERT_EQ(dropped[0].conjecture, primeTypeGuard);
    ASSERT_EQ(dropped[0].reason, std::string("unneeded premise (domain-typed) (prime[1,4,5,6,7,12])"));
    ASSERT_EQ(dropped[1].conjecture, enumRelTypeGuard);
    ASSERT_EQ(dropped[1].reason, std::string("unneeded premise (domain-typed) (preorder[1,4,6,9])"));

    // 5a. !headBound safety guard: Stage 2 skips removals that leave a conclusion variable unbound.
    const std::string intervalBoundRow =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](interval[1,4,2,7,9])(>[10](preorder[1,4,10,7])(in[10,9]))))";
    const std::vector<std::string> intervalFacts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])",
        "(in[i2,N])",
        "!(in[nm1,N])",
        "(interval[N,+,i0,i2,set_0_1_2])",
        "(in[i0,set_0_1_2])",
        "(in[i1,set_0_1_2])",
        "(in[i2,set_0_1_2])",
        "!(in[i0,set_empty])",
        "(preorder[N,+,i0,i2])",
        "(preorder[N,+,i1,i2])",
        "(preorder[N,+,i2,i2])",
    };
    const std::string singlePrem =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](preorder[1,4,7,9])(preorder[1,4,2,9])))";
    std::vector<gl::RedundantConjecture> unboundDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { intervalFacts }, { intervalBoundRow, singlePrem }, {}, configurations, unboundDropped)
        == std::vector<std::string>{ intervalBoundRow, singlePrem }));
    ASSERT_TRUE(unboundDropped.empty());

    // 5b. Polymorphic `=` type propagation: `11` and `12` appear only in `=` edges linked to P(1)
    // variable `10`, so replacing `(=[10,11])` emits `(subset[11,1])` (not `(in[11,1])`) and stays refuted.
    const std::string eqSetRow =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9](subset[9,1])(>[10](subset[10,1])(>[11](=[10,11])(>[12](=[11,12])"
        "(>[]!(=[9,10])!(=[9,12])))))))";
    const std::vector<std::string> eqSetFacts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "!(in[nm1,N])",
        "!(in[i0,set_empty])",
        "(in[i0,set_1])",
        "(in[i0,set_2])",
        "(subset[set_empty,N])",
        "(subset[set_empty,set_empty])",
        "(subset[set_empty,set_1])",
        "(subset[set_empty,set_2])",
        "(subset[set_1,N])",
        "(subset[set_1,set_1])",
        "(subset[set_2,N])",
        "(subset[set_2,set_2])",
        "!(subset[set_nm1,N])",
        "(hasMinimum[N,+,set_1])",
        "(hasMinimum[N,+,set_2])",
        "(=[i0,i0])",
        "(=[set_1,set_1])",
        "(=[set_2,set_2])",
        "!(=[set_1,set_2])",
        "!(=[set_2,set_1])",
    };
    std::vector<gl::RedundantConjecture> eqDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { eqSetFacts }, { eqSetRow }, {}, configurations, eqDropped)
        == std::vector<std::string>{ eqSetRow }));
    ASSERT_TRUE(eqDropped.empty());

    // 6. Empty-set gate on headBound == true: subset[S, N] replacement is disabled
    // when empty-set witness is absent, and fires once a complete empty-set witness exists.
    const std::string setLeakRow =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10](divisorSet[1,4,5,7,10,9])(>[11](hasMinimum[1,4,11])(>[]!(subset[9,11])!(subset[11,9])))))";
    const std::vector<std::string> noEmptySetFacts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i2,N])",
        "(subset[set_1,N])",
        "(subset[set_1,set_1])",
        "(subset[set_2,N])",
        "(subset[set_2,set_2])",
        "!(subset[set_1,set_2])",
        "!(subset[set_2,set_1])",
        "!(subset[set_other,N])",
        "!(subset[set_other,set_1])",
        "(subset[set_1,set_other])",
        "(subset[set_big,set_2])",
        "!(subset[set_2,set_big])",
        "!(hasMinimum[N,+,set_big])",
        "(hasMinimum[N,+,set_1])",
        "(hasMinimum[N,+,set_2])",
        "!(hasMinimum[N,+,set_other])",
        "(divisorSet[N,+,*,i2,i2,set_2])",
    };
    std::vector<gl::RedundantConjecture> noEmptyDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { noEmptySetFacts }, { setLeakRow }, {}, configurations, noEmptyDropped)
        == std::vector<std::string>{ setLeakRow }));
    ASSERT_TRUE(noEmptyDropped.empty());

    std::vector<std::string> withEmptySetFacts = noEmptySetFacts;
    withEmptySetFacts.push_back("!(in[i2,set_empty])");
    withEmptySetFacts.push_back("(subset[set_empty,N])");
    withEmptySetFacts.push_back("(subset[set_empty,set_empty])");
    withEmptySetFacts.push_back("(subset[set_empty,set_1])");
    withEmptySetFacts.push_back("(subset[set_empty,set_2])");
    withEmptySetFacts.push_back("(subset[set_empty,set_other])");
    withEmptySetFacts.push_back("(subset[set_empty,set_big])");
    std::vector<gl::RedundantConjecture> withEmptyDropped;
    ASSERT_TRUE(gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { withEmptySetFacts }, { setLeakRow }, {}, configurations, withEmptyDropped).empty());
    ASSERT_EQ(withEmptyDropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(withEmptyDropped[0].reason, std::string("unneeded premise (domain-typed) (divisorSet[1,4,5,7,10,9])"));

    // 7. required_premises protection holds in Stage 2 too.
    const std::vector<gl::RequiredPremiseRule> reqRules = {
        gl::RequiredPremiseRule{ "fold", "sequence", { { 5, 5 }, { 6, 3 }, { 7, 4 } } }
    };
    const std::string row11 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,10,11](in2[9,10,11])"
        "(>[](sequence[1,4,2,9,11])"
        "(>[12](fold[1,3,4,5,11,2,9,12])"
        "(>[](primeseq[1,4,5,6,7,11])(preorder[1,4,10,12]))))))";
    const std::vector<std::string> seqFacts = {
        "(AnchorFTA[N,i0,s,+,*,i1,i2,id])",
        "(in[i0,N])",
        "(in[i1,N])",
        "(in[i2,N])",
        "(in[i3,N])",
        "!(in[nm1,N])",
        "(in2[i0,i1,rel_1])",
        "(sequence[N,+,i0,i0,rel_1])",
        "(fold[N,s,+,*,rel_1,i0,i0,i2])",
        "(primeseq[N,+,*,i1,i2,rel_1])",
        "(preorder[N,+,i1,i2])",
        "(in2[i0,i1,rel_gapped])",
        "!(sequence[N,+,i0,i0,rel_gapped])",
        "(fold[N,s,+,*,rel_gapped,i0,i0,i2])",
        "(primeseq[N,+,*,i1,i2,rel_gapped])",
        "(in2[nm1,i2,rel_nm1])",
        "!(sequence[N,+,i0,nm1,rel_nm1])",
        "(fold[N,s,+,*,rel_nm1,i0,nm1,i1])",
        "(primeseq[N,+,*,i1,i2,rel_nm1])",
        "(in2[i0,i2,rel_0])",
        "(sequence[N,+,i0,i0,rel_0])",
        "(fold[N,s,+,*,rel_0,i0,i0,i1])",
        "!(primeseq[N,+,*,i1,i2,rel_0])",
        "!(preorder[N,+,i1,i0])",
        "!(preorder[N,+,i2,i1])",
        "!(preorder[N,+,i3,i2])",
    };
    std::vector<gl::RedundantConjecture> reqDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { seqFacts }, { row11 }, {}, configurations, reqDropped, reqRules)
        == std::vector<std::string>{ row11 }));
    ASSERT_TRUE(reqDropped.empty());

    // Without required_premises, Stage 1 is refuted on rel_nm1 while Stage 2 drops row11 on sequence.
    std::vector<gl::RedundantConjecture> noReqDropped;
    ASSERT_TRUE(gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { seqFacts }, { row11 }, {}, configurations, noReqDropped).empty());
    ASSERT_EQ(noReqDropped.size(), static_cast<std::size_t>(1));
    ASSERT_EQ(noReqDropped[0].reason, std::string("unneeded premise (domain-typed) (sequence[1,4,2,9,11])"));

    // 7b. Tautology guard under headBound == true: sequence is protected by reqRules,
    // Stage 1 removal of fold is refuted on rel_nm1_ok (9=nm1, !(in[nm1,N])), and
    // Stage 2 replacing fold with (in[9,1]) hits typingAtom == shape.head and stays kept.
    const std::string foldHeadInN =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])"
        "(>[9,11](sequence[1,4,2,9,11])(>[12](fold[1,3,4,5,11,2,9,12])(in[9,1]))))";
    std::vector<std::string> tautFacts = seqFacts;
    tautFacts.push_back("(sequence[N,+,i0,nm1,rel_nm1_ok])");
    std::vector<gl::RedundantConjecture> tautDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { tautFacts }, { foldHeadInN }, {}, configurations, tautDropped, reqRules)
        == std::vector<std::string>{ foldHeadInN }));
    ASSERT_TRUE(tautDropped.empty());

    // 8. Rewritten-chain capacity guard: 63 premises (MAX_RULE_CHAIN_ELEMENTS - 2) plus 2
    // replacement typing atoms would yield 64 premises (66 chain elements > 65), skipped cleanly.
    std::vector<std::string> capChain;
    capChain.push_back("(AnchorFTA[1,2,3,4,5,6,7,8])");
    capChain.push_back("(in3[9,10,11,5])");
    capChain.push_back("!(preorder[1,4,9,11])");
    capChain.push_back("!(preorder[1,4,10,11])");
    for (int v = 12; v <= 71; ++v)
        capChain.push_back("!(preorder[1,4," + std::to_string(v) + ",11])");
    const std::string atCapRow = gl::ImplicationBuilder::reconstructImplicationFullBind(
        capChain, "(preorder[1,4,6,11])");
    std::vector<gl::RedundantConjecture> capDropped;
    ASSERT_TRUE((gl::dropUnneededPremiseConjectures(
        analyzer.ceFactJoin, { facts }, { atCapRow }, {}, configurations, capDropped)
        == std::vector<std::string>{ atCapRow }));
    ASSERT_TRUE(capDropped.empty());
}
