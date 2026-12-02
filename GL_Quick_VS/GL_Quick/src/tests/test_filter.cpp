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
#include "../parameters.hpp"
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
