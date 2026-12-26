/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the shared shot routine of the disintegration
///        package (I-333).
///
/// @details
/// `shootUniversal` fires a universal once on products: the compiler with
/// placeholders, the disintegrator with temporary witnesses or permanent
/// names. The cases pin the matching rules (operator and polarity, fixed
/// arguments, consistent bound variables, the `u_` spelling ignored), the
/// head instantiation, and the cases that fire nothing. The package cases
/// pin what the compiler stores per existence, the frame cases how the
/// disintegrator instantiates a package on a witness path, and the runtime
/// case I1's existence unfolding its shot heads with their history.

#include "../logical_block/disintegration_shots.hpp"
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "compiled_definition_fixture.hpp"
#include "disintegration_processor_fixture.hpp"
#include "runtime_support_fixture.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../memory_infra/steward.hpp"
#include "../prover.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace {
    // 1 MiB pool / 256 KiB block.
    const gl::StaticMemoryConfig kShotTestCfg{ 1 << 20, 1 << 18 };

    /// @brief Run `shootUniversal` and return the heads as strings.
    std::vector<std::string> shoot(gl::ScratchArena& arena, const std::string& rule,
        const std::vector<std::string>& products, std::vector<std::vector<int32_t>>* premises = nullptr) {
        std::vector<gl::StrSpan> spans;
        for (const std::string& product : products) spans.emplace_back(product);
        gl::UniversalShot shots[16];
        const int32_t n = gl::shootUniversal(gl::StrSpan(rule), spans.data(),
            static_cast<int32_t>(spans.size()), arena, shots, 16);
        std::vector<std::string> heads;
        for (int32_t i = 0; i < n; ++i) {
            heads.push_back(shots[i].head.toStdString());
            if (premises != nullptr) {
                std::vector<int32_t> chosen;
                for (int32_t p = 0; p < shots[i].premiseN; ++p) chosen.push_back(shots[i].premiseProduct[p]);
                premises->push_back(chosen);
            }
        }
        return heads;
    }
} // namespace

// divisorSet's membership universal fires on p in D (the I1 shot): the head
// takes p, the other membership fact (of another set) fires nothing.
TEST(disintegration_shots, single_premise_fires_on_the_matching_product) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    std::vector<std::vector<int32_t>> premises;
    const std::vector<std::string> heads = shoot(arena,
        "(>[1](in[1,u_D])(preorder[u_N,u_A,u_2,1]))",
        { "(in[u_q,u_E])", "(in[u_p,u_D])" }, &premises);
    ASSERT_EQ(heads.size(), static_cast<size_t>(1));
    ASSERT_EQ(heads[0], std::string("(preorder[u_N,u_A,u_2,u_p])"));
    ASSERT_EQ(premises[0].size(), static_cast<size_t>(1));
    ASSERT_EQ(premises[0][0], 1);
}

// A universal of ten premises fires like a short one
// (D-1107): each membership premise of the bound
// variable takes the one product of its set, and the shot records all ten.
TEST(disintegration_shots, a_universal_of_ten_premises_fires) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    std::string rule = "(>[1](in[1,u_D0])";
    std::vector<std::string> products;
    for (int32_t k = 1; k < 10; ++k) rule += "(>[](in[1,u_D" + std::to_string(k) + "])";
    rule += "(preorder[u_N,u_A,u_2,1])" + std::string(10, ')');
    for (int32_t k = 9; k >= 0; --k) products.push_back("(in[u_p,u_D" + std::to_string(k) + "])");
    std::vector<std::vector<int32_t>> premises;
    const std::vector<std::string> heads = shoot(arena, rule, products, &premises);
    ASSERT_EQ(heads.size(), static_cast<size_t>(1));
    ASSERT_EQ(heads[0], std::string("(preorder[u_N,u_A,u_2,u_p])"));
    ASSERT_EQ(premises[0].size(), static_cast<size_t>(10));
    for (int32_t k = 0; k < 10; ++k) ASSERT_EQ(premises[0][static_cast<std::size_t>(k)], 9 - k);
}

// A fixed argument of the premise that differs from the product's fires
// nothing.
TEST(disintegration_shots, fixed_argument_mismatch_fires_nothing) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1](in[1,u_D])(preorder[u_N,u_A,u_2,1]))", { "(in[u_q,u_E])" });
    ASSERT_TRUE(heads.empty());
}

// The `u_` spelling is ignored in the comparison: the disintegrator's slot
// witness is a bare token, its enclosing witnesses carry `u_`.
TEST(disintegration_shots, u_prefix_is_ignored_in_the_comparison) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1](in[1,u_D])(preorder[u_N,u_A,u_2,1]))", { "(in[p,D])" });
    ASSERT_EQ(heads.size(), static_cast<size_t>(1));
    ASSERT_EQ(heads[0], std::string("(preorder[u_N,u_A,u_2,p])"));
}

// Two premises bind their shared variables consistently; a product that
// breaks the binding is not used.
TEST(disintegration_shots, two_premises_bind_consistently) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    std::vector<std::vector<int32_t>> premises;
    const std::vector<std::string> heads = shoot(arena,
        "(>[1,2](in3[1,2,u_n,u_m])(>[](in[1,u_S])(foo[1,2])))",
        { "(in3[u_a,u_b,u_n,u_m])", "(in[u_b,u_S])", "(in[u_a,u_S])" }, &premises);
    ASSERT_EQ(heads.size(), static_cast<size_t>(1));
    ASSERT_EQ(heads[0], std::string("(foo[u_a,u_b])"));
    ASSERT_EQ(premises[0][0], 0);
    ASSERT_EQ(premises[0][1], 2);
}

// A bound variable that only the head names cannot be taken: no shot.
TEST(disintegration_shots, head_variable_not_taken_fires_nothing) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1,2](in[1,u_S])(bar[1,2]))", { "(in[u_a,u_S])" });
    ASSERT_TRUE(heads.empty());
}

// Polarity is part of the shape: a negated premise matches a negated
// product only.
TEST(disintegration_shots, negated_premise_matches_a_negated_product_only) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1]!(in[1,u_S])(baz[1]))", { "(in[u_a,u_S])", "!(in[u_b,u_S])" });
    ASSERT_EQ(heads.size(), static_cast<size_t>(1));
    ASSERT_EQ(heads[0], std::string("(baz[u_b])"));
}

// A compound head keeps its own binder; only the universal's variables are
// replaced.
TEST(disintegration_shots, compound_head_keeps_its_own_binder) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1](in[1,u_S])!(>[2](in[2,u_N])!(in3[1,2,u_n,u_m])))", { "(in[u_p,u_S])" });
    ASSERT_EQ(heads.size(), static_cast<size_t>(1));
    ASSERT_EQ(heads[0], std::string("!(>[2](in[2,u_N])!(in3[u_p,2,u_n,u_m]))"));
}

// Every matching product is one shot, in product order.
TEST(disintegration_shots, every_matching_product_is_one_shot_in_order) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1](in[1,u_D])(preorder[u_N,u_A,1,1]))",
        { "(in[u_p,u_D])", "(in[u_r,u_D])" });
    ASSERT_EQ(heads.size(), static_cast<size_t>(2));
    ASSERT_EQ(heads[0], std::string("(preorder[u_N,u_A,u_p,u_p])"));
    ASSERT_EQ(heads[1], std::string("(preorder[u_N,u_A,u_r,u_r])"));
}

// A compound product never matches a flat premise.
TEST(disintegration_shots, compound_product_never_matches) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const std::vector<std::string> heads = shoot(arena,
        "(>[1](in[1,u_D])(preorder[u_N,u_A,u_2,1]))",
        { "(>[1](in[1,u_D])(in[1,u_N]))" });
    ASSERT_TRUE(heads.empty());
}

// I1's existence (the divisor set D of n with a minimum p): divisorSet's three
// membership compacts fire on p in D and attach to the witness of
// hasMinimum's existence; minimum's own compact stays in hasMinimum's package.
TEST(disintegration_package, divisor_set_existence_gets_the_three_membership_shots) {
    gl::tests::ProverFixture ea("FTA");
    std::string expression = "!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))";
    expression = ea.structuralCompiler.compileExpression(expression);
    const std::string name = gl::extractExpressionUniversalSpan(gl::StrSpan(expression)).toStdString();
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const auto& entity = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at(name);
    ASSERT_TRUE(entity.shotsPrepared);
    ASSERT_EQ(entity.shotBinders.size(), std::size_t(2));
    ASSERT_EQ(entity.shotPlaceholders.size(), std::size_t(2));
    ASSERT_EQ(entity.shotBinders[0], entity.signature);
    ASSERT_EQ(entity.shots.size(), std::size_t(3));
    const std::string& p = entity.shotPlaceholders[1];
    const std::string& d = entity.shotPlaceholders[0];
    int lowerBound = 0, upperBounds = 0;
    std::set<std::string> upperOperators;
    for (const auto& shot : entity.shots) {
        ASSERT_EQ(shot.binder, 1);
        ASSERT_EQ(shot.premises.size(), std::size_t(1));
        ASSERT_EQ(shot.premises[0], "(in[" + p + "," + d + "])");
        ASSERT_TRUE(shot.head.rfind("(preorder[", 0) == 0);
        const std::vector<std::string> args = ce::getArgs(shot.head);
        ASSERT_EQ(args.size(), std::size_t(4));
        if (args[3] == p) ++lowerBound;
        if (args[2] == p) { ++upperBounds; upperOperators.insert(args[1]); }
    }
    // 2 <= p, then p <= n over + and p | n over *.
    ASSERT_EQ(lowerBound, 1);
    ASSERT_EQ(upperBounds, 2);
    ASSERT_EQ(upperOperators.size(), std::size_t(2));
}

// hasMinimum's existence carries its own shot: minimum's universal on the
// minimum's membership gives the minimum below itself.
TEST(disintegration_package, has_minimum_gets_its_own_reflexive_shot) {
    gl::tests::ProverFixture ea("FTA");
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const auto& entity = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions).at("hasMinimum");
    ASSERT_TRUE(entity.category == "existence");
    ASSERT_TRUE(entity.shotsPrepared);
    ASSERT_EQ(entity.shotBinders.size(), std::size_t(1));
    ASSERT_EQ(entity.shots.size(), std::size_t(1));
    ASSERT_EQ(entity.shots[0].binder, 0);
    const std::vector<std::string> args = ce::getArgs(entity.shots[0].head);
    ASSERT_EQ(args.size(), std::size_t(4));
    ASSERT_EQ(args[2], entity.shotPlaceholders[0]);
    ASSERT_EQ(args[3], entity.shotPlaceholders[0]);
}

// An existence without internal universals gets an empty, prepared package,
// and a second pass changes nothing.
TEST(disintegration_package, existence_without_universals_gets_an_empty_package) {
    gl::tests::ProverFixture ea("FTA");
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const auto& registry = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    const auto& preorder = registry.at("preorder");
    ASSERT_TRUE(preorder.category == "existence");
    ASSERT_TRUE(preorder.shotsPrepared);
    ASSERT_TRUE(preorder.shots.empty());
    const std::size_t count = registry.size();
    const auto shots = registry.at("hasMinimum").shots.size();
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ASSERT_EQ(registry.size(), count);
    ASSERT_EQ(registry.at("hasMinimum").shots.size(), shots);
    for (const auto& [name, entity] : registry)
        if (entity.category == "existence") ASSERT_TRUE(entity.shotsPrepared);
}

namespace {
    /// @brief A two-binder package owner: `existence90[u_1,u_2]` whose
    ///        witness (placeholder `u_pi_lev_0_1`) encloses the nested
    ///        existence `existence91[u_1,u_pi_lev_0_1]` (binder 1, placeholder
    ///        `u_pi_lev_0_2`).
    gl::StaticLogicalEntity frameOwner() {
        static constexpr char kElem0[] = "(in[pi_lev_0_1,u_1])";
        static constexpr char kElem1[] = "(existence91[u_1,pi_lev_0_1])";
        static constexpr char kBind0[] = "(existence90[u_1,u_2])";
        static constexpr char kBind1[] = "(existence91[u_1,u_pi_lev_0_1])";
        static constexpr char kPh0[] = "u_pi_lev_0_1";
        static constexpr char kPh1[] = "u_pi_lev_0_2";
        static constexpr char kCat[] = "existence";
        static const gl::StrSpan kElements[2] = {
            gl::StrSpan(kElem0, static_cast<int32_t>(sizeof(kElem0) - 1)),
            gl::StrSpan(kElem1, static_cast<int32_t>(sizeof(kElem1) - 1))
        };
        static const gl::StrSpan kBinders[2] = {
            gl::StrSpan(kBind0, static_cast<int32_t>(sizeof(kBind0) - 1)),
            gl::StrSpan(kBind1, static_cast<int32_t>(sizeof(kBind1) - 1))
        };
        static const gl::StrSpan kPlaceholders[2] = {
            gl::StrSpan(kPh0, static_cast<int32_t>(sizeof(kPh0) - 1)),
            gl::StrSpan(kPh1, static_cast<int32_t>(sizeof(kPh1) - 1))
        };
        gl::StaticLogicalEntity owner;
        owner.category = gl::EntityCategory::Existence;
        owner.categoryText = gl::StrSpan(kCat, static_cast<int32_t>(sizeof(kCat) - 1));
        owner.elements = gl::StaticSpan<gl::StrSpan>{ kElements, 2 };
        owner.signature = gl::StrSpan(kBind0, static_cast<int32_t>(sizeof(kBind0) - 1));
        owner.arity = 2;
        owner.shotBinders = gl::StaticSpan<gl::StrSpan>{ kBinders, 2 };
        owner.shotPlaceholders = gl::StaticSpan<gl::StrSpan>{ kPlaceholders, 2 };
        owner.shotsPrepared = true;
        return owner;
    }
} // namespace

// A frame maps the owner's signature to the instance simultaneously and
// spells a filled binder bare as the current one, u_-prefixed otherwise;
// an unfilled binder keeps its placeholder.
TEST(disintegration_frame, instantiates_texts_on_the_path) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const gl::StaticLogicalEntity owner = frameOwner();
    const std::string instance = "(existence90[u_2,u_1])";
    gl::ShotFrame frame;
    gl::bindShotFrame(frame, owner, gl::StrSpan(instance), nullptr);
    ASSERT_EQ(frame.argN, 2);
    ASSERT_TRUE(frame.outer == nullptr);
    const std::string text = "(foo[u_1,u_2,u_pi_lev_0_1,u_pi_lev_0_2])";
    ASSERT_EQ(gl::instantiateShotText(gl::StrSpan(text), frame, -1, arena).toStdString(),
        std::string("(foo[u_2,u_1,u_pi_lev_0_1,u_pi_lev_0_2])"));
    const std::string w = "w";
    frame.binderToken[0] = gl::StrSpan(w);
    ASSERT_EQ(gl::instantiateShotText(gl::StrSpan(text), frame, 0, arena).toStdString(),
        std::string("(foo[u_2,u_1,w,u_pi_lev_0_2])"));
    ASSERT_EQ(gl::instantiateShotText(gl::StrSpan(text), frame, -1, arena).toStdString(),
        std::string("(foo[u_2,u_1,u_w,u_pi_lev_0_2])"));
    const std::string v = "v";
    frame.binderToken[1] = gl::StrSpan(v);
    ASSERT_EQ(gl::instantiateShotText(gl::StrSpan(text), frame, 1, arena).toStdString(),
        std::string("(foo[u_2,u_1,u_w,v])"));
}

// A nested existence fills its binder only below the enclosing witness its
// template names, and only while the binder is unfilled; binder 0 is never
// matched.
TEST(disintegration_frame, nested_binder_matches_below_its_enclosing_witness) {
    gl::GlobalMemoryManager m;
    m.init(kShotTestCfg);
    gl::ScratchArena arena; arena.bind(&m);
    const gl::StaticLogicalEntity owner = frameOwner();
    const std::string instance = "(existence90[u_7,u_8])";
    gl::ShotFrame frame;
    gl::bindShotFrame(frame, owner, gl::StrSpan(instance), nullptr);
    const std::string below = "(existence91[u_7,u_w])";
    ASSERT_EQ(gl::matchShotBinder(frame, gl::StrSpan(below), arena), -1);
    const std::string w = "w";
    frame.binderToken[0] = gl::StrSpan(w);
    ASSERT_EQ(gl::matchShotBinder(frame, gl::StrSpan(below), arena), 1);
    const std::string elsewhere = "(existence91[u_7,u_v])";
    ASSERT_EQ(gl::matchShotBinder(frame, gl::StrSpan(elsewhere), arena), -1);
    ASSERT_EQ(gl::matchShotBinder(frame, gl::StrSpan(instance), arena), -1);
    const std::string x = "x";
    frame.binderToken[1] = gl::StrSpan(x);
    ASSERT_EQ(gl::matchShotBinder(frame, gl::StrSpan(below), arena), -1);
}

// I1's existence disintegrates with its package: p's constituents gain the
// three membership heads and hasMinimum's reflexive head, the heads unfold in
// the same walk (p | n gives a witness d with p * d = n), and the published
// head p | n carries the implication row of its shot: the membership rule
// and p in D.
TEST(disintegration_package, divisor_set_witness_unfolds_its_shot_heads) {
    gl::tests::ProverFixture ea("FTA");
    const std::string compiled =
        ea.structuralCompiler.compileExpression("!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))");
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    const std::map<std::string, std::string> values{
        {"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}};
    for (const std::string& argument : ce::getArgs(compiled)) ASSERT_EQ(values.count(argument), std::size_t(1));
    const std::string source = ce::replaceKeysInString(compiled, values);
    ea.parameters.trackHistory = true;
    gl::Memory memory;
    memory.level = 2;
    memory.nameMap.encode(gl::StrSpan("main", 4));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    int levels[2] = {0, 2};
    gl::DisintProducts output(&arena);
    ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), memory, 0, true,
        gl::StrSpan("main", 4), output, true, false, levels, 2, true);
    std::set<std::string> statements;
    output.statements.forEachSorted([&](gl::StrSpan text, gl::StrSpan) { statements.insert(text.toStdString()); });

    std::string minimum;
    for (const std::string& statement : statements)
        if (statement.rfind("(minimum[1,4,", 0) == 0) {
            ASSERT_TRUE(minimum.empty());
            minimum = statement;
        }
    ASSERT_FALSE(minimum.empty());
    const std::vector<std::string> minimumArgs = ce::getArgs(minimum);
    const std::string& D = minimumArgs[2];
    const std::string& p = minimumArgs[3];
    ASSERT_EQ(statements.count("(preorder[1,4,7," + p + "])"), std::size_t(1));
    ASSERT_EQ(statements.count("(preorder[1,4," + p + ",9])"), std::size_t(1));
    ASSERT_EQ(statements.count("(preorder[1,5," + p + ",9])"), std::size_t(1));
    ASSERT_EQ(statements.count("(preorder[1,4," + p + "," + p + "])"), std::size_t(1));
    int cofactors = 0;
    for (const std::string& statement : statements) {
        if (statement.rfind("(in3[" + p + ",", 0) != 0) continue;
        const std::vector<std::string> args = ce::getArgs(statement);
        if (args[2] == "9" && args[3] == "5" && args[1] != p && values.count(args[1]) == 0) ++cofactors;
    }
    ASSERT_EQ(cofactors, 1);

    int64_t key = 0;
    ASSERT_TRUE(gl::lookupOriginKey(memory.originInterner, "(preorder[1,5," + p + ",9])", "main", key));
    const int32_t originId = memory.exprOriginMap.lookup(key);
    ASSERT_NE(originId, 0);
    int implicationRows = 0;
    for (const auto& row : memory.exprOriginMap.recordsAt(originId)) {
        const auto line = gl::decodeOrigin(row, memory.originInterner);
        if (line.first != "implication") continue;
        ASSERT_EQ(line.second.size(), std::size_t(2));
        ASSERT_TRUE(line.second[0].original.rfind("(>[", 0) == 0);
        ASSERT_TRUE(line.second[0].original.find("(in[") != std::string::npos);
        ASSERT_EQ(line.second[1].original, "(in[" + p + "," + D + "])");
        ASSERT_EQ(line.second[1].validityName, std::string("main"));
        ++implicationRows;
    }
    ASSERT_EQ(implicationRows, 1);
}

// ---------------------------------------------------------------------------
// The lean discover pass (ProverParameters::lean_discover): the discover pass
// of disintegrateExpr2 leaves out the work no later stage reads and hands on
// the same result as the full pass.
// ---------------------------------------------------------------------------

namespace {
    /// @brief Everything one `disintegrateExpr2` call hands on, as text and
    ///        bytes: its return value, every product row in insertion order
    ///        with its source, the block's names, its witness counters and
    ///        the canonical deload bytes of its `LbMemory` (statements, parks,
    ///        admission maps, mail and origin rows).
    struct DisintegrationOutcome {
        bool covered = false;
        std::vector<std::string> products;
        std::vector<std::string> names;
        std::vector<int> counters;
        std::vector<std::vector<char>> dump;
    };

    /// @brief Collect the outcome of one call; @p tag names its dump folder.
    DisintegrationOutcome outcomeOf(bool covered, const gl::DisintProducts& out, gl::Memory& memory,
                                    const std::string& tag) {
        DisintegrationOutcome outcome;
        outcome.covered = covered;
        const gl::DisintPairChannel* channels[] = { &out.implications, &out.statements, &out.relayCompacts,
            &out.orSources, &out.unconditionalOrdis, &out.hypothesisDemands, &out.successorDemands };
        for (int c = 0; c < 7; ++c) {
            const gl::DisintPairChannel& channel = *channels[c];
            outcome.products.push_back("channel " + std::to_string(c));
            for (int32_t k = 0; k < channel.origIds.size(); ++k) {
                std::string row = channel.keys.decode(channel.origIds[k]).toStdString() + " @ "
                    + channel.keys.decode(channel.valIds[k]).toStdString();
                if (k < channel.srcIds.size() && channel.srcIds[k] != 0)
                    row += " <- " + channel.keys.decode(channel.srcIds[k]).toStdString();
                outcome.products.push_back(row);
            }
        }
        for (gl::NameId id = 1; id <= memory.nameMap.nameCount(); ++id)
            outcome.names.push_back(memory.nameMap.decode(id));
        outcome.counters = { memory.startInt, memory.startIntRepl, memory.startIntPi };
        const std::filesystem::path directory = std::filesystem::path(".debug") / ("test_lean_discover_" + tag);
        std::error_code error;
        std::filesystem::remove_all(directory, error);
        std::filesystem::create_directories(directory, error);
        for (const std::string& file : gl::lbdeload::dumpLbMemory(memory.lbMemory, "lean_discover", 0,
                 directory, 1 << 18)) {
            std::ifstream in(directory / file, std::ios::binary);
            outcome.dump.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        }
        return outcome;
    }

    /// @brief Fail at the first difference of two outcomes, printing it.
    void expectSameOutcome(const DisintegrationOutcome& lean, const DisintegrationOutcome& full) {
        ASSERT_EQ(lean.covered, full.covered);
        const std::size_t rows = lean.products.size() < full.products.size()
            ? lean.products.size() : full.products.size();
        for (std::size_t i = 0; i < rows; ++i)
            if (lean.products[i] != full.products[i]) {
                std::printf("lean product %s\nfull product %s\n", lean.products[i].c_str(), full.products[i].c_str());
                break;
            }
        ASSERT_TRUE(lean.products == full.products);
        ASSERT_TRUE(lean.names == full.names);
        ASSERT_TRUE(lean.counters == full.counters);
        ASSERT_EQ(lean.dump.size(), full.dump.size());
        for (std::size_t i = 0; i < lean.dump.size(); ++i) ASSERT_TRUE(lean.dump[i] == full.dump[i]);
    }

    /// @brief Disintegrate @p source once in a fresh block of @p ea, with the
    ///        lean discover pass on or off; @p prepare files demands first.
    template <class Prepare>
    DisintegrationOutcome disintegrateFresh(gl::tests::ProverFixture& ea, const std::string& source,
                                            bool lean, bool forceDeep, const std::string& tag,
                                            Prepare&& prepare) {
        gl::Memory memory;
        memory.level = 2;
        memory.nameMap.encode(gl::StrSpan("main", 4));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        prepare(memory, arena);
        int levels[2] = {0, 2};
        gl::DisintProducts output(&arena);
        const bool covered = ea.disintegrationProcessor.disintegrateExpr2(gl::StrSpan(source), memory, 0,
            forceDeep, gl::StrSpan("main", 4), output, true, false, levels, 2, true);
        DisintegrationOutcome outcome = outcomeOf(covered, output, memory, tag + (lean ? "_lean" : "_full"));
        return outcome;
    }

    /// @brief Compile @p mpl in @p ea and instantiate it with @p values.
    std::string compiledInstance(gl::tests::ProverFixture& ea, const std::string& mpl,
                                 const std::map<std::string, std::string>& values) {
        const std::string compiled = ea.structuralCompiler.compileExpression(mpl);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        for (const std::string& argument : ce::getArgs(compiled)) ASSERT_EQ(values.count(argument), std::size_t(1));
        return ce::replaceKeysInString(compiled, values);
    }

    /// @brief The value of an environment variable, empty when unset.
    std::string environmentValue(const char* name) {
#ifdef _WIN32
        char value[64]{};
        std::size_t required = 0;
        const errno_t status = getenv_s(&required, value, sizeof(value), name);
        ASSERT_EQ(status, 0);
        return required == 0 ? std::string() : std::string(value);
#else
        const char* value = std::getenv(name);
        return value == nullptr ? std::string() : std::string(value);
#endif
    }
} // namespace



// For every FTA entity with contraposition or supporting compacts, the lean
// routine leaves the keys, children and ensure records of the full one, in
// order, and no rule record; the full routine in discover form leaves the
// block alone. A second call on the same collections adds nothing in either:
// every compact has started.
TEST(lean_discover, contraposition_keys_match_the_full_products) {
    gl::tests::ProverFixture ea("FTA");
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    const int startPi = ea.body.startIntPi;
    const int32_t origins = ea.body.exprOriginMap.count();
    int owners = 0;
    int ruleRecords = 0;
    for (const auto& [name, entity] : gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)) {
        ea.definitions.syncStaticImage();
        if (entity.contrapositives.empty() && entity.supportingImplications.empty()) continue;
        ++owners;
        const std::string ownerKey = gl::DefinitionExpansion::removeUPrefixFromArguments(entity.signature);
        gl::CollectedArena full(&arena), lean(&arena);
        gl::NewVarStore fullDefinitions(&arena), leanDefinitions(&arena);
        gl::WitnessMetaStore fullWitnesses(arena), leanWitnesses(arena);
        gl::WorkInstruction fullInstruction(&arena), leanInstruction(&arena);
        for (int round = 0; round < 2; ++round) {
            gl::tests::DisintegrationProcessorFixture::collectContrapositionProducts(ea.disintegrationProcessor,
                gl::StrSpan(entity.signature), gl::StrSpan(ownerKey), ea.body, full, gl::StrSpan("main", 4), false);
            gl::tests::DisintegrationProcessorFixture::collectContrapositionKeys(ea.disintegrationProcessor,
                gl::StrSpan(entity.signature), gl::StrSpan(ownerKey), lean);
            ASSERT_TRUE(gl::tests::DisintegrationProcessorFixture::discoverResultsMatch(full, fullDefinitions,
                fullWitnesses, fullInstruction, lean, leanDefinitions, leanWitnesses, leanInstruction));
        }
        full.forEachKey([&](gl::StrSpan key) { full.forImpls(key, [&](gl::StrSpan, gl::StrSpan) { ++ruleRecords; }); });
        lean.forEachKey([&](gl::StrSpan key) {
            lean.forImpls(key, [&](gl::StrSpan, gl::StrSpan) { ASSERT_TRUE(false); });
        });
    }
    ASSERT_TRUE(owners > 0);
    ASSERT_TRUE(ruleRecords > 0);
    ASSERT_EQ(ea.body.startIntPi, startPi);
    ASSERT_EQ(ea.body.exprOriginMap.count(), origins);
}

// Equal discover results match; a difference in any field that a later stage
// reads (a child record, the key order, a definition element, a slot field,
// the root instruction) does not; an implication record alone does not count.
TEST(lean_discover, results_match_detects_each_difference) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    // variant 0: the base; 1: an extra implication record; 2: another child;
    // 3: another key order; 4: another definition element; 5: another slot
    // kind; 6: another root entity.
    const auto build = [&](int variant, gl::CollectedArena& collected, gl::NewVarStore& definitions,
                           gl::WitnessMetaStore& witnesses, gl::WorkInstruction& instruction) {
        if (variant == 3) collected.ensureKey(gl::StrSpan("(in[b,N])", 9));
        collected.ensureKey(gl::StrSpan("(and1[a,b])", 11));
        collected.insertChild(gl::StrSpan("(and1[a,b])", 11),
            variant == 2 ? gl::StrSpan("(in[c,N])", 9) : gl::StrSpan("(in[a,N])", 9));
        if (variant == 1)
            collected.insertImpl(gl::StrSpan("(and1[a,b])", 11), gl::StrSpan("(>[x](in[x,N])(in[x,M]))", 24),
                gl::StrSpan("main", 4));
        collected.ensureKey(gl::StrSpan("(in[b,N])", 9));
        const int32_t slot = witnesses.append(variant == 5 ? gl::TemporaryWitnessKind::Algebra
            : gl::TemporaryWitnessKind::Integration, 0, 0, 0, gl::StrSpan("(existence1[u_a])", 17), 0, -1);
        witnesses.closeSubtree(slot);
        definitions.addElement(witnesses.token(slot), variant == 4 ? gl::StrSpan("(in[a,M])", 9)
            : gl::StrSpan("(in[a,N])", 9));
        const int32_t start = instruction.elemMark();
        instruction.addElement(gl::StrSpan("(in[u_a,u_N])", 13));
        instruction.commitEntity(gl::StrSpan("existence", 9),
            variant == 6 ? gl::StrSpan("(existence2[u_a])", 17) : gl::StrSpan("(existence1[u_a])", 17),
            gl::StrSpan("", 0), 1, start);
        instruction.setMarkedGoal(gl::StrSpan("(existence1[u_a])", 17));
    };
    gl::CollectedArena baseCollected(&arena);
    gl::NewVarStore baseDefinitions(&arena);
    gl::WitnessMetaStore baseWitnesses(arena);
    gl::WorkInstruction baseInstruction(&arena);
    build(0, baseCollected, baseDefinitions, baseWitnesses, baseInstruction);
    for (int variant = 0; variant <= 6; ++variant) {
        gl::CollectedArena collected(&arena);
        gl::NewVarStore definitions(&arena);
        gl::WitnessMetaStore witnesses(arena);
        gl::WorkInstruction instruction(&arena);
        build(variant, collected, definitions, witnesses, instruction);
        const bool match = gl::tests::DisintegrationProcessorFixture::discoverResultsMatch(baseCollected,
            baseDefinitions, baseWitnesses, baseInstruction, collected, definitions, witnesses, instruction);
        ASSERT_EQ(match, variant <= 1);
    }
}

// A copied instruction reads field for field like its source, and a copy of
// an empty instruction is empty.
TEST(lean_discover, copy_instruction_copies_every_field) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::WorkInstruction source(&arena);
    for (int e = 0; e < 2; ++e) {
        const int32_t start = source.elemMark();
        source.addElement(gl::StrSpan(e == 0 ? "(in[u_a,u_N])" : "(in3[u_a,u_b,u_c,u_m])", e == 0 ? 13 : 22));
        source.addElement(gl::StrSpan("(in[u_b,u_N])", 13));
        source.commitEntity(gl::StrSpan(e == 0 ? "and" : "atomic", e == 0 ? 3 : 6),
            gl::StrSpan(e == 0 ? "(and1[u_a,u_b])" : "(in3[u_a,u_b,u_c,u_m])", e == 0 ? 15 : 22),
            gl::StrSpan("(1)", 3), 2 + e, start);
    }
    source.setMarkedGoal(gl::StrSpan("(and1[u_a,u_b])", 15));
    source.setGoal(gl::StrSpan("(and1[a,b])", 11));
    source.setPathVariables(gl::StrSpan("[a,b]", 5));
    source.forbidden.variables = 6;
    source.forbidden.levels = 2;
    source.forbidden.premiseLevel = 1;
    gl::WorkInstruction copy(&arena);
    gl::tests::DisintegrationProcessorFixture::copyInstruction(source, copy);
    ASSERT_EQ(copy.entityCount(), 2);
    ASSERT_EQ(copy.elemCount(1), 2);
    ASSERT_EQ(copy.elemAt(1, 0).toStdString(), std::string("(in3[u_a,u_b,u_c,u_m])"));
    ASSERT_EQ(copy.arity(1), 3);
    ASSERT_EQ(copy.goal().toStdString(), std::string("(and1[a,b])"));
    ASSERT_EQ(copy.pathVariables().toStdString(), std::string("[a,b]"));
    ASSERT_EQ(copy.forbidden.premiseLevel, 1);
    gl::CollectedArena collected(&arena), otherCollected(&arena);
    gl::NewVarStore definitions(&arena), otherDefinitions(&arena);
    gl::WitnessMetaStore witnesses(arena), otherWitnesses(arena);
    ASSERT_TRUE(gl::tests::DisintegrationProcessorFixture::discoverResultsMatch(collected, definitions,
        witnesses, source, otherCollected, otherDefinitions, otherWitnesses, copy));
    gl::WorkInstruction empty(&arena), emptyCopy(&arena);
    gl::tests::DisintegrationProcessorFixture::copyInstruction(empty, emptyCopy);
    ASSERT_EQ(emptyCopy.entityCount(), 0);
    ASSERT_TRUE(emptyCopy.markedGoal().empty() && emptyCopy.goal().empty() && emptyCopy.pathVariables().empty());
    ASSERT_TRUE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, copy));
    ASSERT_TRUE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(empty, emptyCopy));
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, empty));
    emptyCopy.setGoal(gl::StrSpan("(=[a,b])", 8));
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(empty, emptyCopy));
    gl::WorkInstruction diffMarked(&arena);
    gl::tests::DisintegrationProcessorFixture::copyInstruction(source, diffMarked);
    diffMarked.setMarkedGoal(gl::StrSpan("(in[a,marker])", 14));
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, diffMarked));
    gl::WorkInstruction diffPath(&arena);
    gl::tests::DisintegrationProcessorFixture::copyInstruction(source, diffPath);
    diffPath.setPathVariables(gl::StrSpan("[a,c]", 5));
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, diffPath));
    gl::WorkInstruction diffForbidden(&arena);
    gl::tests::DisintegrationProcessorFixture::copyInstruction(source, diffForbidden);
    diffForbidden.forbidden.premiseLevel = 2;
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, diffForbidden));
    auto makeTwoEntity = [&](gl::WorkInstruction& w, int arity0, const char* elem10) {
        for (int e = 0; e < 2; ++e) {
            const int32_t start = w.elemMark();
            const char* e0 = (e == 0) ? "(in[u_a,u_N])" : elem10;
            w.addElement(gl::StrSpan(e0, static_cast<int32_t>(std::strlen(e0))));
            w.addElement(gl::StrSpan("(in[u_b,u_N])", 13));
            w.commitEntity(gl::StrSpan(e == 0 ? "and" : "atomic", e == 0 ? 3 : 6),
                gl::StrSpan(e == 0 ? "(and1[u_a,u_b])" : "(in3[u_a,u_b,u_c,u_m])", e == 0 ? 15 : 22),
                gl::StrSpan("(1)", 3), e == 0 ? arity0 : 3, start);
        }
        w.setMarkedGoal(gl::StrSpan("(and1[u_a,u_b])", 15));
        w.setGoal(gl::StrSpan("(and1[a,b])", 11));
        w.setPathVariables(gl::StrSpan("[a,b]", 5));
        w.forbidden.variables = 6;
        w.forbidden.levels = 2;
        w.forbidden.premiseLevel = 1;
    };
    gl::WorkInstruction diffArity(&arena);
    makeTwoEntity(diffArity, 3, "(in3[u_a,u_b,u_c,u_m])");
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, diffArity));
    gl::WorkInstruction diffElem(&arena);
    makeTwoEntity(diffElem, 2, "(in3[u_a,u_b,u_d,u_m])");
    ASSERT_FALSE(gl::tests::DisintegrationProcessorFixture::instructionsEqual(source, diffElem));
}

// An existence over two flat facts, parked, admitted through an algebra
// demand, admitted through the integration admission set, and forced: the
// lean and the full discover pass hand on the same statements, parks,
// admission maps, mail and origin rows.
TEST(lean_discover, flat_fact_existence_hands_on_the_same_result) {
    gl::tests::ProverFixture analyzer{"Peano"};
    gl::CompiledDefinitionFixture::operators(analyzer.definitions).clear();
    gl::CompiledDefinitionFixture::operators(analyzer.definitions).insert("in3");
    gl::CompiledDefinitionFixture::compiledExpressions(analyzer.definitions)["existence96"] = gl::LogicalEntity(
        "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
    analyzer.supportingRuleCompiler.compileDisintegrationPackages();
    analyzer.parameters.trackHistory = true;
    const std::string source = "(existence96[1,2,3,4])";
    const std::string marker = "(in3[2,3,marker,4])";
    for (int mode = 0; mode < 4; ++mode) {
        const auto prepare = [&](gl::Memory& memory, gl::ScratchArena& arena) {
            if (mode == 0 || mode == 3) return;
            const int64_t key = gl::mintTemplateKey(memory.templateInterner, memory.nameMap, marker,
                std::string("main"));
            if (mode == 2) {
                memory.overallHashMemory.admissionSetIntegration.mint(key);
                return;
            }
            gl::AdmissionMapValue value;
            value.standardMaxAdmissionDepth = analyzer.parameters.maxIterationNumberVariable;
            value.standardMaxSecondaryNumber = analyzer.parameters.maxNumberSecondaryVariables;
            value.key = { memory.valueInterner.encode("(in3[8,9,10,11])") };
            gl::insertAdmissionValue(memory.overallHashMemory.admissionMap, key, value, memory.valueInterner, arena);
        };
        const std::string tag = "flat_" + std::to_string(mode);
        const DisintegrationOutcome lean = disintegrateFresh(analyzer, source, true, mode == 3, tag, prepare);
        const DisintegrationOutcome full = disintegrateFresh(analyzer, source, false, mode == 3, tag, prepare);
        expectSameOutcome(lean, full);
        ASSERT_TRUE(lean.products.size() > 7);
    }
}

// Existences over compound operator facts (FTA): I1's divisor set with its
// minimum (atomic and compound shot heads in one section), one `fold` fact,
// two chained `fold` facts (the shape of the power of a product: the first
// fact's output is the second's input), and a `sequence` fact (conjunctions
// with contraposition compacts); each parked and forced. The lean and the
// full discover pass hand on the same result.
TEST(lean_discover, compound_operator_existences_hand_on_the_same_result) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    const std::map<std::string, std::string> values{
        {"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"},
        {"f", "10"}, {"g", "11"}, {"k", "12"}, {"r", "13"}};
    const std::vector<std::string> sources{
        compiledInstance(ea, "!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))", values),
        compiledInstance(ea, "!(>[p](fold[N,s,a,m,f,n,k,p])!(in[p,N]))", values),
        compiledInstance(ea, "!(>[p](fold[N,s,a,m,f,n,k,p])!(fold[N,s,a,m,g,n,p,r]))", values),
        "(sequence[1,4,9,12,10])"};
    const auto noDemand = [](gl::Memory&, gl::ScratchArena&) {};
    for (std::size_t i = 0; i < sources.size(); ++i) {
        for (const bool forceDeep : {false, true}) {
            const std::string tag = "compound_" + std::to_string(i) + (forceDeep ? "_forced" : "_parked");
            const DisintegrationOutcome lean = disintegrateFresh(ea, sources[i], true, forceDeep, tag, noDemand);
            const DisintegrationOutcome full = disintegrateFresh(ea, sources[i], false, forceDeep, tag, noDemand);
            expectSameOutcome(lean, full);
            ASSERT_TRUE(lean.products.size() > 7);
        }
    }
}

// ---------------------------------------------------------------------------
// Discover templates (ProverParameters::discovery_templates)
// ---------------------------------------------------------------------------

namespace {
    using TemplateFixture = gl::tests::DisintegrationProcessorFixture;

    /// @brief A span over a string literal or a string that outlives the use.
    gl::StrSpan templateSpan(const std::string& text) {
        return gl::StrSpan(text.data(), static_cast<int32_t>(text.size()));
    }

    /// @brief Disintegrate @p sources in order in one fresh block of @p ea
    ///        bound to a fresh template store (its batch store empty, the
    ///        test thread's slot memo receiving the builds), with discover
    ///        templates on or off; source i fires at generation
    ///        `generations[i % size]`. @p templateCount and @p usableCount
    ///        receive the number of templates the slot memo built and marked
    ///        usable.
    DisintegrationOutcome disintegrateSequence(gl::tests::ProverFixture& ea,
                                               const std::vector<std::pair<std::string, bool>>& sources,
                                               bool templates, bool verify, const std::vector<int>& generations,
                                               const std::string& tag, int32_t& templateCount,
                                               int32_t& usableCount) {
        gl::Memory memory;
        memory.level = 2;
        memory.nameMap.encode(gl::StrSpan("main", 4));
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::DiscoveryTemplateStore store;
        store.open(gl::genScratchArenas().slotCount());
        gl::ScopedDiscoveryTemplates bound(memory, store, templates);
        int levels[2] = {0, 2};
        DisintegrationOutcome all;
        for (std::size_t i = 0; i < sources.size(); ++i) {
            gl::DisintProducts output(&arena);
            const bool covered = ea.disintegrationProcessor.disintegrateExpr2(templateSpan(sources[i].first),
                memory, generations[i % generations.size()], sources[i].second, gl::StrSpan("main", 4), output,
                true, false, levels, 2, true);
            const DisintegrationOutcome one = outcomeOf(covered, output, memory, tag + "_" + std::to_string(i)
                + (templates ? (verify ? "_templates_verify" : "_templates") : "_walk"));
            all.products.push_back(sources[i].first + (covered ? " covered" : " open"));
            all.products.insert(all.products.end(), one.products.begin(), one.products.end());
            all.names = one.names;
            all.counters = one.counters;
            all.dump = one.dump;
        }
        const gl::DiscoveryTemplateMemo& built = store.workerSlotMemo();
        templateCount = built.templates.size();
        usableCount = 0;
        for (int32_t t = 0; t < templateCount; ++t) usableCount += built.templates[t].usable ? 1 : 0;
        return all;
    }

    /// @brief Disintegrate @p sources three ways: two templated legs (second
    ///        argument true then false) and templates off; require the same
    ///        outcome from all three. @p templateCount and @p usableCount
    ///        receive the counts of the second templated leg (equal to the
    ///        first leg's).
    void expectSameSequenceThreeWays(gl::tests::ProverFixture& ea,
                                     const std::vector<std::pair<std::string, bool>>& sources,
                                     const std::vector<int>& generations, const std::string& tag,
                                     int32_t& templateCount, int32_t& usableCount) {
        int32_t verifiedTemplates = 0, verifiedUsable = 0, walkedTemplates = 0, walkedUsable = 0;
        const DisintegrationOutcome verified = disintegrateSequence(ea, sources, true, true, generations, tag,
            verifiedTemplates, verifiedUsable);
        const DisintegrationOutcome templated = disintegrateSequence(ea, sources, true, false, generations, tag,
            templateCount, usableCount);
        const DisintegrationOutcome walked = disintegrateSequence(ea, sources, false, false, generations, tag,
            walkedTemplates, walkedUsable);
        expectSameOutcome(verified, walked);
        expectSameOutcome(templated, walked);
        ASSERT_EQ(verifiedTemplates, templateCount);
        ASSERT_EQ(verifiedUsable, usableCount);
        ASSERT_EQ(walkedTemplates, 0);
    }

    /// @brief Prepare @p instance's root instruction in @p memory and walk its
    ///        lean discover pass into the given stores.
    void prepareAndWalk(gl::tests::ProverFixture& ea, gl::Memory& memory, const std::string& instance,
                        gl::WorkInstruction& root, gl::CollectedArena& collected, gl::NewVarStore& definitions,
                        gl::WitnessMetaStore& witnesses) {
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        const gl::ScratchString prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings,
            templateSpan(instance));
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), root, memory, templateSpan(instance),
            true, nullptr, false);
        TemplateFixture::disintegrateExprCore2(ea.disintegrationProcessor, gl::StrSpan(prefixed), root, memory, 0,
            collected, definitions, gl::StrSpan("main", 4), false, false, nullptr, 0, false, gl::StrSpan(),
            &witnesses);
    }
} // namespace


// A positive flat instance has a key: its core, the pattern of equal
// arguments, the depth, the forced flag and the level; another spelling of
// the same pattern has the same key, anything else another. An instance with
// a negation, a nested argument or an argument the pass itself spells has no
// key.
TEST(discovery_templates, key_reads_the_shape_of_a_flat_instance) {
    char first[256], second[256];
    int32_t firstLength = 0, secondLength = 0;
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
    int32_t positions = 0;
    const auto keyOf = [&](const char* text, int32_t depth, bool forced, int level, char* key, int32_t& length) {
        return TemplateFixture::discoveryTemplateKey(gl::StrSpan(text, static_cast<int32_t>(std::strlen(text))),
            depth, forced, level, key, 256, length, arguments, argumentCount, argumentOf, positions);
    };
    ASSERT_TRUE(keyOf("(existence9[1,4,1,7])", 0, false, 2, first, firstLength));
    ASSERT_EQ(positions, 4);
    ASSERT_EQ(argumentCount, 3);
    ASSERT_EQ(argumentOf[0], 0);
    ASSERT_EQ(argumentOf[1], 1);
    ASSERT_EQ(argumentOf[2], 0);
    ASSERT_EQ(argumentOf[3], 2);
    ASSERT_EQ(arguments[2].toStdString(), std::string("7"));
    const auto same = [&]() {
        return firstLength == secondLength && std::memcmp(first, second, static_cast<std::size_t>(firstLength)) == 0;
    };
    ASSERT_TRUE(keyOf("(existence9[3,it_lev_1_2,3,8])", 0, false, 2, second, secondLength));
    ASSERT_TRUE(same());
    ASSERT_TRUE(keyOf("(existence9[3,5,6,8])", 0, false, 2, second, secondLength));
    ASSERT_FALSE(same());
    ASSERT_TRUE(keyOf("(existence9[1,4,1,7])", 1, false, 2, second, secondLength));
    ASSERT_FALSE(same());
    ASSERT_TRUE(keyOf("(existence9[1,4,1,7])", 0, true, 2, second, secondLength));
    ASSERT_FALSE(same());
    ASSERT_TRUE(keyOf("(existence9[1,4,1,7])", 0, false, 3, second, secondLength));
    ASSERT_TRUE(same());
    ASSERT_TRUE(keyOf("(existence9[1,4,1,7])", 0, false, 0, second, secondLength));
    ASSERT_FALSE(same());
    ASSERT_TRUE(keyOf("(existence8[1,4,1,7])", 0, false, 2, second, secondLength));
    ASSERT_FALSE(same());
    for (const char* none : {"!(existence9[1,4,1,7])", "(existence9[1,(in[a,N]),1,7])", "(existence9[1,u_4,1,7])",
                             "(existence9[1,pi_lev_2_3,1,7])", "(existence9[1,__gl_x,1,7])", "(existence9)",
                             "(existence9[1,,7])"})
        ASSERT_FALSE(keyOf(none, 0, false, 2, second, secondLength));
}

// A generic text compiles into copied bytes, argument steps and pi_lev_
// steps; its other tokens are literals of the template, a literal beginning
// with u_ with its rest. A pi_lev_ step is a whole token pi_lev_<level>_<n> of
// the block's level in canonical decimal: a name of another level, after
// another prefix, with a suffix or a leading zero is a literal, also when its
// number falls into the pass's range. A placeholder beyond the argument
// count, a malformed placeholder, a name of the block's level outside the
// pass's range and such a name after u_ make the text unusable. An instance
// fits a usable template unless an argument equals one of its literals.
TEST(discovery_templates, compiled_text_writes_arguments_and_pi_names) {
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateMemo memo(&arena);
    const std::string text = "(in3[u___gl_template_argument_1,pi_lev_2_40,__gl_template_argument_0,N])";
    ASSERT_TRUE(TemplateFixture::compileDiscoveryTemplateText(memo, templateSpan(text), 0, 2, 2, 38, 4));
    struct Step { int32_t type; int32_t a; std::string literal; };
    const std::vector<Step> expected = {
        {gl::DiscoveryTemplateOp::kLiteral, 0, "(in3[u_"}, {gl::DiscoveryTemplateOp::kArgument, 1, ""},
        {gl::DiscoveryTemplateOp::kLiteral, 0, ",pi_lev_"}, {gl::DiscoveryTemplateOp::kPiName, 2, ""},
        {gl::DiscoveryTemplateOp::kLiteral, 0, ","}, {gl::DiscoveryTemplateOp::kArgument, 0, ""},
        {gl::DiscoveryTemplateOp::kLiteral, 0, ",N])"}};
    ASSERT_EQ(memo.ops.size(), static_cast<int32_t>(expected.size()));
    for (std::size_t s = 0; s < expected.size(); ++s) {
        const gl::DiscoveryTemplateOp step = memo.ops[static_cast<int32_t>(s)];
        ASSERT_EQ(step.type, expected[s].type);
        if (step.type == gl::DiscoveryTemplateOp::kLiteral)
            ASSERT_EQ(text.substr(static_cast<std::size_t>(step.a), static_cast<std::size_t>(step.b)), expected[s].literal);
        else
            ASSERT_EQ(step.a, expected[s].a);
    }
    ASSERT_EQ(memo.opRanges.size(), 1);
    const auto literal = [&](int32_t templateIndex, const char* token) {
        const int32_t id = memo.literalTokens.lookup(gl::StrSpan(token, static_cast<int32_t>(std::strlen(token))));
        return id != 0 && memo.literals.contains(gl::packInt32Pair(templateIndex, id));
    };
    ASSERT_TRUE(literal(0, "in3"));
    ASSERT_TRUE(literal(0, "N"));
    ASSERT_FALSE(literal(0, "pi_lev_2_40"));
    ASSERT_FALSE(literal(0, "__gl_template_argument_0"));
    for (const char* bad : {"(f[__gl_template_argument_2])", "(f[__gl_template_argument_0x])", "(f[x__gl_template_argument_0])",
                            "(f[pi_lev_2_37])", "(f[pi_lev_2_42])", "(f[u_pi_lev_2_39])", "(f[u_pi_lev_2_45])",
                            "(f[pi_lev_3_39])"})
        ASSERT_FALSE(TemplateFixture::compileDiscoveryTemplateText(memo, gl::StrSpan(bad, static_cast<int32_t>(std::strlen(bad))),
            1, 2, 2, 38, 4));
    // Literals: level-0 package placeholder (also after u_), another prefix,
    // a suffix, a leading zero, an incomplete name.
    for (const char* other : {"(f[u_pi_lev_0_39])", "(f[xpi_lev_2_39])", "(f[pi_lev_2_39x])",
                              "(f[pi_lev_2_039])", "(f[pi_lev_02_39])", "(f[pi_lev_2_])", "(f[pi_lev_])",
                              "(f[pi_lev_2])"}) {
        const int32_t opsBefore = memo.ops.size();
        ASSERT_TRUE(TemplateFixture::compileDiscoveryTemplateText(memo,
            gl::StrSpan(other, static_cast<int32_t>(std::strlen(other))), 3, 1, 2, 38, 4));
        ASSERT_EQ(memo.ops.size(), opsBefore + 1);
        ASSERT_EQ(memo.ops[opsBefore].type, gl::DiscoveryTemplateOp::kLiteral);
        const std::string token = std::string(other).substr(3, std::strlen(other) - 5);
        ASSERT_TRUE(literal(3, token.c_str()));
    }
    // The same in-range name of the block's level at level 3 is a step.
    const int32_t opsBefore = memo.ops.size();
    ASSERT_TRUE(TemplateFixture::compileDiscoveryTemplateText(memo, gl::StrSpan("(f[pi_lev_3_39])", 16), 4, 1, 3, 38, 4));
    ASSERT_EQ(memo.ops.size(), opsBefore + 3);
    ASSERT_EQ(memo.ops[opsBefore].type, gl::DiscoveryTemplateOp::kLiteral);
    ASSERT_EQ(memo.ops[opsBefore + 1].type, gl::DiscoveryTemplateOp::kPiName);
    ASSERT_EQ(memo.ops[opsBefore + 1].a, 1);
    ASSERT_EQ(memo.ops[opsBefore + 2].type, gl::DiscoveryTemplateOp::kLiteral);
    ASSERT_FALSE(literal(4, "pi_lev_3_39"));
    ASSERT_TRUE(TemplateFixture::compileDiscoveryTemplateText(memo, gl::StrSpan("(f[u_7])", 8), 2, 1, 2, 38, 4));
    ASSERT_TRUE(literal(2, "u_7"));
    ASSERT_TRUE(literal(2, "7"));
    gl::DiscoveryTemplate usable{};
    usable.usable = true;
    usable.argumentCount = 2;
    memo.templates.push_back(usable);
    gl::DiscoveryTemplate unusable = usable;
    unusable.usable = false;
    memo.templates.push_back(unusable);
    usable.argumentCount = 1;
    memo.templates.push_back(usable);
    const gl::StrSpan plain[2] = {gl::StrSpan("a", 1), gl::StrSpan("b", 1)};
    const gl::StrSpan literalArgument[2] = {gl::StrSpan("N", 1), gl::StrSpan("b", 1)};
    ASSERT_TRUE(TemplateFixture::discoveryTemplateFits(memo, 0, plain, 2));
    ASSERT_FALSE(TemplateFixture::discoveryTemplateFits(memo, 0, literalArgument, 2));
    ASSERT_FALSE(TemplateFixture::discoveryTemplateFits(memo, 1, plain, 2));
    const gl::StrSpan seven[1] = {gl::StrSpan("7", 1)};
    ASSERT_FALSE(TemplateFixture::discoveryTemplateFits(memo, 2, seven, 1));
    ASSERT_TRUE(TemplateFixture::discoveryTemplateFits(memo, 2, plain, 1));
}

// The template built from one instance of a shape (two chained `fold`
// facts, FTA) gives the walk of another instance: built, it leaves the
// block's counter alone and starts usable immediately; instantiated with the
// other instance's arguments and counter it matches that instance's walk;
// through the bound memo the third and fourth instances reuse it directly, and
// a new shape builds its own.
TEST(discovery_templates, template_of_a_shape_gives_the_walk_of_another_instance) {
    gl::tests::ProverFixture ea("FTA");
    const std::string mpl = "!(>[p](fold[N,s,a,m,f,n,k,p])!(fold[N,s,a,m,g,n,p,r]))";
    const std::string first = compiledInstance(ea, mpl,
        {{"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", "10"}, {"n", "9"}, {"g", "11"}, {"k", "12"}, {"r", "13"}});
    const std::string second = compiledInstance(ea, mpl,
        {{"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", "20"}, {"n", "21"}, {"g", "22"}, {"k", "23"}, {"r", "24"}});
    const std::string third = compiledInstance(ea, mpl,
        {{"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", "30"}, {"n", "31"}, {"g", "32"}, {"k", "33"}, {"r", "34"}});
    const std::string fourth = compiledInstance(ea, mpl,
        {{"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", "40"}, {"n", "41"}, {"g", "42"}, {"k", "43"}, {"r", "44"}});
    gl::Memory memory;
    memory.level = 2;
    memory.nameMap.encode(gl::StrSpan("main", 4));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateMemo memo(&arena);
    char key[256];
    int32_t keyLength = 0;
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
    int32_t positions = 0;
    ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(first), 0, false, memory.level, key, 256,
        keyLength, arguments, argumentCount, argumentOf, positions));
    const std::size_t open = first.find('[');
    const int startPi = memory.startIntPi;
    const int32_t index = TemplateFixture::buildDiscoveryTemplate(ea.disintegrationProcessor, memo,
        gl::StrSpan(key, keyLength), gl::StrSpan(first.data() + 1, static_cast<int32_t>(open) - 1), argumentOf,
        positions, argumentCount, memory, 0, gl::StrSpan("main", 4), 0, false, startPi);
    ASSERT_EQ(index, 0);
    ASSERT_EQ(memory.startIntPi, startPi);
    const gl::DiscoveryTemplate entry = memo.templates[0];
    ASSERT_TRUE(entry.usable);
    ASSERT_TRUE(entry.recordCount > 7 && entry.slotCount > 0 && entry.definitionCount > 0);
    // The second instance's walk and the template with its arguments.
    ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(second), 0, false, memory.level, key, 256,
        keyLength, arguments, argumentCount, argumentOf, positions));
    ASSERT_EQ(memo.find(gl::StrSpan(key, keyLength)), 0);
    ASSERT_TRUE(TemplateFixture::discoveryTemplateFits(memo, 0, arguments, argumentCount));
    const int secondPi = memory.startIntPi;
    gl::WorkInstruction root(&arena);
    gl::CollectedArena walked(&arena), instantiated(&arena);
    gl::NewVarStore walkedDefinitions(&arena), instantiatedDefinitions(&arena);
    gl::WitnessMetaStore walkedWitnesses(arena), instantiatedWitnesses(arena);
    prepareAndWalk(ea, memory, second, root, walked, walkedDefinitions, walkedWitnesses);
    ASSERT_EQ(memory.startIntPi - secondPi, entry.prepareDelta + entry.discoverDelta);
    TemplateFixture::instantiateDiscoveryTemplate(memo, 0, arguments, memory.level, secondPi, 0, instantiated,
        instantiatedDefinitions, instantiatedWitnesses);
    ASSERT_TRUE(TemplateFixture::discoverResultsMatch(walked, walkedDefinitions, walkedWitnesses, root,
        instantiated, instantiatedDefinitions, instantiatedWitnesses, root));
    // Through the bound memo (beside an empty batch store): a hit for the
    // third instance, a miss for a new shape.
    gl::DiscoveryTemplateMemo emptyBatch(&arena);
    memory.discoveryTemplates = &memo;
    memory.discoveryTemplateBatch = &emptyBatch;
    for (const std::string& instance : {third, fourth, std::string("(sequence[1,4,9,12,10])")}) {
        const int piBase = memory.startIntPi;
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        const gl::ScratchString prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings,
            templateSpan(instance));
        gl::WorkInstruction instanceRoot(&arena), walkRoot(&arena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), instanceRoot, memory,
            templateSpan(instance), true, nullptr, false);
        TemplateFixture::copyInstruction(instanceRoot, walkRoot);
        const int afterPrepare = memory.startIntPi;
        gl::CollectedArena collected(&arena), walkCollected(&arena);
        gl::NewVarStore definitions(&arena), walkDefinitions(&arena);
        gl::WitnessMetaStore witnesses(arena), walkWitnesses(arena);
        const int32_t templatesBefore = memo.templates.size();
        TemplateFixture::discoverThroughTemplates(ea.disintegrationProcessor, templateSpan(instance),
            gl::StrSpan(prefixed), instanceRoot, memory, 0, gl::StrSpan("main", 4), 0, false, piBase, collected,
            definitions, witnesses);
        const int afterDiscover = memory.startIntPi;
        const bool shapeOfFirst = instance == third || instance == fourth;
        ASSERT_EQ(memo.templates.size(), templatesBefore + (shapeOfFirst ? 0 : 1));
        ASSERT_TRUE(memo.templates[shapeOfFirst ? 0 : templatesBefore].usable);
        memory.startIntPi = afterPrepare;
        TemplateFixture::disintegrateExprCore2(ea.disintegrationProcessor, gl::StrSpan(prefixed), walkRoot, memory,
            0, walkCollected, walkDefinitions, gl::StrSpan("main", 4), false, false, nullptr, 0, false,
            gl::StrSpan(), &walkWitnesses);
        ASSERT_EQ(memory.startIntPi, afterDiscover);
        ASSERT_TRUE(TemplateFixture::discoverResultsMatch(collected, definitions, witnesses, instanceRoot,
            walkCollected, walkDefinitions, walkWitnesses, walkRoot));
    }
    memory.discoveryTemplates = nullptr;
    memory.discoveryTemplateBatch = nullptr;
}

// The token helpers of the templates: the separators are the brackets,
// parentheses, commas and `!`; the argument placeholder's prefix starts with
// `__gl_`; decimals are written most significant digit first, 0 and
// INT32_MAX included.
TEST(discovery_templates, token_helpers_split_spell_and_count) {
    for (const char c : {'[', ']', '(', ')', ',', '!'}) ASSERT_TRUE(gl::templateSeparator(c));
    for (const char c : {'a', '_', '0', ' ', '-', 'u'}) ASSERT_FALSE(gl::templateSeparator(c));
    const gl::StrSpan prefix = gl::templateArgumentPrefix();
    ASSERT_EQ(prefix.toStdString(), std::string("__gl_template_argument_"));
    char digits[12];
    const auto decimal = [&](int64_t value) {
        const int32_t n = gl::templateDecimal(value, digits);
        return std::string(digits, static_cast<std::size_t>(n));
    };
    ASSERT_EQ(decimal(0), std::string("0"));
    ASSERT_EQ(decimal(7), std::string("7"));
    ASSERT_EQ(decimal(40), std::string("40"));
    ASSERT_EQ(decimal(1000), std::string("1000"));
    ASSERT_EQ(decimal(INT32_MAX), std::string("2147483647"));
}

// An unusable template through discoverThroughTemplates: an instance of its
// shape runs the walk (the template is never instantiated), the result and
// the block's counter are the walk's and the template stays unusable; with
// the template usable again, subsequent instances reuse it directly.
TEST(discovery_templates, unusable_template_walks) {
    gl::tests::ProverFixture ea("FTA");
    const std::string mpl = "!(>[p](fold[N,s,a,m,f,n,k,p])!(fold[N,s,a,m,g,n,p,r]))";
    std::vector<std::string> instances;
    for (const int base : {10, 20, 30, 40})
        instances.push_back(compiledInstance(ea, mpl,
            {{"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", std::to_string(base)},
             {"n", std::to_string(base + 1)}, {"g", std::to_string(base + 2)}, {"k", std::to_string(base + 3)},
             {"r", std::to_string(base + 4)}}));
    gl::Memory memory;
    memory.level = 2;
    memory.nameMap.encode(gl::StrSpan("main", 4));
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateMemo memo(&arena);
    char key[256];
    int32_t keyLength = 0;
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
    int32_t positions = 0;
    ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(instances[0]), 0, false, memory.level, key, 256,
        keyLength, arguments, argumentCount, argumentOf, positions));
    const std::size_t open = instances[0].find('[');
    ASSERT_EQ(TemplateFixture::buildDiscoveryTemplate(ea.disintegrationProcessor, memo, gl::StrSpan(key, keyLength),
        gl::StrSpan(instances[0].data() + 1, static_cast<int32_t>(open) - 1), argumentOf, positions, argumentCount,
        memory, 0, gl::StrSpan("main", 4), 0, false, memory.startIntPi), 0);
    gl::DiscoveryTemplate entry = memo.templates[0];
    ASSERT_TRUE(entry.usable);
    entry.usable = false;
    memo.templates.setAt(0, entry);
    gl::DiscoveryTemplateMemo emptyBatch(&arena);
    memory.discoveryTemplates = &memo;
    memory.discoveryTemplateBatch = &emptyBatch;
    for (std::size_t i = 1; i < instances.size(); ++i) {
        if (i == 2) {
            entry.usable = true;
            memo.templates.setAt(0, entry);
        }
        const std::string& instance = instances[i];
        const int piBase = memory.startIntPi;
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        const gl::ScratchString prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings,
            templateSpan(instance));
        gl::WorkInstruction instanceRoot(&arena), walkRoot(&arena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), instanceRoot, memory,
            templateSpan(instance), true, nullptr, false);
        TemplateFixture::copyInstruction(instanceRoot, walkRoot);
        const int afterPrepare = memory.startIntPi;
        gl::CollectedArena collected(&arena), walkCollected(&arena);
        gl::NewVarStore definitions(&arena), walkDefinitions(&arena);
        gl::WitnessMetaStore witnesses(arena), walkWitnesses(arena);
        TemplateFixture::discoverThroughTemplates(ea.disintegrationProcessor, templateSpan(instance),
            gl::StrSpan(prefixed), instanceRoot, memory, 0, gl::StrSpan("main", 4), 0, false, piBase, collected,
            definitions, witnesses);
        const int afterDiscover = memory.startIntPi;
        ASSERT_EQ(memo.templates.size(), 1);
        ASSERT_EQ(memo.templates[0].usable, i >= 2);
        memory.startIntPi = afterPrepare;
        TemplateFixture::disintegrateExprCore2(ea.disintegrationProcessor, gl::StrSpan(prefixed), walkRoot, memory,
            0, walkCollected, walkDefinitions, gl::StrSpan("main", 4), false, false, nullptr, 0, false,
            gl::StrSpan(), &walkWitnesses);
        ASSERT_EQ(memory.startIntPi, afterDiscover);
        ASSERT_TRUE(TemplateFixture::discoverResultsMatch(collected, definitions, witnesses, instanceRoot,
            walkCollected, walkDefinitions, walkWitnesses, walkRoot));
    }
    memory.discoveryTemplates = nullptr;
    memory.discoveryTemplateBatch = nullptr;
}

// Disintegrations of several instances per shape in one block, with the
// absorb memo bound and the instances firing at several generations (-1, 0
// and others): compound operator existences (FTA: two chained `fold` facts in
// two spellings and with two equal arguments, I1's divisor set with its
// minimum, a `sequence` fact), each parked and forced, and a flat fact
// existence (Peano) whose first instance has an argument equal to a literal
// of its template (it walks, later instances reuse the template), in
// three more spellings, one with equal arguments. With discover templates on
// (both templated legs) and without templates, the block hands on the same
// statements, parks, admission maps, mail, origin rows, names and counters;
// with templates the memo holds one usable template per shape.
TEST(discovery_templates, instances_of_one_shape_leave_the_same_block) {
    {
        gl::tests::ProverFixture ea("FTA");
        ea.parameters.trackHistory = true;
        const std::map<std::string, std::string> base{
            {"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"},
            {"f", "10"}, {"g", "11"}, {"k", "12"}, {"r", "13"}};
        std::map<std::string, std::string> other = base;
        other["f"] = "20"; other["n"] = "21"; other["g"] = "22"; other["k"] = "23"; other["r"] = "24"; other["t"] = "25";
        std::map<std::string, std::string> equal = other;
        equal["r"] = equal["k"];
        const std::string chain = "!(>[p](fold[N,s,a,m,f,n,k,p])!(fold[N,s,a,m,g,n,p,r]))";
        const std::string divisors = "!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))";
        std::vector<std::pair<std::string, bool>> sources;
        for (const bool forced : {false, true}) {
            sources.push_back({compiledInstance(ea, chain, base), forced});
            sources.push_back({compiledInstance(ea, chain, other), forced});
            sources.push_back({compiledInstance(ea, chain, equal), forced});
            sources.push_back({compiledInstance(ea, chain, base), forced});
            sources.push_back({compiledInstance(ea, divisors, base), forced});
            sources.push_back({compiledInstance(ea, divisors, other), forced});
            sources.push_back({"(sequence[1,4,9,12,10])", forced});
            sources.push_back({"(sequence[1,4,21,23,20])", forced});
        }
        int32_t withTemplates = 0, usable = 0;
        expectSameSequenceThreeWays(ea, sources, {3, -1, 0, 6, 2}, "templates_fta", withTemplates, usable);
        ASSERT_TRUE(withTemplates > 0 && withTemplates < static_cast<int32_t>(sources.size()));
        ASSERT_EQ(usable, withTemplates);
    }
    {
        gl::tests::ProverFixture ea{"Peano"};
        gl::CompiledDefinitionFixture::operators(ea.definitions).clear();
        gl::CompiledDefinitionFixture::operators(ea.definitions).insert("in3");
        gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity(
            "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
        ea.supportingRuleCompiler.compileDisintegrationPackages();
        ea.parameters.trackHistory = true;
        // `in3` is a literal of the shape's template (the core of an element).
        const std::vector<std::pair<std::string, bool>> sources{
            {"(existence96[in3,6,7,8])", false}, {"(existence96[1,2,3,4])", false},
            {"(existence96[5,6,7,8])", false}, {"(existence96[5,6,6,8])", false},
            {"(existence96[9,2,3,4])", true}, {"(existence96[1,6,7,4])", true}};
        int32_t withTemplates = 0, usable = 0;
        expectSameSequenceThreeWays(ea, sources, {4, 4, 9, 0, -1, 2}, "templates_flat", withTemplates, usable);
        ASSERT_EQ(withTemplates, 3);
        ASSERT_EQ(usable, withTemplates);
    }
}

// The guard binds the batch store and the calling thread's slot memo to an
// unbound block and unbinds both on exit; a disabled guard binds nothing.
// A thread outside the pool (core id -1) has the store's last slot, a worker
// its own. (The statement drains of one block do not nest, so a guard never
// meets a bound block: asserted.) A store has no slot memo before `open` and
// one per slot after it. A memo finds a key's template by the key's id, and
// misses an unknown key.
TEST(discovery_templates, guard_binds_the_batch_store_and_the_worker_slot_memo) {
    gl::Memory memory;
    gl::DiscoveryTemplateStore store;
    ASSERT_EQ(store.slotCount(), 0u);
    store.open(3);
    ASSERT_EQ(store.slotCount(), 3u);
    const int savedCore = gl::WorkerContext::coreId();
    gl::WorkerContext::setCoreId(-1);
    {
        gl::ScopedDiscoveryTemplates disabled(memory, store, false);
        ASSERT_TRUE(memory.discoveryTemplates == nullptr && memory.discoveryTemplateBatch == nullptr);
        ASSERT_FALSE(disabled.active);
    }
    {
        gl::ScopedDiscoveryTemplates outer(memory, store, true);
        ASSERT_TRUE(outer.active);
        ASSERT_TRUE(memory.discoveryTemplates == &store.slotMemo(2) && outer.slot == &store.slotMemo(2));
        ASSERT_TRUE(memory.discoveryTemplateBatch == &store.batch() && outer.batch == &store.batch());
        ASSERT_TRUE(&store.workerSlotMemo() == &store.slotMemo(2));
        ASSERT_EQ(outer.slot->find(gl::StrSpan("k", 1)), -1);
        outer.slot->keys.mint(gl::StrSpan("j", 1));
        outer.slot->keys.mint(gl::StrSpan("k", 1));
        ASSERT_EQ(outer.slot->find(gl::StrSpan("k", 1)), 1);
        ASSERT_EQ(outer.slot->find(gl::StrSpan("j", 1)), 0);
    }
    ASSERT_TRUE(memory.discoveryTemplates == nullptr && memory.discoveryTemplateBatch == nullptr);
    gl::WorkerContext::setCoreId(1);
    {
        gl::ScopedDiscoveryTemplates worker(memory, store, true);
        ASSERT_TRUE(memory.discoveryTemplates == &store.slotMemo(1));
        ASSERT_TRUE(&store.workerSlotMemo() == &store.slotMemo(1));
    }
    gl::WorkerContext::setCoreId(savedCore);
    ASSERT_TRUE(memory.discoveryTemplates == nullptr && memory.discoveryTemplateBatch == nullptr);
}

namespace {
    /// @brief The chained `fold` facts of FTA as one existence instance whose
    ///        arguments start at @p base: one shape for every base.
    std::string foldChainInstance(gl::tests::ProverFixture& ea, int base) {
        return compiledInstance(ea, "!(>[p](fold[N,s,a,m,f,n,k,p])!(fold[N,s,a,m,g,n,p,r]))",
            {{"N", "1"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", std::to_string(base)},
             {"n", std::to_string(base + 1)}, {"g", std::to_string(base + 2)}, {"k", std::to_string(base + 3)},
             {"r", std::to_string(base + 4)}});
    }

    /// @brief Build the template of @p instance's shape (depth 0, not
    ///        forced) into @p memo at @p memory's level and counter; @p key
    ///        receives the shape key's bytes. Returns the template's index.
    int32_t buildTemplateOf(gl::tests::ProverFixture& ea, gl::DiscoveryTemplateMemo& memo, gl::Memory& memory,
                            const std::string& instance, std::string& key) {
        char bytes[256];
        int32_t length = 0;
        gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
        int32_t argumentCount = 0;
        int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
        int32_t positions = 0;
        ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(instance), 0, false, memory.level, bytes, 256,
            length, arguments, argumentCount, argumentOf, positions));
        key.assign(bytes, static_cast<std::size_t>(length));
        const std::size_t open = instance.find('[');
        return TemplateFixture::buildDiscoveryTemplate(ea.disintegrationProcessor, memo, gl::StrSpan(bytes, length),
            gl::StrSpan(instance.data() + 1, static_cast<int32_t>(open) - 1), argumentOf, positions, argumentCount,
            memory, 0, gl::StrSpan("main", 4), 0, false, memory.startIntPi);
    }

    /// @brief Set the flags of template @p index of @p memo.
    void setTemplateFlags(gl::DiscoveryTemplateMemo& memo, int32_t index, bool usable) {
        gl::DiscoveryTemplate entry = memo.templates[index];
        entry.usable = usable;
        memo.templates.setAt(index, entry);
    }

    /// @brief Run @p instance's lean discover pass through the templates
    ///        bound to @p memory (root preparation, then
    ///        `discoverThroughTemplates`) and require the walk's result and
    ///        counter: the same instance is walked again from the same
    ///        counter and compared.
    void discoverAndCompareWithWalk(gl::tests::ProverFixture& ea, gl::Memory& memory, const std::string& instance) {
        gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        const int piBase = memory.startIntPi;
        const gl::ScratchString prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings,
            templateSpan(instance));
        gl::WorkInstruction instanceRoot(&arena), walkRoot(&arena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), instanceRoot, memory,
            templateSpan(instance), true, nullptr, false);
        TemplateFixture::copyInstruction(instanceRoot, walkRoot);
        const int afterPrepare = memory.startIntPi;
        gl::CollectedArena collected(&arena), walkCollected(&arena);
        gl::NewVarStore definitions(&arena), walkDefinitions(&arena);
        gl::WitnessMetaStore witnesses(arena), walkWitnesses(arena);
        TemplateFixture::discoverThroughTemplates(ea.disintegrationProcessor, templateSpan(instance),
            gl::StrSpan(prefixed), instanceRoot, memory, 0, gl::StrSpan("main", 4), 0, false, piBase, collected,
            definitions, witnesses);
        const int afterDiscover = memory.startIntPi;
        memory.startIntPi = afterPrepare;
        TemplateFixture::disintegrateExprCore2(ea.disintegrationProcessor, gl::StrSpan(prefixed), walkRoot, memory,
            0, walkCollected, walkDefinitions, gl::StrSpan("main", 4), false, false, nullptr, 0, false,
            gl::StrSpan(), &walkWitnesses);
        ASSERT_EQ(memory.startIntPi, afterDiscover);
        ASSERT_TRUE(TemplateFixture::discoverResultsMatch(collected, definitions, witnesses, instanceRoot,
            walkCollected, walkDefinitions, walkWitnesses, walkRoot));
    }

    /// @brief A fresh block of level 2 with the scope `main`.
    void freshLevelTwoBlock(gl::Memory& memory) {
        memory.level = 2;
        memory.nameMap.encode(gl::StrSpan("main", 4));
    }
} // namespace

// (a) copyDiscoveryTemplate and DiscoveryTemplateStore::adopt
// (D-1110): the batch store already holds a
// `sequence` template, and a memo of its own a divisor-set template, so no
// remap is the identity. The first instance of the chained `fold` shape
// builds its template in the test thread's slot memo (a template
// with literal tokens and `pi_lev_` names). The copy at index 1 of the other
// memo and the adopted template at index 1 of the batch store give another
// instance the same collection, definitions, witness slots and names as the
// slot memo did, at another counter and generation; the entry's flags, counts
// and name counts travel, its column ranges and literal run move, and the
// literal tokens travel: an argument equal to one keeps the instance off
// every copy. The adoption reports one template and the blocks it saw.
TEST(discovery_templates, adoption_copies_a_template_faithfully) {
    gl::tests::ProverFixture ea("FTA");
    const std::string first = foldChainInstance(ea, 10);
    const std::string second = foldChainInstance(ea, 20);
    const std::string divisors = compiledInstance(ea, "!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))",
        {{"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}});
    gl::Memory memory;
    freshLevelTwoBlock(memory);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    gl::DiscoveryTemplateMemo& slot = store.workerSlotMemo();
    std::string sequenceKey, divisorsKey;
    ASSERT_EQ(buildTemplateOf(ea, slot, memory, "(sequence[1,4,9,12,10])", sequenceKey), 0);
    setTemplateFlags(slot, 0, slot.templates[0].usable);
    ASSERT_EQ(store.adopt().adopted, 1);
    {
        gl::ScopedDiscoveryTemplates bound(memory, store, true);
        discoverAndCompareWithWalk(ea, memory, first);
    }
    ASSERT_EQ(slot.templates.size(), 1);
    const gl::DiscoveryTemplate built = slot.templates[0];
    ASSERT_TRUE(built.usable && built.prepareDelta + built.discoverDelta > 0);
    std::string literalToken;
    int32_t literalCount = 0;
    for (int32_t id = 1; id <= slot.literals.count(); ++id) {
        const int64_t literal = slot.literals.keyAt(id);
        if (static_cast<int32_t>(static_cast<uint64_t>(literal) >> 32) != 0) continue;
        ++literalCount;
        if (literalToken.empty())
            literalToken = gl::StrSpan(slot.literalTokens.keyAt(static_cast<int32_t>(static_cast<uint32_t>(literal))))
                .toStdString();
    }
    ASSERT_TRUE(literalCount > 0 && !literalToken.empty());
    ASSERT_EQ(built.literalBegin, 1);
    ASSERT_EQ(built.literalCount, literalCount);
    char key[256];
    int32_t keyLength = 0;
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
    int32_t positions = 0;
    ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(second), 0, false, memory.level, key, 256,
        keyLength, arguments, argumentCount, argumentOf, positions));
    const gl::StrSpan shape(key, keyLength);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateMemo copy(&arena);
    ASSERT_EQ(buildTemplateOf(ea, copy, memory, divisors, divisorsKey), 0);
    ASSERT_EQ(gl::copyDiscoveryTemplate(slot, 0, copy), 1);
    ASSERT_EQ(slot.find(shape), 0);
    ASSERT_EQ(copy.find(shape), 1);
    gl::WorkInstruction root(&arena);
    gl::CollectedArena fromSlot(&arena), fromCopy(&arena), fromBatch(&arena);
    gl::NewVarStore slotDefinitions(&arena), copyDefinitions(&arena), batchDefinitions(&arena);
    gl::WitnessMetaStore slotWitnesses(arena), copyWitnesses(arena), batchWitnesses(arena);
    TemplateFixture::instantiateDiscoveryTemplate(slot, 0, arguments, memory.level, 40, 3, fromSlot, slotDefinitions,
        slotWitnesses);
    TemplateFixture::instantiateDiscoveryTemplate(copy, 1, arguments, memory.level, 40, 3, fromCopy, copyDefinitions,
        copyWitnesses);
    const gl::DiscoveryTemplateAdoption adoption = store.adopt();
    ASSERT_EQ(adoption.adopted, 1);
    ASSERT_EQ(adoption.batchTemplates, 2);
    ASSERT_TRUE(adoption.batchBlocks > 0 && adoption.slotBlocks > 0);
    const gl::DiscoveryTemplateMemo& batch = store.batch();
    ASSERT_EQ(batch.find(gl::StrSpan(sequenceKey)), 0);
    ASSERT_EQ(batch.find(shape), 1);
    TemplateFixture::instantiateDiscoveryTemplate(batch, 1, arguments, memory.level, 40, 3, fromBatch, batchDefinitions,
        batchWitnesses);
    ASSERT_TRUE(TemplateFixture::discoverResultsMatch(fromSlot, slotDefinitions, slotWitnesses, root, fromCopy,
        copyDefinitions, copyWitnesses, root));
    ASSERT_TRUE(TemplateFixture::discoverResultsMatch(fromSlot, slotDefinitions, slotWitnesses, root, fromBatch,
        batchDefinitions, batchWitnesses, root));
    for (const gl::DiscoveryTemplate moved : { copy.templates[1], batch.templates[1] }) {
        ASSERT_TRUE(moved.usable == built.usable);
        ASSERT_EQ(moved.argumentCount, built.argumentCount);
        ASSERT_EQ(moved.textCount, built.textCount);
        ASSERT_EQ(moved.recordCount, built.recordCount);
        ASSERT_EQ(moved.slotCount, built.slotCount);
        ASSERT_EQ(moved.definitionCount, built.definitionCount);
        ASSERT_EQ(moved.prepareDelta, built.prepareDelta);
        ASSERT_EQ(moved.discoverDelta, built.discoverDelta);
        ASSERT_EQ(moved.literalCount, built.literalCount);
        ASSERT_TRUE(moved.textBegin > 0 && moved.literalBegin > 1);
    }
    ASSERT_TRUE(TemplateFixture::discoveryTemplateFits(copy, 1, arguments, argumentCount));
    ASSERT_TRUE(TemplateFixture::discoveryTemplateFits(batch, 1, arguments, argumentCount));
    gl::StrSpan literalArguments[gl::ExecutionParameters::MAX_ARITY];
    for (int32_t a = 0; a < argumentCount; ++a) literalArguments[a] = arguments[a];
    literalArguments[0] = templateSpan(literalToken);
    ASSERT_FALSE(TemplateFixture::discoveryTemplateFits(copy, 1, literalArguments, argumentCount));
    ASSERT_FALSE(TemplateFixture::discoveryTemplateFits(batch, 1, literalArguments, argumentCount));
}

// (b) The lookup order of discoverThroughTemplates
// (D-1110): with the chained `fold` shape in
// the batch store, an instance of it takes the batch store's template and an
// instance whose argument equals a literal of the template walks; neither
// builds the shape again in the slot memo, and both give the walk's result
// and counter.
TEST(discovery_templates, the_batch_store_is_asked_before_the_slot_memo) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory memory;
    freshLevelTwoBlock(memory);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    gl::DiscoveryTemplateMemo& slot = store.workerSlotMemo();
    {
        gl::ScopedDiscoveryTemplates bound(memory, store, true);
        discoverAndCompareWithWalk(ea, memory, foldChainInstance(ea, 10));
    }
    ASSERT_EQ(store.adopt().adopted, 1);
    ASSERT_EQ(slot.templates.size(), 0);
    {
        gl::ScopedDiscoveryTemplates bound(memory, store, true);
        discoverAndCompareWithWalk(ea, memory, foldChainInstance(ea, 20));
        ASSERT_EQ(slot.templates.size(), 0);
        // `fold` is a literal of the template: the instance walks.
        const std::string literal = compiledInstance(ea, "!(>[p](fold[N,s,a,m,f,n,k,p])!(fold[N,s,a,m,g,n,p,r]))",
            {{"N", "fold"}, {"s", "3"}, {"a", "4"}, {"m", "5"}, {"f", "30"}, {"n", "31"}, {"g", "32"},
             {"k", "33"}, {"r", "34"}});
        discoverAndCompareWithWalk(ea, memory, literal);
        ASSERT_EQ(slot.templates.size(), 0);
    }
    ASSERT_EQ(store.batch().templates.size(), 1);
}

// (c) DiscoveryTemplateStore::adopt copies every built template (D-1110):
// of three shapes in one slot memo, all three (usable and unusable) are
// adopted in the slot's index order with their usable flags preserved.
TEST(discovery_templates, adoption_takes_finished_templates_only) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory memory;
    freshLevelTwoBlock(memory);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    gl::DiscoveryTemplateMemo& slot = store.slotMemo(0);
    std::string usableKeyA, unusableKey, usableKeyB;
    ASSERT_EQ(buildTemplateOf(ea, slot, memory, foldChainInstance(ea, 10), usableKeyA), 0);
    ASSERT_EQ(buildTemplateOf(ea, slot, memory, "(sequence[1,4,9,12,10])", unusableKey), 1);
    const std::string divisors = compiledInstance(ea, "!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))",
        {{"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}});
    ASSERT_EQ(buildTemplateOf(ea, slot, memory, divisors, usableKeyB), 2);
    setTemplateFlags(slot, 0, true);
    setTemplateFlags(slot, 1, false);
    setTemplateFlags(slot, 2, true);
    const gl::DiscoveryTemplateAdoption adoption = store.adopt();
    ASSERT_EQ(adoption.adopted, 3);
    const gl::DiscoveryTemplateMemo& batch = store.batch();
    ASSERT_EQ(batch.templates.size(), 3);
    ASSERT_EQ(batch.find(gl::StrSpan(usableKeyA)), 0);
    ASSERT_EQ(batch.find(gl::StrSpan(unusableKey)), 1);
    ASSERT_EQ(batch.find(gl::StrSpan(usableKeyB)), 2);
    ASSERT_TRUE(batch.templates[0].usable);
    ASSERT_FALSE(batch.templates[1].usable);
    ASSERT_TRUE(batch.templates[2].usable);
}

// (d) DiscoveryTemplateStore::adopt keeps one template per key
// (D-1110): two slots built the same shape; the adoption takes the first
// slot's and skips the second's. A later build of the shape is not adopted
// either.
TEST(discovery_templates, adoption_keeps_one_template_per_key) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory memory;
    freshLevelTwoBlock(memory);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    ASSERT_TRUE(store.slotCount() >= 2u);
    std::string firstKey, secondKey;
    ASSERT_EQ(buildTemplateOf(ea, store.slotMemo(0), memory, foldChainInstance(ea, 10), firstKey), 0);
    ASSERT_EQ(buildTemplateOf(ea, store.slotMemo(1), memory, foldChainInstance(ea, 20), secondKey), 0);
    ASSERT_TRUE(firstKey == secondKey);
    setTemplateFlags(store.slotMemo(0), 0, true);
    setTemplateFlags(store.slotMemo(1), 0, true);
    gl::DiscoveryTemplateAdoption adoption = store.adopt();
    ASSERT_EQ(adoption.adopted, 1);
    ASSERT_EQ(adoption.batchTemplates, 1);
    ASSERT_EQ(store.batch().find(gl::StrSpan(firstKey)), 0);
    std::string againKey;
    ASSERT_EQ(buildTemplateOf(ea, store.slotMemo(0), memory, foldChainInstance(ea, 30), againKey), 0);
    setTemplateFlags(store.slotMemo(0), 0, true);
    adoption = store.adopt();
    ASSERT_EQ(adoption.adopted, 0);
    ASSERT_EQ(adoption.batchTemplates, 1);
}

// (e) The slot memos after DiscoveryTemplateStore::adopt
// (D-1110): every slot memo is empty (no
// key, template, text, step, record, slot, definition or literal) and its
// arena holds no block; a slot memo builds again from index 0 and its
// template is adopted at the next seam.
TEST(discovery_templates, slot_memos_are_empty_after_an_adoption_and_usable_again) {
    gl::tests::ProverFixture ea("FTA");
    gl::Memory memory;
    freshLevelTwoBlock(memory);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    std::string key, divisorsKey;
    ASSERT_EQ(buildTemplateOf(ea, store.slotMemo(0), memory, foldChainInstance(ea, 10), key), 0);
    setTemplateFlags(store.slotMemo(0), 0, true);
    ASSERT_EQ(store.adopt().adopted, 1);
    for (unsigned s = 0; s < store.slotCount(); ++s) {
        const gl::DiscoveryTemplateMemo& memo = store.slotMemo(s);
        ASSERT_EQ(memo.keys.count(), 0);
        ASSERT_EQ(memo.templates.size(), 0);
        ASSERT_EQ(memo.texts.count(), 0);
        ASSERT_EQ(memo.localTexts.size(), 0);
        ASSERT_EQ(memo.ops.size(), 0);
        ASSERT_EQ(memo.records.size(), 0);
        ASSERT_EQ(memo.slots.size(), 0);
        ASSERT_EQ(memo.definitions.size(), 0);
        ASSERT_EQ(memo.literals.count(), 0);
        ASSERT_EQ(memo.find(gl::StrSpan(key)), -1);
    }
    const gl::DiscoveryTemplateAdoption idle = store.adopt();
    ASSERT_EQ(idle.adopted, 0);
    ASSERT_EQ(idle.slotBlocks, 0);
    const std::string divisors = compiledInstance(ea, "!(>[D](divisorSet[N,a,m,t,n,D])!(hasMinimum[N,a,D]))",
        {{"N", "1"}, {"a", "4"}, {"m", "5"}, {"t", "7"}, {"n", "9"}});
    ASSERT_EQ(buildTemplateOf(ea, store.slotMemo(0), memory, divisors, divisorsKey), 0);
    ASSERT_EQ(store.slotMemo(0).find(gl::StrSpan(divisorsKey)), 0);
    setTemplateFlags(store.slotMemo(0), 0, false);
    ASSERT_EQ(store.adopt().adopted, 1);
    ASSERT_EQ(store.batch().find(gl::StrSpan(divisorsKey)), 1);
}

// (f) The store of a prover (D-1110): a new
// prover opens one slot memo per worker scratch slot and starts with an
// empty batch store; `Prover::adoptDiscoveryTemplates` adopts what its slot
// memos built; the next batch's prover starts empty again.
TEST(discovery_templates, a_new_batch_starts_with_an_empty_store) {
    std::string key;
    {
        gl::tests::ProverFixture ea("FTA");
        gl::DiscoveryTemplateStore& store = ea.discoveryTemplateStore;
        ASSERT_EQ(store.slotCount(), gl::genScratchArenas().slotCount());
        ASSERT_EQ(store.batch().templates.size(), 0);
        gl::Memory memory;
        freshLevelTwoBlock(memory);
        gl::DiscoveryTemplateMemo& slot = store.workerSlotMemo();
        ASSERT_TRUE(&slot == &store.slotMemo(store.slotCount() - 1));
        ASSERT_EQ(buildTemplateOf(ea, slot, memory, foldChainInstance(ea, 10), key), 0);
        setTemplateFlags(slot, 0, true);
        ea.adoptDiscoveryTemplates();
        ASSERT_EQ(store.batch().templates.size(), 1);
        ASSERT_EQ(store.batch().find(gl::StrSpan(key)), 0);
        ASSERT_EQ(slot.templates.size(), 0);
    }
    {
        gl::tests::ProverFixture next("FTA");
        ASSERT_EQ(next.discoveryTemplateStore.batch().templates.size(), 0);
        ASSERT_EQ(next.discoveryTemplateStore.batch().find(gl::StrSpan(key)), -1);
        for (unsigned s = 0; s < next.discoveryTemplateStore.slotCount(); ++s)
            ASSERT_EQ(next.discoveryTemplateStore.slotMemo(s).templates.size(), 0);
    }
}

// (g) Two blocks of one level (D-1110): the
// statement disintegration of block A builds and checks the chained `fold`
// template in the slot memo; after the adoption, block B's disintegration of
// another instance of the shape takes the batch store's template without a
// build, and B ends exactly as block C that disintegrates the same instance
// without templates (products, names, counters, deload bytes).
TEST(discovery_templates, a_second_block_takes_the_template_of_the_first) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    const std::string first = foldChainInstance(ea, 10);
    const std::string second = foldChainInstance(ea, 20);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    int levels[2] = {0, 2};
    const auto disintegrate = [&](gl::Memory& memory, const std::string& source, bool templates,
                                  const std::string& tag) {
        gl::ScopedDiscoveryTemplates bound(memory, store, templates);
        gl::DisintProducts output(&arena);
        const bool covered = ea.disintegrationProcessor.disintegrateExpr2(templateSpan(source), memory, 3, false,
            gl::StrSpan("main", 4), output, true, false, levels, 2, true);
        DisintegrationOutcome outcome = outcomeOf(covered, output, memory, tag);
        return outcome;
    };
    gl::Memory blockA;
    freshLevelTwoBlock(blockA);
    disintegrate(blockA, first, true, "templates_block_a");
    
    ASSERT_EQ(store.workerSlotMemo().templates.size(), 1);
    ASSERT_TRUE(store.workerSlotMemo().templates[0].usable);
    ASSERT_EQ(store.adopt().adopted, 1);
    gl::Memory blockB, blockC;
    freshLevelTwoBlock(blockB);
    freshLevelTwoBlock(blockC);
    const DisintegrationOutcome fromBatch = disintegrate(blockB, second, true, "templates_block_b");
    ASSERT_EQ(store.workerSlotMemo().templates.size(), 0);
    const DisintegrationOutcome walked = disintegrate(blockC, second, false, "templates_block_c");
    expectSameOutcome(fromBatch, walked);
    ASSERT_EQ(store.batch().templates.size(), 1);
}

// The registry's discover walk generation
// (D-1110): a prover's registry starts at
// generation 0 with every entity prepared; the door moves it by one and a
// copy of the registry carries it; a change through the compiled-definition
// door leaves preparations pending until the reduced-OR seam has run again.
TEST(discovery_templates, registry_generation_moves_only_through_its_door) {
    gl::tests::ProverFixture ea("FTA");
    ASSERT_EQ(ea.definitions.discoverWalkGeneration(), 0);
    ASSERT_TRUE(ea.definitions.walkFieldsPrepared());
    ea.definitions.advanceDiscoverWalkGeneration();
    ASSERT_EQ(ea.definitions.discoverWalkGeneration(), 1);
    const gl::CompiledDefinitionRegistry copied = ea.definitions;
    ASSERT_EQ(copied.discoverWalkGeneration(), 1);
    (void)gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    ASSERT_FALSE(ea.definitions.walkFieldsPrepared());
    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(ea.definitions.walkFieldsPrepared());
    ASSERT_EQ(ea.definitions.discoverWalkGeneration(), 1);
}

// DiscoveryTemplateStore::alignGeneration after a registry change
// (D-1110): a template of the flat existence
// `existence96` (Peano) is adopted at generation 0. The entity's body then
// changes (its second and third arguments trade places) and the registry's
// generation moves through its own door (`advanceDiscoverWalkGeneration`; a
// fixture cannot easily build the grouped-carrier case of
// `compileContrapositionFamilies`). The adopted template no longer gives the
// walk of the changed entity. Aligned before the next sweep, the store empties
// its batch store, takes generation 1 and counts one drop; a second align at
// the same generation changes nothing. The next instance of the shape builds
// the template again in the slot memo and gets the changed entity's walk.
TEST(discovery_templates, a_new_registry_generation_empties_the_batch_store) {
    gl::tests::ProverFixture ea{"Peano"};
    gl::CompiledDefinitionFixture::operators(ea.definitions).clear();
    gl::CompiledDefinitionFixture::operators(ea.definitions).insert("in3");
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity(
        "existence", {"(in[w,u_1])", "(in3[u_2,u_3,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    gl::Memory memory;
    freshLevelTwoBlock(memory);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());
    ASSERT_FALSE(store.alignGeneration(ea.definitions.discoverWalkGeneration()));
    {
        gl::ScopedDiscoveryTemplates bound(memory, store, true);
        discoverAndCompareWithWalk(ea, memory, "(existence96[1,2,3,4])");
    }
    ASSERT_EQ(store.adopt().adopted, 1);
    ASSERT_EQ(store.batch().templates.size(), 1);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateMemo stale(&arena);
    ASSERT_EQ(gl::copyDiscoveryTemplate(store.batch(), 0, stale), 0);
    gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions)["existence96"] = gl::LogicalEntity(
        "existence", {"(in[w,u_1])", "(in3[u_3,u_2,w,u_4])"}, "(existence96[u_1,u_2,u_3,u_4])", 4);
    ea.supportingRuleCompiler.compileDisintegrationPackages();
    ea.definitions.advanceDiscoverWalkGeneration();
    // The stale template against the walk of the changed entity.
    const std::string instance = "(existence96[5,6,7,8])";
    char key[256];
    int32_t keyLength = 0;
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
    int32_t positions = 0;
    ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(instance), 0, false, memory.level, key, 256,
        keyLength, arguments, argumentCount, argumentOf, positions));
    ASSERT_EQ(stale.find(gl::StrSpan(key, keyLength)), 0);
    {
        const int piBase = memory.startIntPi;
        gl::WorkInstruction root(&arena);
        gl::CollectedArena walked(&arena), fromStale(&arena);
        gl::NewVarStore walkedDefinitions(&arena), staleDefinitions(&arena);
        gl::WitnessMetaStore walkedWitnesses(arena), staleWitnesses(arena);
        prepareAndWalk(ea, memory, instance, root, walked, walkedDefinitions, walkedWitnesses);
        TemplateFixture::instantiateDiscoveryTemplate(stale, 0, arguments, memory.level, piBase, 0, fromStale,
            staleDefinitions, staleWitnesses);
        ASSERT_FALSE(TemplateFixture::discoverResultsMatch(walked, walkedDefinitions, walkedWitnesses, root,
            fromStale, staleDefinitions, staleWitnesses, root));
    }
    ASSERT_TRUE(store.alignGeneration(ea.definitions.discoverWalkGeneration()));
    ASSERT_EQ(store.generation(), 1);
    ASSERT_EQ(store.drops(), 1);
    ASSERT_EQ(store.batch().templates.size(), 0);
    ASSERT_EQ(store.batch().keys.count(), 0);
    ASSERT_FALSE(store.alignGeneration(ea.definitions.discoverWalkGeneration()));
    ASSERT_EQ(store.drops(), 1);
    {
        gl::ScopedDiscoveryTemplates bound(memory, store, true);
        discoverAndCompareWithWalk(ea, memory, instance);
    }
    ASSERT_EQ(store.workerSlotMemo().templates.size(), 1);
    ASSERT_TRUE(store.workerSlotMemo().templates[0].usable);
    const gl::DiscoveryTemplateAdoption adoption = store.adopt();
    ASSERT_EQ(adoption.adopted, 1);
    ASSERT_EQ(adoption.generation, 1);
    ASSERT_EQ(adoption.drops, 1);
}

// A burst of Prover::executeFusedBurst (D-1110):
// the block's phase-1 statement drain disintegrates a chained `fold` instance
// from the block's internal mail; the burst's worker builds its
// template in its slot memo, and the seam after the sweep adopts it. After the
// burst every slot memo is empty and the shape is in the batch store, at the
// registry's generation, without a drop.
TEST(discovery_templates, a_burst_adopts_the_templates_of_its_sweep) {
    gl::tests::ProverFixture ea("FTA");
    const std::string instance = foldChainInstance(ea, 10);
    ea.orRuleCompiler.preMintReducedOrs();
    ASSERT_TRUE(ea.definitions.walkFieldsPrepared());
    ea.steward = std::make_unique<gl::MemorySteward>(false);
    ea.body.isActive = true;
    // A block level of its own: the root sentinel's level -1 names no witness.
    ea.body.level = 2;
    char key[256];
    int32_t keyLength = 0;
    gl::StrSpan arguments[gl::ExecutionParameters::MAX_ARITY];
    int32_t argumentCount = 0;
    int32_t argumentOf[gl::ExecutionParameters::MAX_ARITY];
    int32_t positions = 0;
    ASSERT_TRUE(TemplateFixture::discoveryTemplateKey(templateSpan(instance), 0, false, ea.body.level, key, 256,
        keyLength, arguments, argumentCount, argumentOf, positions));
    const std::string shape(key, static_cast<std::size_t>(keyLength));
    gl::insertInternalStatement(ea.body.nextIterationInternalMail, ea.body.nameMap, templateSpan(instance),
        gl::StrSpan("main", 4), std::set<int>{ 0 });
    // The drain reads every mailed statement's internal origin row.
    const std::string source = "(in[1,3])";
    const gl::OriginDep dependency[1] = { { templateSpan(source), gl::StrSpan("main", 4) } };
    gl::addInternalMailOrigin(ea.body.nextIterationInternalMail, ea.body.originInterner, templateSpan(instance),
        gl::StrSpan("main", 4), gl::OriginTag::compilation, dependency, 1, 1);
    std::vector<gl::Memory*> active{ &ea.body };
    double p1 = -1.0, p2 = -1.0, p3 = -1.0;
    std::chrono::steady_clock::time_point p2Start{};
#if RT_MEASUREMENT
    std::vector<int64_t> a(1, 0), b(1, 0), c(1, 0), d(1, 0), e(1, 0);
#endif
    ea.executeFusedBurst(active, 1u, p1, p2, p3, p2Start
#if RT_MEASUREMENT
        , a, b, c, d, e
#endif
    );
    for (unsigned slot = 0; slot < ea.discoveryTemplateStore.slotCount(); ++slot)
        ASSERT_EQ(ea.discoveryTemplateStore.slotMemo(slot).templates.size(), 0);
    ASSERT_TRUE(ea.discoveryTemplateStore.batch().find(gl::StrSpan(shape)) >= 0);
    ASSERT_EQ(ea.discoveryTemplateStore.generation(), ea.definitions.discoverWalkGeneration());
    ASSERT_EQ(ea.discoveryTemplateStore.drops(), 0);
    gl::batchByteCandidates().releaseAll();
    gl::WorkerContext::setCoreId(-1);
}

// Positive block levels share a single compiled discovery template whose
// kPiName steps emit `<level>_<piBase + offset>`: a template built
// at level 2 is hit directly at level 5 (matching the level-5 walk bit-for-bit,
// including `pi_lev_5_*` names), while level 0 keeps its own key class.
TEST(discovery_templates, positive_levels_share_one_template_and_patch_level_prefix) {
    gl::tests::ProverFixture ea("FTA");
    const std::string first = foldChainInstance(ea, 10);
    const std::string second = foldChainInstance(ea, 20);
    const std::string third = foldChainInstance(ea, 30);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateMemo memo(&arena);
    gl::DiscoveryTemplateMemo emptyBatch(&arena);

    const auto runDiscoverAt = [&](gl::Memory& mem, const std::string& instance) {
        mem.discoveryTemplates = &memo;
        mem.discoveryTemplateBatch = &emptyBatch;
        const int piBase = mem.startIntPi;
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope sScope(strings);
        const gl::ScratchString prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(strings,
            templateSpan(instance));
        gl::WorkInstruction instRoot(&arena), walkRoot(&arena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), instRoot, mem,
            templateSpan(instance), true, nullptr, false);
        TemplateFixture::copyInstruction(instRoot, walkRoot);
        const int afterPrepare = mem.startIntPi;
        gl::CollectedArena collected(&arena), walkCollected(&arena);
        gl::NewVarStore definitions(&arena), walkDefinitions(&arena);
        gl::WitnessMetaStore witnesses(arena), walkWitnesses(arena);
        TemplateFixture::discoverThroughTemplates(ea.disintegrationProcessor, templateSpan(instance),
            gl::StrSpan(prefixed), instRoot, mem, 0, gl::StrSpan("main", 4), 0, false, piBase,
            collected, definitions, witnesses);
        const int afterDiscover = mem.startIntPi;
        mem.startIntPi = afterPrepare;
        TemplateFixture::disintegrateExprCore2(ea.disintegrationProcessor, gl::StrSpan(prefixed), walkRoot, mem,
            0, walkCollected, walkDefinitions, gl::StrSpan("main", 4), false, false, nullptr, 0, false,
            gl::StrSpan(), &walkWitnesses);
        ASSERT_EQ(mem.startIntPi, afterDiscover);
        ASSERT_TRUE(TemplateFixture::discoverResultsMatch(collected, definitions, witnesses, instRoot,
            walkCollected, walkDefinitions, walkWitnesses, walkRoot));
        mem.discoveryTemplates = nullptr;
        mem.discoveryTemplateBatch = nullptr;
    };

    gl::Memory memLev2;
    memLev2.level = 2;
    memLev2.nameMap.encode(gl::StrSpan("main", 4));
    runDiscoverAt(memLev2, first);
    ASSERT_EQ(memo.templates.size(), 1);
    ASSERT_TRUE(memo.templates[0].usable);

    // Level 5 reuses template 0 without building a second template and matches the level-5 walk.
    gl::Memory memLev5;
    memLev5.level = 5;
    memLev5.startIntPi = 17;
    memLev5.nameMap.encode(gl::StrSpan("main", 4));
    runDiscoverAt(memLev5, second);
    ASSERT_EQ(memo.templates.size(), 1);

    // Level 0 uses a distinct key class so package `u_pi_lev_0_*` handling stays isolated.
    gl::Memory memLev0;
    memLev0.level = 0;
    memLev0.nameMap.encode(gl::StrSpan("main", 4));
    runDiscoverAt(memLev0, third);
    ASSERT_EQ(memo.templates.size(), 2);
}

TEST(disintegration_fast_paths, admission_witness_name_less_matches_snprintf_oracle) {
    const gl::TemporaryWitnessKind kinds[3] = {
        gl::TemporaryWitnessKind::Algebra,
        gl::TemporaryWitnessKind::Integration,
        gl::TemporaryWitnessKind::Forced
    };
    const int32_t vals[9] = { 0, 1, 2, 9, 10, 11, 19, 20, 100 };
    const int32_t level = 3;
    const auto formatOracle = [&](gl::TemporaryWitnessKind kind, int32_t tier, int32_t num) {
        char buf[96];
        const int n = kind == gl::TemporaryWitnessKind::Algebra
            ? std::snprintf(buf, sizeof(buf), "it_%d_lev_%d_%d", tier, level, num)
            : std::snprintf(buf, sizeof(buf), "int_%d_lev_%d_%d", tier, level, num);
        return std::string(buf, static_cast<std::size_t>(n));
    };
    for (gl::TemporaryWitnessKind ka : kinds) {
        for (gl::TemporaryWitnessKind kb : kinds) {
            for (int32_t ta : vals) {
                for (int32_t tb : vals) {
                    for (int32_t na : { 0, 1, 9, 10, 11, 100 }) {
                        for (int32_t nb : { 0, 1, 9, 10, 11, 100 }) {
                            const bool actual = TemplateFixture::admissionWitnessNameLess(ka, ta, na, kb, tb, nb);
                            const bool expected = formatOracle(ka, ta, na) < formatOracle(kb, tb, nb);
                            ASSERT_EQ(actual, expected);
                        }
                    }
                }
            }
        }
    }
}

TEST(disintegration_fast_paths, positive_implication_fast_path_matches_full_path) {
    gl::tests::ProverFixture ea("Peano");
    auto& compiled = gl::CompiledDefinitionFixture::compiledExpressions(ea.definitions);
    compiled["implication9900"] = gl::LogicalEntity(
        "implication", { "(in[x,y])", "(=[x,y])" }, "(implication9900[])", 0);
    compiled["implication9901"] = gl::LogicalEntity(
        "implication", { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(implication9901[u_1,u_2])", 2);
    compiled["implication9902"] = gl::LogicalEntity(
        "implication", { "!(=[u_1,u_2])", "!(in[u_1,u_2])" }, "(implication9902[u_1,u_2])", 2);
    gl::LogicalEntity withContra(
        "implication", { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(implication9903[u_1,u_2])", 2);
    withContra.supportingImplications = { "(implication9902[u_1,u_2])" };
    compiled["implication9903"] = withContra;
    compiled["or9904"] = gl::LogicalEntity(
        "or", { "(in[u_1,u_2])", "(=[u_1,u_2])" }, "(or9904[u_1,u_2])", 2);
    compiled["implication9904"] = gl::LogicalEntity(
        "implication", { "(or9904[u_1,u_2])", "(in[u_2,u_1])" }, "(implication9904[u_1,u_2])", 2);
    ea.definitions.markStaticImageDirty();
    ea.definitions.syncStaticImage();

    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::Memory negMem;
    negMem.level = 2;
    negMem.nameMap.encode(gl::StrSpan("main", 4));
    gl::DisintProducts negOut(&arena);
    // Negative cases must return false without touching output.
    for (const char* reject : {
             "!(implication9901[1,2])", "(in[1,2])", "(or9904[1,2])",
             "(implication9901[u_1,2])", "(implication9901[1])", "(implication9901[1,(in[1,2])])",
             "(implication9901[1, 2])", "(implication9901[1,,2])", "(unknownImp[1,2])" }) {
        ASSERT_FALSE(TemplateFixture::tryFastPathPositiveImplication(
            ea.disintegrationProcessor, gl::StrSpan(reject, static_cast<int32_t>(std::strlen(reject))),
            negMem, 0, false, gl::StrSpan("main", 4), negOut, true, 0, -1));
    }
    ASSERT_EQ(negOut.statements.origIds.size(), 0);
    ASSERT_EQ(negOut.implications.origIds.size(), 0);

    // Positive cases (0-arg closed, plain multi-arg, with contrapositive, with OR-intro premise),
    // with history ON and OFF, match full prepareIntegrationCore + disintegrateExprCore2 bit-for-bit.
    const auto runFullOracle = [&](const std::string& expr, bool trackHist, const std::string& tag) {
        ea.parameters.trackHistory = trackHist;
        gl::Memory mem;
        mem.level = 2;
        mem.nameMap.encode(gl::StrSpan("main", 4));
        gl::ScratchArena& strings = gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
        gl::ScratchScope sScope(strings);
        const gl::ScratchString prefixed = gl::DefinitionExpansion::prefixArgumentsWithUScratch(
            strings, templateSpan(expr));
        gl::WorkInstruction inst(&arena);
        ea.integrationBuilder.prepareIntegrationCore(gl::StrSpan(prefixed), inst, mem,
            templateSpan(expr), true, nullptr, false);
        gl::CollectedArena published(&arena);
        gl::NewVarStore defs(&arena);
        TemplateFixture::disintegrateExprCore2(ea.disintegrationProcessor, gl::StrSpan(prefixed), inst,
            mem, 0, published, defs, gl::StrSpan("main", 4), trackHist, false, nullptr, 0, false,
            gl::StrSpan(), nullptr);
        gl::DisintProducts out(&arena);
        gl::DisintegrationProcessor::emitDisintPublishedToOut(published, gl::StrSpan("main", 4), out);
        return outcomeOf(true, out, mem, tag + "_oracle");
    };
    const auto runFast = [&](const std::string& expr, bool trackHist, const std::string& tag) {
        ea.parameters.trackHistory = trackHist;
        gl::Memory mem;
        mem.level = 2;
        mem.nameMap.encode(gl::StrSpan("main", 4));
        gl::DisintProducts out(&arena);
        ASSERT_TRUE(TemplateFixture::tryFastPathPositiveImplication(
            ea.disintegrationProcessor, templateSpan(expr), mem, 0, false,
            gl::StrSpan("main", 4), out, trackHist, 0, -1));
        return outcomeOf(true, out, mem, tag + "_fast");
    };

    for (bool trackHist : { false, true }) {
        for (const std::string& expr : {
                 std::string("(implication9900[])"),
                 std::string("(implication9901[1,2])"),
                 std::string("(implication9903[1,2])"),
                 std::string("(implication9904[1,2])") }) {
            const std::string tag = (trackHist ? "imp_h1_" : "imp_h0_") + std::to_string(expr.size());
            expectSameOutcome(runFast(expr, trackHist, tag), runFullOracle(expr, trackHist, tag));
        }
    }
    ea.parameters.trackHistory = false;
}

TEST(discovery_templates, lookup_checked_template_and_lazy_root_existence_skip) {
    gl::tests::ProverFixture ea("FTA");
    ea.parameters.trackHistory = true;
    const std::string first = foldChainInstance(ea, 10);
    const std::string second = foldChainInstance(ea, 20);
    gl::ScratchArena& arena = gl::genScratchArenas().forSlot(gl::genScratchArenas().slotCount() - 1);
    gl::DiscoveryTemplateStore store;
    store.open(gl::genScratchArenas().slotCount());

    // 1. Direct lookupUsableDiscoveryTemplate negative & positive checks.
    gl::Memory probeMem;
    freshLevelTwoBlock(probeMem);
    int32_t hitIdx = -1;
    gl::StrSpan hitArgs[gl::ExecutionParameters::MAX_ARITY];
    int32_t hitArgN = 0;
    // Unbound store -> nullptr.
    ASSERT_TRUE(TemplateFixture::lookupUsableDiscoveryTemplate(
        ea.disintegrationProcessor, templateSpan(first), 0, false, probeMem, hitIdx, hitArgs, hitArgN) == nullptr);

    // Build usable template -> immediately hits slot memo; unusable -> nullptr.
    std::string builtKey;
    ASSERT_EQ(buildTemplateOf(ea, store.workerSlotMemo(), probeMem, first, builtKey), 0);
    const gl::DiscoveryTemplate built = store.workerSlotMemo().templates[0];
    ASSERT_TRUE(built.usable);
    ASSERT_TRUE(built.literalBytes > 0);
    ASSERT_TRUE(built.argRefCount > 0);
    ASSERT_TRUE(built.rootIsSingleWitnessExistence);
    setTemplateFlags(store.workerSlotMemo(), 0, false);
    {
        gl::ScopedDiscoveryTemplates bound(probeMem, store, true);
        ASSERT_TRUE(TemplateFixture::lookupUsableDiscoveryTemplate(
            ea.disintegrationProcessor, templateSpan(second), 0, false, probeMem, hitIdx, hitArgs, hitArgN) == nullptr);
    }
    // Restore usable -> slot memo hit.
    setTemplateFlags(store.workerSlotMemo(), 0, true);
    {
        gl::ScopedDiscoveryTemplates bound(probeMem, store, true);
        if (true) {
            const gl::DiscoveryTemplateMemo* hit = TemplateFixture::lookupUsableDiscoveryTemplate(
                ea.disintegrationProcessor, templateSpan(second), 0, false, probeMem, hitIdx, hitArgs, hitArgN);
            ASSERT_TRUE(hit == &store.workerSlotMemo());
            ASSERT_EQ(hitIdx, 0);
            ASSERT_EQ(hitArgN, built.argumentCount);
        }
    }
    // Adopt into batch store -> copyDiscoveryTemplate preserves new metadata fields & batch lookup hits.
    ASSERT_EQ(store.adopt().adopted, 1);
    const gl::DiscoveryTemplate& adopted = store.batch().templates[0];
    ASSERT_EQ(adopted.literalBytes, built.literalBytes);
    ASSERT_EQ(adopted.argRefCount, built.argRefCount);
    ASSERT_EQ(adopted.piRefCount, built.piRefCount);
    ASSERT_EQ(adopted.rootIsSingleWitnessExistence, built.rootIsSingleWitnessExistence);
    {
        gl::ScopedDiscoveryTemplates bound(probeMem, store, true);
        if (true) {
            const gl::DiscoveryTemplateMemo* hit = TemplateFixture::lookupUsableDiscoveryTemplate(
                ea.disintegrationProcessor, templateSpan(second), 0, false, probeMem, hitIdx, hitArgs, hitArgN);
            ASSERT_TRUE(hit == &store.batch());
            ASSERT_EQ(hitIdx, 0);
        }
    }

    // 2. End-to-end unadmitted root-existence skip (NoDrain) and forced-deep admitted path
    //    match templates-off bit-for-bit (products, names, startIntPi, deload bytes).
    int levels[2] = { 0, 2 };
    const auto runDisint = [&](gl::Memory& m, const std::string& expr, bool forceDeep, bool templates, const std::string& tag) {
        gl::ScopedDiscoveryTemplates bound(m, store, templates);
        gl::DisintProducts out(&arena);
        const bool cov = ea.disintegrationProcessor.disintegrateExpr2(
            templateSpan(expr), m, 3, forceDeep, gl::StrSpan("main", 4), out, true, false, levels, 2, true);
        DisintegrationOutcome res = outcomeOf(cov, out, m, tag);
        return res;
    };
    // Unadmitted NoDrain: skips both prepareIntegrationCore and DISINT_PUBLISH.
    gl::Memory noDrainFast, noDrainWalk;
    freshLevelTwoBlock(noDrainFast);
    freshLevelTwoBlock(noDrainWalk);
    const DisintegrationOutcome noDrainFastOut =
        runDisint(noDrainFast, second, false, true, "lazy_nodrain_fast");
    const DisintegrationOutcome noDrainWalkOut =
        runDisint(noDrainWalk, second, false, false, "lazy_nodrain_walk");
    expectSameOutcome(noDrainFastOut, noDrainWalkOut);

    // Admitted NoDrain on a usable batch template hit: exercises NoDrain's lazy
    // `ensureInstructionPrepared()` and its `preparePi == piBeforePrepare + prepareDelta`
    // assertion against the templates-off oracle.
    gl::Memory noDrainAdmitFast, noDrainAdmitWalk;
    freshLevelTwoBlock(noDrainAdmitFast);
    freshLevelTwoBlock(noDrainAdmitWalk);
    const std::string foldDemand = "(fold[1,3,4,5,20,21,23,marker])";
    noDrainAdmitFast.overallHashMemory.admissionSetIntegration.mint(
        gl::mintTemplateKey(noDrainAdmitFast.templateInterner, noDrainAdmitFast.nameMap,
            foldDemand, std::string("main")));
    noDrainAdmitWalk.overallHashMemory.admissionSetIntegration.mint(
        gl::mintTemplateKey(noDrainAdmitWalk.templateInterner, noDrainAdmitWalk.nameMap,
            foldDemand, std::string("main")));
    const DisintegrationOutcome noDrainAdmitFastOut =
        runDisint(noDrainAdmitFast, second, false, true, "lazy_nodrain_admit_fast");
    const DisintegrationOutcome noDrainAdmitWalkOut =
        runDisint(noDrainAdmitWalk, second, false, false, "lazy_nodrain_admit_walk");
    expectSameOutcome(noDrainAdmitFastOut, noDrainAdmitWalkOut);
    ASSERT_TRUE(noDrainAdmitFastOut.products.size() > noDrainFastOut.products.size());

    // ForceDeep on a usable forced template: builds+adopts forced template, then runs
    // both the admitted path and the `noWitnessScope` `!anyAdmitted` skip path.
    gl::Memory fdSeed;
    freshLevelTwoBlock(fdSeed);
    runDisint(fdSeed, first, true, true, "lazy_fd_seed");
    store.adopt();
    gl::Memory fdFast, fdWalk;
    freshLevelTwoBlock(fdFast);
    freshLevelTwoBlock(fdWalk);
    const DisintegrationOutcome fdFastOut =
        runDisint(fdFast, second, true, true, "lazy_fd_fast");
    const DisintegrationOutcome fdWalkOut =
        runDisint(fdWalk, second, true, false, "lazy_fd_walk");
    expectSameOutcome(fdFastOut, fdWalkOut);

    gl::Memory fdNoWitFast, fdNoWitWalk;
    freshLevelTwoBlock(fdNoWitFast);
    freshLevelTwoBlock(fdNoWitWalk);
    fdNoWitFast.stepHeadContradictionScope = fdNoWitFast.nameMap.encode(gl::StrSpan("main", 4));
    fdNoWitWalk.stepHeadContradictionScope = fdNoWitWalk.nameMap.encode(gl::StrSpan("main", 4));
    const DisintegrationOutcome fdNoWitFastOut =
        runDisint(fdNoWitFast, second, true, true, "lazy_fd_nowit_fast");
    const DisintegrationOutcome fdNoWitWalkOut =
        runDisint(fdNoWitWalk, second, true, false, "lazy_fd_nowit_walk");
    expectSameOutcome(fdNoWitFastOut, fdNoWitWalkOut);
    ASSERT_TRUE(fdNoWitFastOut.products.size() < fdFastOut.products.size());
}
