/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Byte-identity unit tests for
///        `gl::tests::ProverFixture::reconstructImplicationFullBind` after its T3
///        statification (interior heap -> stack `StrSpan` arrays).
///
/// @details
/// The rewrite (`I-129`) replaced the function's interior
/// `std::vector` / `std::set<std::string>` scratch with fixed stack arrays of
/// `StrSpan` filled by `getArgsSpans`, sorted-array + `binary_search` membership,
/// and a direct return-string build. Output bytes must be unchanged. These cases
/// pin representative implication chains: empty key (pass-through), `u_` filtering,
/// and multi-premise nesting with the left-most-occurrence binder placement.

#include "../compiler/definition_expansion.hpp"
#include "../memory.hpp"
#include <cstddef>
#include <cstring>
#include <utility>
#include "test_harness.hpp"
#include "prover_fixture.hpp"
#include "theorem_publisher_fixture.hpp"

#include "compiled_definition_fixture.hpp"

#include "../prover.hpp"

TEST(reconstruct_implication, full_bind_byte_identity) {
    gl::tests::ProverFixture ea("Peano");

    // Empty key: nothing to bind, the value passes through unchanged.
    ASSERT_TRUE(gl::ImplicationBuilder::reconstructImplicationFullBind({}, "(p[x])")
                == std::string("(p[x])"));

    // Single premise: only non-`u_` args bind, so `x` binds and `u_y` is skipped.
    ASSERT_TRUE(gl::ImplicationBuilder::reconstructImplicationFullBind({ "(a[x,u_y])" }, "(b[x])")
                == std::string("(>[x](a[x,u_y])(b[x]))"));

    // Two premises: each bound var is placed at its left-most occurrence (`x` at
    // the first premise, `y` at the second); the chain nests right-to-left.
    ASSERT_TRUE(gl::ImplicationBuilder::reconstructImplicationFullBind({ "(a[x])", "(b[y])" }, "(c[x,y])")
                == std::string("(>[x](a[x])(>[y](b[y])(c[x,y])))"));

    // The thin forwarder `reconstructImplication` is the same single-binder rule,
    // so it produces the identical string.
    ASSERT_TRUE(gl::ImplicationBuilder::reconstructImplication({ "(a[x])", "(b[y])" }, "(c[x,y])")
                == std::string("(>[x](a[x])(>[y](b[y])(c[x,y])))"));
}

// Byte-identity of the StrSpan overloads added for the absorb-door origin deposits:
// ValueInterner::encode(StrSpan) and mintOriginKey(StrSpan, StrSpan) must produce the
// same id / packed key as their std::string forms (they intern the same bytes).
TEST(absorb_door_span_overloads, origin_mint_byte_identical) {
    gl::tests::ProverFixture ea("Peano");  // inits the static memory pool
    gl::Memory m;

    const std::string s = "(in3[i0,i1,v1,+])";
    ASSERT_TRUE(((m).valueInterner).encode(gl::StrSpan(s)) == ((m).valueInterner).encode(s));
    const std::string t = "(=[a,b])";
    ASSERT_TRUE(((m).valueInterner).encode(t) == ((m).valueInterner).encode(gl::StrSpan(t)));

    const std::string e = "(in2[i0,v1,s])";
    const std::string v = "main";
    ASSERT_TRUE(gl::mintOriginKey(((m).originInterner), e, v)
                == gl::mintOriginKey(((m).originInterner), gl::StrSpan(e), gl::StrSpan(v)));
}

// prefixArgumentsWithU statified: every argument is `u_`-prefixed (new bytes
// built on the per-slot scratch arena), all other bytes pass through. The
// reference outputs are exactly what the former heap vector<string>+map version
// produced. The test thread leaves gl::WorkerContext::coreId() at -1, so the reserved
// scratch slot is exercised.
TEST(absorb_door_span_overloads, prefix_arguments_with_u) {
    gl::tests::ProverFixture ea("Peano");  // inits the scratch arenas (logicalCores+1)

    // No args: plain pass-through.
    ASSERT_TRUE(gl::DefinitionExpansion::prefixArgumentsWithU("(zero[])") == std::string("(zero[])"));
    // Every arg prefixed.
    ASSERT_TRUE(gl::DefinitionExpansion::prefixArgumentsWithU("(in3[a,b,c])")
                == std::string("(in3[u_a,u_b,u_c])"));
    ASSERT_TRUE(gl::DefinitionExpansion::prefixArgumentsWithU("(=[x,y])")
                == std::string("(=[u_x,u_y])"));
    // Already-`u_` args are prefixed again (the original prefixes every arg).
    ASSERT_TRUE(gl::DefinitionExpansion::prefixArgumentsWithU("(p[u_x])")
                == std::string("(p[u_u_x])"));
    // Repeated arg: the source is scanned token-by-token, each replaced once.
    ASSERT_TRUE(gl::DefinitionExpansion::prefixArgumentsWithU("(=[x,x])")
                == std::string("(=[u_x,u_x])"));
}

// Test-local heap oracle for the retired std::set<std::string> body of
// listLastRemovedArgsLE -- the byte-identity reference for the span-out-param form.
static std::vector<std::string> listLastRemovedArgsLEOracle(const gl::LogicalEntity& le) {
    std::set<std::string> uniqueArgs;
    for (const std::string& element : le.elements) {
        gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
        const int32_t argsN = gl::getArgsSpans(gl::StrSpan(element), args,
                                               gl::ExecutionParameters::MAX_ARITY);
        for (int32_t a = 0; a < argsN; ++a) {
            if (!(args[a].len >= 2 && args[a].ptr[0] == 'u' && args[a].ptr[1] == '_')) {
                uniqueArgs.insert(args[a].toStdString());
            }
        }
    }
    return std::vector<std::string>(uniqueArgs.begin(), uniqueArgs.end());
}

// listLastRemovedArgsLE statified: the former sorted std::vector<std::string>
// return (from a std::set) became a sorted-unique StrSpan out-param + count. The
// out spans alias le.elements; the sort/dedup reproduce the std::set order.
TEST(prover_span_twins, list_last_removed_args_le_matches_heap) {
    gl::tests::ProverFixture ea("Peano");

    // duplicate arg across elements (a, b) + u_-prefixed args (skipped) + distinct.
    gl::LogicalEntity le;
    le.category = "existence";
    le.elements = { "(P[a,u_x,b])", "(Q[b,a])", "(R[u_y,c])" };

    const std::vector<std::string> oracle = listLastRemovedArgsLEOracle(le);
    gl::StrSpan out[gl::ExecutionParameters::MAX_KEY_SLOTS];
    const int32_t n = gl::DefinitionExpansion::listLastRemovedArgsLE(
        le, out, gl::ExecutionParameters::MAX_KEY_SLOTS);

    ASSERT_EQ(static_cast<std::size_t>(n), oracle.size());
    for (int32_t i = 0; i < n; ++i)
        ASSERT_EQ(gl::StrSpan(out[i]).toStdString(), oracle[i]);

    // Span-run entry point directly (the LE form forwards to it).
    gl::StrSpan elemRun[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS + 1];
    const int32_t elemN = static_cast<int32_t>(le.elements.size());
    for (int32_t i = 0; i < elemN; ++i) elemRun[i] = gl::StrSpan(le.elements[i]);
    gl::StrSpan outSpan[gl::ExecutionParameters::MAX_KEY_SLOTS];
    const int32_t nSpan = gl::DefinitionExpansion::listLastRemovedArgsLE(
        gl::StrSpan("existence", 9), elemRun, elemN, outSpan,
        gl::ExecutionParameters::MAX_KEY_SLOTS);
    ASSERT_EQ(nSpan, n);
    for (int32_t i = 0; i < nSpan; ++i)
        ASSERT_EQ(gl::StrSpan(outSpan[i]).toStdString(), oracle[i]);
}

// getGlobalKey statified: the former std::vector<std::string> return (walk to
// the root sentinel, deepest-first, then std::reverse) became a caller-fill
// StrSpan out-param + count. The out spans alias the skeletonInterner (via
// exprKeyView); the reverse is done in place on the span array. Byte-identical
// to the retained vector oracle across a multi-level chain, a single-key chain,
// an intermediate LB with an empty exprKey (skipped, like the vector form), and
// the root sentinel alone (empty key).
TEST(prover_span_twins, get_global_key_span_matches_vector) {
    gl::tests::ProverFixture ea("Peano");  // inits the static memory pool

    gl::Memory root;                       // root sentinel: empty exprKey
    gl::Memory child;
    child.setExprKey("(=[a,b])");
    ((child).parentMemory) = &root;
    gl::Memory middle;                     // empty exprKey -> skipped by both
    ((middle).parentMemory) = &child;
    gl::Memory grand;
    grand.setExprKey("(in2[x,N])");
    ((grand).parentMemory) = &middle;

    const gl::Memory* nodes[] = { &grand, &child, &root };
    for (const gl::Memory* mb : nodes) {
        const std::vector<std::string> oracle = ea.blockKeyReader.getGlobalKey(*mb);
        gl::StrSpan out[64];
        const int32_t n = ea.blockKeyReader.getGlobalKey(*mb, out, 64);
        ASSERT_EQ(static_cast<std::size_t>(n), oracle.size());
        for (int32_t i = 0; i < n; ++i)
            ASSERT_EQ(gl::StrSpan(out[i]).toStdString(), oracle[i]);
    }
}

// dischargeToBeProved Part B: the proven single-chapter theorems ride a shared
// SealedPageSet as UpdateGlobalSingleChapterRec records. The drain's index-sort on
// updateGlobalSingleChapterLess orders by (theorem bytes, level verdict TRUE first,
// producer chain) — every key a pure function of proof state. The dispatch
// coreId is deliberately ABSENT from the order (a scheduling race outcome:
// ordering same-theorem records by it let the worker race pick the
// registration method), so the coreIds here are adversarial noise — within
// each theorem the true-verdict record carries the LARGER coreId and must
// still drain first. Appended scrambled; all (theorem, verdict) pairs
// distinct so the expected order is total without producers.
TEST(prover_span_twins, update_global_direct_sealed_drain_matches_sorted) {
    gl::GlobalMemoryManager m;
    m.init(gl::StaticMemoryConfig{ 1 << 20, 1 << 18 });
    gl::SealedPageSet ps;
    ps.bind(&m);

    struct Row { std::string thm; int coreId; bool verdict; };
    const std::vector<Row> input = {
        { "(=[b,a])", 2, false }, { "(=[a,b])", 9, true },
        { "(zero[])", 3, true },  { "(=[b,a])", 7, true },
        { "(=[a,b])", 0, false },
    };
    for (const auto& r : input) {
        ps.appendRecord(gl::UpdateGlobalSingleChapterRec{
            gl::SealedString::copyFrom(ps, r.thm.data(),
                static_cast<int32_t>(r.thm.size())),
            r.coreId, nullptr, r.verdict });
    }

    // Gather + index-sort via updateGlobalSingleChapterLess (the drain's replay order).
    std::vector<const gl::UpdateGlobalSingleChapterRec*> refs;
    ps.forEachRecord<gl::UpdateGlobalSingleChapterRec>(
        [&](const gl::UpdateGlobalSingleChapterRec& r) {
            refs.push_back(&r);
        });
    std::vector<int> idx(refs.size());
    for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return gl::tests::TheoremPublisherFixture::updateGlobalSingleChapterLess(
                   *refs[static_cast<std::size_t>(a)],
                   *refs[static_cast<std::size_t>(b)]) < 0;
    });

    // Expected: theorem bytes ascending; within a theorem, verdict true
    // first — the record's coreId never consulted.
    const std::vector<std::pair<std::string, bool>> oracle = {
        { "(=[a,b])", true }, { "(=[a,b])", false },
        { "(=[b,a])", true }, { "(=[b,a])", false },
        { "(zero[])", true },
    };

    ASSERT_EQ(idx.size(), oracle.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        const auto& r = *refs[static_cast<std::size_t>(idx[i])];
        ASSERT_EQ(gl::StrSpan(r.theorem).toStdString(), oracle[i].first);
        ASSERT_EQ(r.allLevelsInvolved, oracle[i].second);
    }
    ps.seal();
    ps.freePages();
}

// Verbatim retained heap oracle for the former std::string-returning expandSignature
// (moved to tests -- a prover-only heap form is not kept in production). Reproduces
// the AND / existence / implication / OR build + u_/it_/int_/c_ renaming byte-for-byte;
// the implication case delegates to the surviving member
// reconstructImplicationFullBindScratch. The single-threaded test thread leaves
// gl::WorkerContext::coreId() at -1, so the scratch slot is the reserved slotCount()-1.
static std::string expandSignatureOracle(gl::tests::ProverFixture& ea,
                                         const gl::LogicalEntity& le) {
    const std::string& category = le.category;
    const std::string& signature = le.signature;
    const std::vector<std::string>& elements = le.elements;

    gl::StrSpan sigArgsVec[gl::ExecutionParameters::MAX_ARITY];
    const int32_t sigArgsN = gl::getArgsSpans(gl::StrSpan(signature), sigArgsVec,
                                              gl::ExecutionParameters::MAX_ARITY);
    std::set<std::string> sigArgs;
    for (int32_t i = 0; i < sigArgsN; ++i) sigArgs.insert(sigArgsVec[i].toStdString());
    for (const auto& arg : sigArgs) {
        bool startsWithU = (arg.size() >= 2 && arg[0] == 'u' && arg[1] == '_');
        assert(startsWithU && "Signature arguments must start with 'u_' as per assumption.");
    }

    std::string result;
    if (category == "and") {
        if (elements.empty()) result = signature;
        else if (elements.size() == 1) result = elements[0];
        else {
            std::string current = elements[0];
            for (size_t i = 1; i < elements.size(); ++i)
                current = "(&" + current + elements[i] + ")";
            result = current;
        }
    }
    else if (category == "existence") {
        if (elements.size() < 2) result = signature;
        else {
            std::string body = elements[0];
            std::string head = elements[1];
            std::string negatedHead;
            if (!head.empty() && head[0] == '!') negatedHead = head.substr(1);
            else negatedHead = "!" + head;
            gl::StrSpan bodyArgs[gl::ExecutionParameters::MAX_ARITY];
            const int32_t bodyArgsN = gl::getArgsSpans(gl::StrSpan(body), bodyArgs,
                                                       gl::ExecutionParameters::MAX_ARITY);
            std::set<std::string> boundVars;
            for (int32_t i = 0; i < bodyArgsN; ++i) {
                std::string arg = bodyArgs[i].toStdString();
                if (sigArgs.find(arg) == sigArgs.end()) boundVars.insert(arg);
            }
            std::string varsStr;
            for (const auto& v : boundVars) {
                if (!varsStr.empty()) varsStr += ",";
                varsStr += v;
            }
            result = "!(>[" + varsStr + "]" + body + negatedHead + ")";
        }
    }
    else if (category == "implication") {
        if (elements.empty()) result = signature;
        else {
            std::vector<std::string> chain = elements;
            std::string head = chain.back();
            chain.pop_back();
            const int32_t chainN = static_cast<int32_t>(chain.size());
            assert(chainN <= 64 && "expandSignature: implication chain exceeds 64");
            gl::StrSpan chainSpans[64];
            for (int32_t i = 0; i < chainN; ++i) chainSpans[i] = gl::StrSpan(chain[i]);
            gl::ScratchArena& a =
                gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
            result = gl::ImplicationBuilder::reconstructImplicationFullBindScratch(
                a, chainSpans, chainN, gl::StrSpan(head)).toStdString();
        }
    }
    else if (category == "or") {
        if (elements.empty()) result = signature;
        else if (elements.size() == 1) result = elements[0];
        else {
            // Elements carry true disjunct polarity; the conjunct form is the
            // element's negation with double-negation cancellation. The
            // or-so-far is itself a disjunct of the next level, so it too
            // enters negated (its !(&…) form cancels to the bare (&…)).
            const auto neg = [](const std::string& e) {
                return (!e.empty() && e[0] == '!') ? e.substr(1) : "!" + e;
            };
            std::string current = "!(&" + neg(elements[0]) + neg(elements[1]) + ")";
            for (size_t i = 2; i < elements.size(); ++i)
                current = "!(&" + neg(current) + neg(elements[i]) + ")";
            result = current;
        }
    }
    else {
        assert(false && "Forbidden category encountered in expandSignature.");
        return signature;
    }

    if (category == "implication") return result;

    gl::ScratchArena& esArena =
        gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    gl::ScratchScope esScope(esArena);
    gl::StrReplacement pairs[512];
    int32_t pairN = 0;
    int esLevel = 0, esId = 0;
    gl::collectExprTokens(gl::StrSpan(result), [&](const gl::StrSpan& t) {
        if (t.len >= 2 && t.ptr[0] == 'u' && t.ptr[1] == '_') {
            assert(pairN < 512 && "expandSignature rename pairs exceed 512");
            pairs[pairN++] = gl::StrReplacement{ t, gl::StrSpan(t.ptr + 2, t.len - 2) };
        }
        else if (gl::matchItLevId(t, esLevel, esId) || gl::matchIntLevId(t, esLevel, esId)) {
            // it_ / int_ tokens are kept as-is.
        }
        else {
            assert(pairN < 512 && "expandSignature rename pairs exceed 512");
            char* cval = esArena.allocBytes(2 + t.len);
            cval[0] = 'c'; cval[1] = '_';
            std::memcpy(cval + 2, t.ptr, static_cast<size_t>(t.len));
            pairs[pairN++] = gl::StrReplacement{ t, gl::StrSpan(cval, 2 + t.len) };
        }
    });
    return gl::replaceKeysToString(gl::StrSpan(result), pairs, pairN);
}

// expandSignature statified: the former std::string return built from
// std::set/std::vector/std::string scratch became a 0% heap arena builder onto a
// caller ScratchArena (no internal ScratchScope). Byte-identical to the retained
// heap oracle across every category + rename branch.
TEST(prover_span_twins, expand_signature_scratch_matches_heap) {
    gl::tests::ProverFixture ea("Peano");  // inits the global scratch arenas
    gl::ScratchArena& arena =
        gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);

    std::vector<gl::LogicalEntity> cases;
    cases.push_back(gl::LogicalEntity(
        "and", { "(P[u_a,x])", "(Q[u_b])", "(R[u_a,y])" }, "(sig[u_a,u_b])", 2));
    cases.push_back(gl::LogicalEntity(
        "existence", { "(body[u_a,z,w])", "(head[u_a])" }, "(sig[u_a])", 1));
    cases.push_back(gl::LogicalEntity(
        "existence", { "(body[u_a,z])", "!(head[u_a])" }, "(sig[u_a])", 1));
    cases.push_back(gl::LogicalEntity(
        "implication", { "(a[u_x])", "(b[u_y])", "(c[u_x,u_y])" }, "(sig[u_x,u_y])", 2));
    cases.push_back(gl::LogicalEntity(
        "or", { "(d0[u_a])", "(d1[u_b])", "(d2[u_c])" }, "(sig[u_a])", 1));
    cases.push_back(gl::LogicalEntity(
        "or", { "(=[u_a,u_b])", "!(=[u_c,u_d])" }, "(sig[u_a,u_b,u_c,u_d])", 4));
    // rename branches: u_ stripped, int_lev kept-or-c_ (both paths agree), plain -> c_.
    cases.push_back(gl::LogicalEntity(
        "and", { "(P[u_a,int_0_lev_0,plain])", "(Q[u_b])" }, "(sig[u_a,u_b])", 2));

    for (const gl::LogicalEntity& le : cases) {
        const std::string oracle = expandSignatureOracle(ea, le);
        gl::ScratchScope sc(arena);
        const gl::ScratchString twin = gl::DefinitionExpansion::expandSignature(le, arena);
        ASSERT_EQ(gl::StrSpan(twin).toStdString(), oracle);

        // Span-run entry point directly (the LE form forwards to it).
        gl::StrSpan elemRun[gl::ExecutionParameters::MAX_INSTRUCTION_ELEMENTS + 1];
        const int32_t elemN = static_cast<int32_t>(le.elements.size());
        for (int32_t i = 0; i < elemN; ++i) elemRun[i] = gl::StrSpan(le.elements[i]);
        const gl::ScratchString twinSpan = gl::DefinitionExpansion::expandSignature(
            gl::StrSpan(le.category), gl::StrSpan(le.signature), elemRun, elemN, arena);
        ASSERT_EQ(gl::StrSpan(twinSpan).toStdString(), oracle);
    }
}

// Mixed-polarity or: a registered element may carry its true (negated) sign;
// the expansion negates with double-negation cancellation, so a negated
// disjunct contributes its bare positive core. A positive-only store would
// flip the disjunct's sign on round-trip and mint a FALSE or compound
// ((a=b) OR (c=d) instead of (a=b) OR !(c=d)).
TEST(prover_span_twins, expand_signature_or_negated_disjunct_cancels) {
    gl::tests::ProverFixture ea("Peano");
    gl::ScratchArena& arena =
        gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    const gl::LogicalEntity le(
        "or", { "(=[u_a,u_b])", "!(=[u_c,u_d])" }, "(sig[u_a,u_b,u_c,u_d])", 4);
    gl::ScratchScope sc(arena);
    const gl::ScratchString twin = gl::DefinitionExpansion::expandSignature(le, arena);
    ASSERT_EQ(gl::StrSpan(twin).toStdString(),
              std::string("!(&!(=[a,b])(=[c,d]))"));
    ASSERT_EQ(expandSignatureOracle(ea, le),
              std::string("!(&!(=[a,b])(=[c,d]))"));
}

// k >= 3 or-expansion nests the or-so-far NEGATED: its !(&…) form cancels
// to the bare positive (&…) conjunct, so the nest reads (D1 v D2) v D3.
// The former builder inserted the or-so-far un-negated — semantically
// NOT(D1 v D2) v D3 — byte-mirrored in the verifier's
// _build_or_from_elements, so the prover-vs-verifier compare PASSED on
// the wrong form (the D-260 latent defect). Literal-bytes assertions so
// a shared oracle/production error cannot mask again.
TEST(prover_span_twins, expand_signature_or_three_disjuncts_nests_negated) {
    gl::tests::ProverFixture ea("Peano");
    gl::ScratchArena& arena =
        gl::scratchArenas().forSlot(gl::scratchArenas().slotCount() - 1);
    const gl::LogicalEntity le(
        "or", { "(d0[u_a])", "(d1[u_b])", "(d2[u_c])" }, "(sig[u_a])", 1);
    gl::ScratchScope sc(arena);
    const gl::ScratchString twin = gl::DefinitionExpansion::expandSignature(le, arena);
    ASSERT_EQ(gl::StrSpan(twin).toStdString(),
              std::string("!(&(&!(d0[a])!(d1[b]))!(d2[c]))"));
    ASSERT_EQ(expandSignatureOracle(ea, le),
              std::string("!(&(&!(d0[a])!(d1[b]))!(d2[c]))"));

    // A negated third disjunct still cancels to its bare positive core.
    const gl::LogicalEntity leNeg(
        "or", { "(d0[u_a])", "(d1[u_b])", "!(d2[u_c])" }, "(sig[u_a])", 1);
    gl::ScratchScope sc2(arena);
    const gl::ScratchString twinNeg = gl::DefinitionExpansion::expandSignature(leNeg, arena);
    ASSERT_EQ(gl::StrSpan(twinNeg).toStdString(),
              std::string("!(&(&!(d0[a])!(d1[b]))(d2[c]))"));
}

// Test-local heap oracle for the retired std::set<std::string> body of
// getRemainingArgs -- the byte-identity reference for the span-out-param form.
static std::vector<std::string> getRemainingArgsOracle(const std::vector<std::string>& key) {
    std::set<std::string> argsWithoutUPrefix;
    for (std::size_t i = 0; i < key.size(); ++i) {
        gl::StrSpan sp[gl::ExecutionParameters::MAX_ARITY];
        const int32_t n = gl::getArgsSpans(gl::StrSpan(key[i]), sp,
                                           gl::ExecutionParameters::MAX_ARITY);
        for (int32_t j = 0; j < n; ++j) {
            const std::string arg = sp[j].toStdString();
            if (arg.size() >= 2 && arg[0] == 'u' && arg[1] == '_') {
                int uCount = 0;
                std::size_t pos = 0;
                while ((pos = arg.find("u_", pos)) != std::string::npos) { ++uCount; pos += 2; }
                assert(uCount == 1 && "Argument starting with 'u_' must not contain additional 'u_' substrings");
                argsWithoutUPrefix.insert(arg.substr(2));
            }
        }
    }
    return std::vector<std::string>(argsWithoutUPrefix.begin(), argsWithoutUPrefix.end());
}

// getRemainingArgs statified: the former sorted std::set<std::string> return became
// a sorted-unique StrSpan out-param + count. The out spans alias key; the sort/dedup
// reproduce the std::set order (so the downstream NameMap mint sequence is unchanged).
TEST(prover_span_twins, get_remaining_args_matches_heap) {
    gl::tests::ProverFixture ea("Peano");

    // u_ args stripped, non-u_ args (x, c) ignored, duplicate stripped tail (a).
    const std::vector<std::string> key = {
        "(P[u_a,x,u_b])", "(Q[u_a,c])", "(R[u_d])"
    };
    const std::vector<std::string> oracle = getRemainingArgsOracle(key);
    gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    const int32_t n = gl::HashKeyBuilder::getRemainingArgs(
        key, out, gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);

    ASSERT_EQ(static_cast<std::size_t>(n), oracle.size());
    for (int32_t i = 0; i < n; ++i)
        ASSERT_EQ(gl::StrSpan(out[i]).toStdString(), oracle[i]);
}

// Retained heap oracle for the former std::set<std::string>-returning
// findDigitArgs (moved to tests; a prover-only heap form is not kept in
// production), following the always-input rule: configured inputs minus the
// anchor's arguments minus every argument at a non-input slot of a configured
// element. Uses the same gl::tests::ProverFixture config state (operators /
// coreExpressionMap / anchorInfo) the twin reads, so the differential comparison is
// meaningful. The dropped-from-the-twin coreExpressionMap parameter is read here as
// ea.coreExpressionMap (the value every caller passed).
static std::set<std::string> findDigitArgsOracle(gl::tests::ProverFixture& ea,
        const std::string& theorem, const ce::AnchorInfo& anchor) {
    std::vector<std::string> chain;
    gl::StrSpan headSpan;
    ce::disintegrateImplicationSpans(gl::StrSpan(theorem), headSpan,
        [&chain](gl::StrSpan keySpan, const gl::StrSpan*, int32_t) {
            chain.push_back(keySpan.toStdString());
        });
    chain.push_back(headSpan.toStdString());

    for (const auto& element : chain) {
        bool contains = element.find(ea.anchorInfo.name) != std::string::npos;
        if (ea.canonicalizer.isEquality(element) || contains) continue;
        std::string stripped = element;
        if (stripped.size() >= 2 && stripped[0] == '!' && stripped[1] == '(')
            stripped = stripped.substr(1, stripped.size() - 2) + ")";
        if (ea.canonicalizer.isEquality(stripped)) continue;
        std::string coreExpr = gl::extractExpressionSpan(gl::StrSpan(stripped)).toStdString();
        if (gl::CompiledDefinitionFixture::operators(ea.definitions).find(coreExpr) == gl::CompiledDefinitionFixture::operators(ea.definitions).end()
            && gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).find(coreExpr) == gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).end()) {
            if (coreExpr.find("existence") == 0) continue;
            return {};
        }
    }

    std::set<std::string> allInputArgs;
    for (const auto& element : chain) {
        std::string coreExpr = gl::extractExpressionUniversalSpan(gl::StrSpan(element)).toStdString();
        auto it = gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).find(coreExpr);
        if (it != gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).end()) {
            const auto& cfg = it->second;
            if (!cfg.inputIndices.empty()) {
                gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
                const int32_t argsN = gl::getArgsSpans(gl::StrSpan(element), args,
                                                       gl::ExecutionParameters::MAX_ARITY);
                for (int idx : cfg.inputIndices)
                    if (idx >= 0 && idx < argsN) allInputArgs.insert(args[idx].toStdString());
            }
        }
    }
    for (const auto& element : chain) {
        if (element.find(anchor.name) != std::string::npos) {
            gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
            const int32_t argsN = gl::getArgsSpans(gl::StrSpan(element), args,
                                                   gl::ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argsN; ++a) allInputArgs.erase(args[a].toStdString());
        }
    }
    // Always an input (D-580): every
    // argument at a non-input slot of a configured element (its output, or a
    // slot that is neither input nor output) is removed.
    std::set<std::string> nonInputArgs;
    for (const auto& element : chain) {
        std::string coreExpr = gl::extractExpressionUniversalSpan(gl::StrSpan(element)).toStdString();
        auto it = gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).find(coreExpr);
        if (it != gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions).end()) {
            const auto& cfg = it->second;
            gl::StrSpan args[gl::ExecutionParameters::MAX_ARITY];
            const int32_t argsN = gl::getArgsSpans(gl::StrSpan(element), args,
                                                   gl::ExecutionParameters::MAX_ARITY);
            for (int32_t a = 0; a < argsN; ++a) {
                bool input = false;
                for (int idx : cfg.inputIndices) input = input || idx == a;
                if (!input) nonInputArgs.insert(args[a].toStdString());
            }
        }
    }
    for (const auto& arg : nonInputArgs) allInputArgs.erase(arg);
    return allInputArgs;
}

// findDigitArgs statified: the former std::set<std::string> return became a
// sorted-unique StrSpan out-param + count, and the unused coreExpressionMap param
// was dropped (reads route through coreConfig). Byte-identical (content AND
// compareSpans order) to the retained heap oracle across the branch battery.
TEST(prover_span_twins, find_digit_args_matches_heap) {
    gl::tests::ProverFixture ea("Peano");
    const std::vector<std::string> cases = {
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))",  // anchor + operator
        // Equality cases are well typed: `=` now joins its arguments' types
        // (I-267) and a set/number join asserts.
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[2,6]))", // anchor + equality
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))", // digit equality
        "(AnchorPeano[1,2,3,4,5,6])",                          // anchor alone
        "(>[1,2]!(in[1,2])(in[2,1]))",                        // negated premise (strip path)
        "(>[1,2,3](in2[1,2,3])(in[1,2]))",                    // chained operators
    };
    for (const std::string& theorem : cases) {
        const std::set<std::string> oracle = findDigitArgsOracle(ea, theorem, ea.anchorInfo);
        gl::CompiledDefinitionFixture::sync(ea.definitions);
        gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t n = ea.scopeTypes.findDigitArgs(theorem, ea.anchorInfo, out,
            gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        ASSERT_EQ(static_cast<std::size_t>(n), oracle.size());
        // compareSpans order == std::set order, so out[i] matches oracle's i-th.
        std::set<std::string>::const_iterator it = oracle.begin();
        for (int32_t i = 0; i < n; ++i, ++it)
            ASSERT_EQ(gl::StrSpan(out[i]).toStdString(), *it);
    }
}

// findDigitArgs — the new StrSpan overload is the real body; the std::string
// form delegates to it. Byte-twin (Rule 18): the two spellings yield an
// identical out run (same count, same spans in compareSpans order) across the
// branch battery.
TEST(prover_span_twins, find_digit_args_span_matches_string) {
    gl::tests::ProverFixture ea("Peano");
    const std::vector<std::string> cases = {
        "(>[1,2,3](AnchorPeano[1,2,3,4,5,6])(in2[1,2,3]))",  // anchor + operator
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(=[2,6]))", // anchor + equality
        "(>[1,2,3,4,5,6](AnchorPeano[1,2,3,4,5,6])(>[7,8](in2[7,8,3])(=[7,8])))", // digit equality
        "(AnchorPeano[1,2,3,4,5,6])",                          // anchor alone
        "(>[1,2]!(in[1,2])(in[2,1]))",                        // negated premise (strip path)
        "(>[1,2,3](in2[1,2,3])(in[1,2]))",                    // chained operators
    };
    for (const std::string& theorem : cases) {
        gl::StrSpan outStr[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t nStr = ea.scopeTypes.findDigitArgs(theorem, ea.anchorInfo, outStr,
            gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        gl::StrSpan outSpan[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t nSpan = ea.scopeTypes.findDigitArgs(gl::StrSpan(theorem), ea.anchorInfo,
            outSpan, gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        ASSERT_EQ(nStr, nSpan);
        for (int32_t i = 0; i < nStr; ++i)
            ASSERT_EQ(gl::StrSpan(outStr[i]).toStdString(),
                      gl::StrSpan(outSpan[i]).toStdString());
    }
}

// Induction variables are always-input arguments
// (D-580): a `(1)`-typed configured input
// qualifies only when none of its occurrences sits at an output slot, at a slot
// its element's configuration lists as neither input nor output, or in the
// anchor; a property's non-input arguments are never candidates (D-565
// retired).
TEST(induction_variables, find_digit_args_keeps_only_always_input_arguments) {
    gl::tests::ProverFixture ea("FTA");
    std::string compiledI4 =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])"
        "!(>[10](in[10,1])(>[11](sequence[1,4,2,10,11])!(primeFactorSeq[1,3,4,5,2,6,7,10,11,9])))))";
    ea.structuralCompiler.compileConjecture(compiledI4);
    struct Case { const char* theorem; std::vector<std::string> expected; };
    const std::vector<Case> cases = {
        // Twin fold premises with numeric output p and inputs P/k: k (9) only.
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](fold[1,3,4,5,10,2,9,11])(>[12](fold[1,3,4,5,12,2,9,11])(=[10,12]))))",
          { "9" } },
        // 10-arg I5: primeFactorSeq has free numeric parameter k (9, 12), input P (10, 13), and output n (11).
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](primeFactorSeq[1,3,4,5,2,6,7,9,10,11])(>[12,13](primeFactorSeq[1,3,4,5,2,6,7,12,13,11])(=[10,13]))))",
          { "12", "9" } },
        // 10-arg I4 (compiled): preorder's input n (9) survives; inner existential k (10) is not an outer binder.
        { compiledI4.c_str(),
          { "9" } },
        // FTA2 row 6: appendToSequence is an operator in FTA2 (inputs n, a,
        // f; output g), so its index (9) and appended value (10) are inputs
        // (D-569); ordered's sequence slots are neither, but they hold no
        // candidate.
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11,12](appendToSequence[9,10,11,12])(>[](ordered[1,4,12])(ordered[1,4,11]))))",
          { "10", "9" } },
        // in2's output 10 discards the input m (10) of fold; its p (12) is an output.
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](in2[9,10,3])(>[11,12](fold[1,3,4,5,11,2,10,12])(ordered[1,4,11]))))",
          { "9" } },
        // fold takes the end point (9) as its input; sequence has input seq (`10`) and free parameter m (`9`).
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10](sequence[1,4,2,9,10])(>[11](fold[1,3,4,5,10,2,9,11])(ordered[1,4,10]))))",
          { "9" } },
        // sequence has non-combinable start n (`9`, excluded), combinable free parameter m (`10`, allowed), and input seq (`11`).
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9,10,11](sequence[1,4,9,10,11])(ordered[1,4,11])))",
          { "10" } },
        // Both `interval` and `minimum` have zero configured inputs, so their
        // free parameters (`m`) do not qualify as induction candidates (`D-580`).
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])(>[10](interval[1,4,2,9,10])(>[11](minimum[1,4,10,11])(prime[1,4,5,6,7,11])))))",
          { } },
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](preorder[1,4,7,9])(>[10](interval[1,4,9,2,10])(ordered[1,4,10]))))",
          { } },
        // in's element slot is its input: x (9) stays; s(x) (10) is in2's
        // output.
        { "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](in2[9,10,3])(preorder[1,4,9,10]))))",
          { "9" } },
    };
    for (const Case& c : cases) {
        // The output spans alias the theorem, so it outlives the reads.
        const std::string theorem(c.theorem);
        gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
        const int32_t n = ea.scopeTypes.findDigitArgs(theorem, ea.anchorInfo, out,
            gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
        ASSERT_EQ(static_cast<std::size_t>(n), c.expected.size());
        for (int32_t i = 0; i < n; ++i)
            ASSERT_EQ(out[i].toStdString(), c.expected[static_cast<std::size_t>(i)]);
    }
}

// The always-input test: an occurrence at an output slot or at a slot that is
// neither input nor output reports the candidate; input slots and elements
// without a core configuration do not.
TEST(induction_variables, occurs_outside_input_slot_reports_output_and_neither_slots) {
    gl::tests::ProverFixture ea("FTA");
    const auto span = [](const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    };
    const gl::StrSpan chain[] = {
        span("(preorder[1,4,7,9])"),
        span("(interval[1,4,11,9,10])"),
        span("(in2[12,13,3])"),
        span("(in[12,1])"),
        span("(notConfiguredCore[14])"),
    };
    const int32_t chainN = static_cast<int32_t>(sizeof(chain) / sizeof(chain[0]));
    // `interval` has zero configured inputs, so `interval.m` (`9`) is a
    // non-input slot and disqualifies the candidate (`D-580`).
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("9")));
    // `interval.n` (`11`) also disqualifies.
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("11")));
    // in2's value slot is its output.
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("13")));
    // in2's and in's element slots are inputs.
    ASSERT_FALSE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("12")));
    // An element without a core configuration is not read.
    ASSERT_FALSE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("14")));
    // A name that does not occur is not reported.
    ASSERT_FALSE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("15")));
}

// A compiled existence head minted in an earlier batch receives a synthetic
// CoreExpressionConfig entry (empty inputIndices) via extendCoreExpressionMap
// without entering configuredNames(). Both occursOutsideInputSlot and
// findDigitArgs must ignore that synthetic entry so induction variables on the
// existence head's arguments remain eligible.
TEST(induction_variables, extended_compiled_existence_head_does_not_disqualify_digits) {
    gl::tests::ProverFixture ea("FTA");
    const std::string remEx =
        ea.structuralCompiler.compileExpression("!(>[11](in[11,1])!(remainder[1,4,5,9,10,11]))");
    const std::string exCore = ce::extractExpression(remEx);
    const gl::LogicalEntity* entity = ea.definitions.compiledEntity(gl::StrSpan(exCore));
    ASSERT_TRUE(entity != nullptr);

    ce::CoreExpressionConfig extended;
    extended.arity = entity->arity;
    extended.signature = entity->signature;
    extended.definition = entity->signature;
    gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions)[exCore] = extended;
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    ASSERT_TRUE(ea.definitions.coreConfig(gl::StrSpan(exCore)) != nullptr);
    ASSERT_TRUE(ea.definitions.configuredNames().count(exCore) == 0);

    const auto span = [](const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    };
    const gl::StrSpan chain[] = {
        span("(in[9,1])"),
        span("(preorder[1,4,6,10])"),
        gl::StrSpan(remEx),
    };
    const int32_t chainN = static_cast<int32_t>(sizeof(chain) / sizeof(chain[0]));
    ASSERT_FALSE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("9")));
    ASSERT_FALSE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("10")));

    const std::string conjecture =
        "(>[1,2,3,4,5,6,7,8](AnchorFTA[1,2,3,4,5,6,7,8])(>[9](in[9,1])(>[10](preorder[1,4,6,10])"
        + remEx + ")))";
    gl::StrSpan out[gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS];
    const int32_t n = ea.scopeTypes.findDigitArgs(conjecture, ea.anchorInfo, out,
        gl::ExecutionParameters::MAX_ADMISSION_REM_ARGS);
    std::vector<std::string> digits;
    digits.reserve(static_cast<std::size_t>(n));
    for (int32_t i = 0; i < n; ++i) digits.push_back(out[i].toStdString());
    ASSERT_EQ(digits, (std::vector<std::string>{ "10", "9" }));
}

TEST(induction_variables, occurs_outside_input_slot_allows_domain_free_param_slot) {
    gl::tests::ProverFixture ea("FTA");
    auto& coreMap = gl::CompiledDefinitionFixture::coreExpressionMap(ea.definitions);
    ASSERT_TRUE(coreMap.count("sequence") > 0);
    auto& seqCfg = coreMap.at("sequence");
    seqCfg.inputIndices = { 4 };  // `seq` (`P(x(1)(1))`)
    seqCfg.outputIndices.clear();
    seqCfg.definitionSets["3"] = { "(1)", false };
    seqCfg.definitionSets["4"] = { "(1)", true };  // combinable free parameter `m`
    gl::CompiledDefinitionFixture::sync(ea.definitions);

    const auto span = [](const char* s) {
        return gl::StrSpan(s, static_cast<int32_t>(std::strlen(s)));
    };
    const gl::StrSpan chain[] = {
        span("(in[10,1])"),
        span("(sequence[1,4,2,10,11])"),
        span("(interval[1,4,2,12,13])"),
        span("(in2[14,15,3])"),
    };
    const int32_t chainN = static_cast<int32_t>(sizeof(chain) / sizeof(chain[0]));

    // `10` appears at `in[10,1]` (input) and combinable `sequence.m` (`sequence` has
    // non-`(1)` input `seq`) -> allowed.
    ASSERT_FALSE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("10")));
    // `interval` has zero configured inputs, so `interval.m` (`12`) is disqualified (`D-580`).
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("12")));
    // Non-combinable `interval.n` (`2`) disqualifies when occupied by a candidate.
    const gl::StrSpan nonCombInterval[] = { span("(interval[1,4,16,12,13])") };
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(nonCombInterval, 1, span("16")));
    // `in2` output (`15`) still disqualifies because `in2` is an operator.
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("15")));

    // Direct unit checks on ScopeTypeResolver::isFreeNumericParamSlot.
    ea.definitions.syncStaticImage();
    ASSERT_TRUE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("sequence")), 3));   // sequence.m (higher-order input seq)
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("sequence")), 2));  // sequence.n (combinable=false)
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("sequence")), 4));  // sequence.seq (input P(x(1)(1)))
    ASSERT_TRUE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("primeFactorSeq")), 7));  // k (higher-order input P)
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("primeFactorSeq")), 9)); // n (output)
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("interval")), 3));       // interval has 0 inputs

    // A `(1)`-only-input predicate must NOT promote free `(1)` slots.
    const gl::StaticCoreConfig* seqStatic = ea.definitions.staticImage().coreConfig(span("sequence"));
    ASSERT_TRUE(seqStatic != nullptr);
    gl::StaticCoreConfig firstOrderOnly = *seqStatic;
    const int32_t firstOrderInputs[1] = { 2 };
    const gl::StaticDefSetEntry firstOrderDefs[1] = { { span("3"), span("(1)"), true } };
    firstOrderOnly.inputIndices = gl::StaticSpan<int32_t>{ firstOrderInputs, 1 };
    firstOrderOnly.definitionSets = gl::StaticSpan<gl::StaticDefSetEntry>{ firstOrderDefs, 1 };
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(firstOrderOnly, 3));

    // A slot marked `noInductionIndices` on a higher-order carrier is excluded.
    seqCfg.noInductionIndices = { 3 };
    ea.definitions.markStaticImageDirty();
    ea.definitions.syncStaticImage();
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("sequence")), 3));
    seqCfg.noInductionIndices.clear();

    // Non-combinable `sequence.m` (`false`) disqualifies `10` as a neither slot.
    seqCfg.definitionSets["4"] = { "(1)", false };
    ea.definitions.markStaticImageDirty();
    ea.definitions.syncStaticImage();
    ASSERT_FALSE(gl::ScopeTypeResolver::isFreeNumericParamSlot(*ea.definitions.staticImage().coreConfig(span("sequence")), 3));
    ASSERT_TRUE(ea.scopeTypes.occursOutsideInputSlot(chain, chainN, span("10")));
}
