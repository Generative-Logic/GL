/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

/// @file
/// @brief Unit tests for the runtime-measurement infrastructure
///        (`rt_tracker.hpp` / `rt_tracker.cpp`).
///
/// @details
/// Positive + negative coverage of the RTTracker / RTScope pair. The
/// tests inject custom trigger and min-percentage thresholds via the
/// test-only two-int constructor so they execute in milliseconds
/// instead of having to wait the production-default 120 s. The
/// production constructor uses the `RTMeasurementParameters` defaults
/// and is exercised indirectly by anyone who builds with
/// `RT_MEASUREMENT = 1`; it does not need a direct test because the
/// only difference is the threshold values.
///
/// Each test that produces a `.rt/` file cleans up after itself via
/// `std::filesystem::remove`; the file lifecycle is per-call by
/// design so cleanup is a test concern, not a production one.

#include <cstddef>
#include <utility>
#include "test_harness.hpp"

#include "../memory.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/kernel_timing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

namespace {

/// Slurp a file's content into a string. Used to inspect what the
/// tracker wrote to `.rt/<chain>.log`.
std::string readWholeFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/// Build a three-deep LB chain (root sentinel + two children) sharing
/// the parent-pointer convention used by the elementary step:
/// root has empty `exprKey` + nullptr parent, every other LB carries
/// its own `exprKey` and a back-pointer.
///
/// The output `leaf` is the innermost LB; the caller passes it to the
/// tracker constructor. The two parents must outlive the tracker.
struct SyntheticChain {
    gl::Memory root;
    gl::Memory middle;
    gl::Memory leaf;
};

void buildSyntheticChain(SyntheticChain& c,
                         const std::string& middle_key,
                         const std::string& leaf_key) {
    ((c.middle).parentMemory) = &c.root;
    c.middle.setExprKey(middle_key);
    ((c.middle).level)        = 0;
    ((c.leaf).parentMemory)   = &c.middle;
    c.leaf.setExprKey(leaf_key);
    ((c.leaf).level)          = 1;
}

/// Return the expected `.rt/<file>.log` path for a given sanitized
/// chain filename. Mirrors the production logic in rt_tracker.cpp.
std::string rtFilePath(const std::string& chain_filename) {
    return std::string(".rt/") + chain_filename + ".log";
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Test 1 — chain build + filename sanitization round-trip.
// ---------------------------------------------------------------------------
//
// The human-readable chain renders root -> leaf with `(root)` for the
// sentinel. The filename form replaces every filesystem-unsafe character
// with `_`.

TEST(rt_tracker, chain_human_and_filename_round_trip) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[v1,v2])");

    ::gl::rt_tracker::RTTracker tracker(c.leaf, /*triggerSeconds=*/9999,
                                        /*minPercentage=*/2);

    // Human chain shows the sentinel and both children, root -> leaf.
    ASSERT_EQ(tracker.chainHuman(),
              std::string("(root) -> (AnchorPeano[N,i0,s]) -> (=[v1,v2])"));

    // Filename strips the brackets / commas / arrows / spaces; underscores
    // are kept literally; nothing else maps to a path-traversal token.
    const std::string& fn = tracker.chainFilename();
    ASSERT_EQ(fn.find('/'),  std::string::npos);
    ASSERT_EQ(fn.find('\\'), std::string::npos);
    ASSERT_EQ(fn.find('('),  std::string::npos);
    ASSERT_EQ(fn.find('['),  std::string::npos);
    ASSERT_EQ(fn.find(','),  std::string::npos);
    ASSERT_EQ(fn.find(' '),  std::string::npos);
    // Anchor word survives so `ls .rt/` groups by outermost LB.
    ASSERT_NE(fn.find("AnchorPeano"), std::string::npos);
}

// The chain-selected audit accepts the tracker's own root-to-leaf chain and
// the leaf-to-root `[RT-LB]` print of the same chain; a shorter, longer,
// differing or empty selection selects nothing.
TEST(rt_tracker, audit_chain_selection_matches_complete_chain_only) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[v1,v2])");
    ::gl::rt_tracker::RTTracker tracker(c.leaf, /*triggerSeconds=*/9999,
                                        /*minPercentage=*/2);
    const std::string& chain = tracker.chainHuman();
    using ::gl::rt_tracker::RTTracker;
    ASSERT_TRUE(RTTracker::auditChainSelects(chain,
        "(root) -> (AnchorPeano[N,i0,s]) -> (=[v1,v2])"));
    ASSERT_TRUE(RTTracker::auditChainSelects(chain,
        "(=[v1,v2]) <- (AnchorPeano[N,i0,s]) <- (root)"));
    ASSERT_FALSE(RTTracker::auditChainSelects(chain, ""));
    ASSERT_FALSE(RTTracker::auditChainSelects(chain,
        "(=[v1,v2]) <- (AnchorPeano[N,i0,s])"));                 // root missing
    ASSERT_FALSE(RTTracker::auditChainSelects(chain,
        "(root) -> (AnchorPeano[N,i0,s])"));                      // parent only
    ASSERT_FALSE(RTTracker::auditChainSelects(chain,
        "(=[v1,v3]) <- (AnchorPeano[N,i0,s]) <- (root)"));       // other leaf
    ASSERT_FALSE(RTTracker::auditChainSelects(chain,
        "(=[v1,v2]) <- (=[v1,v2]) <- (AnchorPeano[N,i0,s]) <- (root)"));
}

// ---------------------------------------------------------------------------
// Test 2 — under-trigger run leaves no file behind.
// ---------------------------------------------------------------------------
//
// Trigger 9999 s, scopes that close in microseconds → no refresh fires,
// no file appears at `.rt/<chain>.log`.

TEST(rt_tracker, under_trigger_writes_no_file) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[a,b])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/9999,
                                            /*minPercentage=*/2);
        path = rtFilePath(tracker.chainFilename());

        // Make sure the file does not exist before we open any scope —
        // otherwise the test would be confused by leftover state.
        std::error_code ec;
        std::filesystem::remove(path, ec);

        {
            ::gl::rt_tracker::RTScope s(tracker, "PHASE_A");
            // Tiny actual work; far below 9999 s.
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    ASSERT_TRUE(!std::filesystem::exists(path));
}

// ---------------------------------------------------------------------------
// Test 3 — over-trigger run writes a file with the expected shape.
// ---------------------------------------------------------------------------
//
// Trigger 0 s, every scope close calls refreshIfTriggered() which writes
// the snapshot. We verify the file appears, contains the chain header and
// the section label. Display threshold 0 % shows every row, so the row is
// there however long a write takes: under a nonzero threshold a slow write
// would push the 2 ms row below its share of the call's elapsed time.

TEST(rt_tracker, over_trigger_writes_table_with_chain_and_label) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[c,d])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        {
            ::gl::rt_tracker::RTScope s(tracker, "SOLE_PHASE");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        // Scope close has fired refreshIfTriggered (trigger == 0 always
        // fires). The file is on disk now.
    }
    ASSERT_TRUE(std::filesystem::exists(path));

    const std::string body = readWholeFile(path);
    ASSERT_NE(body.find("LB chain (root -> leaf):"), std::string::npos);
    ASSERT_NE(body.find("(AnchorPeano[N,i0,s])"),    std::string::npos);
    ASSERT_NE(body.find("(=[c,d])"),                 std::string::npos);
    ASSERT_NE(body.find("SOLE_PHASE"),               std::string::npos);
    // Trigger threshold echoed in the file.
    ASSERT_NE(body.find("Trigger threshold          : 0 s"),
              std::string::npos);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 4 — nested scopes attribute exclusive self-time.
// ---------------------------------------------------------------------------
//
// Outer scope opens, sleeps briefly, then opens an inner scope and
// sleeps inside it. The outer scope's self_ns should reflect only the
// pre-inner sleep; the inner scope's self_ns should reflect the inner
// sleep.

TEST(rt_tracker, nested_scopes_exclusive_self_time) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[e,f])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        {
            ::gl::rt_tracker::RTScope outer(tracker, "OUTER");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            {
                ::gl::rt_tracker::RTScope inner(tracker, "INNER");
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
            }
            // After inner closes, the next attributable interval is
            // charged to OUTER again. Stop short to keep OUTER < INNER.
        }
    }
    ASSERT_TRUE(std::filesystem::exists(path));
    const std::string body = readWholeFile(path);

    // The nested row renders parent-prefixed; the outer row stands alone
    // (padded, so two spaces after the label never match the "OUTER > "
    // prefix of the nested row).
    const std::size_t pos_inner = body.find("OUTER > INNER");
    ASSERT_NE(pos_inner, std::string::npos);
    const std::size_t pos_outer_row = body.find("\nOUTER  ");
    ASSERT_NE(pos_outer_row, std::string::npos);

    // The body lists sections sorted by descending seconds. INNER's
    // self-time is the ~80 ms inner sleep; OUTER's is the ~10 ms
    // before the inner scope. The 8x ratio survives Windows
    // sleep_for jitter (~1-15 ms granularity) so INNER's row
    // reliably appears above OUTER's row in the table.
    ASSERT_TRUE(pos_inner < pos_outer_row);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 5 — noteIterations stamps the open scope.
// ---------------------------------------------------------------------------

TEST(rt_tracker, note_iterations_records_count) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[g,h])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        {
            ::gl::rt_tracker::RTScope s(tracker, "LOOP_PHASE");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            tracker.noteIterations(1234);
        }
    }
    ASSERT_TRUE(std::filesystem::exists(path));
    const std::string body = readWholeFile(path);
    ASSERT_NE(body.find("LOOP_PHASE"), std::string::npos);
    ASSERT_NE(body.find("1234"),       std::string::npos);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 6 — atomic rewrite: the live file never appears empty mid-write.
// ---------------------------------------------------------------------------
//
// Reading the file at any moment must yield either the previous snapshot
// or the new snapshot, never a half-written one. We exercise this by
// taking three snapshots in a row and verifying each one is complete
// (contains the closing separator row).

TEST(rt_tracker, atomic_rewrite_never_truncates_live_file) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[i,j])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/2);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        for (int i = 0; i < 3; ++i) {
            {
                ::gl::rt_tracker::RTScope s(tracker, "REFRESH_PHASE");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_TRUE(std::filesystem::exists(path));
            const std::string body = readWholeFile(path);
            // Every complete snapshot ends with the section-divider
            // row (the trailing one with `-----`).
            ASSERT_NE(body.find(
                          "---------------------------------------------------"
                          "+--------+---------+--------+------+-------"),
                      std::string::npos);
        }
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 7 — same label opened twice accumulates one row with hits == 2.
// ---------------------------------------------------------------------------

TEST(rt_tracker, repeated_label_accumulates_hits) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[k,l])");

    static constexpr const char* kLabel = "REPEAT_PHASE";

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        for (int i = 0; i < 2; ++i) {
            ::gl::rt_tracker::RTScope s(tracker, kLabel);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ASSERT_TRUE(std::filesystem::exists(path));
    const std::string body = readWholeFile(path);
    // The hits column is the fourth `|`-separated field — we just
    // verify the row exists and contains a 2 somewhere reasonable.
    const std::size_t row = body.find("REPEAT_PHASE");
    ASSERT_NE(row, std::string::npos);
    const std::size_t row_end = body.find('\n', row);
    ASSERT_NE(row_end, std::string::npos);
    const std::string row_text = body.substr(row, row_end - row);
    // Loose check: the row must contain the substring "|    2 " or
    // similar, indicating hits == 2.
    ASSERT_NE(row_text.find('2'), std::string::npos);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 8 — one label under two different parents keys two rows.
// ---------------------------------------------------------------------------
//
// Sections are keyed by (label, parentIdx): the same "SHARED_CHILD"
// literal opened under "PARENT_A" and then under "PARENT_B" must
// produce two separately-attributed rows, each rendered parent-prefixed.

TEST(rt_tracker, same_label_under_two_parents_keys_two_rows) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[m,n])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        {
            ::gl::rt_tracker::RTScope a(tracker, "PARENT_A");
            ::gl::rt_tracker::RTScope ca(tracker, "SHARED_CHILD");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            ::gl::rt_tracker::RTScope b(tracker, "PARENT_B");
            ::gl::rt_tracker::RTScope cb(tracker, "SHARED_CHILD");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ASSERT_TRUE(std::filesystem::exists(path));
    const std::string body = readWholeFile(path);
    ASSERT_NE(body.find("PARENT_A > SHARED_CHILD"), std::string::npos);
    ASSERT_NE(body.find("PARENT_B > SHARED_CHILD"), std::string::npos);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 8b — a recursively re-opened label collapses onto its live section.
// ---------------------------------------------------------------------------
//
// A label already open on the scope stack (a re-entrant call chain, e.g.
// the deposit door re-entering itself through class-update products) must
// re-use the live section instead of minting a fresh (label, parent) row
// per recursion level — unbounded recursion would otherwise exhaust
// RT_MAX_SECTIONS. The collapsed row keeps one path (no
// "RECURSIVE > MIDDLE > RECURSIVE" row) and accumulates the hits.

TEST(rt_tracker, recursive_label_collapses_onto_live_section) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[r,r2])");

    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/0,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());

        std::error_code ec;
        std::filesystem::remove(path, ec);

        {
            ::gl::rt_tracker::RTScope outer(tracker, "RECURSIVE");
            ::gl::rt_tracker::RTScope mid(tracker, "MIDDLE");
            ::gl::rt_tracker::RTScope inner(tracker, "RECURSIVE");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ASSERT_TRUE(std::filesystem::exists(path));
    const std::string body = readWholeFile(path);
    ASSERT_NE(body.find("RECURSIVE"), std::string::npos);
    ASSERT_EQ(body.find("MIDDLE > RECURSIVE"), std::string::npos);

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// ---------------------------------------------------------------------------
// Test 9 — the cross-burst aggregate folds every tracker, trigger-free.
// ---------------------------------------------------------------------------
//
// Two trackers with an ABSURDLY high trigger (so neither ever writes a
// per-call snapshot) both fold their sections into the process-wide
// aggregate at destruction; dumpRtAggregate then writes a table carrying
// the (parent, label) rows with summed hits and both tracker calls
// counted. resetRtAggregate isolates the test from earlier trackers.

// All three phase walls register; the aggregate header prints each tree's
// attributed / wall line (phase 2 included — the phase 2 tree needs a
// denominator for its wall~s column).
TEST(rt_tracker, aggregate_registers_all_three_phase_walls) {
    ::gl::rt_tracker::resetRtAggregate();
    ::gl::rt_tracker::addRtPhaseWallSeconds(1, 2.0);
    ::gl::rt_tracker::addRtPhaseWallSeconds(2, 4.0);
    ::gl::rt_tracker::addRtPhaseWallSeconds(3, 8.0);
    const std::string aggPath = ".rt/_aggregate_unit_test_walls.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    ASSERT_TRUE(std::filesystem::exists(aggPath));
    const std::string body = readWholeFile(aggPath);
    ASSERT_NE(body.find("Phase-1 tree               : 0.00 s attributed / 2.00 s wall"),
              std::string::npos);
    ASSERT_NE(body.find("Phase-2 tree               : 0.00 s attributed / 4.00 s wall"),
              std::string::npos);
    ASSERT_NE(body.find("Phase-3 tree               : 0.00 s attributed / 8.00 s wall"),
              std::string::npos);
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

TEST(rt_tracker, aggregate_folds_all_trackers_trigger_independent) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[p,q])");

    ::gl::rt_tracker::resetRtAggregate();
    for (int i = 0; i < 2; ++i) {
        ::gl::rt_tracker::RTTracker tracker(c.leaf,
                                            /*triggerSeconds=*/9999,
                                            /*minPercentage=*/0);
        ::gl::rt_tracker::RTScope batch(tracker, "AGG_BATCH");
        ::gl::rt_tracker::RTScope pairing(tracker, "AGG_PAIRING");
        tracker.noteIterations(3);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    const std::string aggPath = ".rt/_aggregate_unit_test.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    ASSERT_TRUE(std::filesystem::exists(aggPath));

    const std::string body = readWholeFile(aggPath);
    ASSERT_NE(body.find("Tracker calls (bursts)     : 2"), std::string::npos);
    ASSERT_NE(body.find("AGG_BATCH"), std::string::npos);
    ASSERT_NE(body.find("AGG_BATCH > AGG_PAIRING"), std::string::npos);

    // The pairing row carries summed hits (2) and iterations (6).
    const std::size_t row = body.find("AGG_BATCH > AGG_PAIRING");
    const std::size_t row_end = body.find('\n', row);
    ASSERT_NE(row_end, std::string::npos);
    const std::string row_text = body.substr(row, row_end - row);
    ASSERT_NE(row_text.find("| 6"), std::string::npos);

    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

// ---------------------------------------------------------------------------
// The finalize tree (root PH2_FINALIZE): its own header line, its own wall.
// ---------------------------------------------------------------------------

namespace {

/// Read an aggregate file with its line ends normalized to '\n': the
/// aggregate is written in text mode, so on Windows its lines end in "\r\n".
std::string readAggregateText(const std::string& path) {
    std::string text = readWholeFile(path);
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
}

/// Return the aggregate line that starts with @p prefix, without its newline,
/// or an empty string when no line starts with it.
std::string aggregateLine(const std::string& body, const std::string& prefix) {
    const std::size_t at = body.find(prefix);
    if (at == std::string::npos) return std::string();
    const std::size_t end = body.find('\n', at);
    return body.substr(at, end - at);
}

/// Return @p text without leading and trailing spaces.
std::string trimmedText(std::string text) {
    text.erase(0, text.find_first_not_of(' '));
    text.erase(text.find_last_not_of(' ') + 1);
    return text;
}

/// Return the trimmed `|`-separated field @p index (0 = the path, 1 =
/// seconds, 4 = wall~s, 5 = hits, 6 = iter) of the aggregate table row whose
/// path is exactly @p path, or an empty string when no row has that path.
std::string aggregateRowField(const std::string& body, const std::string& path, int index) {
    std::istringstream lines(body);
    std::string line;
    while (std::getline(lines, line)) {
        const std::size_t bar = line.find('|');
        if (bar == std::string::npos || trimmedText(line.substr(0, bar)) != path) continue;
        std::size_t begin = 0;
        for (int field = 0; field < index; ++field) begin = line.find('|', begin) + 1;
        return trimmedText(line.substr(begin, line.find('|', begin) - begin));
    }
    return std::string();
}

/// Return the trimmed `wall~s` field of the aggregate row whose path is
/// exactly @p path.
std::string aggregateWallField(const std::string& body, const std::string& path) {
    return aggregateRowField(body, path, 4);
}

} // anonymous namespace

// addRtFinalizeWallSeconds sums its registrations into the finalize line's
// wall; without a registration the wall reads '-'. The finalize line follows
// the three phase lines, which keep their form.
TEST(rt_tracker, aggregate_finalize_wall_sums_registrations) {
    const std::string aggPath = ".rt/_aggregate_unit_test_finalize_wall.log";
    std::error_code ec;
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    std::string body = readAggregateText(aggPath);
    ASSERT_EQ(aggregateLine(body, "Finalize tree"),
              std::string("Finalize tree              : 0.00 s attributed / - wall"));

    ::gl::rt_tracker::addRtFinalizeWallSeconds(1.0);
    ::gl::rt_tracker::addRtFinalizeWallSeconds(1.5);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    body = readAggregateText(aggPath);
    ASSERT_EQ(aggregateLine(body, "Finalize tree"),
              std::string("Finalize tree              : 0.00 s attributed / 2.50 s wall"
                          " = 0.00x parallel"));
    ASSERT_NE(body.find("Phase-2 tree               : 0.00 s attributed / 0.00 s wall\n"
                        "Finalize tree              : "), std::string::npos);
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

// A tracker rooted at PH2_FINALIZE on a finalize-pool thread lands in the
// finalize tree, not in the phase-2 tree; its rows scale the registered pool
// wall, and no time is reported outside a pool.
TEST(rt_tracker, aggregate_finalize_tree_counts_pool_calls_against_the_wall) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[f,g])");
    ::gl::rt_tracker::resetRtAggregate();
    ::gl::rt_tracker::setRtFinalizePoolThread(true);
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, /*triggerSeconds=*/9999,
                                            /*minPercentage=*/0);
        ::gl::rt_tracker::RTScope root(tracker, "PH2_FINALIZE");
        ::gl::rt_tracker::RTScope drain(tracker, "FIN_DRAIN_ALGEBRA");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ::gl::rt_tracker::setRtFinalizePoolThread(false);
    ::gl::rt_tracker::addRtFinalizeWallSeconds(0.01);

    const std::string aggPath = ".rt/_aggregate_unit_test_finalize_pool.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    const std::string body = readAggregateText(aggPath);
    const std::string line = aggregateLine(body, "Finalize tree");
    ASSERT_NE(line.find(" s attributed / 0.01 s wall = "), std::string::npos);
    ASSERT_NE(line.find("x parallel"), std::string::npos);
    ASSERT_EQ(line.find("0.00 s attributed"), std::string::npos);
    ASSERT_EQ(line.find("outside a finalize pool"), std::string::npos);
    ASSERT_NE(body.find("Phase-2 tree               : 0.00 s attributed"), std::string::npos);
    ASSERT_NE(body.find("PH2_FINALIZE > FIN_DRAIN_ALGEBRA "), std::string::npos);
    ASSERT_NE(aggregateWallField(body, "PH2_FINALIZE > FIN_DRAIN_ALGEBRA"), std::string("-"));
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

// A finalize tracker on an unmarked thread counts in the finalize tree and is
// named apart as time outside a pool; a non-finalize tracker on the same
// thread is not. Only the exact root PH2_FINALIZE is the finalize tree: a
// longer root label lands in the phase-2 tree. Once a pool registers its wall,
// the ratio counts the pool calls only.
TEST(rt_tracker, aggregate_finalize_tree_names_calls_outside_a_pool) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[h,k])");
    ::gl::rt_tracker::resetRtAggregate();
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, 9999, 0);
        ::gl::rt_tracker::RTScope root(tracker, "PH2_FINALIZE");
        ::gl::rt_tracker::RTScope apply(tracker, "FIN_APPLY_FIRING_RECORDS");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, 9999, 0);
        ::gl::rt_tracker::RTScope load(tracker, "PH1_CLAIM_LOAD");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, 9999, 0);
        ::gl::rt_tracker::RTScope other(tracker, "PH2_FINALIZE_LIKE");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    const std::string aggPath = ".rt/_aggregate_unit_test_finalize_outside.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    std::string body = readAggregateText(aggPath);
    std::string line = aggregateLine(body, "Finalize tree");
    const std::string prefix = "Finalize tree              : ";
    ASSERT_EQ(line.rfind(prefix, 0), static_cast<std::size_t>(0));
    const std::string attributed = line.substr(prefix.size(), line.find(" s attributed") - prefix.size());
    ASSERT_NE(attributed, std::string("0.00"));
    ASSERT_NE(line.find(" s attributed / - wall (" + attributed
                        + " s ran outside a finalize pool, without a wall)"), std::string::npos);
    ASSERT_EQ(body.find("Phase-2 tree               : 0.00 s attributed"), std::string::npos);

    ::gl::rt_tracker::setRtFinalizePoolThread(true);
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, 9999, 0);
        ::gl::rt_tracker::RTScope root(tracker, "PH2_FINALIZE");
        ::gl::rt_tracker::RTScope apply(tracker, "FIN_APPLY_FIRING_RECORDS");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ::gl::rt_tracker::setRtFinalizePoolThread(false);
    ::gl::rt_tracker::addRtFinalizeWallSeconds(1.0);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    body = readAggregateText(aggPath);
    line = aggregateLine(body, "Finalize tree");
    ASSERT_NE(line.find(" s attributed / 1.00 s wall = "), std::string::npos);
    ASSERT_NE(line.find(" s ran outside a finalize pool, without a wall;"
                        " the ratio counts the pool calls only)"), std::string::npos);
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

namespace {

/// Sum of the numeric `wall~s` fields of the finalize rows (root
/// PH2_FINALIZE) of an aggregate text; @p dashes counts the rows whose field
/// is '-'.
double finalizeWallSum(const std::string& body, int& dashes) {
    double sum = 0.0;
    dashes = 0;
    std::istringstream lines(body);
    std::string line;
    bool inTable = false;
    while (std::getline(lines, line)) {
        if (line.rfind("Parent > Section", 0) == 0) { inTable = true; continue; }
        if (!inTable || line.rfind("---", 0) == 0) continue;
        if (line.rfind("PH2_FINALIZE |", 0) != 0 && line.rfind("PH2_FINALIZE ", 0) != 0) continue;
        std::size_t begin = 0;
        for (int field = 0; field < 4; ++field) begin = line.find('|', begin) + 1;
        std::string field = line.substr(begin, line.find('|', begin) - begin);
        field.erase(0, field.find_first_not_of(' '));
        field.erase(field.find_last_not_of(' ') + 1);
        if (field == "-") ++dashes;
        else sum += std::stod(field);
    }
    return sum;
}

/// One finalize tracker with the root PH2_FINALIZE and the child @p child,
/// whose section lasts @p milliseconds, on the calling thread.
void runFinalizeTracker(const gl::Memory& leaf, const char* child, int milliseconds) {
    ::gl::rt_tracker::RTTracker tracker(leaf, 9999, 0);
    ::gl::rt_tracker::RTScope root(tracker, "PH2_FINALIZE");
    ::gl::rt_tracker::RTScope step(tracker, child);
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

} // anonymous namespace

// refreshIfTriggered tests the time it is given: below the trigger nothing is
// written, at or past it the snapshot is.
TEST(rt_tracker, refresh_if_triggered_tests_the_given_time) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[t,u])");
    std::string path;
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, /*triggerSeconds=*/2,
                                            /*minPercentage=*/0);
        path = rtFilePath(tracker.chainFilename());
        std::error_code ec;
        std::filesystem::remove(path, ec);
        ::gl::rt_tracker::RTScope s(tracker, "TIMED");
        tracker.refreshIfTriggered(::gl::rt_tracker::RTTracker::Clock::now());
        ASSERT_FALSE(std::filesystem::exists(path));
        tracker.refreshIfTriggered(::gl::rt_tracker::RTTracker::Clock::now()
                                   + std::chrono::seconds(3));
        ASSERT_TRUE(std::filesystem::exists(path));
    }
    ASSERT_NE(readWholeFile(path).find("TIMED"), std::string::npos);
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// RTRecordKinds: each record's time goes to its kind under the enclosing
// section, hits count the records of a kind, iterations noted during a
// record go to its kind, and a scope opened during a record nests under it.
// Without a tracker on the thread the accumulator does nothing.
TEST(rt_tracker, record_kinds_attribute_each_record_to_its_kind) {
    {
        ::gl::rt_tracker::RTRecordKinds inert;
        inert.next("NO_TRACKER_KIND");
    }
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[r,s])");
    ::gl::rt_tracker::resetRtAggregate();
    {
        ::gl::rt_tracker::RTTracker tracker(c.leaf, 9999, 0);
        ::gl::rt_tracker::RTScope loop(tracker, "KIND_LOOP");
        ::gl::rt_tracker::RTRecordKinds kinds;
        kinds.next("KIND_A");
        ::gl::rt_tracker::rtNoteIterationsHere(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        kinds.next("KIND_B");
        {
            ::gl::rt_tracker::RTScope nested(tracker, "KIND_NESTED");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        kinds.next("KIND_A");
        ::gl::rt_tracker::rtNoteIterationsHere(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const std::string aggPath = ".rt/_aggregate_unit_test_record_kinds.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    const std::string body = readAggregateText(aggPath);
    const auto field = [&body](const std::string& path, int index) {
        return aggregateRowField(body, path, index);
    };
    ASSERT_EQ(field("KIND_LOOP > KIND_A", 5), std::string("2"));
    ASSERT_EQ(field("KIND_LOOP > KIND_A", 6), std::string("2"));
    ASSERT_EQ(field("KIND_LOOP > KIND_B", 5), std::string("1"));
    ASSERT_EQ(field("KIND_LOOP > KIND_B > KIND_NESTED", 5), std::string("1"));
    ASSERT_GE(std::stod(field("KIND_LOOP > KIND_A", 1)), 0.01);
    ASSERT_EQ(body.find("NO_TRACKER_KIND"), std::string::npos);
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

// A finalize row's wall share counts its time in the pools only: a row folded
// only outside a pool shows '-', and the pool rows' shares add up to the
// registered pool wall.
TEST(rt_tracker, aggregate_finalize_row_wall_counts_pool_time_only) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[w,x])");
    ::gl::rt_tracker::resetRtAggregate();
    ::gl::rt_tracker::setRtFinalizePoolThread(true);
    runFinalizeTracker(c.leaf, "FIN_POOL_ONLY", 20);
    runFinalizeTracker(c.leaf, "FIN_MIXED", 20);
    ::gl::rt_tracker::setRtFinalizePoolThread(false);
    runFinalizeTracker(c.leaf, "FIN_OUTSIDE_ONLY", 20);
    runFinalizeTracker(c.leaf, "FIN_MIXED", 20);
    ::gl::rt_tracker::addRtFinalizeWallSeconds(1.0);
    const std::string aggPath = ".rt/_aggregate_unit_test_finalize_row_wall.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    const std::string body = readAggregateText(aggPath);
    ASSERT_EQ(aggregateWallField(body, "PH2_FINALIZE > FIN_OUTSIDE_ONLY"), std::string("-"));
    ASSERT_NE(aggregateWallField(body, "PH2_FINALIZE > FIN_POOL_ONLY"), std::string("-"));
    ASSERT_NE(aggregateWallField(body, "PH2_FINALIZE > FIN_MIXED"), std::string("-"));
    // The root's own pool time can be 0 at the clock's resolution, so its
    // field may read '-' as well.
    int dashes = 0;
    const double sum = finalizeWallSum(body, dashes);
    ASSERT_GE(dashes, 1);
    ASSERT_LT(std::abs(sum - 1.0), 0.02);
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

// The finalize ratio is the pool time over the pool wall: the printed ratio
// equals (attributed - outside) / wall within the printed rounding.
TEST(rt_tracker, aggregate_finalize_ratio_is_pool_time_over_pool_wall) {
    SyntheticChain c;
    buildSyntheticChain(c, "(AnchorPeano[N,i0,s])", "(=[y,z])");
    ::gl::rt_tracker::resetRtAggregate();
    ::gl::rt_tracker::setRtFinalizePoolThread(true);
    runFinalizeTracker(c.leaf, "FIN_RATIO_POOL", 200);
    ::gl::rt_tracker::setRtFinalizePoolThread(false);
    runFinalizeTracker(c.leaf, "FIN_RATIO_OUTSIDE", 100);
    ::gl::rt_tracker::addRtFinalizeWallSeconds(0.10);
    const std::string aggPath = ".rt/_aggregate_unit_test_finalize_ratio.log";
    std::error_code ec;
    std::filesystem::remove(aggPath, ec);
    ::gl::rt_tracker::dumpRtAggregate(aggPath);
    const std::string line = aggregateLine(readAggregateText(aggPath), "Finalize tree");
    const auto number = [&line](const std::string& before, const std::string& after) {
        const std::size_t begin = line.find(before) + before.size();
        return std::stod(line.substr(begin, line.find(after, begin) - begin));
    };
    const double attributed = number("Finalize tree              : ", " s attributed");
    const double wall = number(" s attributed / ", " s wall");
    const double ratio = number(" s wall = ", "x parallel");
    const double outside = number("parallel (", " s ran outside");
    ASSERT_EQ(wall, 0.10);
    ASSERT_GE(outside, 0.09);
    ASSERT_LT(std::abs(ratio - (attributed - outside) / wall), 0.005 + 0.01 / wall + 1e-9);
    ::gl::rt_tracker::resetRtAggregate();
    std::filesystem::remove(aggPath, ec);
}

// ---------------------------------------------------------------------------
// [KERNEL-SEAMS] line (infra/kernel_timing.hpp).
// ---------------------------------------------------------------------------

TEST(rt_tracker, kernel_seams_line_lists_setup_barrier_steps_and_total) {
    gl::KernelTiming timing;
    timing.setup = 0.001;
    timing.phase1 = 9.0;   // phase walls have their own lines and stay out
    timing.phase2 = 9.0;
    timing.phase3 = 9.0;
    timing.barrier.mail = 0.002;
    timing.barrier.drain = 0.003;
    timing.barrier.quiesce = 0.004;
    timing.barrier.discharge = 0.005;
    timing.barrier.tail = 0.006;
    timing.barrier.total = 0.02;
    timing.total = 0.5;
    ASSERT_EQ(gl::formatKernelSeamsLine(timing, 64),
        std::string("[KERNEL-SEAMS] setup_seconds=0.001000 barrier_seconds=0.020000"
                    " barrier_mail_seconds=0.002000 barrier_drain_seconds=0.003000"
                    " barrier_quiesce_seconds=0.004000 barrier_discharge_seconds=0.005000"
                    " barrier_tail_seconds=0.006000 kernel_seconds=0.500000"
                    " active_logical_blocks=64"));
}

TEST(rt_tracker, kernel_seams_line_of_default_timing_is_all_zero) {
    const std::string line = gl::formatKernelSeamsLine(gl::KernelTiming{}, 0);
    ASSERT_EQ(line.rfind("[KERNEL-SEAMS] setup_seconds=0.000000 barrier_seconds=0.000000", 0),
              static_cast<std::size_t>(0));
    ASSERT_NE(line.find(" active_logical_blocks=0"), std::string::npos);
    ASSERT_EQ(line.find("9.0"), std::string::npos);
}
