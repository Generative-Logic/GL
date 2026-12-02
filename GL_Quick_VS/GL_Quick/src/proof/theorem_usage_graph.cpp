/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "theorem_usage_graph.hpp"
#include <cassert>
namespace gl {

/// @brief Drop every edge — fresh graph for a new export run.
///
/// @details
/// Called once at `generateRawProofGraph` entry (next to
/// `clearChapterGoals`) so consecutive exports (main batch after
/// incubator batch in one process) never see stale cross-run edges.
void TheoremUsageGraph::clear() {
    edges.clear();
    citedBy.clear();
    publication.clear();
}

/// @brief Commit one written chapter's citation edges into the graph.
///
/// @details
/// Scans the emitted rows of the chapter of `theorem` and records
/// `theorem -> cited` for every citation channel: a `theorem` row cites its
/// own row expression; `reformulated from` and `incubator back
/// reformulation` rows cite their source at `row[3]`; an `or theorem` row
/// cites its two source implications at `row[3]` and `row[5]`; an
/// `or elimination` row cites its two guard variants at `row[3]`/`row[5]`
/// and its licensing or theorem at `row[7]`. Row arity is
/// asserted per channel — a malformed row is a producer bug to stop on,
/// never to skip. Induction triads call this once per chapter file; the
/// three files' edges union under the one theorem node.
///
/// @param theorem    The theorem whose chapter was just written
///                   (global-theorem-list string form).
/// @param stackRows  The chapter's emitted rows (cells per row: expression,
///                   namespace, tag, then (dependency, namespace) pairs).
void TheoremUsageGraph::addEdgesFromStack(
    const std::string& theorem,
    const std::vector<std::vector<std::string>>& stackRows)
{
    std::set<std::string>& out = edges[theorem];
    const auto cite = [&](const std::string& cited) {
        out.insert(cited);
        citedBy[cited].insert(theorem);
    };
    for (const std::vector<std::string>& row : stackRows) {
        assert(row.size() >= 3
            && "TheoremUsageGraph: chapter row must carry expression, namespace, tag");
        const std::string& tag = row[2];
        if (tag == "theorem") {
            cite(row[0]);
        } else if (tag == "reformulated from"
                || tag == "incubator back reformulation") {
            assert(row.size() >= 5
                && "TheoremUsageGraph: source citation at row[3] required");
            cite(row[3]);
        } else if (tag == "or theorem") {
            assert(row.size() >= 7
                && "TheoremUsageGraph: or-theorem sources at row[3]/row[5] required");
            cite(row[3]);
            cite(row[5]);
        } else if (tag == "or elimination") {
            assert(row.size() >= 9
                && "TheoremUsageGraph: or-elimination sources at row[3]/row[5]/row[7] required");
            cite(row[3]);
            cite(row[5]);
            cite(row[7]);
        }
    }
}

/// @brief Every theorem that reaches `to` over committed edges, `to` itself
///        included.
///
/// @details
/// Iterative search over the reverse adjacency `citedBy` from `to`: U is in
/// the result iff a chain of committed edges leads from U to `to` (a
/// self-citation is a length-1 cycle, so `to` is always in it). The chapter
/// walk reads it once per chapter as the cross-chapter admissibility probe:
/// a `theorem` line citing U is rejected while building the chapter of T
/// iff U is in `theoremsReaching(T)`.
///
/// @param to  Theorem whose chapter is currently being built.
/// @return The theorems whose chapters already reach `to`, and `to`.
std::set<std::string> TheoremUsageGraph::theoremsReaching(const std::string& to) const
{
    std::set<std::string> reaching{ to };
    std::vector<std::string> frontier{ to };
    while (!frontier.empty()) {
        const std::string current = frontier.back();
        frontier.pop_back();
        const auto citers = citedBy.find(current);
        if (citers == citedBy.end()) continue;
        for (const std::string& citer : citers->second) {
            if (reaching.insert(citer).second) frontier.push_back(citer);
        }
    }
    return reaching;
}

/// @brief Take the batch's publication order for the export.
///
/// @details
/// The export's theorem list is sorted, so it no longer says which theorem
/// was available when; `TheoremPublisher::publicationPositions` does. With
/// the order in place, the chapter walk admits a `theorem` line citing U in
/// the chapter of T only when U was published before T (`publishedBefore`):
/// a chapter then shows a derivation the prover could have made when it
/// proved T, never a later re-derivation through theorems proved
/// afterwards, and the usage graph is acyclic by construction
/// (D-769). `clear` drops it.
///
/// @param order  Theorem string -> publication position, as the publisher
///               recorded it.
/// @return No value.
/// @see publishedBefore, hasPublication.
void TheoremUsageGraph::setPublicationOrder(const std::unordered_map<std::string, int64_t>& order)
{
    publication = order;
}

/// @brief Whether a theorem has a publication position.
///
/// @details
/// Every theorem the export walks a chapter for has one (the export asserts
/// it). A chapter without one — a debug probe, a walk of a direct caller or
/// a unit test that gave no order — keeps the reachability check alone.
///
/// @param theorem  Theorem string.
/// @return True iff `setPublicationOrder` gave the theorem a position.
/// @see setPublicationOrder, publishedBefore.
bool TheoremUsageGraph::hasPublication(const std::string& theorem) const
{
    return publication.count(theorem) != 0;
}

/// @brief Whether `cited` was published before `citing`.
///
/// @details
/// Compares the two publication positions. A theorem is not published
/// before itself. Both theorems belong to the export's batch: a `theorem`
/// line cites a theorem the batch published (asserted).
///
/// @param cited   Theorem a `theorem` line cites.
/// @param citing  Theorem whose chapter is being built.
/// @return True iff `cited` has the smaller position.
/// @invariant Both theorems have a publication position (asserted).
/// @see setPublicationOrder, hasPublication.
bool TheoremUsageGraph::publishedBefore(const std::string& cited, const std::string& citing) const
{
    const auto citedPosition = publication.find(cited);
    const auto citingPosition = publication.find(citing);
    assert(citedPosition != publication.end()
        && "TheoremUsageGraph: a theorem line cites a theorem the batch published");
    assert(citingPosition != publication.end()
        && "TheoremUsageGraph: the chapter's theorem was published");
    return citedPosition->second < citingPosition->second;
}

}
