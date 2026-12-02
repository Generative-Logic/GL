/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
namespace gl {
namespace tests { struct TheoremUsageGraphFixture; }











    /// @brief Directed usage graph over proven theorems, maintained by the
    ///        chapter export to keep inter-chapter theorem citations acyclic.
    ///
    /// @details
    /// One instance lives on `Prover` (`exportTheoremUsage`) for
    /// the duration of one `generateRawProofGraph` run. Nodes are theorem
    /// strings exactly as they appear in the global theorem list; the edge
    /// T -> U records that a written chapter or a fixed synthetic chapter of
    /// theorem T cites theorem U — via a `theorem` row or a synthetic-chapter source citation
    /// (`reformulated from`, `incubator back reformulation`, `or theorem`).
    ///
    /// The chapter walk consults the graph through `theoremsReaching` before
    /// it reads a `theorem` line: citing U while building the chapter of T
    /// is admissible only when U does not already reach T in the committed
    /// graph (U == T included). An inadmissible line would close a
    /// cross-chapter cycle that every per-chapter check misses — within each
    /// chapter a cited theorem is a foundation leaf, so two chapters can
    /// otherwise ground themselves in each other (the `theorem usage
    /// termination` verifier check flags exactly this; see
    /// docs/agentic_swdd/10_pipeline/08_verifier.md).
    ///
    /// Fixed synthetic citations are seeded before any proof walk. Chosen
    /// proof edges commit after their chapter is written. Every edge starts
    /// at its own theorem, so a later fixed reformulation cannot silently
    /// close a cycle behind the admissibility probe. The walk itself adds
    /// no edge.
    ///
    /// Post-prove export code on the sequential chapter-export loop:
    /// single-threaded by contract, heap containers are the norm here (the
    /// statified-kernel rules do not bind the export path).
    ///
    /// @invariant The committed graph is acyclic at every point in time.
    /// @invariant `cachedProofStacks` currently has no write site; if it is
    ///            ever repopulated, cached stacks bypass the chapter walk's
    ///            admissibility probe — the cache fill must then re-run the
    ///            probe over the cached rows (edge commitment itself stays
    ///            correct: it operates on emitted rows, however built).
    class TheoremUsageGraph {
friend struct tests::TheoremUsageGraphFixture;
private:
        /// Adjacency: theorem -> set of theorems its chapter cites.
        std::map<std::string, std::set<std::string>> edges;
        /// Reverse adjacency: theorem -> set of theorems whose chapters cite
        /// it; the same edges as `edges`, kept in step by every writer.
        std::map<std::string, std::set<std::string>> citedBy;
        /// Publication position of every theorem of the export's batch
        /// (`setPublicationOrder`); empty when no batch order was given.
        std::unordered_map<std::string, int64_t> publication;

        /// @brief Drop every edge — fresh graph for a new export run.
        ///
        /// @details
        /// Called once at `generateRawProofGraph` entry (next to
        /// `clearChapterGoals`) so consecutive exports (main batch after
        /// incubator batch in one process) never see stale cross-run edges.
    public:
        void clear();

        /// @brief Commit one written chapter's citation edges into the graph.
        ///
        /// @details
        /// Scans the emitted rows of the chapter of `theorem` and records
        /// `theorem -> cited` for every citation channel: a `theorem` row
        /// cites its own row expression; `reformulated from` and
        /// `incubator back reformulation` rows cite their source at
        /// `row[3]`; an `or theorem` row cites its two source implications
        /// at `row[3]` and `row[5]`. Row arity is asserted per channel —
        /// a malformed row is a producer bug to stop on, never to skip.
        /// Induction triads call this once per chapter file; the three
        /// files' edges union under the one theorem node.
        ///
        /// @param theorem    The theorem whose chapter was just written
        ///                   (global-theorem-list string form).
        /// @param stackRows  The chapter's emitted rows (cells per row:
        ///                   expression, namespace, tag, then
        ///                   (dependency, namespace) pairs).
        void addEdgesFromStack(const std::string& theorem,
                               const std::vector<std::vector<std::string>>& stackRows);

        /// @brief Every theorem that reaches `to` over committed edges, `to`
        ///        itself included.
        ///
        /// @details
        /// Iterative search over the reverse adjacency `citedBy` from `to`:
        /// U is in the result iff a chain of committed edges leads from U to
        /// `to` (a self-citation is a length-1 cycle, so `to` is always in
        /// it). The chapter walk reads it once per chapter as the
        /// cross-chapter admissibility probe: a `theorem` line citing U is
        /// rejected while building the chapter of T iff U is in
        /// `theoremsReaching(T)`.
        ///
        /// @param to  Theorem whose chapter is currently being built.
        /// @return The theorems whose chapters already reach `to`, and `to`.
        std::set<std::string> theoremsReaching(const std::string& to) const;

        /// @brief Take the batch's publication order for the export.
        ///
        /// @details
        /// The export's theorem list is sorted, so it no longer says which
        /// theorem was available when; `TheoremPublisher::publicationPositions`
        /// does. With the order in place, the chapter walk admits a
        /// `theorem` line citing U in the chapter of T only when U was
        /// published before T (`publishedBefore`): a chapter then shows a
        /// derivation the prover could have made when it proved T, never a
        /// later re-derivation through theorems proved afterwards, and the
        /// usage graph is acyclic by construction
        /// (D-769). `clear` drops it.
        ///
        /// @param order  Theorem string -> publication position, as the
        ///               publisher recorded it.
        /// @return No value.
        /// @see publishedBefore, hasPublication.
        void setPublicationOrder(const std::unordered_map<std::string, int64_t>& order);

        /// @brief Whether a theorem has a publication position.
        ///
        /// @details
        /// Every theorem the export walks a chapter for has one (the export
        /// asserts it). A chapter without one — a debug probe, a walk of a
        /// direct caller or a unit test that gave no order — keeps the
        /// reachability check alone.
        ///
        /// @param theorem  Theorem string.
        /// @return True iff `setPublicationOrder` gave the theorem a
        ///         position.
        /// @see setPublicationOrder, publishedBefore.
        bool hasPublication(const std::string& theorem) const;

        /// @brief Whether `cited` was published before `citing`.
        ///
        /// @details
        /// Compares the two publication positions. A theorem is not
        /// published before itself. Both theorems belong to the export's
        /// batch: a `theorem` line cites a theorem the batch published
        /// (asserted).
        ///
        /// @param cited   Theorem a `theorem` line cites.
        /// @param citing  Theorem whose chapter is being built.
        /// @return True iff `cited` has the smaller position.
        /// @invariant Both theorems have a publication position (asserted).
        /// @see setPublicationOrder, hasPublication.
        bool publishedBefore(const std::string& cited, const std::string& citing) const;
    };
}
