/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "counterexample_filter.hpp"
namespace gl {
/// @brief Bind the counterexample filter operation inputs.
/// @details Construction stores explicit references; all invocation lifetimes remain with their owners.
/// @param anchorInfo Borrowed ce::AnchorInfo (the batch's anchor, which names its fact files); must outlive this component.
/// @param filteredConjecturesDirectory Borrowed std::filesystem::path (where the survivors are written); must outlive this component.
/// @return None; construction binds the supplied references.
CounterexampleFilter::CounterexampleFilter(const ce::AnchorInfo& anchorInfo, std::filesystem::path& filteredConjecturesDirectory) : anchorInfo(anchorInfo), filteredConjecturesDirectory(filteredConjecturesDirectory) {}

// ------------------------------------------------------------------
    // CE-filter file IO.
    // ------------------------------------------------------------------

    /// @brief Load the per-anchor *simple facts* — small ground-fact tables
    /// the CE filter probes each conjecture against — from the `files/simple_facts/`
    /// directory.
    ///
    /// @details
    /// Resolves the anchor's short name (strips the `"Anchor"` prefix and
    /// lowercases — `"AnchorPeano"` → `"peano"`, `"AnchorGauss"` → `"gauss"`),
    /// then walks `files/simple_facts/` for files matching
    /// `simple_facts_<name>(_<n>)?\.txt` (case-insensitive). Hits are sorted
    /// by the optional integer `n` ascending so j-copies appear in
    /// `simple_facts_<name>_5.txt`, `simple_facts_<name>_6.txt`, … order.
    /// Each surviving file is loaded line-by-line; trailing `\r` from Windows
    /// line endings is stripped. The result is a vector-of-vectors: one inner
    /// vector per file, in sorted order.
    ///
    /// j-copy ordering matters because the CE filter generates encoded
    /// requests against each fact-list separately and the prover's
    /// determinism depends on stable iteration order across runs.
    ///
    /// @return Vector of fact-lists, sorted by their numeric suffix.
    /// @pre  `this->anchorInfo.name` has already been initialized (it is set
    ///       in the `Prover` constructor by `initAnchor`).
    /// @post Files are read once; no caching — each call re-walks the
    ///       directory. The CE filter calls this once per batch.
    /// @see `docs/agentic_swdd/10_pipeline/03_ce_filter.md` — fact-base shape rationale.
std::vector<std::vector<std::string>> CounterexampleFilter::readSimpleFacts() const {
        // The anchor's fact files in the run's simple_facts folder, by size
        // (gl::simpleFactsFilesIn, shared with the conjecturer's truth tables).
        const std::vector<std::pair<int, std::filesystem::path>> hits =
            gl::simpleFactsFilesIn(gl::outputFolder("simple_facts"), this->anchorInfo.name);

        // Read files: one file -> one list<string> (one line == one element).
        //    Preserve line order; strip trailing '\r' if present (Windows line endings).
        std::vector<std::vector<std::string>> out;
        out.reserve(hits.size());

        for (const auto& [n, path] : hits) {
            std::ifstream in(path);
            std::vector<std::string> lines;
            if (in) {
                std::string line;
                while (std::getline(in, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    lines.push_back(std::move(line));
                }
            }
            out.push_back(std::move(lines));
        }

        return out;
    }

/// @brief Write the post-CE-filter conjecture list to
    /// `filteredConjecturesDirectory/filtered_conjectures.txt`.
    ///
    /// @details
    /// Called once per batch after the CE filter has finished probing every
    /// conjecture. Survivors (those that did NOT produce a confirmed
    /// contradiction in the CE pass, or that the CE filter is configured to
    /// pass through verbatim) are persisted to disk so the main prover stage
    /// can read them as its theorem list. The file is overwritten on each
    /// call.
    ///
    /// @param filteredConjectures The full list of conjectures to persist,
    ///                            one per output line.
    /// @post The selected directory contains `filtered_conjectures.txt` with
    ///       `filteredConjectures.size()` lines of MPL text.
    /// @see `proof/counterexample_filter.hpp::CEFilter` — primary caller.
    /// @see `docs/agentic_swdd/10_pipeline/03_ce_filter.md` — pipeline stage chapter.
void CounterexampleFilter::saveFilteredConjectures(const std::vector<std::string>& filteredConjectures) {
        namespace fs = std::filesystem;

        const auto& dir = filteredConjecturesDirectory;
        const auto out = dir / "filtered_conjectures.txt";

        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec) throw std::runtime_error("Failed to create directory: " + dir.string());

        std::ofstream ofs(out);
        if (!ofs) throw std::runtime_error("Failed to open output file: " + out.string());

        for (const auto& line : filteredConjectures) ofs << line << '\n';
        ofs.flush();
        if (!ofs) throw std::runtime_error("Failed while writing: " + out.string());
    }

}
