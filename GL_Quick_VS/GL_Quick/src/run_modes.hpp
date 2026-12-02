/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschr�nkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include "compilation_state.hpp"
#include <filesystem>
#include <functional>
#include <optional>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>
#include <string>

namespace run_modes {

    // Full batch entry point (conjecture load -> CE filter -> prover ->
    // compression -> raw proof graph). `Config<anchor_id>.json` drives the
    // folder layout via `theorems_folder` / `raw_proof_graph_folder`, both
    // relative to the process's output root (`gl::outputDirectory`).
    //
    // The two optional overrides serve the shortcut's first batch
    // (`gl_quick.exe <Tag> --conjectures-file <path>`): when non-empty they
    // replace, respectively, the conjecture-list file (default
    // `<theorems_folder>/conjectures.txt`) and the file external theorems are
    // loaded from (default `<theorems_folder>/compressed_external_theorems.txt`).
    // Relative paths resolve against the project root. Empty string = no override.
    /**
     * @brief Run one configured proof batch through its complete native stages.
     *
     * @details The configured theorem pool provides prior results. Every
     * output folder the config names lies below the process's output root
     * (`gl::outputFolder`): the run's folder, or its shortcut folder when the
     * shortcut replays the batch. Explicit input files are resolved after the
     * directory selection.
     *
     * The equivalence round (`--equivalence-round`, D-763)
     * is the same run on the round's list: no supplied conjectures and no
     * compression. Its rows are saved to `theorems.txt` as an uncompressed
     * batch saves them, a proved row and its head switch as one or theorem,
     * so the batch's main run loads them as earlier theorems. Its prover lines
     * and frame stages are named apart, and its proved rows, before the or
     * construction, go to the round's theorems file (`writeRoundTheorems`).
     * @param anchor_id Configuration suffix selecting the batch.
     * @param conjecturesFileOverride Optional explicit conjecture input file.
     * @param externalsFileOverride Optional explicit external theorem input file.
     * @param equivalenceRound Whether this run is the batch's equivalence round.
     * @return None.
     * @invariant An equivalence round names its conjecture list (asserted).
     */
    void fullRun(const std::string& anchor_id,
                 const std::string& conjecturesFileOverride = std::string(),
                 const std::string& externalsFileOverride = std::string(),
                 bool equivalenceRound = false);

    /**
     * @brief Write the rows an equivalence round proved.
     *
     * @details Every published row except the `proved not broadcast` tier
     * (I-198: recorded evidence, never a circulating fact), sorted and unique,
     * one per line: the merge (`conj::Conjecturer::mergeEquivalentConjectures`)
     * counts a lemma as proved when one of these rows has its key. Written
     * after the vacuity classification and before the or construction, which
     * removes the parents an or theorem consumes from every other file.
     * @param published The batch's published rows (theorem, method, ...).
     * @param file The round's theorems file.
     * @return None.
     * @invariant The file opens and is written completely (asserted).
     */
    void writeRoundTheorems(
        const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& published,
        const std::filesystem::path& file);

    // CE-filter-only entry point. Performs the same config + theorem-loading
    // setup as `fullRun` but runs only the counterexample filter and exits
    // after writing `filtered_conjectures.txt`. Compression, proof-graph
    // emission, and the main prover are all skipped. The batch's supplied
    // conjectures join the rows of its conjecture file, as a full run
    // appends them (`loadSuppliedConjectures`). No conjecture is protected:
    // the equivalence round, its merge and its bridges belong to the full
    // run (D-770).
    //
    // Used by the `--ce-only <Tag>` CLI flag for the fast-iteration
    // filter-design workflow (peano_filter_design_decisions.md D-rtf-1).
    void ceOnlyRun(const std::string& anchor_id);

    /**
     * @brief Read theorem rows from files and bring them to a batch's compiled
     *        names.
     *
     * @details The rows of every file are joined: trimmed, non-empty, not a
     * `#` comment; a file that does not exist has no rows (a batch without
     * earlier theorems). Each row is rewritten to the batch's compiled names
     * (`gl::rewriteCompilationReferences`), and the result is sorted with
     * duplicates removed. A batch reads its proved theorems (with the
     * background pool's) and its external theorems this way, in `fullRun`
     * and in `ceOnlyRun` alike, so the conjecture filter of `--ce-only` gets
     * the rules of the full run (D-757).
     * @param files The files to read, in any order.
     * @param replacements The batch's compiled-name replacements
     *        (`Prover::compiledNames().replacements()`).
     * @return The rows, sorted and unique.
     */
    std::vector<std::string> loadTheoremRows(const std::vector<std::filesystem::path>& files,
        const gl::CompilationReplacements& replacements);

    /**
     * @brief Read a batch's supplied conjectures, spelled as the batch reads
     *        its conjectures.
     *
     * @details The pipeline appends the rows of a batch's supplied file
     * (`external_conjectures_file`, relative to the project root) to the
     * batch's `conjectures.txt`, where they are no longer told apart from the
     * generated rows. The conjecture filter's fewer-premise test never drops
     * a supplied conjecture (D-766), so `fullRun` and
     * `ceOnlyRun` read the file again and hand its rows to the prover
     * (`Prover::runCeFilterOnly`): rewritten to the batch's compiled names,
     * sorted and unique (`loadTheoremRows`), the spelling of the batch's
     * conjectures. `ceOnlyRun` also merges them into its conjecture list,
     * which `--conjecture <Tag>` writes without them. A batch whose config
     * names no supplied file has none.
     * @param configuredFile The config's `external_conjectures_file`, empty
     *        when the config names none; relative to the project root or
     *        absolute.
     * @param replacements The batch's compiled-name replacements
     *        (`Prover::compiledNames().replacements()`).
     * @return The supplied conjectures, sorted and unique; empty without a
     *         supplied file.
     * @invariant A named file exists (asserted), as the pipeline asserts
     *            before the batch starts.
     */
    std::vector<std::string> loadSuppliedConjectures(const std::string& configuredFile,
        const gl::CompilationReplacements& replacements);

    /**
     * @brief Read a bridge list the equivalence merge left to a batch's main
     *        run, spelled as the batch reads its conjectures.
     *
     * @details The merge (`conj::Conjecturer::mergeEquivalentConjectures`)
     * writes every lemma direction its round did not prove to
     * `equivalence_bridges.txt` in the batch's theorems folder, and those it
     * added to the conjectures only as bridges to
     * `equivalence_added_bridges.txt`, each empty when there is none
     * (D-770). `fullRun` hands the first to the prover as
     * protected conjectures (`gl::Prover::setProtectedConjectures`) and the
     * second as the lemmas proved without broadcast
     * (`gl::Prover::setBridgeOnlyConjectures`): rewritten to the batch's
     * compiled names, sorted and unique (`loadTheoremRows`), the spelling of
     * the batch's conjectures.
     * @param file The bridge list.
     * @param replacements The batch's compiled-name replacements
     *        (`Prover::compiledNames().replacements()`).
     * @return The bridges, sorted and unique.
     * @invariant The file exists (asserted): a batch with the equivalence
     *            round ran its merge before its main run.
     */
    std::vector<std::string> loadEquivalenceBridges(const std::filesystem::path& file,
        const gl::CompilationReplacements& replacements);

    /**
     * @brief The merge step of a batch's main run, for the prover: the rows
     *        to retire as (row, reason, cited).
     */
    using EquivalenceMergeStep = std::function<std::vector<std::tuple<std::string, std::string, std::string>>(
        const std::vector<std::string>&, const std::vector<std::string>&)>;

    /**
     * @brief The rule check of a batch's main run, for the prover: the
     *        indices of the members that are merge rules, ascending.
     */
    using EquivalenceRuleCheck = std::function<std::vector<std::size_t>(const std::vector<std::string>&)>;

    /**
     * @brief Build the equivalence merge of a batch's main run
     *        (D-770): its rule check and its merge step.
     *
     * @details Constructs the batch's conjecturer and reads, from the batch's
     * theorems folder, the round's candidates (`equivalence_candidates.txt`)
     * and the rows the round proved (`equivalence_round_theorems.txt`). The
     * rule check keys the session's proved rows (`conj::Conjecturer::
     * equivalenceKey`, each row keyed once and remembered) beside the round's
     * and returns the members both of whose lemmas are proved
     * (`conj::Conjecturer::mergeRuleMembers`); the prover asks it after every
     * burst that changed its published list, and a new rule is the proof
     * event of a merge. The merge step calls `conj::Conjecturer::sessionMerge`
     * with the open conjectures and the session's proved rows
     * (`gl::Prover::runIntermittentEquivalenceMerge`) and returns each row to
     * retire with its reason (`twin` or `lemma`) and the row or class it
     * cites.
     * @param anchorId The batch tag, selecting `Config<Tag>.json`.
     * @param theoremsFolder The batch's theorems folder.
     * @return The rule check and the merge step; they own what they read.
     * @invariant Both files exist (asserted): the batch's conjecturer and
     *            round wrote them before its main run.
     */
    std::pair<EquivalenceRuleCheck, EquivalenceMergeStep> equivalenceMergeSteps(const std::string& anchorId,
        const std::filesystem::path& theoremsFolder);

    /**
     * @brief Compile the supplied conjectures of a rows file as a batch compiles them.
     *
     * @details The check behind `gl_quick.exe --check-conjectures <Tag>
     * <rows file>`, which the MPL editor's Compile and the start of every run
     * call. Reads one numbered conjecture per line (blank lines dropped),
     * builds the batch's prover from `Config<Tag>.json` of the config folder
     * (`GL_CONFIG_DIR`, else run main's), compiling
     * its definitions, writes `[check-conjectures] ready`, then compiles the
     * conjectures (`Prover::checkSuppliedConjectures`), one line per compiled
     * conjecture. A conjecture the compiler cannot compile stops the process
     * at the compiler's assertion; the caller reads the lines to learn which.
     * @param anchor_id Configuration suffix selecting the batch.
     * @param rowsFile The rows file, absolute or relative to the working folder.
     * @param out Receives the ready line and one line per compiled conjecture.
     * @return None.
     * @invariant The file opens and holds at least one conjecture (asserted).
     */
    void checkConjecturesRun(const std::string& anchor_id, const std::string& rowsFile, std::ostream& out);

    /**
     * @brief Name the anonymous definition bodies of a bodies file through the
     *        batch's own compiler, and export the resulting registry as a GL
     *        binary on request.
     *
     * @details The run mode behind `gl_quick.exe --reverse-names <Tag>
     * <GL binary> <bodies file> <report file> [<export folder>]`, the naming
     * step of the reverse compiler. Reads one body per line (each line
     * trimmed, blank lines dropped) and creates or truncates the report file,
     * so a report never holds lines of an earlier call. Builds the batch's
     * prover as `checkConjecturesRun` does, from `Config<Tag>.json` of the
     * config folder (`GL_CONFIG_DIR`, else run main's) on the processor
     * route, its registry seeded from the GL binary (a `GL_binary_<name>.json`
     * file, with the `GL_compilation_state_<name>.json` beside it when there
     * is one) or, for `-`, compiled from the configuration alone; then runs
     * the compile stage a batch runs on its definitions before its first
     * burst (`Prover::checkDefinitionCompile`). Each body then compiles to its
     * compact (`Prover::reverseNames`), one report line
     * `<k>\t<existing|new>\t<compact>` per body. With an export folder the
     * registry is written there as a batch writes its registry
     * (`CompilationPersistence::exportCompiledExpressionsJSON`:
     * `GL_binary_<Tag>.json` and `GL_compilation_state_<Tag>.json`), which a
     * later prover loads as its GL binary; an export folder that holds the
     * given binary under the same tag replaces it. A body the compiler cannot
     * compile stops the process at the compiler's assertion; the report then
     * holds the lines of the bodies before it and nothing is exported.
     * @param anchor_id Configuration suffix selecting the batch.
     * @param glBinary The GL binary seeding the registry, or `-` for none.
     * @param bodiesFile The bodies file, absolute or relative to the working folder.
     * @param reportFile The report file, created or truncated.
     * @param exportFolder The folder the registry is exported to; absent for no export.
     * @return None.
     * @invariant The bodies file opens and holds at least one body; a GL binary
     *            other than `-` is an existing `GL_binary_<name>.json` file;
     *            the report file opens and is written (asserted).
     * @see checkConjecturesRun, gl::Prover::reverseNames,
     *      gl::CompilationPersistence::exportCompiledExpressionsJSON.
     */
    void reverseNamesRun(const std::string& anchor_id, const std::string& glBinary,
                         const std::string& bodiesFile, const std::string& reportFile,
                         const std::optional<std::string>& exportFolder);
}
