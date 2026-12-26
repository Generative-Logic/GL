/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschr�nkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "infra/system_load.hpp"
#include "project_paths.hpp"
#include "run_modes.hpp"
#include "conjecturer.hpp"
#include "prover.hpp"
#include "infra/diagnostics_log.hpp"
#include "infra/memory_census.hpp"
#include <string>
#include <vector>
#include <filesystem>
#include <fstream>
#include <optional>
#include <unordered_set>
#include <set>
#include <utility>
#include <unordered_map>
#include <memory>
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <chrono>
#include "compressor.hpp"
#include <json.hpp>

namespace run_modes {

    inline const std::filesystem::path PROJECT_ROOT =
        gl::projectRoot();

    // Every output folder lies below the process's output root
    // (`gl::outputDirectory`, the run's folder or its shortcut folder).
    inline std::filesystem::path RAW_PROOF_DIR = gl::outputFolder("raw_proof_graph");

    // Mutable: may be overridden by config (e.g. incubator mode)
    inline std::filesystem::path THEOREMS_FOLDER = gl::outputFolder("theorems");
    inline std::filesystem::path THEOREMS_FILE = THEOREMS_FOLDER / "conjectures.txt";
    inline std::filesystem::path PROVED_THEOREMS_FILE = THEOREMS_FOLDER / "theorems.txt";
    inline std::filesystem::path COMPRESSED_EXTERNAL_THEOREMS_FILE =
        THEOREMS_FOLDER / "compressed_external_theorems.txt";
    inline std::filesystem::path BACKGROUND_PROVED_THEOREMS_FILE = PROVED_THEOREMS_FILE;

    static inline std::string trim_copy(const std::string& s) {
        const auto b = s.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) return {};
        const auto e = s.find_last_not_of(" \t\r\n");
        return s.substr(b, e - b + 1);
    }

    // Helper to read a file into a unique set of non-empty lines
    std::unordered_set<std::string> loadLinesFromFile(const std::filesystem::path& path) {
        std::unordered_set<std::string> lines;
        if (!std::filesystem::exists(path)) return lines;

        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            line = trim_copy(line);
            if (line.empty() || line[0] == '#') continue;
            lines.emplace(std::move(line));
        }
        return lines;
    }

    /**
     * @brief Read theorem rows from files and bring them to a batch's compiled
     *        names.
     *
     * @details The files' rows are joined (`loadLinesFromFile`), rewritten to
     * the batch's compiled names, sorted and made unique: the proved and
     * external theorems `fullRun` and `ceOnlyRun` read
     * (D-757).
     * @param files The files to read, in any order.
     * @param replacements The batch's compiled-name replacements.
     * @return The rows, sorted and unique.
     */
    std::vector<std::string> loadTheoremRows(const std::vector<std::filesystem::path>& files,
        const gl::CompilationReplacements& replacements) {
        std::unordered_set<std::string> joined;
        for (const std::filesystem::path& file : files) {
            std::unordered_set<std::string> rows = loadLinesFromFile(file);
            joined.insert(rows.begin(), rows.end());
        }
        std::vector<std::string> theorems(joined.begin(), joined.end());
        for (std::string& theorem : theorems)
            theorem = gl::rewriteCompilationReferences(theorem, replacements);
        std::sort(theorems.begin(), theorems.end());
        theorems.erase(std::unique(theorems.begin(), theorems.end()), theorems.end());
        return theorems;
    }

    /**
     * @brief Read a batch's supplied conjectures, spelled as the batch reads
     *        its conjectures.
     *
     * @details The pipeline appends the rows of a batch's supplied file
     * (`external_conjectures_file`, relative to the project root) to the
     * batch's `conjectures.txt` (`run_modes._prepare_batch_conjectures` in
     * Python), so the batch's conjecture list no longer tells them from the
     * generated rows. The conjecture filter's fewer-premise test never drops
     * a supplied conjecture (D-766), so the batch
     * drivers read the file again: its rows, rewritten to the batch's
     * compiled names, sorted and unique (`loadTheoremRows`), as `fullRun`
     * and `ceOnlyRun` read the conjectures; `ceOnlyRun` also merges them
     * into its conjecture list. A batch whose config names no supplied file
     * has none.
     * @param configuredFile The config's `external_conjectures_file`, empty
     *        when the config names none; relative to the project root or
     *        absolute.
     * @param replacements The batch's compiled-name replacements.
     * @return The supplied conjectures, sorted and unique; empty without a
     *         supplied file.
     * @invariant A named file exists (asserted), as the pipeline asserts
     *            before the batch starts.
     */
    std::vector<std::string> loadSuppliedConjectures(const std::string& configuredFile,
        const gl::CompilationReplacements& replacements) {
        if (configuredFile.empty()) return {};
        const std::filesystem::path file = PROJECT_ROOT / configuredFile;
        assert(std::filesystem::is_regular_file(file)
            && "loadSuppliedConjectures: the supplied-conjectures file the config names exists");
        return loadTheoremRows({ file }, replacements);
    }

    /**
     * @brief Read a bridge list the equivalence merge left to a batch's main
     *        run, spelled as the batch reads its conjectures.
     *
     * @details See the declaration: `equivalence_bridges.txt` or
     * `equivalence_added_bridges.txt` of the batch's theorems folder, read
     * like the batch's other rows (`loadTheoremRows`) (D-770).
     * @param file The bridge list.
     * @param replacements The batch's compiled-name replacements.
     * @return The bridges, sorted and unique.
     * @invariant The file exists (asserted).
     */
    std::vector<std::string> loadEquivalenceBridges(const std::filesystem::path& file,
        const gl::CompilationReplacements& replacements) {
        assert(std::filesystem::is_regular_file(file)
            && "loadEquivalenceBridges: the equivalence merge wrote the batch's bridge list");
        return loadTheoremRows({ file }, replacements);
    }

    /**
     * @brief Build the equivalence merge of a batch's main run
     *        (D-770): its rule check and its merge step.
     *
     * @details See the declaration. The conjecturer, the candidates, the
     * round's rows and their keys are read once and shared by every call;
     * the rule check remembers the key of every row it keyed.
     * @param anchorId The batch tag.
     * @param theoremsFolder The batch's theorems folder.
     * @return The rule check and the merge step.
     * @invariant The candidates and the round's theorems file exist
     *            (asserted).
     */
    std::pair<EquivalenceRuleCheck, EquivalenceMergeStep> equivalenceMergeSteps(const std::string& anchorId,
        const std::filesystem::path& theoremsFolder) {
        const std::filesystem::path candidatesFile = theoremsFolder / conj::kEquivalenceCandidatesFile;
        const std::filesystem::path roundTheoremsFile = theoremsFolder / conj::kEquivalenceRoundTheoremsFile;
        assert(std::filesystem::is_regular_file(candidatesFile)
            && std::filesystem::is_regular_file(roundTheoremsFile)
            && "equivalenceMergeSteps: the batch's conjecturer and round wrote their files");
        const auto conjecturer = std::make_shared<const conj::Conjecturer>(anchorId);
        std::set<std::string> addons;
        const auto members = std::make_shared<const std::vector<conj::EquivalenceMember>>(
            conj::readEquivalenceCandidatesFile(candidatesFile, addons));
        const std::unordered_set<std::string> rows = loadLinesFromFile(roundTheoremsFile);
        std::vector<std::string> sortedRows(rows.begin(), rows.end());
        std::sort(sortedRows.begin(), sortedRows.end());
        const auto roundTheorems = std::make_shared<const std::vector<std::string>>(std::move(sortedRows));
        std::set<std::string> roundKeySet;
        for (const std::string& row : *roundTheorems) roundKeySet.insert(conjecturer->equivalenceKey(row));
        const auto roundKeys = std::make_shared<const std::set<std::string>>(std::move(roundKeySet));
        const auto keyOf = std::make_shared<std::unordered_map<std::string, std::string>>();
        EquivalenceRuleCheck rules = [conjecturer, members, roundKeys, keyOf](const std::vector<std::string>& proved) {
            std::set<std::string> keys = *roundKeys;
            for (const std::string& row : proved) {
                auto known = keyOf->find(row);
                if (known == keyOf->end()) known = keyOf->emplace(row, conjecturer->equivalenceKey(row)).first;
                keys.insert(known->second);
            }
            std::vector<std::pair<bool, bool>> directions;
            return conjecturer->mergeRuleMembers(*members, keys, directions);
        };
        EquivalenceMergeStep step = [conjecturer, members, roundTheorems](const std::vector<std::string>& open,
                                                                          const std::vector<std::string>& proved) {
            std::vector<std::tuple<std::string, std::string, std::string>> drops;
            for (const conj::MergeDrop& drop : conjecturer->sessionMerge(open, proved, *members, *roundTheorems))
                drops.emplace_back(drop.row, drop.reason, drop.cited);
            return drops;
        };
        return { std::move(rules), std::move(step) };
    }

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
        const std::filesystem::path& file) {
        std::vector<std::string> rows;
        for (const auto& row : published)
            if (std::get<1>(row) != "proved not broadcast") rows.push_back(std::get<0>(row));
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        std::ofstream out(file, std::ios::out | std::ios::trunc);
        assert(out.is_open() && "writeRoundTheorems: the round's theorems file opens");
        for (const std::string& row : rows) out << row << "\n";
        out.flush();
        assert(out.good() && "writeRoundTheorems: the round's theorems file is written");
    }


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
                 const std::string& conjecturesFileOverride,
                 const std::string& externalsFileOverride,
                 bool equivalenceRound) {
        using namespace std;
        namespace fs = std::filesystem;
        using FrameClock = std::chrono::steady_clock;
        assert((!equivalenceRound || !conjecturesFileOverride.empty())
               && "fullRun: the equivalence round runs on the list --conjectures-file names");
        // The round's frame stages sit below its own pipeline stage, so the
        // batch's main stages do not add them up.
        const std::string frameParent = "native." + anchor_id + (equivalenceRound ? ".equivalence_round" : "");

        const auto fullRunStarted = FrameClock::now();
        const auto frameSecondsSince = [](FrameClock::time_point started) {
            return std::chrono::duration<double>(FrameClock::now() - started).count();
        };
        const auto recordFrameTiming = [&](const char* stage,
                                           double seconds,
                                           bool excluded,
                                           int64_t count = 1) {
            assert(stage != nullptr && stage[0] != '\0');
            assert(seconds >= 0.0);
            assert(count > 0);
            std::string timingPath;
#ifdef _WIN32
            char* timingPathRaw = nullptr;
            size_t timingPathLength = 0;
            const errno_t timingEnvironmentResult = _dupenv_s(
                &timingPathRaw, &timingPathLength, "GL_FRAME_TIMING_PATH");
            assert(timingEnvironmentResult == 0);
            if (timingPathRaw == nullptr) return;
            timingPath.assign(timingPathRaw);
            std::free(timingPathRaw);
#else
            const char* timingPathRaw = std::getenv("GL_FRAME_TIMING_PATH");
            if (timingPathRaw == nullptr) return;
            timingPath.assign(timingPathRaw);
#endif
            std::ofstream timing(timingPath, std::ios::app);
            assert(timing.is_open());
            timing << "{\"batch\":\"" << anchor_id
                   << "\",\"count\":" << count
                   << ",\"excluded\":" << (excluded ? "true" : "false")
                   << ",\"parent\":\"" << frameParent
                   << "\",\"seconds\":" << std::setprecision(12) << seconds
                   << ",\"stage\":\"" << stage << "\"}\n";
            timing.flush();
            assert(timing.good());
        };

        if (!anchor_id.empty()) {
            std::cout << "\n[fullRun] Processing Tag/Anchor: " << anchor_id
                      << (equivalenceRound ? " (equivalence round)" : "") << "\n";
        }

        // --- Read config JSON for path overrides ---
        bool skipCompression = false;
        bool skipProofGraph = false;
        // The batch's anchor: every AnchorFTA batch (FTA1, FTA2) extends the
        // paired theorem pool.
        std::string configAnchorName;
        // The batch's supplied-conjectures file as its config names it
        // (`external_conjectures_file`); empty for a batch without one.
        std::string suppliedConjecturesFile;
        // Whether the batch runs the equivalence round before its main run
        // (the conjecturer parameter `equivalence_round`, D-763).
        bool batchHasEquivalenceRound = false;
        {
            auto configPath = gl::batchConfigPath(anchor_id);
            if (fs::exists(configPath)) {
                // A config that does not parse, or a setting of the wrong type, throws: the batch
                // stops here rather than run with default folders.
                std::ifstream f(configPath);
                nlohmann::json j;
                f >> j;
                if (j.contains("anchor_name")) {
                    configAnchorName = j["anchor_name"].get<std::string>();
                }
                if (j.contains("parameters") && j["parameters"].contains("equivalence_round")) {
                    assert(j["parameters"]["equivalence_round"].is_boolean()
                        && "fullRun: equivalence_round must be true or false");
                    batchHasEquivalenceRound = j["parameters"]["equivalence_round"].get<bool>();
                }
                if (j.contains("external_conjectures_file")) {
                    suppliedConjecturesFile = j["external_conjectures_file"].get<std::string>();
                }
                // Output folders are relative to the output root
                // (`gl::outputFolder`): the run's folder, or its shortcut
                // folder when the shortcut replays the batch.
                if (j.contains("theorems_folder")) {
                    std::string folder = j["theorems_folder"];
                    THEOREMS_FOLDER = gl::outputFolder(folder);
                    THEOREMS_FILE = THEOREMS_FOLDER / "conjectures.txt";
                    PROVED_THEOREMS_FILE = THEOREMS_FOLDER / "theorems.txt";
                    COMPRESSED_EXTERNAL_THEOREMS_FILE = THEOREMS_FOLDER / "compressed_external_theorems.txt";
                }
                if (j.contains("raw_proof_graph_folder")) {
                    std::string folder = j["raw_proof_graph_folder"];
                    RAW_PROOF_DIR = gl::outputFolder(folder);
                }
                if (j.contains("background_theorems_folder")) {
                    std::string bgFolder = j["background_theorems_folder"];
                    BACKGROUND_PROVED_THEOREMS_FILE = gl::outputFolder(bgFolder) / "theorems.txt";
                } else {
                    BACKGROUND_PROVED_THEOREMS_FILE = PROVED_THEOREMS_FILE;
                }
                if (j.contains("prover_parameters")) {
                    auto& pp = j["prover_parameters"];
                    if (pp.contains("ban_disintegration") && pp["ban_disintegration"].get<bool>()) {
                        skipCompression = true;
                    }
                    if (pp.contains("incubator_mode") && pp["incubator_mode"].get<bool>()) {
                        skipCompression = true;
                    }
                    // Skip the compressor without the prover-semantics
                    // changes incubator_mode / ban_disintegration imply.
                    // Proved theorems are then appended to the configured
                    // theorems folder by the skipCompression branch below.
                    if (pp.contains("skip_compression") && pp["skip_compression"].get<bool>()) {
                        skipCompression = true;
                    }
                }
            }
        }

        // Command-line file overrides (the shortcut's first batch). Applied after the
        // config sniff so an explicit path wins over the
        // theorems_folder-derived defaults. Relative paths resolve against
        // the project root.
        if (!conjecturesFileOverride.empty()) {
            fs::path p = conjecturesFileOverride;
            if (p.is_relative()) p = PROJECT_ROOT / p;
            THEOREMS_FILE = p.lexically_normal();
        }
        if (!externalsFileOverride.empty()) {
            fs::path p = externalsFileOverride;
            if (p.is_relative()) p = PROJECT_ROOT / p;
            COMPRESSED_EXTERNAL_THEOREMS_FILE = p.lexically_normal();
        }
        // The equivalence round appends its proved rows to theorems.txt, where
        // the batch's main run loads them as earlier theorems: a compression
        // would rewrite the file with its survivors only.
        if (equivalenceRound) skipCompression = true;

        // ====== PHASE 1: FULL PROVE ======
        gl::Prover expressionAnalyzer(
            anchor_id,
            gl::outputFolder("GL_binaries") / ("GL_binary_" + anchor_id + ".json"));
        // The counterexample filter reads mirror_pairs.txt and writes
        // filtered_conjectures.txt in the batch's theorems folder: the folder
        // its config names below the output root (`theorems` by default; a
        // shortcut's output root is the run's shortcut folder).
        expressionAnalyzer.setFilteredConjecturesDirectory(THEOREMS_FOLDER);

        // The GUI's "System load" window: main.py names the status file; the
        // writer samples RAM, SSD deload and CPU load once per second
        // and writes a final sample when the batch ends.
        std::optional<gl::SystemLoadWriter> systemLoadWriter;
        if (const std::string statusPath = gl::environmentSetting("GL_MEMORY_STATUS_PATH");
            !statusPath.empty())
            systemLoadWriter.emplace(statusPath, anchor_id);

        std::cout << "Loading proved theorems..." << std::endl;
        // The background pool's theorems join the batch's own when it differs.
        std::vector<fs::path> provedFiles{ PROVED_THEOREMS_FILE };
        if (BACKGROUND_PROVED_THEOREMS_FILE != PROVED_THEOREMS_FILE)
            provedFiles.push_back(BACKGROUND_PROVED_THEOREMS_FILE);
        std::vector<std::string> proved_lst =
            loadTheoremRows(provedFiles, expressionAnalyzer.compiledNames().replacements());
        std::cout << "Loaded " << proved_lst.size() << " proved theorems." << std::endl;

        std::cout << "Loading external theorems (incl. mirrors)..." << std::endl;
        std::vector<std::string> external_lst = loadTheoremRows(
            { COMPRESSED_EXTERNAL_THEOREMS_FILE }, expressionAnalyzer.compiledNames().replacements());
        std::cout << "Loaded " << external_lst.size() << " external theorems." << std::endl;
        // Spelled as the batch's conjectures below: compiled names rewritten.
        // The equivalence round proves its lemmas only; the supplied
        // conjectures belong to the batch's main run.
        const std::vector<std::string> supplied_lst = equivalenceRound
            ? std::vector<std::string>()
            : loadSuppliedConjectures(suppliedConjecturesFile, expressionAnalyzer.compiledNames().replacements());
        std::cout << "Loaded " << supplied_lst.size() << " supplied conjectures." << std::endl;

        if (!fs::exists(THEOREMS_FILE)) {
            std::cerr << "[full_run] Missing theorems file: " << THEOREMS_FILE << "\n";
            return;
        }

        std::unordered_set<std::string> theorem_set = loadLinesFromFile(THEOREMS_FILE);
        std::vector<std::string> tmp_lst(theorem_set.begin(), theorem_set.end());
        for (auto& expression : tmp_lst)
            expression = gl::rewriteCompilationReferences(expression, expressionAnalyzer.compiledNames().replacements());
        std::sort(tmp_lst.begin(), tmp_lst.end());
        tmp_lst.erase(std::unique(tmp_lst.begin(), tmp_lst.end()), tmp_lst.end());

        recordFrameTiming(
            "native.setup", frameSecondsSince(fullRunStarted), false);

        // The round's completion lines read "Runtime prover (equivalence
        // round): ..." so the run report counts the batch's main run only.
        if (equivalenceRound) expressionAnalyzer.setRunLabel(" (equivalence round)");
        const auto proverStarted = FrameClock::now();
        gl::Prover::CompressionStep compressionStep;
        if (!skipCompression && gl::theoremStoreMode() == 1) {
            compressionStep = [&](const std::vector<std::string>& pool) {
                gl::Compressor compressor(expressionAnalyzer, pool, THEOREMS_FOLDER);
                return compressor.run();
            };
        }
        // Bridge goals (D-770): the round protects every
        // lemma row of its list before proof; the batch's main run protects
        // the lemmas the round left to it, proves those added only as bridges
        // without broadcast, and merges again after every burst whose proofs
        // complete a class.
        const bool bridgeGoals = !equivalenceRound && batchHasEquivalenceRound;
        if (equivalenceRound) {
            expressionAnalyzer.setProtectedConjectures(tmp_lst);
        } else if (bridgeGoals) {
            const auto& replacements = expressionAnalyzer.compiledNames().replacements();
            expressionAnalyzer.setProtectedConjectures(
                loadEquivalenceBridges(THEOREMS_FOLDER / conj::kEquivalenceBridgesFile, replacements));
            expressionAnalyzer.setBridgeOnlyConjectures(
                loadEquivalenceBridges(THEOREMS_FOLDER / conj::kEquivalenceAddedBridgesFile, replacements));
            auto [rules, step] = equivalenceMergeSteps(anchor_id, THEOREMS_FOLDER);
            expressionAnalyzer.setEquivalenceMerge(std::move(rules), std::move(step));
        }
        expressionAnalyzer.analyzeExpressions(tmp_lst, proved_lst, external_lst, supplied_lst, compressionStep);
        const double analyzeSeconds = frameSecondsSince(proverStarted);
        // The start-up stages before the prover run count as outside the
        // prover; `native.prover` keeps the rest of the call
        // (D-533).
        const auto& startup = expressionAnalyzer.startupTimings;
        recordFrameTiming("native.extent_purge", startup.extentPurgeSeconds, false);
        recordFrameTiming("native.uniqueness_probe", startup.uniquenessProbeSeconds, false);
        recordFrameTiming("native.ce_filter", startup.ceFilterSeconds, false);
        recordFrameTiming("native.batch_preparation", startup.batchPreparationSeconds, false);
        const double startupTotal = startup.extentPurgeSeconds + startup.uniquenessProbeSeconds
            + startup.ceFilterSeconds + startup.batchPreparationSeconds;
        assert(startupTotal <= analyzeSeconds);
        const auto compressionStatus = expressionAnalyzer.compressionStatus();
        assert(startupTotal + compressionStatus.seconds <= analyzeSeconds);
        recordFrameTiming("native.prover", analyzeSeconds - startupTotal - compressionStatus.seconds, true);
        if (compressionStatus.count != 0)
            recordFrameTiming("native.compressor.intermittent", compressionStatus.seconds,
                true, compressionStatus.count);

        // Export the load-time compiled twins of the external theorems and
        // the installed spellings that differ from them (the rule of the
        // compact an external compiled to). Base-form externals are
        // registry-independent on the wire; the chapter citations carry
        // these compiled forms, so the processed graph's external registry
        // needs both (the processor unions this file into
        // external_theorems.txt).
        if (!expressionAnalyzer.precompiledExternals().empty()) {
            std::ofstream pex(THEOREMS_FOLDER / "precompiled_external_theorems.txt");
            for (const std::string& row :
                 expressionAnalyzer.precompiledExternals()) {
                pex << row << "\n";
            }
            pex.flush();
            assert(pex.good());
        }

        // Sort globalTheoremList for deterministic downstream processing
        // (OR construction deferred to after compression)
        expressionAnalyzer.results().sortPublished();

        // ====== COMPRESS (D-25: moved out of analyzeExpressions) ======
        // Pool must include: (a) old proved theorems from prior batches, (b)
        // new theorems proved in this batch (globalTheoremList), (c) external
        // theorems read from compressed_external_theorems.txt. Otherwise the
        // compressor cannot evaluate whether old/external theorems remain
        // essential, and cross-batch pruning is broken.
        // fullTheoremList is populated from the pre-compression batch even when
        // skipCompression is true, so the proof-graph generator below can use
        // it (run_modes.cpp:303-305 falls back to globalTheoremList only when
        // fullTheoremList is empty).
        // Post-prove vacuity classification (maintainer-directed): the
        // premise-contradiction pair certificate takes vacuous truths out of
        // the published list BEFORE compression and before every
        // proved-theorem save, so they never reach theorems.txt /
        // compiled_theorems.txt and never feed a later batch. The batch's
        // two sets — pair-certified here, producer-retracted during the
        // prove pass — are listed in the vacuous_theorems.txt artifact
        // (THEOREMS_FOLDER is config-mutable, so the path resolves at use
        // time) and kept whole in `vacuousRows`: after the save they join
        // the proof-graph list, so every proof that used a vacuous theorem
        // inside the batch keeps a resolvable citation
        // (D-668).
        std::vector<std::tuple<std::string, std::string, std::string, std::string>> vacuousRows(
            expressionAnalyzer.results().retractions().begin(),
            expressionAnalyzer.results().retractions().end());
        {
            const auto vacuousPairs =
                expressionAnalyzer.results().classifyVacuousPremisePairs();
            if (!vacuousPairs.empty() || !vacuousRows.empty()) {
                std::ofstream vout(THEOREMS_FOLDER / "vacuous_theorems.txt",
                                   std::ios::app);
                assert(vout.is_open());
                for (const auto& row : vacuousRows)
                    vout << std::get<0>(row) << "\tretracted producer\n";
                for (const auto& row : vacuousPairs)
                    vout << std::get<0>(row) << "\tpremise contradiction\n";
                vout.flush();
                assert(vout.good());
            }
            vacuousRows.insert(vacuousRows.end(), vacuousPairs.begin(), vacuousPairs.end());
        }
        // The lemmas added only as bridges that the session proved without
        // broadcast, after the vacuity certificate took its rows out of the
        // published list: a later batch's lookup of earlier lemmas reads them
        // in compressed_out_theorems.txt, which no batch loads as rules
        // (D-770). The rows count the head-switched mirrors
        // too.
        if (bridgeGoals) {
            const std::vector<std::string> provedBridges = expressionAnalyzer.provedBridgeOnlyRows();
            std::ofstream out(THEOREMS_FOLDER / "compressed_out_theorems.txt", std::ios::app);
            assert(out.is_open() && "fullRun: compressed_out_theorems.txt opens for the proved bridges");
            for (const std::string& row : provedBridges) out << row << "\n";
            out.flush();
            assert(out.good() && "fullRun: the proved bridges are written");
            std::cout << "Proved rows of the lemmas added only as bridges and of their mirrors, not broadcast: "
                      << provedBridges.size() << "\n";
        }
        // The round's proved rows, before the or construction removes the
        // parents an or theorem consumes (D-763).
        if (equivalenceRound)
            writeRoundTheorems(expressionAnalyzer.results().published(),
                               THEOREMS_FOLDER / conj::kEquivalenceRoundTheoremsFile);

        // Pre-split family collapse (maintainer-directed): a merged
        // theorem's guard variants are graph support, not pool content —
        // the compressor judges the merged representative alone, and the
        // variants leave every proved-theorems artifact while keeping
        // their list rows and chapters.
        std::set<std::string> mergeVariantRows;
        for (const auto& tpl : expressionAnalyzer.results().published()) {
            if (std::get<1>(tpl) != "or elimination") continue;
            mergeVariantRows.insert(std::get<2>(tpl));
            mergeVariantRows.insert(std::get<3>(tpl));
        }

        const auto compressorStarted = FrameClock::now();
        if (!skipCompression) {
            std::vector<std::string> theoremsForCompressor;
            std::unordered_set<std::string> seen;
            std::set<std::string> alreadyInFull;
            // (a) Old proved theorems from prior batches.
            for (const auto& thm : proved_lst) {
                std::string compiled = thm;
                expressionAnalyzer.compiler().compileLoadedTheorem(compiled);
                if (!expressionAnalyzer.inputWasCompressedOut(compiled) && seen.insert(compiled).second) {
                    theoremsForCompressor.push_back(compiled);
                }
            }
            // (b) New theorems from this batch (already compiled — produced
            // in-flight through the compiled pipeline).
            for (const auto& tpl : expressionAnalyzer.results().published()) {
                const std::string& thm = std::get<0>(tpl);
                // The proved-not-broadcast tier never enters the redundancy
                // probe: an unbroadcast row must not subsume (and thereby
                // eliminate) a first-class theorem, and the tier itself is
                // not compressible pool content. It still mirrors into
                // fullTheoremList so the proof graph renders its chapter.
                if (std::get<1>(tpl) == "proved not broadcast"
                    || mergeVariantRows.count(thm)) {
                    // Tier rows and pre-split guard variants are graph
                    // support: never redundancy-probe content, never
                    // redundancy witnesses. They still mirror into
                    // fullTheoremList so the proof graph renders them.
                    if (alreadyInFull.insert(thm).second) {
                        expressionAnalyzer.results().archive(tpl);
                    }
                    continue;
                }
                if (!expressionAnalyzer.inputWasCompressedOut(thm) && seen.insert(thm).second) {
                    theoremsForCompressor.push_back(thm);
                }
                if (alreadyInFull.insert(thm).second) {
                    expressionAnalyzer.results().archive(tpl);
                }
            }
            // (c) External theorems (mirrors included).
            for (const auto& ext : external_lst) {
                std::string compiled = ext;
                expressionAnalyzer.compiler().compileLoadedTheorem(compiled);
                if (!expressionAnalyzer.inputWasCompressedOut(compiled) && seen.insert(compiled).second) {
                    theoremsForCompressor.push_back(compiled);
                }
            }
            if (theoremsForCompressor.size() > 1) {
                std::cout << "\nCompressing (" << theoremsForCompressor.size() << " theorems)..." << std::endl;
                gl::Compressor compressor(expressionAnalyzer, theoremsForCompressor, THEOREMS_FOLDER);
                std::vector<std::string> survivors = compressor.run();
                std::unordered_set<std::string> survivorSet(survivors.begin(), survivors.end());

                expressionAnalyzer.setCompressionSurvivors(survivors);
                const auto context = expressionAnalyzer.compressionStatus();
                std::cout << "[COMPRESS] stage=final burst=" << context.proofBursts
                          << " pool=" << theoremsForCompressor.size() << " kept=" << survivors.size()
                          << " T=" << context.threshold << std::endl;

                expressionAnalyzer.results().retainCompressionSurvivors(survivorSet, mergeVariantRows);
                std::cout << "After compression: " << survivors.size() << " essential theorems." << std::endl;
            } else {
                expressionAnalyzer.setCompressionSurvivors(theoremsForCompressor);
            }
        }
        recordFrameTiming(
            "native.compressor", frameSecondsSince(compressorStarted), true);

        auto saveStarted = FrameClock::now();

        if (skipCompression) {
            // Uncompressed batches retain their proved rows and proof graphs.
            std::cout << "\nSkipping compression for this configured batch." << std::endl;

            // OR construction on the raw batch output — this mode has no
            // compression survivors, so the current globalTheoremList IS
            // the proved pool. Constructed ORs join globalTheoremList and
            // therefore ride into both the save below and the raw proof
            // graph (the writer synthesizes the or_theorem chapter).
            std::set<std::string> orConsumedParents;
            expressionAnalyzer.orConstruction().constructOrTheoremsFromPairs(orConsumedParents);

            // Save proved theorems directly. Parents subsumed by an OR are
            // dropped from the file (they stay in globalTheoremList so
            // their chapters still render); "or theorem" rows are written
            // in expanded base form for inter-batch communication, like
            // the compression path's theorems.txt append.
            std::size_t savedCount = 0;
            {
                std::ofstream ofs(PROVED_THEOREMS_FILE, std::ios::app);
                assert(ofs.is_open());
                // The AnchorFTA batches (FTA, then FTA2) extend the preceding
                // batches' paired theorem pool. The compiled column identifies
                // roots retained by graph pruning.
                const bool appendCompiledRows = configAnchorName == "AnchorFTA";
                std::ofstream compiled;
                if (appendCompiledRows) {
                    const auto compiledPath = THEOREMS_FOLDER / "compiled_theorems.txt";
                    assert(fs::is_regular_file(compiledPath));
                    compiled.open(compiledPath, std::ios::app);
                    assert(compiled.is_open());
                }
                for (const auto& tpl : expressionAnalyzer.results().published()) {
                    const std::string& thm = std::get<0>(tpl);
                    if (orConsumedParents.count(thm)) continue;
                    // The proved-not-broadcast tier AND pre-split guard
                    // variants stay out of theorems.txt — the
                    // proved-theorems artifact carries first-class rows
                    // only; graph-support rows exist for the proof graph
                    // and the merge, never for inter-batch consumption.
                    if (std::get<1>(tpl) == "proved not broadcast") continue;
                    if (mergeVariantRows.count(thm)) continue;
                    // Derived rows (or theorems, pre-split merges) go out in
                    // expanded base form — registry-independent, consumable
                    // as externals by later batches.
                    if (std::get<1>(tpl) == "or theorem"
                        || std::get<1>(tpl) == "or elimination") {
                        ofs << expressionAnalyzer.expressionExpansion().expandToBaseForm(thm) << "\n";
                    } else {
                        ofs << thm << "\n";
                    }
                    if (appendCompiledRows) compiled << thm << "\n";
                    ++savedCount;
                }
                ofs.flush();
                assert(ofs.good());
                if (appendCompiledRows) {
                    compiled.flush();
                    assert(compiled.good());
                }
            }
            std::cout << "Saved " << savedCount
                      << " theorems to " << PROVED_THEOREMS_FILE << std::endl;

            // Generate proof graph in incubator mode too
            recordFrameTiming(
                "native.save_orchestration", frameSecondsSince(saveStarted), false);
            const auto rawProofStarted = FrameClock::now();
            // A batch proving without history writes its theorem list only.
            // With history, the batch's vacuous theorems keep their chapters:
            // proofs inside the batch may cite them (D-668).
            if (expressionAnalyzer.configuration().trackHistory) {
                auto graphRows = expressionAnalyzer.results().published();
                gl::TheoremPublisher::appendVacuousRowsToProofGraph(vacuousRows, graphRows);
                expressionAnalyzer.proofWriter().generateRawProofGraph(graphRows, RAW_PROOF_DIR);
            }
            else
                expressionAnalyzer.proofWriter().writeTheoremListOnly(expressionAnalyzer.results().published(), RAW_PROOF_DIR);
            // Grid's last reader done — wipe it so the root's arena-backed
            // encodedMaps don't outlive their arena at process teardown.
            expressionAnalyzer.gridOperations().destroyGrid();
            recordFrameTiming(
                "native.raw_proof", frameSecondsSince(rawProofStarted), false);
        } else {
            // ====== PHASE 2: SAVE ======
            // globalTheoremList was compressed by the run_modes.cpp invocation above.
            // Handle external theorem pruning and save theorems.txt.

            // Full survivor set from compression: includes old proved theorems
            // (from prior batches), new theorems from this batch, and external
            // theorems that remain essential. Sourced from analyzeExpressions via
            // lastCompressionSurvivors because globalTheoremList only contains
            // this-batch entries after pruning.
            const std::vector<std::string>& survivorsVec =
                expressionAnalyzer.compressionSurvivors();
            std::unordered_set<std::string> survivorsSet(
                survivorsVec.begin(), survivorsVec.end());

            // Determine which external theorems survived (are still needed)
            std::vector<std::string> survivingExternals;
            std::vector<std::string> eliminatedExternals;
            for (const auto& ext : external_lst) {
                if (survivorsSet.count(ext)) {
                    survivingExternals.push_back(ext);
                } else {
                    eliminatedExternals.push_back(ext);
                }
            }

            // Rewrite compressed_external_theorems.txt with survivors only
            {
                std::ofstream ofs(COMPRESSED_EXTERNAL_THEOREMS_FILE, std::ios::trunc);
                for (const auto& ext : survivingExternals) {
                    ofs << ext << "\n";
                }
            }

            // Append eliminated externals to compressed_out_theorems.txt
            if (!eliminatedExternals.empty()) {
                const auto compOutPath = THEOREMS_FOLDER / "compressed_out_theorems.txt";
                std::ofstream ofs(compOutPath, std::ios::app);
                for (const auto& ext : eliminatedExternals) {
                    ofs << ext << "\n";
                }
            }

            // Build survivingTheorems list (essential survivors from compression).
            // saveProvedTheoremsFiltered will be called AFTER OR construction so
            // we can drop OR-consumed parents in the same write.
            std::vector<std::string> survivingTheorems = survivorsVec;
            std::sort(survivingTheorems.begin(), survivingTheorems.end());
            survivingTheorems.erase(
                std::unique(survivingTheorems.begin(), survivingTheorems.end()),
                survivingTheorems.end());
            std::unordered_set<std::string> survivingExternalSet(survivingExternals.begin(), survivingExternals.end());

            // OR construction (after compression, before proof graph).
            //
            // Two cleanups beyond the prior straight-loop:
            //   1. De-dup A∨B vs B∨A.  orPairsFromHeadSwitch contains BOTH
            //      (mirror1, mirror2) AND (mirror2, mirror1) because head-switch
            //      walks every theorem with a negated premise.  Constructing
            //      both produces or<N> and or<N+1> for the same logical OR with
            //      disjuncts in opposite order — pre-fix this is exactly the
            //      or0/or1 duplication on Peano.  Canonicalize each pair as
            //      (min, max) and skip already-seen disjunct-sets.
            //   2. Remove parent theorems on OR creation.  Once or<N> is
            //      registered, the K mutual-exclusion implications recovered
            //      via OR-disintegration produce both mirrors as derived
            //      results.  The standalone parent theorems then shadow the
            //      OR — same procedure as the compressor's redundancy removal,
            //      done manually here at OR-construction time so it lands in
            //      the same emit pass rather than racing the compressor.
            //
            // Per D-55, amended by the single-direction sufficiency
            // decision: one proved straightened form licenses the OR;
            // walk + registration live in constructOrTheoremsFromPairs
            // (shared with the skip-compression path, which runs it on
            // the raw batch output instead of the compression survivors).
            std::set<std::string> consumedParents;
            const std::vector<std::string> orTheorems =
                expressionAnalyzer.orConstruction().constructOrTheoremsFromPairs(consumedParents);

            // Drop OR-consumed parents from the survivors list before saving.
            if (!consumedParents.empty()) {
                survivingTheorems.erase(
                    std::remove_if(survivingTheorems.begin(), survivingTheorems.end(),
                        [&](const std::string& t) { return consumedParents.count(t) > 0; }),
                    survivingTheorems.end());
            }

            // Save proved theorems (essential survivors minus OR-consumed parents,
            // excluding externals).  saveProvedTheoremsFiltered truncates and
            // rewrites both theorems.txt and compiled_theorems.txt.
            expressionAnalyzer.results().saveProvedTheoremsFiltered(survivingTheorems, survivingExternalSet,
                                                                   THEOREMS_FOLDER);

            // Append newly constructed OR theorems to both proved_theorems files,
            // skipping in-run OR theorems already written by
            // saveProvedTheoremsFiltered as surviving non-external theorems.
            // theorems.txt: expanded form for inter-batch communication.
            // compiled_theorems.txt: compiled form for proof graph pruning.
            const std::vector<std::string> unsavedOrTheorems =
                gl::OrTheoremBuilder::filterUnsavedOrTheorems(
                    orTheorems, survivingTheorems, survivingExternalSet);
            if (!unsavedOrTheorems.empty()) {
                std::ofstream ofs(PROVED_THEOREMS_FILE, std::ios::app);
                std::ofstream ofsCompiled(THEOREMS_FOLDER / "compiled_theorems.txt", std::ios::app);
                assert(ofs.is_open() && ofsCompiled.is_open()
                    && "fullRun: proved theorem files open for OR append");
                for (const auto& ot : unsavedOrTheorems) {
                    ofsCompiled << ot << "\n";
                    std::string expanded = expressionAnalyzer.expressionExpansion().expandToBaseForm(ot);
                    ofs << expanded << "\n";
                }
                ofs.flush();
                ofsCompiled.flush();
                assert(ofs.good() && ofsCompiled.good()
                    && "fullRun: OR append to proved theorem files succeeded");
            }

            // Append OR-consumed parents to compressed_out_theorems.txt — they
            // are now subsumed by the OR theorem (recoverable via OR-disintegration's
            // K mutual-exclusion implications) and treated as redundant going
            // forward.  Same procedure the compressor applies to redundant
            // theorems, done manually here at OR-creation time.
            if (!consumedParents.empty()) {
                std::ofstream ofs(THEOREMS_FOLDER / "compressed_out_theorems.txt", std::ios::app);
                for (const auto& p : consumedParents) {
                    ofs << p << "\n";
                }
            }

            // Generate proof graph using fullTheoremList (all proved theorems incl. non-essential)
            // so proof stacks can reference non-essential theorems. Python pruning trims the rest.
            recordFrameTiming(
                "native.save_orchestration", frameSecondsSince(saveStarted), false);
            if (!skipProofGraph) {
                const auto rawProofStarted = FrameClock::now();
                // Use fullTheoremList if populated (big iteration mode); otherwise globalTheoremList
                const auto& listForGraph = expressionAnalyzer.results().sortedForProofGraph();
                if (expressionAnalyzer.configuration().debug) {
                    std::vector<std::string> expr_lst{ "(AnchorPeano[1,2,3,4,5,6])", "(in3[6,7,8,4])", "(in2[rec0,7,3])" };
                    expressionAnalyzer.proofWriter().findEnds(expr_lst, RAW_PROOF_DIR);
                }
                else if (expressionAnalyzer.configuration().trackHistory) {
                    // The batch's vacuous theorems keep their chapters: proofs
                    // inside the batch may cite them (D-668).
                    auto graphRows = listForGraph;
                    gl::TheoremPublisher::appendVacuousRowsToProofGraph(vacuousRows, graphRows);
                    expressionAnalyzer.proofWriter().generateRawProofGraph(graphRows, RAW_PROOF_DIR);
                }
                else {
                    // A batch proving without history writes its theorem list only.
                    expressionAnalyzer.proofWriter().writeTheoremListOnly(listForGraph, RAW_PROOF_DIR);
                }
                // Grid's last reader done — wipe it so the root's arena-backed
                // encodedMaps don't outlive their arena at process teardown.
                expressionAnalyzer.gridOperations().destroyGrid();
                recordFrameTiming(
                    "native.raw_proof", frameSecondsSince(rawProofStarted), false);
            }
        }

        // Persist retirement and counters even when this batch has no chapter.
        expressionAnalyzer.compilationFiles().exportCompiledExpressionsJSON(gl::outputFolder("GL_binaries"));
        const auto telemetryStarted = FrameClock::now();

        // `mailArena` is owned exclusively by MailLog. Its blocks are retained
        // until analyzer teardown, so the end-of-batch held count is also the
        // log's physical high-water, including spilled arena directories.
        const auto mailUsage = expressionAnalyzer.mailUsage();
        const int64_t mailLogPeakBlocks =
            mailUsage.mailLogBlocks;
        const int64_t mailPeakBlocks = gl::mailMemory().peakBlocksInUse();
        const int64_t mailBlockBytes =
            expressionAnalyzer.configuration().static_mail_block_bytes;
        const int64_t mailInternerPeakBlocks =
            gl::mailInterner().arenaBlocksHeld();
        const int64_t routingMailInPeakBlocks =
            mailUsage.routingPeak;
        const int64_t deloadableMailOutPeakBytes =
            mailUsage.deloadableMailOutPeakBytes;
        assert(mailUsage.routingInFlight == 0
            && "batch ended with routing mailIn attribution still in flight");
        const int64_t mailEndBlocks = gl::mailMemory().blocksInUse();
        assert(mailEndBlocks >= mailLogPeakBlocks + mailInternerPeakBlocks);
        const int64_t mailEndUnattributedBlocks =
            mailEndBlocks - mailLogPeakBlocks - mailInternerPeakBlocks;
        gl::diagnosticsLog() << "[mail-memory] dormant_lbs="
                  << mailUsage.dormantBlocks
                  << " mode="
                  << (mailUsage.rollingHistory
                          ? "rolling" : "full")
                  << " total_committed_history_bytes="
                  << mailUsage.committedHistoryBytes
                  << " peak_retained_history_bytes="
                  << mailUsage.retainedHistoryPeakBytes
                  << " mail_log_peak_blocks=" << mailLogPeakBlocks
                  << " mail_log_peak_bytes="
                  << mailLogPeakBlocks * mailBlockBytes
                  << " mail_interner_peak_blocks="
                  << mailInternerPeakBlocks
                  << " mail_interner_peak_bytes="
                  << mailInternerPeakBlocks * mailBlockBytes
                  << " routing_mail_in_peak_blocks="
                  << routingMailInPeakBlocks
                  << " routing_mail_in_peak_bytes="
                  << routingMailInPeakBlocks * mailBlockBytes
                  << " deloadable_mail_out_peak_bytes="
                  << deloadableMailOutPeakBytes
                  << " peak_pool_blocks=" << mailPeakBlocks
                  << " block_bytes=" << mailBlockBytes
                  << " peak_pool_bytes=" << mailPeakBlocks * mailBlockBytes
                  << " end_pool_blocks=" << mailEndBlocks
                  << " end_unattributed_blocks="
                  << mailEndUnattributedBlocks
                  << std::endl;

        // One executable invocation processes one batch, so each manager's
        // lifetime high-water is this batch's actual physical pool peak. Keep
        // every pool separate: their peaks need not occur simultaneously.
        const int64_t mainPeakBlocks = gl::staticMemory().peakBlocksInUse();
        const int64_t mainBlockBytes = gl::staticMemory().blockBytes();
        const int64_t persistentPeakBlocks =
            gl::persistentMemory().peakBlocksInUse();
        const int64_t persistentBlockBytes =
            gl::persistentMemory().blockBytes();
        const int64_t lbPeakBlocks = gl::lbMemory().peakBlocksInUse();
        const int64_t lbBlockBytes = gl::lbMemory().blockBytes();
        gl::diagnosticsLog() << "[pool-memory]"
                  << " main_peak_blocks=" << mainPeakBlocks
                  << " main_block_bytes=" << mainBlockBytes
                  << " main_peak_bytes=" << mainPeakBlocks * mainBlockBytes
                  << " main_capacity_bytes="
                  << gl::staticMemory().totalBlocks() * mainBlockBytes
                  << " persistent_peak_blocks=" << persistentPeakBlocks
                  << " persistent_block_bytes=" << persistentBlockBytes
                  << " persistent_peak_bytes="
                  << persistentPeakBlocks * persistentBlockBytes
                  << " persistent_capacity_bytes="
                  << gl::persistentMemory().totalBlocks()
                        * persistentBlockBytes
                  << " mail_peak_blocks=" << mailPeakBlocks
                  << " mail_block_bytes=" << mailBlockBytes
                  << " mail_peak_bytes=" << mailPeakBlocks * mailBlockBytes
                  << " mail_capacity_bytes="
                  << gl::mailMemory().totalBlocks() * mailBlockBytes
                  << " lb_peak_blocks=" << lbPeakBlocks
                  << " lb_block_bytes=" << lbBlockBytes
                  << " lb_peak_bytes=" << lbPeakBlocks * lbBlockBytes
                  << " lb_capacity_bytes="
                  << gl::lbMemory().totalBlocks() * lbBlockBytes
                  << " run_peak_blocks=" << gl::runMemory().peakBlocksInUse()
                  << " run_block_bytes=" << gl::runMemory().blockBytes()
                  << " run_peak_bytes="
                  << gl::runMemory().peakBlocksInUse() * gl::runMemory().blockBytes()
                  << " run_capacity_bytes="
                  << gl::runMemory().totalBlocks() * gl::runMemory().blockBytes()
                  << std::endl;

        std::string memoryLogPath;
#ifdef _WIN32
        char* memoryLogPathRaw = nullptr;
        size_t memoryLogPathLength = 0;
        const errno_t environmentResult = _dupenv_s(
            &memoryLogPathRaw, &memoryLogPathLength, "GL_MEMORY_LOG_PATH");
        assert(environmentResult == 0);
        assert(memoryLogPathRaw != nullptr && memoryLogPathLength > 1);
        memoryLogPath.assign(memoryLogPathRaw);
        std::free(memoryLogPathRaw);
#else
        const char* memoryLogPathRaw = std::getenv("GL_MEMORY_LOG_PATH");
        assert(memoryLogPathRaw != nullptr && memoryLogPathRaw[0] != '\0');
        memoryLogPath.assign(memoryLogPathRaw);
#endif
        std::ofstream memoryLog(memoryLogPath, std::ios::app);
        assert(memoryLog.is_open());
        memoryLog << "\n## " << anchor_id << "\n\n"
                  << "| Pool | Block KiB | Peak blocks | Peak MiB | "
                     "Reservation MiB | Headroom MiB | Used |\n"
                  << "|---|---:|---:|---:|---:|---:|---:|\n";
        const auto writePoolRow = [&](const char* poolName,
                                      int64_t peakBlocks,
                                      int64_t blockBytes,
                                      int64_t capacityBytes) {
            const int64_t peakBytes = peakBlocks * blockBytes;
            assert(peakBytes <= capacityBytes);
            constexpr double bytesPerMiB = 1024.0 * 1024.0;
            memoryLog << "| " << poolName
                      << " | " << std::fixed << std::setprecision(3)
                      << blockBytes / 1024.0
                      << " | " << peakBlocks
                      << " | " << peakBytes / bytesPerMiB
                      << " | " << capacityBytes / bytesPerMiB
                      << " | " << (capacityBytes - peakBytes) / bytesPerMiB
                      << " | " << 100.0 * peakBytes / capacityBytes
                      << "% |\n";
        };
        writePoolRow("Main", mainPeakBlocks, mainBlockBytes,
                     gl::staticMemory().totalBlocks() * mainBlockBytes);
        writePoolRow("Persistent", persistentPeakBlocks,
                     persistentBlockBytes,
                     gl::persistentMemory().totalBlocks()
                         * persistentBlockBytes);
        writePoolRow("Mail", mailPeakBlocks, mailBlockBytes,
                     gl::mailMemory().totalBlocks() * mailBlockBytes);
        writePoolRow("LB-body", lbPeakBlocks, lbBlockBytes,
                     gl::lbMemory().totalBlocks() * lbBlockBytes);
        memoryLog << "\n### Mail-pool attribution\n\n"
                  << "Component peaks are independent and must not be summed. "
                     "The end-state rows are simultaneous.\n\n"
                  << "| Component | Blocks | MiB | Meaning |\n"
                  << "|---|---:|---:|---|\n";
        const auto writeMailAttributionRow = [&](const char* component,
                                                 int64_t blocks,
                                                 const char* meaning) {
            memoryLog << "| " << component
                      << " | " << blocks
                      << " | " << std::fixed << std::setprecision(3)
                      << blocks * mailBlockBytes / (1024.0 * 1024.0)
                      << " | " << meaning << " |\n";
        };
        writeMailAttributionRow("MailLog exclusive arena peak",
                                mailLogPeakBlocks,
                                "Retained blobs, references, routing, cursors");
        writeMailAttributionRow("Global mail interner arena peak",
                                mailInternerPeakBlocks,
                                "Largest retained global-id dictionary arena");
        writeMailAttributionRow("Routing mailIn simultaneous peak",
                                routingMailInPeakBlocks,
                                "All phase-1 inboxes concurrently in flight");
        memoryLog << "| Deloadable mailOut live-byte peak"
                  << " | main-pool shared"
                  << " | " << std::fixed << std::setprecision(3)
                  << deloadableMailOutPeakBytes / (1024.0 * 1024.0)
                  << " | Exact logical bytes across all per-LB output mailboxes and private interners; physical blocks are in Main static peak |\n";
        writeMailAttributionRow("Whole mail pool physical peak",
                                mailPeakBlocks,
                                "GlobalMemoryManager lifetime high-water");
        writeMailAttributionRow("End-of-batch pool in use",
                                mailEndBlocks,
                                "Simultaneous retained state after grid teardown");
        writeMailAttributionRow("End-of-batch unattributed",
                                mailEndUnattributedBlocks,
                                "End pool minus MailLog and global interner arenas");
        // Pool attribution by purpose and prover step, and process and heap
        // memory (the memory playbook's census).
        gl::memory_census::writeReport(gl::diagnosticsLog(), memoryLog);
        memoryLog.flush();
        assert(memoryLog.good());
        recordFrameTiming(
            "native.telemetry", frameSecondsSince(telemetryStarted), false);
    }

    /**
     * @brief Compile the supplied conjectures of a rows file as a batch compiles them.
     *
     * @details The check behind `gl_quick.exe --check-conjectures <Tag>
     * <rows file>`, which the MPL editor's Compile and the start of every run
     * call. Reads one numbered conjecture per line (blank lines dropped),
     * builds the batch's prover from `Config<Tag>.json` of the config folder
     * (`GL_CONFIG_DIR`, else run main's), compiling
     * its definitions, and runs the compile stage a batch runs on them before
     * its first burst (`Prover::checkDefinitionCompile`); it writes
     * `[check-conjectures] ready`, then compiles the conjectures through the
     * batch's compile stages (`Prover::checkSuppliedConjectures`), one line
     * per compiled conjecture. A definition or a conjecture a batch would stop
     * on stops the process at the same assertion, a definition before the
     * ready line; the caller reads the lines to learn which.
     * @param anchor_id Configuration suffix selecting the batch.
     * @param rowsFile The rows file, absolute or relative to the working folder.
     * @param out Receives the ready line and one line per compiled conjecture.
     * @return None.
     * @invariant The file opens and holds at least one conjecture (asserted).
     */
    void checkConjecturesRun(const std::string& anchor_id, const std::string& rowsFile, std::ostream& out) {
        std::ifstream in(rowsFile);
        assert(in.is_open() && "checkConjecturesRun: the rows file opens");
        std::vector<std::string> rows;
        for (std::string line; std::getline(in, line); ) {
            std::string row = trim_copy(line);
            if (!row.empty()) rows.push_back(std::move(row));
        }
        assert(!rows.empty() && "checkConjecturesRun: the rows file holds a conjecture");
        gl::Prover checker(anchor_id);
        checker.checkDefinitionCompile();
        out << "[check-conjectures] ready" << std::endl;
        checker.checkSuppliedConjectures(rows, out);
    }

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
                         const std::optional<std::string>& exportFolder) {
        std::ifstream in(bodiesFile);
        assert(in.is_open() && "reverseNamesRun: the bodies file opens");
        std::vector<std::string> bodies;
        for (std::string line; std::getline(in, line); ) {
            std::string body = trim_copy(line);
            if (!body.empty()) bodies.push_back(std::move(body));
        }
        assert(!bodies.empty() && "reverseNamesRun: the bodies file holds a body");
        // The loader reads the compilation state beside a GL_binary_<name>.json
        // file and silently reads nothing from a missing file, so both are
        // checked here.
        std::optional<std::filesystem::path> binary;
        if (glBinary != "-") {
            binary = std::filesystem::path(glBinary);
            assert(binary->filename().string().rfind("GL_binary_", 0) == 0
                && "reverseNamesRun: the GL binary is a GL_binary_<name>.json file");
            assert(std::filesystem::is_regular_file(*binary)
                && "reverseNamesRun: the GL binary exists");
        }
        std::ofstream report(reportFile, std::ios::binary | std::ios::trunc);
        assert(report.is_open() && "reverseNamesRun: the report file opens");
        gl::Prover compiler(anchor_id, binary);
        compiler.checkDefinitionCompile();
        compiler.reverseNames(bodies, report);
        report.flush();
        assert(report.good() && "reverseNamesRun: the report file is written");
        if (exportFolder.has_value()) {
            compiler.compilationFiles().exportCompiledExpressionsJSON(*exportFolder);
        }
    }

    void ceOnlyRun(const std::string& anchor_id) {
        using namespace std;
        namespace fs = std::filesystem;

        if (!anchor_id.empty()) {
            std::cout << "\n[ceOnlyRun] Processing Tag/Anchor: " << anchor_id << "\n";
        }

        // Same config sniff as `fullRun` to honour `theorems_folder` overrides
        // (incubator vs main tags). Only paths matter for the CE-filter step;
        // skipCompression / skipProofGraph are irrelevant here, but the
        // theorems folder override IS: the filter reads the batch's
        // conjectures.txt and mirror_pairs.txt there and writes its
        // filtered_conjectures.txt there, never in the main pool's folder.
        std::string suppliedConjecturesFile;
        {
            auto configPath = gl::batchConfigPath(anchor_id);
            if (fs::exists(configPath)) {
                // A config that does not parse, or a setting of the wrong type, throws: the batch
                // stops here rather than run with default folders.
                std::ifstream f(configPath);
                nlohmann::json j;
                f >> j;
                // The supplied conjectures, which the conjecture filter's
                // fewer-premise test never drops, as in `fullRun`.
                if (j.contains("external_conjectures_file"))
                    suppliedConjecturesFile = j["external_conjectures_file"].get<std::string>();
                if (j.contains("theorems_folder")) {
                    std::string folder = j["theorems_folder"];
                    THEOREMS_FOLDER = gl::outputFolder(folder);
                    THEOREMS_FILE = THEOREMS_FOLDER / "conjectures.txt";
                    PROVED_THEOREMS_FILE = THEOREMS_FOLDER / "theorems.txt";
                    COMPRESSED_EXTERNAL_THEOREMS_FILE = THEOREMS_FOLDER / "compressed_external_theorems.txt";
                }
                // The conjecture filter's rules come from the same pools as
                // in `fullRun`.
                if (j.contains("background_theorems_folder"))
                    BACKGROUND_PROVED_THEOREMS_FILE = gl::outputFolder(
                        j["background_theorems_folder"].get<std::string>()) / "theorems.txt";
                else
                    BACKGROUND_PROVED_THEOREMS_FILE = PROVED_THEOREMS_FILE;
            }
        }

        gl::Prover expressionAnalyzer(
            anchor_id,
            gl::outputFolder("GL_binaries") / ("GL_binary_" + anchor_id + ".json"));
        expressionAnalyzer.setFilteredConjecturesDirectory(THEOREMS_FOLDER);

        if (!fs::exists(THEOREMS_FILE)) {
            std::cerr << "[ceOnlyRun] Missing theorems file: " << THEOREMS_FILE << "\n";
            std::cerr << "[ceOnlyRun] Run `--conjecture " << anchor_id
                      << "` first to generate it." << std::endl;
            return;
        }

        // The conjectures as the batch receives them: the rows of the
        // conjecture file and the batch's supplied rows, compiled names
        // rewritten, sorted and unique. A full run appends the supplied rows
        // to the file (`run_modes._prepare_batch_conjectures` in Python);
        // `--conjecture <Tag>` writes the generated rows only, and after a
        // full run the file holds its last batch's rows.
        const std::vector<std::string> supplied = loadSuppliedConjectures(
            suppliedConjecturesFile, expressionAnalyzer.compiledNames().replacements());
        std::vector<std::string> tmp_lst =
            loadTheoremRows({ THEOREMS_FILE }, expressionAnalyzer.compiledNames().replacements());
        tmp_lst.insert(tmp_lst.end(), supplied.begin(), supplied.end());
        std::sort(tmp_lst.begin(), tmp_lst.end());
        tmp_lst.erase(std::unique(tmp_lst.begin(), tmp_lst.end()), tmp_lst.end());
        std::cout << "[ceOnlyRun] Loaded " << tmp_lst.size() << " conjectures from " << THEOREMS_FILE
                  << " and " << supplied.size() << " supplied conjectures\n";

        std::vector<fs::path> provedFiles{ PROVED_THEOREMS_FILE };
        if (BACKGROUND_PROVED_THEOREMS_FILE != PROVED_THEOREMS_FILE)
            provedFiles.push_back(BACKGROUND_PROVED_THEOREMS_FILE);
        const std::vector<std::string> proved =
            loadTheoremRows(provedFiles, expressionAnalyzer.compiledNames().replacements());
        const std::vector<std::string> external = loadTheoremRows(
            { COMPRESSED_EXTERNAL_THEOREMS_FILE }, expressionAnalyzer.compiledNames().replacements());
        // No conjecture is protected here: the equivalence round, its merge
        // and its bridges run only in a full run, so neither state this mode
        // reads (the conjecturer's rows, or a full run's last batch) holds
        // the batch's bridges (D-770).
        std::vector<std::string> survivors =
            expressionAnalyzer.runCeFilterOnly(tmp_lst, proved, external, supplied);
        std::cout << "[ceOnlyRun] Final survivors: " << survivors.size() << "\n";
    }

} // namespace run_modes
