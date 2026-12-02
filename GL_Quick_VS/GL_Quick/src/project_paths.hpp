/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschr�nkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace gl {

/// @brief Resolve a project root from a deployed native executable path.
///
/// @details The executable belongs to `<root>/GL_Quick_VS/GL_Quick/` on
/// every supported platform. Lexical normalization removes dot components;
/// the build directory and process working directory are not inputs.
///
/// @param executable Absolute path to the running native executable.
/// @return Absolute root of the executable's deployed project tree.
/// @invariant A relative path or an unexpected executable layout asserts.
/// @see projectRoot
std::filesystem::path projectRootFromExecutable(
    const std::filesystem::path& executable);

/// @brief Return the running executable's project root.
///
/// @details The operating system supplies the executable location once.
/// The cached absolute root is shared by configuration, definitions, theorem
/// pools, simple facts and proof exports, including pre-main path objects.
/// Moving a binary to another project tree moves all of these paths together.
///
/// @return Process-lifetime root for this executable's deployed project tree.
/// @invariant Executable discovery must succeed without truncation or fallback.
/// @see projectRootFromExecutable
const std::filesystem::path& projectRoot();

/// @brief Resolve the batch-config folder from a project root and a setting.
///
/// @details A run's batch configs `Config<Tag>.json` live in one folder,
/// `files/runs/<run>/configs`. The empty setting selects run main's
/// `<root>/files/runs/main/configs`; a relative setting is taken relative to
/// the root; an absolute setting is used as it is. Pure path arithmetic, so
/// it is testable without a process environment.
///
/// @param root The project root.
/// @param setting The value of `GL_CONFIG_DIR`, or the empty string when unset.
/// @return The batch-config folder.
/// @see configDirectory
std::filesystem::path configDirectoryFrom(
    const std::filesystem::path& root, const std::string& setting);

/// @brief Return the folder this process reads batch configs from.
///
/// @details `main.py --run <run file>` sets the environment variable
/// `GL_CONFIG_DIR` to the folder holding that run's compiled configs, so the
/// conjecturer, the prover and the run-mode sniff of every batch read the
/// run's configs; unset, run main's `files/runs/main/configs` is used. Read
/// once and cached for the process lifetime. A set folder must exist.
///
/// @return Process-lifetime batch-config folder.
/// @invariant A setting that names no existing folder asserts.
/// @see configDirectoryFrom, batchConfigPath
const std::filesystem::path& configDirectory();

/// @brief Path of the config of batch `tag`: `configDirectory()/Config<tag>.json`.
///
/// @param tag The batch tag, for example `Peano` or `IncubatorGauss3`.
/// @return The config path (existence is the caller's question).
std::filesystem::path batchConfigPath(const std::string& tag);

/// @brief Read one environment variable of this process.
///
/// @details The value as the process environment holds it; an unset
/// variable reads as the empty string, which every caller treats as "use the
/// default". On Windows `_dupenv_s` copies the value (C4996 forbids
/// `getenv`).
///
/// @param name The variable's name.
/// @return The value, or the empty string when the variable is unset.
/// @invariant Reading the environment succeeds (asserted).
/// @see configDirectory, outputDirectory
std::string environmentSetting(const char* name);

/// @brief Resolve the output root from a project root and a setting.
///
/// @details Every run keeps its outputs in its own folder. The empty setting
/// selects run main's folder `<root>/files/runs/main`; a relative setting is
/// taken relative to the root; an absolute setting is used as it is. Pure
/// path arithmetic, so it is testable without a process environment.
///
/// @param root The project root.
/// @param setting The value of `GL_OUTPUT_DIR`, or the empty string when unset.
/// @return The output root.
/// @see outputDirectory
std::filesystem::path outputDirectoryFrom(
    const std::filesystem::path& root, const std::string& setting);

/// @brief Return the folder this process writes its run outputs below.
///
/// @details `main.py --run <run file>` sets the environment variable
/// `GL_OUTPUT_DIR` to the run's folder `files/runs/<run>` for a full run and
/// to its shortcut folder `files/runs/<run>/shortcut` for the shortcut, so
/// every run keeps its theorem folders, proof chapters, compiler registries
/// (`GL_binaries`) and counterexample facts (`simple_facts`) apart from every
/// other run's; unset, run main's folder is used. Read once and cached for
/// the process lifetime. The folder may not exist yet; the pipeline creates it.
///
/// @return Process-lifetime output root.
/// @see outputDirectoryFrom, outputFolder
const std::filesystem::path& outputDirectory();

/// @brief Resolve an output folder below an output root.
///
/// @details The pipeline and a batch config's folder settings
/// (`theorems_folder`, `raw_proof_graph_folder`, `background_theorems_folder`)
/// name output folders relative to the output root, such as `theorems` or
/// `incubator/raw_proof_graph`. Pure path arithmetic.
///
/// @param outputRoot The output root.
/// @param setting The folder relative to it.
/// @return The folder, lexically normal.
/// @invariant The setting is non-empty, relative and stays inside the root (asserted).
/// @see outputFolder
std::filesystem::path outputFolderFrom(
    const std::filesystem::path& outputRoot, const std::string& setting);

/// @brief Resolve an output folder of this process: `outputDirectory()/<setting>`.
///
/// @details Every writer and reader of a run output (theorem folders, raw
/// proof chapters, compiler registries, counterexample facts) names its folder
/// relative to the process's output root, the run's folder or its shortcut
/// folder (`GL_OUTPUT_DIR`), and resolves it here, so runs and their shortcut
/// never write into each other's folders.
///
/// @param setting The folder relative to the output root.
/// @return The folder.
/// @invariant The setting is relative and stays inside the root (asserted by `outputFolderFrom`).
/// @see outputFolderFrom, outputDirectory
std::filesystem::path outputFolder(const std::string& setting);

/// @brief The counterexample fact files of an anchor in a folder, by size.
///
/// @details
/// The anchor's short name is its name without the `Anchor` prefix, in
/// lower case (`AnchorFTA` → `fta`; a name without the prefix as a strict
/// start loses its first `Anchor`). A file of the folder belongs to the
/// anchor when its name is `simple_facts_<name>.txt` or
/// `simple_facts_<name>_<n>.txt`, the short name compared without regard to
/// case; `<n>` is the largest number of its facts (`incubator_to_simple_facts`
/// writes one file per entry of the incubator's `simple_facts_parameters`),
/// 0 when absent. The files are sorted by `<n>` ascending. Shared by the
/// counterexample filter (`CounterexampleFilter::readSimpleFacts`) and the
/// conjecturer's truth tables (`conj::Conjecturer::readFactTable`).
///
/// @param folder The folder of the run's facts (`outputFolder("simple_facts")`).
/// @param anchorName The batch's anchor, for example `AnchorFTA`.
/// @return `(n, path)` per matching file, `n` ascending; empty when the folder
///         holds none or does not exist.
/// @see outputFolder
std::vector<std::pair<int, std::filesystem::path>> simpleFactsFilesIn(
    const std::filesystem::path& folder, const std::string& anchorName);

} // namespace gl
