/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschr�nkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#include "project_paths.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <regex>
#include <string>
#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__APPLE__)
#  include <mach-o/dyld.h>
#else
#  include <unistd.h>
#endif

namespace gl {

/// @brief Resolve a project root from a deployed native executable path.
///
/// @details Validate the fixed distribution layout after lexical normalization.
/// Neither source-file locations nor the process working directory select data.
///
/// @param executable Absolute path to the running native executable.
/// @return Absolute root of the executable's deployed project tree.
/// @invariant A relative path or an unexpected executable layout asserts.
/// @see projectRoot
std::filesystem::path projectRootFromExecutable(
    const std::filesystem::path& executable) {
    assert(executable.is_absolute() && "native executable path must be absolute");
    const auto path = executable.lexically_normal();
    assert((path.filename() == "gl_quick.exe" || path.filename() == "gl_quick")
        && "unexpected native executable filename");
    assert(path.parent_path().filename() == "GL_Quick"
        && path.parent_path().parent_path().filename() == "GL_Quick_VS"
        && "native executable must be inside GL_Quick_VS/GL_Quick");
    return path.parent_path().parent_path().parent_path();
}

/// @brief Return the running executable's project root.
///
/// @details Discover the actual executable through the platform API and cache
/// its deployed root. The result is independent of invocation spelling and
/// working directory, and remains valid for the complete process lifetime.
///
/// @return Process-lifetime root for this executable's deployed project tree.
/// @invariant Executable discovery must succeed without truncation or fallback.
/// @see projectRootFromExecutable
const std::filesystem::path& projectRoot() {
    static const std::filesystem::path root = [] {
#ifdef _WIN32
        wchar_t executable[32768];
        const DWORD length = GetModuleFileNameW(nullptr, executable, 32768);
        assert(length > 0 && length < 32768 && "native executable discovery failed");
        return projectRootFromExecutable(std::filesystem::path(executable));
#elif defined(__APPLE__)
        char executable[32768];
        uint32_t capacity = sizeof(executable);
        const int result = _NSGetExecutablePath(executable, &capacity);
        assert(result == 0 && "native executable discovery failed");
        return projectRootFromExecutable(std::filesystem::canonical(executable));
#else
        char executable[32768];
        const ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable));
        assert(length > 0 && length < static_cast<ssize_t>(sizeof(executable))
            && "native executable discovery failed");
        return projectRootFromExecutable(std::filesystem::path(executable, executable + length));
#endif
    }();
    return root;
}

/// @brief Resolve the batch-config folder from a project root and a setting.
///
/// @details Empty selects run main's config folder
/// `<root>/files/runs/main/configs`; a relative setting is resolved against
/// the root, an absolute one is kept.
///
/// @param root The project root.
/// @param setting The value of `GL_CONFIG_DIR`, or the empty string when unset.
/// @return The batch-config folder.
/// @see configDirectory
std::filesystem::path configDirectoryFrom(
    const std::filesystem::path& root, const std::string& setting) {
    if (setting.empty()) return root / "files" / "runs" / "main" / "configs";
    const std::filesystem::path chosen(setting);
    return (chosen.is_absolute() ? chosen : root / chosen).lexically_normal();
}

/// @brief Return the folder this process reads batch configs from.
///
/// @details Reads `GL_CONFIG_DIR` once; `main.py --run` sets it to the run's
/// compiled-config folder for every native process of the pipeline.
///
/// @return Process-lifetime batch-config folder.
/// @invariant A setting that names no existing folder asserts.
/// @see configDirectoryFrom, batchConfigPath
const std::filesystem::path& configDirectory() {
    static const std::filesystem::path directory = [] {
        const std::filesystem::path chosen =
            configDirectoryFrom(projectRoot(), environmentSetting("GL_CONFIG_DIR"));
        assert(std::filesystem::is_directory(chosen) && "GL_CONFIG_DIR names no folder");
        return chosen;
    }();
    return directory;
}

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
std::string environmentSetting(const char* name) {
    assert(name != nullptr && name[0] != '\0' && "an environment variable has a name");
    std::string setting;
#ifdef _WIN32
    char* raw = nullptr;
    size_t length = 0;
    const errno_t result = _dupenv_s(&raw, &length, name);
    assert(result == 0 && "reading an environment variable failed");
    if (raw != nullptr) {
        setting.assign(raw);
        std::free(raw);
    }
#else
    const char* raw = std::getenv(name);
    if (raw != nullptr) setting.assign(raw);
#endif
    return setting;
}

/// @brief Resolve the output root from a project root and a setting.
///
/// @details Empty selects run main's folder `<root>/files/runs/main`; a
/// relative setting is resolved against the root, an absolute one is kept.
/// Pure path arithmetic, testable without a process environment.
///
/// @param root The project root.
/// @param setting The value of `GL_OUTPUT_DIR`, or the empty string when unset.
/// @return The output root.
/// @see outputDirectory
std::filesystem::path outputDirectoryFrom(
    const std::filesystem::path& root, const std::string& setting) {
    if (setting.empty()) return root / "files" / "runs" / "main";
    const std::filesystem::path chosen(setting);
    return (chosen.is_absolute() ? chosen : root / chosen).lexically_normal();
}

/// @brief Return the folder this process writes its run outputs below.
///
/// @details Reads `GL_OUTPUT_DIR` once; `main.py --run` sets it to the run's
/// folder `files/runs/<run>` for a full run and to its shortcut folder
/// `files/runs/<run>/shortcut` for the shortcut, so every run keeps its
/// theorem folders, proof chapters, compiler registries and counterexample
/// facts apart from every other run's. The folder may not exist yet; the
/// pipeline creates it.
///
/// @return Process-lifetime output root.
/// @see outputDirectoryFrom, outputFolder
const std::filesystem::path& outputDirectory() {
    static const std::filesystem::path directory =
        outputDirectoryFrom(projectRoot(), environmentSetting("GL_OUTPUT_DIR"));
    return directory;
}

/// @brief Resolve an output folder below an output root.
///
/// @details The pipeline and a batch config's folder settings
/// (`theorems_folder`, `raw_proof_graph_folder`, `background_theorems_folder`)
/// name output folders relative to the output root, such as `theorems` or
/// `incubator/raw_proof_graph`.
///
/// @param outputRoot The output root.
/// @param setting The folder relative to it.
/// @return The folder.
/// @invariant The setting is non-empty, relative and stays inside the root (asserted).
/// @see outputFolder
std::filesystem::path outputFolderFrom(
    const std::filesystem::path& outputRoot, const std::string& setting) {
    const std::filesystem::path relative(setting);
    assert(!setting.empty() && relative.is_relative() && !relative.has_root_name()
        && "an output folder is relative to the run's folder");
    for (const auto& part : relative.lexically_normal())
        assert(part != ".." && "an output folder stays inside the run's folder");
    return (outputRoot / relative).lexically_normal();
}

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
std::filesystem::path outputFolder(const std::string& setting) {
    return outputFolderFrom(outputDirectory(), setting);
}

/// @brief Path of the config of batch `tag`.
///
/// @param tag The batch tag.
/// @return `configDirectory()/Config<tag>.json`.
std::filesystem::path batchConfigPath(const std::string& tag) {
    return configDirectory() / ("Config" + tag + ".json");
}

/// @brief The counterexample fact files of an anchor in a folder, by size.
///
/// @details
/// The anchor's short name is its name without the `Anchor` prefix, in lower
/// case (`AnchorFTA` → `fta`; a name without the prefix as a strict start
/// loses its first `Anchor`). A file of the folder belongs to the anchor when
/// its name is `simple_facts_<name>.txt` or `simple_facts_<name>_<n>.txt`, the
/// short name compared without regard to case; `<n>` is the largest number of
/// its facts, 0 when absent. The files are sorted by `<n>` ascending. Shared
/// by `CounterexampleFilter::readSimpleFacts` and the conjecturer's truth
/// tables (`conj::Conjecturer::readFactTable`).
///
/// @param folder The folder of the run's facts.
/// @param anchorName The batch's anchor, for example `AnchorFTA`.
/// @return `(n, path)` per matching file, `n` ascending; empty when the folder
///         holds none or does not exist.
/// @see outputFolder
std::vector<std::pair<int, std::filesystem::path>> simpleFactsFilesIn(
    const std::filesystem::path& folder, const std::string& anchorName) {
    std::string shortName = anchorName;
    const std::string prefix = "Anchor";
    if (shortName.rfind(prefix, 0) == 0) {
        shortName.erase(0, prefix.size());
    } else {
        const std::size_t pos = shortName.find(prefix);
        if (pos != std::string::npos) shortName.erase(pos, prefix.size());
    }
    for (auto& c : shortName) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    std::vector<std::pair<int, std::filesystem::path>> hits;
    const std::regex rx(R"(^(?:simple_facts)_([A-Za-z]+?)(?:_(\d+))?\.txt$)",
                        std::regex::ECMAScript | std::regex::icase);
    if (std::filesystem::exists(folder) && std::filesystem::is_directory(folder)) {
        for (const auto& dirent : std::filesystem::directory_iterator(folder)) {
            if (!dirent.is_regular_file()) continue;
            const std::string fname = dirent.path().filename().string();
            std::smatch m;
            if (!std::regex_match(fname, m, rx)) continue;
            std::string candidateName = m[1].str();
            for (auto& c : candidateName) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (candidateName != shortName) continue;
            const int n = m[2].matched ? std::stoi(m[2].str()) : 0;
            hits.emplace_back(n, dirent.path());
        }
    }
    std::sort(hits.begin(), hits.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return hits;
}

} // namespace gl
