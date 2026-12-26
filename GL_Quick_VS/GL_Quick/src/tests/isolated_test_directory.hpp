/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include "test_harness.hpp"
#include "../project_paths.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <cwchar>
#include <windows.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace gl::tests {

// Tests run sequentially. Relative writer paths remain inside this unique
// directory, including when a production assertion terminates the process.
class IsolatedTestDirectory {
    std::filesystem::path previous_ = std::filesystem::current_path();
public:
    std::filesystem::path root;
    explicit IsolatedTestDirectory(const char* label) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        root = previous_ / ".debug" / (std::string(label) + "_" + std::to_string(stamp));
        ASSERT_TRUE(std::filesystem::create_directories(root));
        std::filesystem::current_path(root);
    }
    ~IsolatedTestDirectory() { std::filesystem::current_path(previous_); }
};

// projectRoot is executable-relative and cached before the test. Exercise an
// absolute-path exporter in a child deployed to its own project tree; an abort
// can leave only test-owned artifacts, never files in the live project.
inline void runInIsolatedProject(const char* testName) {
    namespace fs = std::filesystem;
    IsolatedTestDirectory directory("export_test_project");
    const auto liveBinaryDirectory = projectRoot() / "GL_Quick_VS" / "GL_Quick";
    const auto binaryDirectory = directory.root / "GL_Quick_VS" / "GL_Quick";
    fs::create_directories(binaryDirectory);
#ifdef _WIN32
    const char* executableName = "gl_quick.exe";
#else
    const char* executableName = "gl_quick";
#endif
    const auto executable = binaryDirectory / executableName;
    fs::copy_file(liveBinaryDirectory / executableName, executable);
    for (const auto& entry : fs::directory_iterator(liveBinaryDirectory)) {
        if (entry.path().extension() == ".dll")
            fs::copy_file(entry.path(), binaryDirectory / entry.path().filename());
    }
    // Run main's folder: its configs, and an empty registry folder its
    // outputs go to (the child's default output root, gl::outputDirectory).
    const auto mainRun = fs::path("files") / "runs" / "main";
    fs::create_directories(directory.root / mainRun);
    fs::copy(projectRoot() / mainRun / "configs", directory.root / mainRun / "configs",
        fs::copy_options::recursive);
    fs::copy(projectRoot() / "files" / "definitions", directory.root / "files" / "definitions",
        fs::copy_options::recursive);
    fs::create_directories(directory.root / "tests" / "fixtures");
    fs::copy(projectRoot() / "tests" / "fixtures" / "native_config",
        directory.root / "tests" / "fixtures" / "native_config", fs::copy_options::recursive);
    fs::create_directories(directory.root / mainRun / "GL_binaries");
#ifdef _WIN32
    wchar_t* const strings = GetEnvironmentStringsW();
    ASSERT_TRUE(strings != nullptr);
    std::wstring block;
    const auto hasPrefixInsensitive = [](std::wstring_view text, std::wstring_view prefix) {
        return text.size() >= prefix.size()
            && _wcsnicmp(text.data(), prefix.data(), prefix.size()) == 0;
    };
    for (const wchar_t* entry = strings; *entry; entry += std::wcslen(entry) + 1) {
        const std::wstring_view view(entry);
        if (!hasPrefixInsensitive(view, L"GL_UNIT_TEST_ONLY=")
            && !hasPrefixInsensitive(view, L"GL_UNIT_TEST_WORKER=")
            && !hasPrefixInsensitive(view, L"GL_ISOLATED_EXPORT_ROOT=")) {
            block.append(view);
            block.push_back(L'\0');
        }
    }
    FreeEnvironmentStringsW(strings);
    const std::string onlyValue = std::string("GL_UNIT_TEST_ONLY=") + testName;
    block.append(onlyValue.begin(), onlyValue.end());
    block.push_back(L'\0');
    block.append(L"GL_ISOLATED_EXPORT_ROOT=");
    block.append(directory.root.wstring());
    block.push_back(L'\0');
    block.push_back(L'\0');

    // Quote the executable in commandLine so a project folder containing a
    // space is not split into several arguments.
    const std::wstring application = executable.wstring();
    std::wstring commandLine = L"\"" + application + L"\" --unit-tests";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION process{};
    const BOOL started = CreateProcessW(
        application.c_str(), commandLine.data(), nullptr, nullptr, TRUE,
        CREATE_UNICODE_ENVIRONMENT, block.data(), nullptr, &startup, &process);
    ASSERT_TRUE(started != 0);
    CloseHandle(process.hThread);
    const DWORD waited = WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exitCode = 0;
    const BOOL readExit = GetExitCodeProcess(process.hProcess, &exitCode);
    CloseHandle(process.hProcess);
    ASSERT_EQ(waited, WAIT_OBJECT_0);
    ASSERT_TRUE(readExit != 0);
    ASSERT_EQ(exitCode, DWORD{0});
#else
    std::vector<std::string> environment;
    for (char** entry = environ; *entry; ++entry) {
        const std::string value(*entry);
        if (value.rfind("GL_UNIT_TEST_ONLY=", 0) != 0
            && value.rfind("GL_UNIT_TEST_WORKER=", 0) != 0
            && value.rfind("GL_ISOLATED_EXPORT_ROOT=", 0) != 0) environment.push_back(value);
    }
    environment.push_back(std::string("GL_UNIT_TEST_ONLY=") + testName);
    environment.push_back("GL_ISOLATED_EXPORT_ROOT=" + directory.root.string());
    std::vector<char*> envp;
    for (auto& value : environment) envp.push_back(value.data());
    envp.push_back(nullptr);
    std::string binary = executable.string();
    std::string flag = "--unit-tests";
    char* arguments[] = {binary.data(), flag.data(), nullptr};
    pid_t child;
    ASSERT_EQ(posix_spawn(&child, binary.c_str(), nullptr, nullptr, arguments, envp.data()), 0);
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
#endif
}
} // namespace gl::tests
