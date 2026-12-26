/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../infra/history_mode.hpp"
#include "proof_graph_writer.hpp"
#include "../compiler/definition_expansion.hpp"
#include "../project_paths.hpp"
#include "../memory_infra/lb_deload.hpp"
#include <cstdlib>
#include <iomanip>
namespace gl {
/// @brief Bind the proof graph writer operation inputs.
/// @details Construction stores explicit references; block storage and all invocation lifetimes remain with their owners.
/// @param body Borrowed Memory interface or state; must outlive this component.
/// @param globalTheoremList Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremStrings Borrowed std::vector interface or state; must outlive this component.
/// @param globalTheoremProducers Borrowed std::vector interface or state; must outlive this component.
/// @param definitions Borrowed CompiledDefinitionRegistry interface or state; must outlive this component.
/// @param simpleMapStore Borrowed SimpleMapStore interface or state; must outlive this component.
/// @param cachedProofStacks Borrowed std::vector interface or state; must outlive this component.
/// @param exportTheoremUsage Borrowed TheoremUsageGraph interface or state; must outlive this component.
/// @param exportCurrentChapterTheorem Borrowed std::string interface or state; must outlive this component.
/// @param orElimCitedOrByMerged Borrowed std::vector interface or state; must outlive this component.
/// @param compilationPersistence Borrowed CompilationPersistence interface or state; must outlive this component.
/// @param theoremPublisher Borrowed TheoremPublisher interface or state; must outlive this component.
/// @param proofReconstructor Borrowed ProofReconstructor interface or state; must outlive this component.
/// @return None; construction binds the supplied references.
ProofGraphWriter::ProofGraphWriter(Memory& body, std::vector< std::tuple<std::string, std::string, std::string, std::string >>& globalTheoremList, std::unordered_set<std::string>& globalTheoremStrings, std::vector<const Memory*>& globalTheoremProducers, const CompiledDefinitionRegistry& definitions, SimpleMapStore& simpleMapStore, std::map<std::string, CachedProofStack>& cachedProofStacks, TheoremUsageGraph& exportTheoremUsage, std::string& exportCurrentChapterTheorem, std::map<std::string, std::string>& orElimCitedOrByMerged, CompilationPersistence& compilationPersistence, TheoremPublisher& theoremPublisher, ProofReconstructor& proofReconstructor) : body(body), globalTheoremList(globalTheoremList), globalTheoremStrings(globalTheoremStrings), globalTheoremProducers(globalTheoremProducers), definitions(definitions), simpleMapStore(simpleMapStore), cachedProofStacks(cachedProofStacks), exportTheoremUsage(exportTheoremUsage), exportCurrentChapterTheorem(exportCurrentChapterTheorem), orElimCitedOrByMerged(orElimCitedOrByMerged), compilationPersistence(compilationPersistence), theoremPublisher(theoremPublisher), proofReconstructor(proofReconstructor) {}

/// @brief Whether a block's history records a `vacuous truth` line for a goal
///        at main (D-573).
/// @details The vacuous-truth branch of `GoalProcessor::dischargeContradiction`
/// closes an induction goal without depositing it as a statement; the closure
/// is recorded only as the goal's history line at main. The induction-chapter
/// gates of `generateRawProofGraph` accept such a block as the goal's closing
/// block, besides a block holding the goal as a statement; the chapter is then
/// built from that history line like any other. Reads the origin interner and
/// `exprOriginMap`, which a deload leaves in memory.
/// @param block The induction block whose history is read.
/// @param goal The goal expression in its literal spelling.
/// @return `true` iff the history holds a `vacuous truth` record for
///         (@p goal, main).
bool ProofGraphWriter::hasVacuousTruthAtMain(const Memory& block, const std::string& goal) {
    int64_t key = 0;
    if (!lookupOriginKey(block.originInterner, StrSpan(goal), StrSpan("main", 4), key)) return false;
    const int32_t id = block.exprOriginMap.lookup(key);
    if (id == 0) return false;
    const int32_t runLen = block.exprOriginMap.runLen(id);
    std::vector<char> peekScratch;
    for (int32_t j = 0; j < runLen; ++j) {
        int32_t recLen = 0;
        const char* bytes = block.exprOriginMap.peekRecordBytes(id, j, recLen, peekScratch);
        assert(bytes != nullptr && recLen >= 5
            && "hasVacuousTruthAtMain: truncated origin record");
        if (static_cast<OriginTag>(static_cast<uint8_t>(bytes[0])) == OriginTag::vacuousTruth) {
            return true;
        }
    }
    return false;
}

/// @brief Write debug proof chapters for the requested logical block.
/// @details Resolves the original child path, reconstructs every recorded end and publishes the indexed chapters and mapping in the existing order.
/// @param path Logical-block routing keys from the root.
/// @param outDirParam Destination for debug chapters and their mapping.
/// @return No value.
void gl::ProofGraphWriter::findEnds(const std::vector<std::string>& path, const std::filesystem::path& outDirParam) {
    namespace fs = std::filesystem;

    proofReconstructor.clearCaches();
    struct FindEndsExitGuard {
        ProofReconstructor& reconstructor;
        ~FindEndsExitGuard() {
            reconstructor.clearCaches();
            const unsigned slot = (gl::WorkerContext::coreId() >= 0)
                ? static_cast<unsigned>(gl::WorkerContext::coreId())
                : genScratchArenas().slotCount() - 1;
            genScratchArenas().forSlot(slot).releaseAll();
        }
    } exitGuard{ proofReconstructor };

    // ---- prepare output dir: the caller names it (the run's raw_proof_graph, gl::outputFolder) ----
    assert(!outDirParam.empty() && "findEnds: the debug chapters' folder is named");
    const std::filesystem::path& outDir = outDirParam;

    // MODIFIED: Do NOT remove existing files. Only ensure directory exists.
    std::error_code ec2;
    fs::create_directories(outDir, ec2);

    // ---- navigate to requested memory block ----
    Memory* memoryBlock = &this->body;
    for (std::size_t i = 0; i < path.size(); ++i) {
        const std::string& elt = path[i];
        Memory* child = simpleMapStore.findChild(memoryBlock, elt);
        if (child == NULL) {
            return; // path invalid
        }
        memoryBlock = child;
    }

    // ---- collect candidate ends (keys of exprOriginMap) ----
    std::set<ExpressionWithValidity> allExprs;
    for (int32_t oid = 1; oid <= memoryBlock->exprOriginMap.count(); ++oid) {
        auto [endExpr, endValidity] = decodeOriginKey(
            memoryBlock->exprOriginMap.decodeKey(oid),
            memoryBlock->originInterner);
        allExprs.insert(ExpressionWithValidity(std::move(endExpr),
                                               std::move(endValidity)));
    }

    // ---- compute stack sizes for sorting ----
    std::vector<ExpressionWithValidity> endsVec(allExprs.begin(), allExprs.end());
    std::vector<int> stackSizes;
    stackSizes.reserve(endsVec.size());
    for (std::size_t i = 0; i < endsVec.size(); ++i) {
        std::vector<std::vector<std::string>> stack;
        std::set<ExpressionWithValidity> covered;
        proofReconstructor.buildStack(*memoryBlock, endsVec[i], stack, covered);
        stackSizes.push_back(static_cast<int>(stack.size()));
    }

    // ---- order ends by size (desc) ----
    std::vector<ExpressionWithValidity> endsOrdered = proofReconstructor.sortByValuesDesc(endsVec, stackSizes);

    // ---- rebuild globalTheoremList (companion dedup set + producer
    // attribution cleared with it; the re-appends below record no producer) ----
    this->globalTheoremList.clear();
    this->globalTheoremStrings.clear();
    this->globalTheoremProducers.clear();
    std::string joinedPath;
    for (std::size_t i = 0; i < path.size(); ++i) {
        if (i > 0) joinedPath.push_back(';');
        joinedPath += path[i];
    }
    for (std::size_t i = 0; i < endsOrdered.size(); ++i) {
        std::string theoremStr;
        // Format: PATH + "+" + VALIDITY + "+" + ORIGINAL
        if (!joinedPath.empty()) {
            theoremStr = joinedPath + "+" + endsOrdered[i].validityName + "+" + endsOrdered[i].original;
        }
        else {
            theoremStr = "+" + endsOrdered[i].validityName + "+" + endsOrdered[i].original;
        }
        theoremPublisher.appendGlobalTheorem(theoremStr, "debug", "-1", "-1");
    }

    // MODIFIED: Scan for highest existing index to append
    int startIdx = 0;
    if (fs::exists(outDir)) {
        int max_found = -1;
        const std::regex reIdx(R"(^(\d+)_.*)");
        for (const auto& entry : fs::directory_iterator(outDir)) {
            if (entry.is_regular_file()) {
                std::string fname = entry.path().filename().string();
                std::smatch m;
                if (std::regex_search(fname, m, reIdx)) {
                    try {
                        int val = std::stoi(m[1].str());
                        if (val > max_found) max_found = val;
                    }
                    catch (...) {}
                }
            }
        }
        if (max_found >= 0) {
            startIdx = max_found + 1;
        }
    }

    // ---- write stacks as <index>_debug.txt and mapping file ----
    // MODIFIED: Open in Append Mode
    std::ofstream mapFile((outDir / "global_theorem_list.txt").string().c_str(), std::ios::out | std::ios::app);
    if (!mapFile.is_open()) {
        return;
    }

    for (std::size_t idx = 0; idx < this->globalTheoremList.size(); ++idx) {
        const std::tuple<std::string, std::string, std::string, std::string>& entry = this->globalTheoremList[idx];
        const std::string& theoremStr = std::get<0>(entry);
        const std::string& method = std::get<1>(entry);
        const std::string& var = std::get<2>(entry);

        // Parse theoremStr... (omitted logic remains same as original, just need to parse)
        std::string pathPart;
        std::string validityPart;
        std::string originalPart;
        std::size_t firstPlus = theoremStr.find('+');
        if (firstPlus == std::string::npos) {
            originalPart = theoremStr;
        }
        else {
            pathPart = theoremStr.substr(0, firstPlus);
            std::size_t secondPlus = theoremStr.find('+', firstPlus + 1);
            if (secondPlus == std::string::npos) {
                originalPart = theoremStr.substr(firstPlus + 1);
            }
            else {
                validityPart = theoremStr.substr(firstPlus + 1, secondPlus - (firstPlus + 1));
                originalPart = theoremStr.substr(secondPlus + 1);
            }
        }

        // navigate to target block
        Memory* mb = &this->body;
        if (!pathPart.empty()) {
            std::size_t start = 0;
            while (true) {
                std::size_t pos = pathPart.find(';', start);
                std::string node = (pos == std::string::npos)
                    ? pathPart.substr(start)
                    : pathPart.substr(start, pos - start);
                if (!node.empty()) {
                    Memory* child = simpleMapStore.findChild(mb, node);
                    if (child == NULL) {
                        mb = NULL; break;
                    }
                    mb = child;
                }
                if (pos == std::string::npos) break;
                start = pos + 1;
            }
        }
        if (mb == NULL) continue;

        // build stack
        ExpressionWithValidity targetKey(originalPart, validityPart);
        std::vector< std::vector<std::string> > stack;
        std::set<ExpressionWithValidity> covered;
        proofReconstructor.buildStack(*mb, targetKey, stack, covered);

        // MODIFIED: Use the calculated accumulated index
        int currentIdx = startIdx + static_cast<int>(idx);
        fs::path filePath = outDir / (std::to_string(static_cast<long long>(currentIdx)) + "_debug.txt");

        std::ofstream ofs(filePath.string().c_str(), std::ios::out | std::ios::trunc);
        if (ofs.is_open()) {
            for (std::size_t r = 0; r < stack.size(); ++r) {
                const std::vector<std::string>& row = stack[r];
                for (std::size_t c = 0; c < row.size(); ++c) {
                    if (c > 0) ofs << '\t';
                    ofs << row[c];
                }
                ofs << '\n';
            }
            ofs.close();
        }

        // record mapping line
        mapFile << theoremStr << '\t' << method << '\t' << var << '\n';
    }
    mapFile.close();
}


/// @brief Export the recorded theorem proofs into raw chapter files.
/// @details Preserves chapter selection, reconstruction, cross-chapter usage checks, serialization and deload release order. Synthetic citations are seeded before traversal; chosen edges are committed after writing each chapter.
/// @param theoremList Ordered theorem records to export.
/// @param outDir Destination for chapter files and their mapping.
/// @return No value.
/// @brief Write the theorem list of a batch that proved without history.
///
/// @details
/// The batch's proof chapters need the history, which a batch proving with
/// `trackHistory` off does not keep; its theorem list does not. This writes
/// what later pipeline steps read from the raw proof-graph folder without
/// chapters: the GL binary export that `generateRawProofGraph` also performs,
/// and one `global_theorem_list.txt` row `name<TAB>method<TAB>var` per theorem,
/// in list order, exactly the row that `generateRawProofGraph` writes for it.
/// No chapter file is written and no block is reloaded.
///
/// @param theoremList Ordered theorem records (name, method, var, counter).
/// @param outDir Destination of the mapping file (created if absent).
/// @return No value.
/// @invariant Called only for a batch whose prover ran with `trackHistory`
///            off (asserted).
/// @see generateRawProofGraph.
void ProofGraphWriter::writeTheoremListOnly(
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& theoremList,
    const std::filesystem::path& outDir) {
    namespace fs = std::filesystem;
    assert(!gl::history_mode::enabled()
        && "writeTheoremListOnly: a batch with history writes its chapters");
    std::error_code ec;
    fs::create_directories(outDir, ec);
    assert(!ec && "writeTheoremListOnly: cannot create the proof-graph folder");
    compilationPersistence.exportCompiledExpressionsJSON(gl::outputFolder("GL_binaries"));
    std::ofstream mapping((outDir / "global_theorem_list.txt").c_str(),
        std::ios::out | std::ios::app);
    assert(mapping.is_open());
    for (const auto& theorem : theoremList)
        mapping << std::get<0>(theorem) << '\t' << std::get<1>(theorem) << '\t'
                << std::get<2>(theorem) << '\n';
    mapping.flush();
    assert(mapping.good());
}

void ProofGraphWriter::generateRawProofGraph(
    const std::vector<std::tuple<std::string, std::string, std::string, std::string>>& theoremList,
    const std::filesystem::path& outDirParam) {
    namespace fs = std::filesystem;
    using FrameClock = std::chrono::steady_clock;

    const auto rawGenerationStarted = FrameClock::now();
    std::string frameBatch;
#ifdef _WIN32
    char* batchRaw = nullptr;
    size_t batchLength = 0;
    const errno_t batchEnvironmentResult =
        _dupenv_s(&batchRaw, &batchLength, "GL_FRAME_BATCH");
    assert(batchEnvironmentResult == 0);
    if (batchRaw != nullptr) {
        frameBatch.assign(batchRaw);
        std::free(batchRaw);
    }
#else
    const char* batchRaw = std::getenv("GL_FRAME_BATCH");
    if (batchRaw != nullptr) frameBatch.assign(batchRaw);
#endif
    const auto frameSecondsSince = [](FrameClock::time_point started) {
        return std::chrono::duration<double>(FrameClock::now() - started).count();
    };
    const auto recordFrameTiming = [&](const char* stage,
                                       double seconds,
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
        timing << "{\"batch\":\"" << frameBatch
               << "\",\"count\":" << count
               << ",\"excluded\":false"
               << ",\"parent\":\"native.raw_proof\""
               << ",\"seconds\":" << std::setprecision(12) << seconds
               << ",\"stage\":\"" << stage << "\"}\n";
        timing.flush();
        assert(timing.good());
    };
    double buildStackSeconds = 0.0;
    double serializationSeconds = 0.0;
    double releaseSeconds = 0.0;
    int64_t buildStackCalls = 0;
    int64_t serializedChapters = 0;
    int64_t releasedTheorems = 0;

    // Forget the chapter goals and per-block caches at run start; each chapter
    // enters and leaves its own goal.
    proofReconstructor.clearChapterGoals();
    proofReconstructor.clearCaches();

    // Fresh cross-chapter usage graph per export run; the current-chapter
    // theorem is set per loop iteration below and empty outside the loop
    // (empty = buildStack's cross-chapter admissibility check disabled).
    exportTheoremUsage.clear();
    exportCurrentChapterTheorem.clear();
    // A chapter cites only theorems published before its own: the sorted
    // list has lost that order, the publisher kept it
    // (D-769).
    exportTheoremUsage.setPublicationOrder(theoremPublisher.publicationPositions());

    auto toLower = [](std::string s) {
        for (std::size_t i = 0; i < s.size(); ++i) {
            s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
        }
        return s;
        };

    // Synthetic chapters have fixed citations, independent of origin choice.
    // Make those obligations visible before any earlier chapter can cite the
    // synthetic result; otherwise its later emission could close a cycle.
    for (const auto& theorem : theoremList) {
        const std::string& name = std::get<0>(theorem);
        const std::string method = toLower(std::get<1>(theorem));
        std::vector<std::string> row{name, "main"};
        if (method == "reformulated statement") row.push_back("reformulated from");
        else if (method == "incubator back reformulation") row.push_back(method);
        else if (method == "or theorem" || method == "or elimination") row.push_back(method);
        else continue; // Ordinary proof chapters choose their origins during the walk.
        row.push_back(std::get<2>(theorem));
        row.push_back("main");
        if (method == "or theorem" || method == "or elimination") {
            row.push_back(std::get<3>(theorem));
            row.push_back("main");
        }
        if (method == "or elimination") {
            const auto license = orElimCitedOrByMerged.find(name);
            assert(license != orElimCitedOrByMerged.end()
                && "generateRawProofGraph: fixed or-elimination edge has no license");
            row.push_back(license->second);
            row.push_back("main");
        }
        exportTheoremUsage.addEdgesFromStack(name, {row});
    }

    // Per-chapter reload release (G-53): the export
    // reloads LBs from their SSD images on demand; without releasing them the
    // resident block set grows monotonically across the walk to static-pool
    // exhaustion. Every reload appends to this sink (Memory::reloadFromImage);
    // each theorem's reloaded LBs are released after its chapters are written
    // (loop below). The on-disk image stays, so a later theorem that revisits
    // an LB reloads it again on demand.
    std::vector<Memory*> exportReloaded;
    g_exportReloadSink = &exportReloaded;

    // ---------- out dir: the caller names it (the run's raw_proof_graph, gl::outputFolder) ----------
    assert(!outDirParam.empty() && "generateRawProofGraph: the chapters' folder is named");
    const fs::path& outDir = outDirParam;
    std::error_code ec;

    // No remove_all: earlier batches' chapters must survive — the export
    // appends, with the start index scanned from existing files below.
    fs::create_directories(outDir, ec);

    // Single canonical GL-binary folder of the run regardless of per-batch
    // outDir (mirrors prover.cpp::compileCoreExpressionMap reader path).
    // Without this, configs that override raw_proof_graph_folder (incubator
    // batches set it to incubator/raw_proof_graph) would land the export in
    // incubator/GL_binaries/ — a directory the loader and the Python
    // _merge_into_shared step never read from. See D-54.
    fs::path glBinDir = gl::outputFolder("GL_binaries");
    const auto binaryExportStarted = FrameClock::now();
    compilationPersistence.exportCompiledExpressionsJSON(glBinDir);
    const double binaryExportSeconds = frameSecondsSince(binaryExportStarted);

    // Scan for the start index from the highest existing numeric prefix.
    const auto indexStarted = FrameClock::now();
    int idx = 0;
    if (fs::exists(outDir)) {
        int max_found = -1;
        const std::regex reIdx(R"(^(\d+)_.*)");
        for (const auto& entry : fs::directory_iterator(outDir)) {
            if (entry.is_regular_file()) {
                std::string fname = entry.path().filename().string();
                std::smatch m;
                if (std::regex_search(fname, m, reIdx)) {
                    try {
                        int val = std::stoi(m[1].str());
                        if (val > max_found) max_found = val;
                    }
                    catch (...) {}
                }
            }
        }
        if (max_found >= 0) {
            idx = max_found + 1;
        }
    }
    const double indexSeconds = frameSecondsSince(indexStarted);

    const auto timedBuildStack = [&](Memory& memoryBlock,
                                     const ExpressionWithValidity& proved,
                                     std::vector<std::vector<std::string>>& stack,
                                     std::set<ExpressionWithValidity>& covered) {
        const auto started = FrameClock::now();
        // Each top-level walk starts with an empty `covered`, and
        // `buildChapterStack` starts its journal empty too. Without that the
        // outermost frame's surviving insertions — which nothing ever rolls
        // back — would accumulate across the export.
        const bool result = proofReconstructor.buildChapterStack(memoryBlock, proved, stack, covered);
        buildStackSeconds += frameSecondsSince(started);
        ++buildStackCalls;
        return result;
    };

    // Generic over the statement-container type: the statified registry and
    // its sibling vectors (ArenaVector) all pass through; each exposes
    // size() + operator[].
    auto containsEncoded = [](const auto& vec,
                              const NameMap& nm, const std::string& expr) -> bool {
        // Stored rows are canonical-pipeline encodings, so full struct
        // equality collapses to the (originalId, validityId) pair. lookup is
        // non-minting: a never-interned needle cannot be a stored statement.
        const NameId origId = nm.lookup(expr);
        if (origId == 0) return false;
        for (int32_t i = 0; i < static_cast<int32_t>(vec.size()); ++i) {
            if (vec[i].originalId == origId
                && vec[i].validityId == NameMap::MAIN_ID) return true;
        }
        return false;
        };

    // The single choke point every chapter kind passes through (direct,
    // induction triad, debug, reformulated, incubator back-reformulation,
    // or-theorem): writes the chapter file, then commits the chapter's
    // theorem-citation edges into the export usage graph so later chapters'
    // buildStack admissibility probes see them
    // (D-276). Committing on emitted rows —
    // not on how they were built — also covers cache-served stacks.
    auto writeStackIndexed = [&](int idx, const std::string& part,
        const std::string& theoremName,
        const std::vector<std::vector<std::string>>& stackRows) {

            const auto started = FrameClock::now();

            fs::path fp = outDir / (std::to_string(idx) + "_" + part + ".txt");
            std::ofstream f(fp.c_str());

            std::string buffer;
            buffer.reserve(stackRows.size() * 128);
            for (std::size_t r = 0; r < stackRows.size(); ++r) {
                const std::vector<std::string>& row = stackRows[r];
                for (std::size_t c = 0; c < row.size(); ++c) {
                    if (c > 0) buffer.push_back('\t');
                    buffer.append(row[c]);
                }
                buffer.push_back('\n');
            }
            if (!buffer.empty()) {
                f.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            }
            f.flush();
            assert(f.good());
            exportTheoremUsage.addEdgesFromStack(theoremName, stackRows);
            serializationSeconds += frameSecondsSince(started);
            ++serializedChapters;
        };

    // Per-theorem chain resolution cached across induction triad chapters and
    // used to retain consecutive parent blocks within RAM headroom (G-53).
    Memory* currentParentMb = nullptr;
    Memory* retainedParentMb = nullptr;
    auto releaseRetainedParent = [&]() {
        if (retainedParentMb != nullptr) {
            const auto t0 = FrameClock::now();
            retainedParentMb->releaseStaticBlocksDispatch();
            retainedParentMb = nullptr;
            releaseSeconds += frameSecondsSince(t0);
        }
    };
    auto resolveTheoremChain = [&](const std::string& theorem,
                                   std::string& headOut,
                                   std::string& chain0Out,
                                   std::vector<std::string>* args0Out) -> Memory* {
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> tempChain;
        headOut = ce::disintegrateImplication(theorem, tempChain, this->definitions.configurations());
        Memory* mb = &body;
        for (std::size_t i = 0; i < tempChain.size(); ++i) {
            Memory* child = simpleMapStore.findChild(mb, std::get<0>(tempChain[i]));
            if (child == nullptr) {
                releaseRetainedParent();
                return nullptr;
            }
            mb = child;
        }
        if (mb != retainedParentMb) {
            releaseRetainedParent();
        }
        if (!tempChain.empty()) {
            chain0Out = std::get<0>(tempChain[0]);
            if (args0Out != nullptr) *args0Out = ce::getArgs(chain0Out);
        } else {
            chain0Out.clear();
            if (args0Out != nullptr) args0Out->clear();
        }
        currentParentMb = mb;
        return mb;
    };

    auto singleChapterStack = [&](const std::string& theorem) -> std::vector<std::vector<std::string> > {
        std::string head;
        std::string chain0;
        Memory* mb = resolveTheoremChain(theorem, head, chain0, nullptr);
        if (mb == nullptr) return std::vector<std::vector<std::string> >();

        std::vector<std::vector<std::string> > stack;
        std::set<ExpressionWithValidity> covered;
        // D-51: mark the chapter goal (the wrapped theorem expression) for the
        // walk. A chapter goal is never justified inside its own chapter, so
        // no line citing it is chosen — exactly the self-reference shape
        // (origin tag "implication" with the wrapped theorem as a dep, which
        // would emit a chapter row that fails the verifier's self-reference
        // check). A conclusion proved by its own reductio is then walked in
        // its contradiction block, where that record lives.
        ExpressionWithValidity chapterGoalEv(theorem, "main");
        proofReconstructor.enterChapterGoal(chapterGoalEv);
        timedBuildStack(*mb, ExpressionWithValidity(head, "main"), stack, covered);
        proofReconstructor.leaveChapterGoal(chapterGoalEv);
        return stack;
        };

    auto checkZeroStack = [&](Memory* mb,
        const std::string& head,
        const std::vector<std::string>& args0,
        const std::string& inductionVar,
        const std::string& recCounter) -> std::vector<std::vector<std::string> > {
            if (mb == nullptr || args0.size() < 2) {
                return std::vector<std::vector<std::string> >();
            }
            const std::string& zeroName = args0[1];
            const std::string keyPrefix = std::string("(=[s(rec") + recCounter;
            const std::string keySuffix = std::string(",") + zeroName + "])";

            std::vector<std::pair<std::string, Memory*>> eqChildren;
            simpleMapStore.forEachChild(mb, [&](const gl::StrSpan& k, Memory* c) {
                if (c == nullptr) return;
                if (k.len < static_cast<int32_t>(keyPrefix.size())
                    || k.len < static_cast<int32_t>(keySuffix.size())) {
                    return;
                }
                if (std::memcmp(k.ptr, keyPrefix.data(), keyPrefix.size()) != 0) return;
                if (std::memcmp(k.ptr + k.len - keySuffix.size(),
                                keySuffix.data(), keySuffix.size()) != 0) {
                    return;
                }
                eqChildren.emplace_back(std::string(k.ptr, static_cast<std::size_t>(k.len)), c);
            });
            for (const std::pair<std::string, Memory*>& kv : eqChildren) {
                const std::string& key = kv.first;
                Memory* eqNode = kv.second;
                // Check header-resident exprKey (skeletonInterner, never deloaded)
                // and target existence BEFORE reloading eqNode from SSD.
                const std::vector<std::string> ev = ce::getArgs(eqNode->exprKey());
                if (ev.empty() || ev[0] != inductionVar) {
                    continue;
                }
                const std::vector<std::string> keyArgs = ce::getArgs(key);
                if (keyArgs.size() < 2) {
                    continue;
                }
                const std::string tempExpr = std::string("(=[") + keyArgs[0] + "," + zeroName + "])";
                Memory* mbTarget = simpleMapStore.findChild(mb, tempExpr);
                if (mbTarget == nullptr) {
                    continue;
                }

                // Relaxed: head may live in the LB's full statement registry
                // (intEncodedStatements) without being in the local-origin
                // registry when it arrived via mailIn (status=3,
                // isLocal=false). A local-only gate misses this case after
                // the symmetry-disabling sequence.
                //
                // A DISCHARGED node emptied its registry at discharge —
                // the probe target is the exact captured pair set
                // (D-157). A live node (parked-
                // never-woken, or an active the final barrier's pressure
                // path dumped) reloads and walks the registry as before.
                bool inRegistry;
                if (eqNode->dischargedForever) {
                    // dischargedRegistryKeys (heap) is the probe target, but
                    // the nameMap lookup that forms its key needs the cold
                    // string tables resident; a discharged node may have been
                    // drained to SSD under pressure, so reload-for-read first
                    // (no-op if resident; sanctioned on discharged LBs,
                    // D-158). The registry stays empty.
                    eqNode->ensureLoadedForRead(lbdeload::kDeloadDirectory);
                    const NameId origId = eqNode->nameMap.lookup(head);
                    inRegistry = origId != 0
                        && eqNode->dischargedRegistryKeys.count(
                               packStatementKey(origId,
                                                NameMap::MAIN_ID)) > 0;
                }
                else {
                    eqNode->ensureLoaded(lbdeload::kDeloadDirectory);
                    inRegistry =
                        containsEncoded(eqNode->intEncodedStatements,
                                        eqNode->nameMap, head);
                }
                // A vacuous closure leaves no goal statement, only the goal's
                // history line (D-573).
                if (!inRegistry && !hasVacuousTruthAtMain(*eqNode, head)) continue;

                std::vector<std::vector<std::string> > stack;
                std::set<ExpressionWithValidity> covered;
                timedBuildStack(
                    *mbTarget, ExpressionWithValidity(head, "main"), stack, covered);
                return stack;
            }
            return std::vector<std::vector<std::string> >();
        };

    auto checkInductionConditionStack = [&](Memory* mb,
        const std::string& head,
        const std::vector<std::string>& args0,
        const std::string& inductionVar,
        const std::string& recCounter) -> std::vector<std::vector<std::string> > {
            if (mb == nullptr || args0.size() < 4) return std::vector<std::vector<std::string> >();
            const std::string& sName = args0[2];
            const std::string keyPrefix = std::string("(in2[rec") + recCounter;
            const std::string keySuffix = inductionVar + "," + sName + "])";

            std::vector<std::pair<std::string, Memory*>> in2Children;
            simpleMapStore.forEachChild(mb, [&](const gl::StrSpan& k, Memory* c) {
                if (c == nullptr) return;
                if (k.len < static_cast<int32_t>(keyPrefix.size())
                    || k.len < static_cast<int32_t>(keySuffix.size())) {
                    return;
                }
                if (std::memcmp(k.ptr, keyPrefix.data(), keyPrefix.size()) != 0) return;
                if (std::memcmp(k.ptr + k.len - keySuffix.size(),
                                keySuffix.data(), keySuffix.size()) != 0) {
                    return;
                }
                in2Children.emplace_back(std::string(k.ptr, static_cast<std::size_t>(k.len)), c);
            });
            for (const std::pair<std::string, Memory*>& kv : in2Children) {
                Memory* node = kv.second;
                // The intLocalEncodedStatementsSet probe is a heap mirror
                // (maintained at every mutation site — I-86) valid on
                // deloaded/discharged nodes, but the nameMap lookup that
                // forms its key needs the cold string tables resident —
                // reload-for-read first (no-op if resident; sanctioned on
                // discharged LBs, D-158). buildStack below
                // reads only RAM state (exprOriginMap, Rule 16).
                node->ensureLoadedForRead(lbdeload::kDeloadDirectory);
                const NameId locOrigId = node->nameMap.lookup(head);
                const bool isLocalStatement = locOrigId != 0
                    && node->intLocalEncodedStatementsSet.contains(
                        packStatementKey(locOrigId, NameMap::MAIN_ID));
                // A vacuous closure leaves no goal statement, only the goal's
                // history line (D-573); a strong-step complement reductio
                // settles the goal in its `__contradiction__!<head>` child.
                const std::string contraKey = "__contradiction__" + gl::DefinitionExpansion::negate(head);
                Memory* contraChild = simpleMapStore.findChild(node, contraKey);
                const bool hasStepReductio = contraChild != nullptr
                    && proofReconstructor.contradictionLbHoldsRecord(*contraChild,
                        ExpressionWithValidity(head, "main"));
                if (!isLocalStatement && !hasVacuousTruthAtMain(*node, head) && !hasStepReductio) continue;

                std::vector<std::vector<std::string> > stack;
                std::set<ExpressionWithValidity> covered;
                timedBuildStack(
                    *node, ExpressionWithValidity(head, "main"), stack, covered);
                return stack;
            }
            return std::vector<std::vector<std::string> >();
        };

    // Induction typing chapter: walk back from (in[inductionVar, N]) in the
    // PARENT memoryBlock's exprOriginMap. fXY / fXYZ forward-chaining on a
    // positive (in2[inductionVar, …])/(in3[…, inductionVar, …, f]) premise
    // fires at the parent memoryBlock, so the derivation's origin chain lives
    // there (mail propagates statements to sub-blocks but the origin record
    // stays with the block where the rule fired). The chapter corresponds to
    // the typing sub-proof that gates induction promotion in updateGlobal.
    // See docs/agentic_swdd/induction_typing_plan.md.
    auto inductionTypingStack = [&](Memory* mb,
        const std::vector<std::string>& args0,
        const std::string& inductionVar) -> std::vector<std::vector<std::string> > {
            if (mb == nullptr || args0.empty()) return std::vector<std::vector<std::string> >();
            const std::string typingGoal =
                std::string("(in[") + inductionVar + "," + args0[0] + "])";

            std::vector<std::vector<std::string> > stack;
            std::set<ExpressionWithValidity> covered;
            timedBuildStack(
                *mb, ExpressionWithValidity(typingGoal, "main"), stack, covered);
            return stack;
        };

    auto debugStack = [&](const std::string& pathPlusEnd) -> std::vector<std::vector<std::string>> {
        std::string::size_type firstPlus = pathPlusEnd.find('+');
        if (firstPlus == std::string::npos) return std::vector<std::vector<std::string>>();

        std::string pathPart = pathPlusEnd.substr(0, firstPlus);
        std::string validityName;
        std::string endExpr;

        std::string::size_type secondPlus = pathPlusEnd.find('+', firstPlus + 1);
        if (secondPlus != std::string::npos) {
            validityName = pathPlusEnd.substr(firstPlus + 1, secondPlus - (firstPlus + 1));
            endExpr = pathPlusEnd.substr(secondPlus + 1);
        }
        else {
            endExpr = pathPlusEnd.substr(firstPlus + 1);
        }

        Memory* mb = &body;
        if (!pathPart.empty()) {
            std::string token;
            for (std::size_t i = 0; i <= pathPart.size(); ++i) {
                if (i == pathPart.size() || pathPart[i] == ';') {
                    if (!token.empty()) {
                        Memory* child = simpleMapStore.findChild(mb, token);
                        if (child == NULL)
                            return std::vector<std::vector<std::string>>();
                        mb = child;
                        token.clear();
                    }
                }
                else {
                    token.push_back(pathPart[i]);
                }
            }
        }

        ExpressionWithValidity target(endExpr, validityName);
        std::vector<std::vector<std::string>> stack;
        std::set<ExpressionWithValidity> covered;

        timedBuildStack(*mb, target, stack, covered);

        return stack;
        };


    // ---------- emit stacks + mapping file ----------
    // Append mode: later batches extend the mapping file; 'idx' already
    // holds the scanned start offset.
    std::ofstream mapping((outDir / "global_theorem_list.txt").c_str(), std::ios::out | std::ios::app);

    int lastSingleChapterIdx = -1;
    for (std::size_t i = 0; i < theoremList.size(); ++i) {
        const std::string& name = std::get<0>(theoremList[i]);
        const std::string& methodOrig = std::get<1>(theoremList[i]);
        const std::string& var = std::get<2>(theoremList[i]);
        const std::string& recCtr = std::get<3>(theoremList[i]);

        const std::string method = toLower(methodOrig);

        // Arm buildStack's cross-chapter admissibility check for every
        // chapter of this theorem (induction triads included); inert for
        // the synthetic branches, which never call buildStack.
        exportCurrentChapterTheorem = name;
        // A walked chapter's theorem was published: its position bounds
        // the theorems the chapter may cite.
        assert(((method != "single chapter proof" && method != "induction"
                 && method != "strong induction" && method != "proved not broadcast")
                || exportTheoremUsage.hasPublication(name))
            && "generateRawProofGraph: a walked chapter's theorem was published");

        // Reset per-theorem parent tracking before dispatching chapter walks.
        currentParentMb = nullptr;
        // Weak and strong induction share the triad's three chapters; only
        // the step chapter's hypothesis row differs (D-500).
        if (method == "induction" || method == "strong induction") {
            auto cacheIt = cachedProofStacks.find(name);
            if (cacheIt != cachedProofStacks.end()) {
                releaseRetainedParent();
            }
            std::string indHead;
            std::string indChain0;
            std::vector<std::string> indArgs0;
            Memory* indMb = (cacheIt != cachedProofStacks.end())
                ? nullptr
                : resolveTheoremChain(name, indHead, indChain0, &indArgs0);

            // Chapter order: typing first, then check_zero, then
            // check_induction_condition. Typing is the gate — it establishes
            // `(in[var,N])` which both subsequent chapters rely on.
            // `mapping << name …` is written once against the TYPING chapter
            // (chapter index `idx`) so the verifier pairs the induction row
            // with index `idx` and its two siblings at `idx+1`, `idx+2`.
            std::vector<std::vector<std::string> > stT =
                (cacheIt != cachedProofStacks.end()) ? cacheIt->second.stack2 : inductionTypingStack(indMb, indArgs0, var);
            writeStackIndexed(idx, "induction_typing", name, stT);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;

            std::vector<std::vector<std::string> > st0 =
                (cacheIt != cachedProofStacks.end()) ? cacheIt->second.stack0 : checkZeroStack(indMb, indHead, indArgs0, var, recCtr);
            writeStackIndexed(idx, "check_zero", name, st0);
            ++idx;

            std::vector<std::vector<std::string> > st1 =
                (cacheIt != cachedProofStacks.end()) ? cacheIt->second.stack1 : checkInductionConditionStack(indMb, indHead, indArgs0, var, recCtr);
            writeStackIndexed(idx, "check_induction_condition", name, st1);
            ++idx;
        }
        else if (method == "single chapter proof") {
            auto cacheIt = cachedProofStacks.find(name);
            if (cacheIt != cachedProofStacks.end()) {
                releaseRetainedParent();
            }
            std::vector<std::vector<std::string> > st =
                (cacheIt != cachedProofStacks.end()) ? cacheIt->second.stack0 : singleChapterStack(name);
            writeStackIndexed(idx, "single_chapter_proof", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            lastSingleChapterIdx = idx;
            ++idx;
        }
        else if (method == "proved not broadcast") {
            // Level-refused closure recorded by the proved-not-broadcast
            // tier: a real derivation exists in the producing LB, so the
            // chapter is the ordinary single-chapter walk under its own
            // chapter kind.
            std::vector<std::vector<std::string> > st = singleChapterStack(name);
            writeStackIndexed(idx, "proved_not_broadcast", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }
        else if (method == "debug") {
            releaseRetainedParent();
            std::vector<std::vector<std::string> > st = debugStack(name);
            writeStackIndexed(idx, "debug", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }
        else if (method == "reformulated statement") {
            releaseRetainedParent();
            std::vector<std::vector<std::string> > st;
            st.push_back(std::vector<std::string>());
            st.back().push_back(name);
            st.back().push_back("main");
            st.back().push_back("reformulated from");
            st.back().push_back(var);
            st.back().push_back("main");
            writeStackIndexed(idx, "reformulated_statement", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }
        else if (method == "incubator back reformulation") {
            releaseRetainedParent();
            std::vector<std::vector<std::string>> st;
            st.push_back(std::vector<std::string>());
            st.back().push_back(name);
            st.back().push_back("main");
            st.back().push_back("incubator back reformulation");
            st.back().push_back(var);
            st.back().push_back("main");
            writeStackIndexed(idx, "back_reformulated_statement", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }
        else if (method == "or theorem") {
            releaseRetainedParent();
            std::vector<std::vector<std::string>> st;
            st.push_back(std::vector<std::string>());
            st.back().push_back(name);
            st.back().push_back("main");
            st.back().push_back("or theorem");
            st.back().push_back(var);       // existence theorem
            st.back().push_back("main");
            st.back().push_back(recCtr);    // companion theorem
            st.back().push_back("main");
            writeStackIndexed(idx, "or_theorem", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }
        else if (method == "or elimination") {
            releaseRetainedParent();
            // Pre-split merge chapter: one fabricated row citing the two
            // guard variants (the row's aux slots) plus the licensing or
            // theorem (the seam's citation ledger — a registered merge
            // without its license is a seam bug, never a skippable state).
            const auto cit = orElimCitedOrByMerged.find(name);
            assert(cit != orElimCitedOrByMerged.end()
                && "generateRawProofGraph: or-elimination row without a recorded or-theorem license");
            std::vector<std::vector<std::string>> st;
            st.push_back(std::vector<std::string>());
            st.back().push_back(name);
            st.back().push_back("main");
            st.back().push_back("or elimination");
            st.back().push_back(var);          // guard variant A
            st.back().push_back("main");
            st.back().push_back(recCtr);       // guard variant B
            st.back().push_back("main");
            st.back().push_back(cit->second);  // licensing or theorem
            st.back().push_back("main");
            writeStackIndexed(idx, "or_elimination", name, st);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }
        else {
            releaseRetainedParent();
            std::vector<std::vector<std::string> > empty;
            writeStackIndexed(idx, "unknown", name, empty);
            mapping << name << '\t' << methodOrig << '\t' << var << '\n';
            ++idx;
        }

        exportCurrentChapterTheorem.clear();

        // Release the LBs this theorem's chapters reloaded from SSD images.
        // The read-only export brought them back on demand; their on-disk
        // images stay, so a later theorem revisiting an LB reloads it again.
        // Without this, the reloads accumulate across theorems to static-pool
        // exhaustion (G-53). Release DISPATCHES on the recorded format exactly
        // as the reload did: a raw-format LB (a live equality node the export
        // reloaded from its eviction image) must keep its container bookkeeping
        // for the next raw rebind — and on the extent path it has no named file
        // set at all — so the v3 release walk would be wrong on both counts.
        const auto releaseStarted = FrameClock::now();
        const bool hasNext = (i + 1 < theoremList.size());
        const bool canRetain = hasNext && currentParentMb != nullptr
            && gl::ramBudget().freeBytes() > gl::ramBudget().limitBytes() / 4;
        if (retainedParentMb != nullptr && (!canRetain || retainedParentMb != currentParentMb)) {
            retainedParentMb->releaseStaticBlocksDispatch();
            retainedParentMb = nullptr;
        }
        bool currentParentInReloads = false;
        for (Memory* lb : exportReloaded) {
            if (canRetain && lb == currentParentMb) {
                currentParentInReloads = true;
                continue;
            }
            lb->releaseStaticBlocksDispatch();
        }
        exportReloaded.clear();
        if (currentParentInReloads) {
            retainedParentMb = currentParentMb;
        }
        releaseSeconds += frameSecondsSince(releaseStarted);
        ++releasedTheorems;
    }
    releaseRetainedParent();
    proofReconstructor.clearCaches();
    const unsigned exportScratchSlot = (gl::WorkerContext::coreId() >= 0)
        ? static_cast<unsigned>(gl::WorkerContext::coreId())
        : genScratchArenas().slotCount() - 1;
    genScratchArenas().forSlot(exportScratchSlot).releaseAll();
    g_exportReloadSink = nullptr;
    mapping.close();

    const double totalSeconds = frameSecondsSince(rawGenerationStarted);
    const double knownSeconds = binaryExportSeconds + indexSeconds
        + buildStackSeconds + serializationSeconds + releaseSeconds;
    assert(totalSeconds >= knownSeconds);
    recordFrameTiming("native.raw.binary_export", binaryExportSeconds);
    recordFrameTiming("native.raw.index", indexSeconds);
    recordFrameTiming(
        "native.raw.build_stack", buildStackSeconds,
        buildStackCalls == 0 ? 1 : buildStackCalls);
    recordFrameTiming(
        "native.raw.serialization", serializationSeconds,
        serializedChapters == 0 ? 1 : serializedChapters);
    recordFrameTiming(
        "native.raw.release", releaseSeconds,
        releasedTheorems == 0 ? 1 : releasedTheorems);
    recordFrameTiming("native.raw.other", totalSeconds - knownSeconds);
}
}
