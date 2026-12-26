/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "../logical_block/theorem_store.hpp"
#include "prover_initialization.hpp"
#include "../project_paths.hpp"
#include "../infra/peak_heap.hpp"
#include "../infra/phase2_trace.hpp"
#include "../infra/diagnostics_log.hpp"

#include "../parameters.hpp"
#include "../infra/hashburst_dump.hpp"
#include "../infra/rt_tracker.hpp"
#include "../infra/memory_census.hpp"
#include "../infra/history_mode.hpp"
#include "../infra/join_mode.hpp"
#include "../memory_infra/global_memory_manager.hpp"
#include "../memory_infra/scratch_arena.hpp"
#include "../memory_infra/lb_deload.hpp"
#include "../memory_infra/deload_stats.hpp"
#include "parked_worker_pool.hpp"
#include <iostream>
#include <fstream>
#include <array>
#include <numeric>
#include <algorithm>
#include <utility>
#include <filesystem>
#include <stdexcept>
#include <sstream>
#include <unordered_set>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <cmath>
#include <chrono>
#include <cstdio>
#ifdef USE_MIMALLOC
#include <mimalloc.h>
#endif


namespace gl {
/// @brief Bind the inputs used to initialize one prover batch.
/// @details Stores explicit references to the owners; construction does not run initialization.
/// @param parameters Existing batch state or operation used during initialization.
/// @param body Existing batch state or operation used during initialization.
/// @param allMappingsAna Pool-backed mapping table populated during initialization.
/// @param globalDependencies Existing batch state or operation used during initialization.
/// @param definitions Existing batch state or operation used during initialization.
/// @param anchorInfo Existing batch state or operation used during initialization.
/// @param anchorID_ Existing batch state or operation used during initialization.
/// @param permanentBodies Existing batch state or operation used during initialization.
/// @param logicalCores Existing batch state or operation used during initialization.
/// @param structuralCompiler Existing batch state or operation used during initialization.
/// @param supportingRuleCompiler Existing batch state or operation used during initialization.
/// @param compilationPersistence Existing batch state or operation used during initialization.
/// @param compilationReuse Reuse component whose state a precompiled configuration replaces.
/// @param requiredPremises Optional receiver for configured `required_premises` rules.
/// @return Constructed initialization interface.
/// @brief Release the initialization interface.
/// @return No value.
ProverInitialization::~ProverInitialization() = default;
ProverInitialization::ProverInitialization(ProverParameters& parameters, Memory& body, StaticMappingsTable& allMappingsAna, Dependencies& globalDependencies, CompiledDefinitionRegistry& definitions, ce::AnchorInfo& anchorInfo, std::string& anchorID_, std::vector<Memory*>& permanentBodies, unsigned& logicalCores, StructuralCompiler& structuralCompiler, SupportingRuleCompiler& supportingRuleCompiler, CompilationPersistence& compilationPersistence, CompilationReuse& compilationReuse, std::vector<RequiredPremiseRule>* requiredPremises) : parameters(parameters), body(body), allMappingsAna(allMappingsAna), globalDependencies(globalDependencies), definitions(definitions), anchorInfo(anchorInfo), anchorID_(anchorID_), permanentBodies(permanentBodies), logicalCores(logicalCores), structuralCompiler(structuralCompiler), supportingRuleCompiler(supportingRuleCompiler), compilationPersistence(compilationPersistence), compilationReuse(compilationReuse), requiredPremises(requiredPremises) {}
/// @brief Initialize the configuration, compiler and memory services for one batch.
/// @details Executes the existing configuration loads, phase 2 settings, pool
/// setup, mapping construction, registry load and rule preparation in their
/// order. The caller owns every referenced store.
///
/// With @p precompiled, the definition compile (`compileCoreExpressionMap`,
/// `compileContrapositionFamilies`) is replaced by installing the recorded
/// registry and reuse state; every other step runs unchanged. The record must
/// come from a prover of the same configuration constructed without a
/// compiled-registry input, so the installed state is exactly what this
/// prover's own compile would produce.
/// @param anchorID Requested anchor configuration.
/// @param glBinaryFile Optional compiled-registry input.
/// @param precompiled Optional recorded compile of the same configuration;
///        exclusive with @p glBinaryFile (asserted).
/// @return No value.
/// @invariant Runs at the prover construction boundary, before any proof work.
void ProverInitialization::initialize(const std::string& anchorID, const std::optional<std::filesystem::path>& glBinaryFile, const PrecompiledDefinitions* precompiled) {
    assert(!(precompiled != nullptr && glBinaryFile.has_value())
        && "a precompiled configuration and a compiled-registry input are exclusive");
    // ---------------------------------------------------------
    // LOAD JSON PARAMETERS (Using existing path logic)
    // ---------------------------------------------------------
    namespace fs = std::filesystem;

    // Path logic matches readSimpleFacts / saveProvedTheorems
    fs::path configPath = gl::batchConfigPath(anchorID);
    std::optional<std::string> configuredAnchorName;
    std::vector<RequiredPremiseRule> parsedRequiredPremises;
    if (requiredPremises != nullptr) requiredPremises->clear();

    if (fs::exists(configPath)) {
        try {
            std::ifstream f(configPath);
            nlohmann::json j;
            f >> j;

            if (j.contains("anchor_name") && j["anchor_name"].is_string()) {
                configuredAnchorName = j["anchor_name"].get<std::string>();
            }

            if (j.contains("prover_parameters")) {
                auto& pp = j["prover_parameters"];
                if (pp.contains("sizeAllBinariesAna")) parameters.sizeAllBinariesAna = pp["sizeAllBinariesAna"];
                if (pp.contains("maxIterationNumberProof")) parameters.maxIterationNumberProof = pp["maxIterationNumberProof"];
                if (pp.contains("maxSizeDefSetMapping")) parameters.maxSizeDefSetMapping = pp["maxSizeDefSetMapping"];
                if (pp.contains("maxSizeTargetSetMapping")) parameters.maxSizeTargetSetMapping = pp["maxSizeTargetSetMapping"];
                if (pp.contains("maxNumberSecondaryVariables")) parameters.maxNumberSecondaryVariables = pp["maxNumberSecondaryVariables"];
                if (pp.contains("maxNumberSecondaryVariablesOrint")) parameters.maxNumberSecondaryVariablesOrint = pp["maxNumberSecondaryVariablesOrint"];
                if (pp.contains("minNumOperatorsKey")) parameters.minNumOperatorsKey = pp["minNumOperatorsKey"];
                if (pp.contains("maxIterationNumberVariable")) parameters.maxIterationNumberVariable = pp["maxIterationNumberVariable"];
                if (pp.contains("maxIntegrationDepth")) {
                    assert(pp["maxIntegrationDepth"].is_number_integer());
                    const int64_t depth = pp["maxIntegrationDepth"].get<int64_t>();
                    assert(depth >= 0 && depth < INT_MAX && "invalid maxIntegrationDepth");
                    parameters.maxIntegrationDepth = static_cast<int>(depth);
                }
                if (pp.contains("standardMaxSecondaryNumber")) parameters.standardMaxSecondaryNumber = pp["standardMaxSecondaryNumber"];
                if (pp.contains("maxNumberFilteredStatements")) {
                    assert(pp["maxNumberFilteredStatements"].is_number_integer()
                        && "maxNumberFilteredStatements must be an integer");
                    const int64_t filteredLimit = pp["maxNumberFilteredStatements"].get<int64_t>();
                    assert(filteredLimit > 0
                        && filteredLimit <= ExecutionParameters::MAX_FILTERED_POSITION_CODE
                        && "maxNumberFilteredStatements exceeds the filtered-position representation");
                    parameters.maxNumberFilteredStatements = static_cast<int>(filteredLimit);
                }
                if (pp.contains("trackHistory")) parameters.trackHistory = pp["trackHistory"];
                // The history write primitives assert the process switch
                // (history_mode.hpp): a batch proving without history
                // stores no history byte.
                gl::history_mode::setEnabled(parameters.trackHistory);
                if (pp.contains("weak_induction")) parameters.weak_induction = pp["weak_induction"];
                if (pp.contains("strong_induction")) parameters.strong_induction = pp["strong_induction"];
                if (pp.contains("inductionMaxAdmissionDepth")) parameters.inductionMaxAdmissionDepth = pp["inductionMaxAdmissionDepth"];
                if (pp.contains("inductionMaxSecondaryNumber")) parameters.inductionMaxSecondaryNumber = pp["inductionMaxSecondaryNumber"];
                if (pp.contains("minLenLongKey")) parameters.minLenLongKey = pp["minLenLongKey"];
                if (pp.contains("maxLenHypoKey")) parameters.maxLenHypoKey = pp["maxLenHypoKey"];
                if (pp.contains("debug")) parameters.debug = pp["debug"];
                if (pp.contains("compressor_mode")) parameters.compressor_mode = pp["compressor_mode"];
                if (pp.contains("ban_disintegration")) parameters.ban_disintegration = pp["ban_disintegration"];
                if (pp.contains("max_origin_per_expr")) parameters.max_origin_per_expr = pp["max_origin_per_expr"];
                if (pp.contains("compressor_max_origins_per_expr")) parameters.compressor_max_origins_per_expr = pp["compressor_max_origins_per_expr"];
                if (pp.contains("compressor_hash_bursts")) parameters.compressor_hash_bursts = pp["compressor_hash_bursts"];
                if (pp.contains("redundancy_filter_hash_bursts")) {
                    assert(pp["redundancy_filter_hash_bursts"].is_number_integer()
                        && pp["redundancy_filter_hash_bursts"].get<int>() >= 0
                        && "redundancy_filter_hash_bursts must be a non-negative integer");
                    parameters.redundancy_filter_hash_bursts = pp["redundancy_filter_hash_bursts"].get<int>();
                }
                if (pp.contains("compression_min_threshold")) {
                    assert(pp["compression_min_threshold"].is_number_integer()
                        && "compression_min_threshold must be an integer");
                    parameters.compression_min_threshold = pp["compression_min_threshold"].get<int>();
                    assert(parameters.compression_min_threshold > 0
                        && "compression_min_threshold must be positive");
                }
                if (pp.contains("try_contradiction")) parameters.try_contradiction = pp["try_contradiction"];
                if (pp.contains("try_contradiction_negated_head")) parameters.try_contradiction_negated_head = pp["try_contradiction_negated_head"];
                if (pp.contains("skip_ce_filter")) parameters.skip_ce_filter = pp["skip_ce_filter"];
                if (pp.contains("mirror_refutation")) parameters.mirror_refutation = pp["mirror_refutation"];
                if (pp.contains("never_fired_definition_sets")) {
                    const nlohmann::json& sets = pp["never_fired_definition_sets"];
                    assert(sets.is_array() && "never_fired_definition_sets lists definition sets");
                    for (const nlohmann::json& set : sets) {
                        assert(set.is_string() && "never_fired_definition_sets holds definition-set labels");
                        parameters.addNeverFiredDefinitionSet(set.get<std::string>());
                    }
                }
                if (pp.contains("skip_eq_classes")) parameters.skip_eq_classes = pp["skip_eq_classes"];
                if (pp.contains("incubator_mode")) parameters.incubator_mode = pp["incubator_mode"];
                if (pp.contains("axed_anchor_exception")) parameters.axed_anchor_exception = pp["axed_anchor_exception"];
                assert((!pp.contains("allow_multiplication") || !pp["allow_multiplication"].get<bool>())
                    && "allow_multiplication has been retired and must be false");
                if (pp.contains("max_or_depth")) parameters.max_or_depth = pp["max_or_depth"];
                if (pp.contains("disable_lb_split")) parameters.disable_lb_split = pp["disable_lb_split"];
                if (pp.contains("lb_split")) parameters.lb_split = pp["lb_split"];
                if (pp.contains("min_split_work")) parameters.min_split_work = pp["min_split_work"];
                assert((!pp.contains("enable_quiesce_skip") || pp["enable_quiesce_skip"].get<bool>())
                    && "enable_quiesce_skip fallback has been retired and must be true");
                assert((!pp.contains("enable_extent_deload") || pp["enable_extent_deload"].get<bool>())
                    && "enable_extent_deload fallback has been retired and must be true");
                if (pp.contains("allow_ssd_deload")) parameters.allow_ssd_deload = pp["allow_ssd_deload"];
                // Memory-size knobs (static pool/block/page, persistent
                // pool/block, hot-arena) are intentionally NOT read from the
                // config: they are fixed in parameters.hpp and identical for
                // every batch (D-139).
            }
            // The inference engine follows the batch kind: an incubator batch
            // runs the join engine, its only engine; every other batch the
            // hash engine (D-862). The join's process switch
            // (join_mode.hpp) makes the install doors write the join records.
            // The join reads every rule as written, so an incubator batch
            // copies no rule; its phases 1 and 3 keep canonical forms only,
            // copy no variable and no anchor, and read x = x by reflexivity
            // (D-863).
            {
                parameters.inference_engine = parameters.incubator_mode
                    ? InferenceEngine::join : InferenceEngine::hash;
                const bool joinBatch = parameters.inference_engine == InferenceEngine::join;
                gl::join_mode::setEnabled(joinBatch);
                // The blocks below the anchor of an incubator batch that
                // bans disintegration read the anchor's facts from the
                // shared store (D-868).
                parameters.shared_anchor_facts = joinBatch && parameters.ban_disintegration
                    && !parameters.compressor_mode;
                // A join batch records one derivation of a fact, not every
                // later one (D-872).
                parameters.join_skip_known_heads = joinBatch && !parameters.compressor_mode;
            }
            // The operators the batch declares commutative or cancellative,
            // read like the conjecturer reads them: by the anchor's argument
            // names, resolved to anchor positions through the shared
            // resolution (D-681,
            // D-680). Shapes are asserted, not left
            // to the catch below.
            const auto readDeclaredOperators = [&](const char* key, int16_t* positionsOut,
                                                   int32_t& countOut) {
                if (!j.contains("parameters") || !j["parameters"].contains(key)) return;
                const nlohmann::json& declaredJson = j["parameters"][key];
                assert(declaredJson.is_array() && "a declared operator list must be an array");
                std::vector<std::string> declared;
                for (const nlohmann::json& v : declaredJson) {
                    assert(v.is_string() && "a declared operator list holds operator names");
                    declared.push_back(v.get<std::string>());
                }
                if (declared.empty()) return;
                assert(j.contains("anchor_name") && j["anchor_name"].is_string()
                    && "a batch declaring operators names its anchor");
                const std::string anchorName = j["anchor_name"].get<std::string>();
                assert(j.contains(anchorName) && j[anchorName].contains("short_mpl")
                    && j[anchorName]["short_mpl"].is_string()
                    && "the anchor of a batch declaring operators has a short_mpl");
                const std::vector<int16_t> positions = ce::resolveOperatorAnchorPositions(
                    ce::getArgs(j[anchorName]["short_mpl"].get<std::string>()), declared);
                assert(static_cast<int32_t>(positions.size())
                        <= ProverParameters::kMaxCommutativeAnchorPositions
                    && "more declared operators than anchor arguments");
                countOut = static_cast<int32_t>(positions.size());
                std::cout << "[INIT] " << key << " anchor positions:";
                for (int32_t i = 0; i < countOut; ++i) {
                    positionsOut[i] = positions[static_cast<std::size_t>(i)];
                    std::cout << ' ' << positions[static_cast<std::size_t>(i)];
                }
                std::cout << std::endl;
            };
            readDeclaredOperators("commutative_operators", parameters.commutativeAnchorPositions,
                parameters.commutativeAnchorPositionCount);
            readDeclaredOperators("cancellative_operators", parameters.cancellativeAnchorPositions,
                parameters.cancellativeAnchorPositionCount);
            if (j.contains("required_premises")) {
                const nlohmann::json& rpList = j["required_premises"];
                assert(rpList.is_array() && "required_premises must be an array");
                for (const nlohmann::json& rp : rpList) {
                    assert(rp.is_object() && rp.contains("premise") && rp.contains("requires")
                        && rp.contains("shared_slots")
                        && "required_premises entry requires premise, requires, shared_slots");
                    assert(rp["premise"].is_string() && rp["requires"].is_string()
                        && rp["shared_slots"].is_array() && !rp["shared_slots"].empty()
                        && "required_premises entry requires valid types and non-empty shared_slots");
                    RequiredPremiseRule rule;
                    rule.premise = rp["premise"].get<std::string>();
                    rule.requires = rp["requires"].get<std::string>();
                    assert(!rule.premise.empty() && !rule.requires.empty() && rule.premise != rule.requires
                        && "required_premises: premise and requires must be distinct non-empty MPLs");
                    for (const nlohmann::json& pairJson : rp["shared_slots"]) {
                        assert(pairJson.is_array() && pairJson.size() == 2
                            && pairJson[0].is_number_integer() && pairJson[1].is_number_integer()
                            && "required_premises: shared_slots entry must be integer pair [pSlot, rSlot]");
                        const int ps = pairJson[0].get<int>();
                        const int rs = pairJson[1].get<int>();
                        assert(ps >= 1 && rs >= 1 && "required_premises: slot indices count from 1");
                        rule.sharedSlots.emplace_back(ps, rs);
                    }
                    parsedRequiredPremises.push_back(std::move(rule));
                }
            }
        }
        catch (const std::exception& e) {
            std::cerr << "Warning: Failed to load config from " << configPath << ": " << e.what() << std::endl;
        }
    }

    assert(parameters.maxNumberFilteredStatements > 0
        && parameters.maxNumberFilteredStatements <= ExecutionParameters::MAX_FILTERED_POSITION_CODE);
    // The phase 2 matcher is the join in every batch (D-899,
    // D-897). An incubator batch is a join batch; every
    // other batch matches by the join in the restricted setting below, while
    // its phases 1 and 3 stay a hash batch's.
    if (parameters.inference_engine != InferenceEngine::join) {
        parameters.join_distinct_binding = true;
        parameters.join_reflexivity = false;
        parameters.join_canonical_rows = false;
        parameters.join_request_limits = true;
        parameters.join_block_split = true;
        parameters.join_drop_known_heads = !parameters.compressor_mode;
    }
    const int storeMode = theoremStoreMode();
    logicalCores = std::max(1u, std::thread::hardware_concurrency());
    //logicalCores = 1;
    assert(logicalCores >= 1);
    // The counterexample filter's fact join runs on parked workers created
    // here, once per batch.
    startCeJoinWorkerPool(logicalCores);
    // Phase 2 keeps the configured SSD permission (default true) and pages
    // through the working-set steward.
    std::cout << "[EXECUTION-POLICY] allow_ssd_deload="
              << (parameters.allow_ssd_deload ? "true" : "false")
              << " theorem_store=" << storeMode
              << " inference_engine="
              << (parameters.inference_engine == InferenceEngine::join ? "join" : "hash")
              << std::endl;
    // Batch header in the diagnostics log: every telemetry line that follows
    // belongs to this analyzer's batch until the next header.
    diagnosticsLog() << "=== batch " << anchorID << " ===" << std::endl;
    // Memory census: the fixed per-object sizes behind the pool figures (a
    // Memory shell occupies one LbStore slot; slots never straddle a block).
    {
        const std::size_t slotStride =
            (sizeof(Memory) + alignof(Memory) - 1) / alignof(Memory) * alignof(Memory);
        diagnosticsLog() << "[lb-geometry] memory_object_bytes=" << sizeof(Memory)
                         << " lb_memory_bytes=" << sizeof(LbMemory)
                         << " lb_arena_bytes=" << sizeof(LbArena)
                         << " int_encoded_expr_bytes=" << sizeof(IntEncodedExpr)
                         << " lb_store_slot_stride_bytes=" << slotStride
                         << " lb_store_slots_per_block="
                         << static_cast<std::size_t>(parameters.static_lb_block_bytes) / slotStride
                         << std::endl;
    }

    // The static pools share one RAM budget, the run setting "RAM limit"
    // (GL_RAM_LIMIT_BYTES from main.py); the SSD deload limit
    // (GL_SSD_DELOAD_LIMIT_BYTES) bounds the .deload files. The block and page
    // sizes stay compile-time constants of parameters.hpp (D-139); a bad
    // geometry stops the run here, not at the first allocation (I-19).
    initBudgetedPools(parameters);

    std::cout << "[INIT] generating all mappings (defSet=" << parameters.maxSizeDefSetMapping
              << ", targetSet=" << parameters.maxSizeTargetSetMapping << ")..." << std::endl;
    allMappingsAna.build(
        parameters.maxSizeDefSetMapping,
        parameters.maxSizeTargetSetMapping
    );



    // Cross-batch persistent naming: load the per-batch GL_binary_<Tag>.json
    // the caller hands in (the batch driver passes the file Python
    // pre-populated by copying GL_binary_shared.json before invoking this
    // executable). The loader populates compiledExpressions, restores
    // generated and public logical-predicate reuse entries, and bumps the
    // four shared counters so newly-allocated names start above the highest
    // already in use. variableCounter remains zero. No-op on a clean run
    // when the file does not yet exist. Without a file — every unit test —
    // nothing is read: the registry is compiled from the config alone, so
    // no run output reaches a test.
    if (glBinaryFile) {
        compilationPersistence.loadGlBinary(*glBinaryFile);
    }

    Dependencies dependencyTable;
    globalDependencies = dependencyTable;

    std::cout << "[INIT] compiling core expression map..." << std::endl;
    definitions.configure(ce::modifyCoreExpressionMap(anchorID));
    std::cout << "[INIT] core expression map done, " << this->definitions.configurations().size() << " entries." << std::endl;

    this->anchorID_ = anchorID;

    std::string effectiveAnchorID = anchorID;
    if (configuredAnchorName && configuredAnchorName->substr(0, 6) == "Anchor") {
        effectiveAnchorID = configuredAnchorName->substr(6);
    }
    std::cout << "[INIT] initAnchor (effectiveID=" << effectiveAnchorID << ")..." << std::endl;
    anchorInfo = initAnchor(this->definitions.configurations(), effectiveAnchorID);
    anchorInfo.syncStatic();
    std::cout << "[INIT] initAnchor done." << std::endl;

    {
        const auto& cfgMap = this->definitions.configurations();
        for (const RequiredPremiseRule& rule : parsedRequiredPremises) {
            assert(rule.premise != anchorInfo.name && rule.requires != anchorInfo.name
                && "required_premises: anchor cannot appear in premise or requires");
            const auto pIt = cfgMap.find(rule.premise);
            const auto rIt = cfgMap.find(rule.requires);
            assert(pIt != cfgMap.end() && "required_premises: premise MPL missing from batch definitions");
            assert(rIt != cfgMap.end() && "required_premises: requires MPL missing from batch definitions");
            const int pArity = pIt->second.arity;
            const int rArity = rIt->second.arity;
            for (const auto& [ps, rs] : rule.sharedSlots) {
                assert(ps >= 1 && ps <= pArity && "required_premises: premise slot exceeds MPL arity");
                assert(rs >= 1 && rs <= rArity && "required_premises: requires slot exceeds MPL arity");
            }
        }
        if (requiredPremises != nullptr) {
            *requiredPremises = std::move(parsedRequiredPremises);
        }
    }

    permanentBodies.clear();
    permanentBodies.push_back(&body);

    // Scratch string arenas: one per worker slot (coreId-indexed), PLUS one
    // reserved slot (index logicalCores) for single-threaded contexts that
    // reach the absorb door's prefixArgumentsWithU off the worker pool (CE-fact
    // load, grid build, compressor, drains; gl::WorkerContext::coreId() == -1) — hence
    // logicalCores + 1. Drawn from the pool on the cold grant path, each
    // released back at its task's exit (no retention). No reserve cap — the
    // pool's own exhaustion assert is the backstop.
    initScratchArenas(logicalCores + 1);

    // Request-generation scratch arenas: a second per-slot set, holding the
    // generators' DFS frontier (byte-bump popTo) and per-batch containers (page
    // tier), isolated from the string-scratch arena above. Released per task.
    // Same shape as the string registry — logicalCores worker slots PLUS the
    // reserved single-threaded slot (index logicalCores) that every
    // gl::WorkerContext::coreId() == -1 caller resolves to: the seam drains, the CE-fact
    // load, the compressor, and any steward / io thread that reaches
    // gen-scratch (a canonical reload's reverse-index rebuild). Without it the
    // "reserved" fallback was worker logicalCores-1's own arena and its
    // rule-index staging pool — a shared arena between a worker and whichever
    // non-worker thread hit the fallback while that worker ran.
    initGenScratchArenas(logicalCores + 1);

    // Compaction scratch: one permutation scratch per worker slot on the
    // never-deloaded LB-body pool, for the worker's end-of-phase-1 compaction
    // of its own claimed logic block (compactIfFragmented).
    initCompactionScratchArenas(logicalCores + 1);

    // Batch byte sharing: the process-wide dictionary on the LB-body pool and
    // one nomination table per worker slot (same slot shape as above).
    initBatchByteSharing();

    if (precompiled != nullptr) {
        // The recorded compile of this configuration: the registry and the
        // reuse state are the complete compile output (the compilers hold
        // only references to these two stores).
        definitions = precompiled->registry;
        compilationReuse.restoreState(precompiled->reuse);
    } else {
        structuralCompiler.compileCoreExpressionMap();
        supportingRuleCompiler.compileContrapositionFamilies();
        supportingRuleCompiler.compileDisintegrationPackages();
    }
    definitions.syncStaticImage();
}
/// @brief Enumerate the finite argument mappings used by the request pipeline.
/// @details Preserves packed-key order and mixed-radix enumeration of every function for the configured arity ranges.
/// @param n Exclusive domain-size limit.
/// @param m Exclusive target-size limit.
/// @return Existing mapping table indexed by packed domain and target sizes.
std::map<int64_t, std::vector<std::vector<int>>> ProverInitialization::generateAllMappings(int n, int m) {
        using MappingTable = std::map<int64_t, std::vector<std::vector<int>>>;
        static std::mutex cacheMutex;
        static std::map<std::pair<int, int>, MappingTable> cache;
        {
            std::lock_guard<std::mutex> lock(cacheMutex);
            const auto found = cache.find({n, m});
            if (found != cache.end()) return found->second;
        }

        MappingTable functionMap;
        // Order-preserving only for non-negative halves (Rule-19 contract
        // documentation; i and j are positive loop indices here).
        constexpr auto packMappingKey = [](int i, int j) -> int64_t {
            assert(i >= 0 && j >= 0
                && "packMappingKey: packing requires non-negative halves");
            return packInt32Pair(i, j);
        };

        for (int i = 1; i < n; ++i) {
            for (int j = 1; j < m; ++j) {
                // total number of functions is j^i
                long long total = 1;
                for (int t = 0; t < i; ++t) {
                    total *= static_cast<long long>(j);
                }

                std::vector<std::vector<int>> functions;
                functions.reserve(static_cast<std::size_t>(total));

                // Mixed-radix counting in base j over i positions.
                // Order matches Python itertools.product(range(j), repeat=i):
                // leftmost position changes slowest, rightmost fastest.
                for (long long index = 0; index < total; ++index) {
                    std::vector<int> f(static_cast<std::size_t>(i), 0);
                    long long value = index;
                    for (int pos = i - 1; pos >= 0; --pos) {
                        f[static_cast<std::size_t>(pos)] = static_cast<int>(value % j);
                        value /= j;
                    }
                    functions.push_back(std::move(f));
                }

                functionMap.emplace(packMappingKey(i, j), std::move(functions));
            }
        }

        std::lock_guard<std::mutex> lock(cacheMutex);
        return cache.emplace(std::make_pair(n, m), std::move(functionMap)).first->second;
    }
}
