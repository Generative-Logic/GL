/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

// Counterexample filtering uses the coordinator phase adapters and the
// CounterexampleFilter operation interface.

#include "project_paths.hpp"
#include "filter.hpp"
#include "prover.hpp"
#include "parameters.hpp"
#include "infra/rt_tracker.hpp"
#include "infra/diagnostics_log.hpp"
#include "memory_infra/arena_stack.hpp"
#include "memory_infra/scratch_arena.hpp"
#include "memory_infra/str_ops.hpp"
#include "proof/parked_worker_pool.hpp"
#include "proof/worker_context.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace gl {











    /// @brief Judge the conjectures of one counterexample round by the fact
    ///        join, on the calling thread and the parked workers of the
    ///        fact join's pool.
    ///
    /// @details
    /// Each participant takes eight conjectures at a time, reads each from its
    /// text (`ceReadJoinRule`) and judges it
    /// (`CeFactJoin::judge`), writing one `CeJoinOutcome` per conjecture into
    /// scratch memory, and formats the conjecture's `[CE-CLONE]` line
    /// (`formatCeCloneLineTo`) from its contradiction-table row as the round
    /// will leave it into the round's line buffer. The participants are the
    /// calling thread and up to one worker of `ceJoinWorkerPool()` per
    /// further chunk, at most `logicalCores - 1`; a round of one chunk runs on
    /// the calling thread alone. After the round the calling thread applies
    /// the outcomes in the order of @p indices: a refuted conjecture's row of
    /// the contradiction table is marked and its firings are added; then it
    /// writes the round's lines in that order with one call. A conjecture the
    /// join does not read (a nested expression) is marked held out: it
    /// survives the pass, and the never-fired filter does not judge it.
    ///
    /// The round creates no thread: the pool's workers exist from the batch's
    /// initialization (`startCeJoinWorkerPool`). A worker keeps
    /// the scratch blocks it used: returning blocks granted fresh costs about
    /// a millisecond, which the round would wait for; the next executor task
    /// on the worker's slot releases them (`releaseSlotScratch`).
    ///
    /// No heap container: the outcomes, the line buffer, the line lengths and
    /// the per-conjecture marks are byte-bump allocations on the calling
    /// thread's gen-scratch slot, released before the return; the round's
    /// shared state lives on the stack.
    ///
    /// @param conjectures The pass's conjectures.
    /// @param indices     The round's conjecture indices, each at most once.
    /// @param count       How many indices; 0 returns at once.
    /// @param passFirings Per conjecture of the pass, the conclusions fired;
    ///                    the round sets its own conjectures' entries.
    /// @param passHeldOut Per conjecture of the pass, nonzero when it was
    ///                    held out; the round sets its own conjectures'.
    /// @param passCensus  The pass's census: `joined`, `unread`,
    ///                    `inlineRounds`, `poolRounds` and `joinSeconds`
    ///                    grow.
    /// @return Nothing.
    /// @invariant The fact join is active, the contradiction table holds a
    ///            row per conjecture and @p indices names each conjecture at
    ///            most once (asserted). Called from the pass's own thread,
    ///            never from a worker (asserted for a round with pool
    ///            workers).
    /// @see Prover::filterConjecturesWithCE, CeFactJoin, ceReadJoinRule,
    ///      ParkedWorkerPool, formatCeCloneLineTo.
    void Prover::runCeFactJoinRound(const std::vector<std::string>& conjectures,
                                    const std::size_t* indices, std::size_t count,
                                    int64_t* passFirings, char* passHeldOut, CePassCensus& passCensus) {
        if (count == 0) return;
        assert(ceFactJoin.active && "fact join round outside a counterexample pass");
        assert(contradictionTable.size() == conjectures.size());
        assert(indices != nullptr && passFirings != nullptr && passHeldOut != nullptr);
        const auto started = std::chrono::steady_clock::now();
        // Conjectures a participant takes at a time.
        static constexpr std::size_t kChunk = 8;
        // Bytes of one conjecture's [CE-CLONE] line with its line end.
        static constexpr int kLineCapacity = 512;
        const std::size_t chunks = (count + kChunk - 1) / kChunk;
        ParkedWorkerPool& pool = ceJoinWorkerPool();
        const unsigned helpers = static_cast<unsigned>(std::min<std::size_t>(
            std::min(pool.workerCount(), std::max(1u, logicalCores) - 1), chunks - 1));
        ScratchArenaRegistry& registry = genScratchArenas();
        const unsigned slot = WorkerContext::coreId() >= 0
            ? static_cast<unsigned>(WorkerContext::coreId()) : registry.slotCount() - 1;
        ScratchArena& scratch = registry.forSlot(slot);
        const ArenaOffset mark = scratch.cursor();
        assert(count <= static_cast<std::size_t>(INT32_MAX) / kLineCapacity
            && conjectures.size() <= static_cast<std::size_t>(INT32_MAX));
        const ArenaOffset outcomesAt = scratch.alloc(
            static_cast<int32_t>(count * sizeof(CeJoinOutcome)), static_cast<int32_t>(alignof(CeJoinOutcome)));
        const ArenaOffset linesAt = scratch.alloc(static_cast<int32_t>(count) * kLineCapacity, 1);
        const ArenaOffset lengthsAt = scratch.alloc(
            static_cast<int32_t>(count * sizeof(int32_t)), static_cast<int32_t>(alignof(int32_t)));
        const ArenaOffset namedAt = scratch.alloc(static_cast<int32_t>(conjectures.size()), 1);
        CeJoinOutcome* const outcomes = reinterpret_cast<CeJoinOutcome*>(scratch.resolve(outcomesAt));
        char* const lines = reinterpret_cast<char*>(scratch.resolve(linesAt));
        int32_t* const lineLengths = reinterpret_cast<int32_t*>(scratch.resolve(lengthsAt));
        char* const named = reinterpret_cast<char*>(scratch.resolve(namedAt));
        // A participant formats a census line from the row as the round found
        // it, so each conjecture is in the round at most once.
        std::memset(named, 0, conjectures.size());
        for (std::size_t position = 0; position < count; ++position) {
            assert(indices[position] < conjectures.size());
            assert(named[indices[position]] == 0 && "a fact join round names each conjecture once");
            named[indices[position]] = 1;
        }
        // The round's shared state: every participant takes chunks of it
        // until none is left.
        struct Round {
            const CeFactJoin* join;
            const std::vector<std::string>* conjectures;
            const ColdStringTable* names;
            const ContradictionItem* table;
            const std::string* batch;
            int pass;
            const std::size_t* indices;
            std::size_t count;
            CeJoinOutcome* outcomes;
            char* lines;
            int32_t* lineLengths;
            std::atomic<std::size_t> next;
        };
        Round round;
        round.join = &ceFactJoin;
        round.conjectures = &conjectures;
        round.names = &ceFactJoin.names;
        round.table = contradictionTable.data();
        round.batch = &passCensus.batch;
        round.pass = passCensus.pass;
        round.indices = indices;
        round.count = count;
        round.outcomes = outcomes;
        round.lines = lines;
        round.lineLengths = lineLengths;
        round.next.store(0, std::memory_order_relaxed);
        // Judges chunks of the round until none is left and formats each
        // conjecture's census line; run by the calling thread and by every
        // pool worker that joins the round.
        const ParkedWorkerPool::Job judgeChunks = [](void* opaque) {
            Round& r = *static_cast<Round*>(opaque);
            CeJoinRule rule;
            for (;;) {
                const std::size_t begin = r.next.fetch_add(kChunk, std::memory_order_relaxed);
                if (begin >= r.count) break;
                const std::size_t end = std::min(r.count, begin + kChunk);
                for (std::size_t position = begin; position < end; ++position) {
                    const std::size_t i = r.indices[position];
                    CeJoinOutcome& outcome = r.outcomes[position];
                    outcome = CeJoinOutcome{ 0, 0, 0 };
                    const StrSpan text((*r.conjectures)[i]);
                    if (ceReadJoinRule(text, *r.names, rule)) {
                        outcome.read = 1;
                        const CeJoinVerdict verdict = r.join->judge(rule);
                        outcome.firings = verdict.firings;
                        outcome.refuted = verdict.refuted ? 1 : 0;
                    }
                    const ContradictionItem& row = r.table[i];
                    CeCloneCensus clone;
                    clone.index = i;
                    clone.firings = row.firings + outcome.firings;
                    clone.refuted = row.successful || outcome.refuted != 0;
                    char* const line = r.lines + position * static_cast<std::size_t>(kLineCapacity);
                    const int length = formatCeCloneLineTo(line, kLineCapacity - 1, *r.batch, r.pass, clone);
                    line[length] = '\n';
                    r.lineLengths[position] = length + 1;
                }
            }
        };
        if (helpers == 0) {
            ++passCensus.inlineRounds;
        } else {
            assert(WorkerContext::coreId() < 0
                && "a fact join round with pool workers runs on the pass's own thread");
            ++passCensus.poolRounds;
        }
        pool.run(helpers, judgeChunks, &round);
        passCensus.joinSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        // Apply the outcomes in index order and gather the lines behind each
        // other: a line never moves forward past its own place.
        std::size_t written = 0;
        for (std::size_t position = 0; position < count; ++position) {
            const std::size_t i = indices[position];
            const CeJoinOutcome& outcome = outcomes[position];
            ContradictionItem& row = contradictionTable[i];
            if (outcome.read == 0) ++passCensus.unread;
            else ++passCensus.joined;
            if (outcome.read == 0) passHeldOut[i] = 1;
            row.firings += outcome.firings;
            if (outcome.refuted != 0) row.successful = true;
            passFirings[i] = row.firings;
            const int32_t length = lineLengths[position];
            assert(length > 1 && length <= kLineCapacity);
            std::memmove(lines + written, lines + position * static_cast<std::size_t>(kLineCapacity),
                         static_cast<std::size_t>(length));
            written += static_cast<std::size_t>(length);
        }
        diagnosticsLog().write(lines, static_cast<std::streamsize>(written));
        scratch.popTo(mark);
    }

    // ------------------------------------------------------------------
    // CE-filter top-level orchestrator.
    // ------------------------------------------------------------------

    std::vector<std::string> Prover::filterConjecturesWithCE(
        const std::vector<std::string>& conjectures,
        const std::vector<std::string>& simpleFacts)
    {
        // Observation-only wall-time census of this pass (CePassCensus,
        // CeCloneCensus): one [CE-CLONE] line per judged conjecture and one
        // [CE-PASS] line, in the run diagnostics log. No decision reads them.
        using CeClock = std::chrono::steady_clock;
        const auto ceSeconds = [](CeClock::time_point from) {
            return std::chrono::duration<double>(CeClock::now() - from).count(); };
        const auto passStarted = CeClock::now();
        CePassCensus passCensus;
        passCensus.batch = anchorID_;
        passCensus.pass = ++cePassCount;
        passCensus.conjectures = conjectures.size();

        // One contradictionTable slot per conjecture.
        contradictionTable.clear();
        contradictionTable.reserve(conjectures.size());
        for (int i = 0; i < static_cast<int>(conjectures.size()); ++i)
            contradictionTable.push_back(ContradictionItem(conjectures[i], false));

        // The fact rows, read from the fact table's lines and sorted for the
        // join that judges every conjecture it can read
        // (D-854).
        const auto loadStarted = CeClock::now();
        ceFactJoin.build(simpleFacts);
        passCensus.loadSeconds = ceSeconds(loadStarted);
        passCensus.facts = ceFactJoin.table.rowCount;

        const unsigned workers = std::max(1u, logicalCores);
        const auto ceStart = std::chrono::high_resolution_clock::now();
        // Mirror rounds: a one-to-one mirror partner runs only when its partner
        // survived the first round (planMirrorRounds); verdicts are unchanged.
        MirrorRoundPlan rounds;
        if (parameters.mirror_refutation) {
            rounds = planMirrorRounds(conjectures, mirrorPartnerMap);
        } else {
            rounds.first.reserve(conjectures.size());
            for (std::size_t i = 0; i < conjectures.size(); ++i) rounds.first.push_back(i);
        }
        std::vector<std::string> ceTexts;
        ceTexts.reserve(conjectures.size());
        for (const std::string& conjecture : conjectures)
            ceTexts.push_back(structuralCompiler.tryResolveExistenceHeadForCe(conjecture));
        // Assignments each conjecture's join visited in this pass (the
        // never-fired filter's input, D-714); -1 for a conjecture that did not
        // run (a mirror partner its partner's refutation decided).
        std::vector<int64_t> passFirings(conjectures.size(), -1);
        // The conjectures held out of the judgment: those the join does not
        // read.
        std::vector<char> passHeldOut(conjectures.size(), 0);
        runCeFactJoinRound(ceTexts, rounds.first.data(), rounds.first.size(),
                           passFirings.data(), passHeldOut.data(), passCensus);
        std::vector<std::size_t> secondRound;
        secondRound.reserve(rounds.deferred.size());
        for (const std::pair<std::size_t, std::size_t>& pair : rounds.deferred)
            if (!contradictionTable[pair.second].successful) secondRound.push_back(pair.first);
        passCensus.deferred = rounds.deferred.size();
        passCensus.skipped = rounds.deferred.size() - secondRound.size();
        runCeFactJoinRound(ceTexts, secondRound.data(), secondRound.size(),
                           passFirings.data(), passHeldOut.data(), passCensus);
        for (std::size_t i = 0; i < conjectures.size(); ++i)
            if (passFirings[i] >= 0) ceFiringsByConjecture[conjectures[i]] += passFirings[i];
        for (std::size_t i = 0; i < conjectures.size(); ++i)
            if (passHeldOut[i]) ceHeldOutConjectures.insert(conjectures[i]);
        const auto ceElapsed =
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - ceStart).count();
        std::cout << "CE filter: " << conjectures.size() << " conjectures, "
                  << workers << " workers, overall=" << ceElapsed << "s" << std::endl;
        if (passCensus.unread != 0)
            std::cout << "CE filter: " << passCensus.unread
                      << " conjectures with a nested expression are kept unjudged." << std::endl;
        std::cout.flush();
        passCensus.mainSeconds = ceElapsed;

        // The rows and their names go with the pass.
        const auto releaseStarted = CeClock::now();
        ceFactJoin.reset();
        passCensus.releaseSeconds = ceSeconds(releaseStarted);
        for (const ContradictionItem& row : contradictionTable)
            passCensus.refutedByFilter += row.successful ? 1 : 0;
        const auto mirrorStarted = CeClock::now();

        // Mirror refutation: a CE-refuted operator-only conjecture dooms its
        // pool mirror too (D-229). Runs
        // single-threaded between the pool join and survivor collection so
        // the flip is a pure function of this pass's CE verdicts.
        if (parameters.mirror_refutation) {
            const int flipped = applyMirrorRefutations(
                contradictionTable, conjectures, mirrorPartnerMap);
            passCensus.mirrorFlipped = flipped;
            std::cout << "CE filter: mirror refutation flipped " << flipped
                      << " conjectures." << std::endl;
        }

        passCensus.mirrorSeconds = ceSeconds(mirrorStarted);
        const auto collectStarted = CeClock::now();
        // Keep non-contradictory conjectures
        std::vector<std::string> filtered;
        filtered.reserve(conjectures.size());
        for (int i = 0; i < static_cast<int>(conjectures.size()); ++i)
            if (!contradictionTable[i].successful) filtered.push_back(conjectures[i]);
        passCensus.collectSeconds = ceSeconds(collectStarted);
        passCensus.survivors = filtered.size();
        passCensus.totalSeconds = ceSeconds(passStarted);
        diagnosticsLog() << formatCePassLine(passCensus) << std::endl;

        return filtered;
    }

    /// @brief Load `mirror_pairs.txt` into a symmetric partner map.
    ///
    /// @details
    /// Reads the conjecturer-written pairs artifact (one
    /// `source<TAB>mirror` row per operator-only conjecture whose mirror
    /// entered the pool; both columns byte-identical to `conjectures.txt`
    /// lines) and inserts BOTH directions — `source → mirror` and
    /// `mirror → source` — with per-key duplicate suppression, so the CE
    /// filter's flip pass can follow the relation from whichever member a
    /// counterexample refutes. Rows are read in file order (source-sorted by
    /// the writer), keeping each key's partner vector deterministic.
    /// Trailing `\r` is stripped; empty lines are skipped (an empty file is
    /// a defined result: no pairs, no flips).
    ///
    /// The file's existence is part of the pipeline contract: the
    /// conjecturer writes it unconditionally whenever `conjectures.txt` is
    /// written, so absence means the pipeline was invoked out of order —
    /// asserted, not tolerated.
    ///
    /// @param path Full path to the batch's `mirror_pairs.txt` in the
    ///             counterexample filter's folder (the batch's theorems folder
    ///             below the output root; the shortcut tree in shortcut mode).
    /// @return Symmetric partner map; empty when the file has no rows.
    /// @see [D-229](../../docs/agentic_swdd/40_decisions.md#d-229)
    MirrorPartnerMap loadMirrorPairs(const std::filesystem::path& path) {
        assert(std::filesystem::exists(path)
            && "loadMirrorPairs: mirror_pairs.txt missing - the conjecturer "
               "writes it whenever conjectures.txt is written; run "
               "--conjecture <Tag> first");

        MirrorPartnerMap partners;
        auto addDirected = [&partners](const std::string& from, const std::string& to) {
            auto& vec = partners[from];
            if (std::find(vec.begin(), vec.end(), to) == vec.end()) {
                vec.push_back(to);
            }
        };

        std::ifstream in(path);
        assert(in && "loadMirrorPairs: mirror_pairs.txt exists but cannot be opened");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const std::size_t tabPos = line.find('\t');
            assert(tabPos != std::string::npos
                && "loadMirrorPairs: malformed row - every non-empty line is "
                   "source<TAB>mirror by the writer contract");
            std::string source = line.substr(0, tabPos);
            std::string mirror = line.substr(tabPos + 1);
            assert(!source.empty() && !mirror.empty()
                && "loadMirrorPairs: empty column - violates the writer contract");
            addDirected(source, mirror);
            addDirected(mirror, source);
        }
        return partners;
    }

    /// @brief Flip the mirror partners of CE-refuted conjectures to refuted.
    ///
    /// @details
    /// The mirror-refutation heuristic's flip pass. Snapshots which slots the
    /// CE bursts refuted (`table[i].successful` seeds), then sweeps them in
    /// ascending index order: for every seeded conjecture, each partner from
    /// `partners` that is present in this batch has its slot's `successful`
    /// set `true`. Only CE-confirmed refutations seed — a flipped slot never
    /// seeds further flips (no cascading) — so the outcome is a pure function
    /// of the CE verdicts plus the pairs file, independent of sweep order. A
    /// partner absent from `conjectures` is a defined case (refuted or
    /// flipped in an earlier fact-file pass, or deduplicated at generation),
    /// not a failure.
    ///
    /// Refutation-side only: this marks conjectures as dropped pre-prover; no
    /// mirror ever re-enters as a proof step
    /// ([I-81](../../docs/agentic_swdd/30_invariants.md#i-81) / D-112).
    ///
    /// @param table       The CE contradiction table, one slot per
    ///                    conjecture; flipped in place.
    /// @param conjectures The batch's conjecture strings, index-aligned with
    ///                    `table`.
    /// @param partners    Symmetric partner map from `loadMirrorPairs`.
    /// @return Number of slots flipped by this pass.
    /// @see loadMirrorPairs — builds `partners`.
    int applyMirrorRefutations(std::vector<ContradictionItem>& table,
        const std::vector<std::string>& conjectures,
        const MirrorPartnerMap& partners) {
        assert(table.size() == conjectures.size()
            && "applyMirrorRefutations: table and conjecture list must be "
               "index-aligned");
        if (partners.empty()) return 0;

        std::unordered_map<std::string, int> slotOf;
        slotOf.reserve(conjectures.size());
        for (int i = 0; i < static_cast<int>(conjectures.size()); ++i) {
            slotOf.emplace(conjectures[i], i);
        }

        std::vector<char> seed(table.size(), 0);
        for (std::size_t i = 0; i < table.size(); ++i) {
            seed[i] = table[i].successful ? 1 : 0;
        }

        int flipped = 0;
        for (int i = 0; i < static_cast<int>(table.size()); ++i) {
            if (!seed[i]) continue;
            const auto it = partners.find(conjectures[i]);
            if (it == partners.end()) continue;
            for (const std::string& partner : it->second) {
                const auto slotIt = slotOf.find(partner);
                if (slotIt == slotOf.end()) continue;
                ContradictionItem& row = table[slotIt->second];
                if (!row.successful) {
                    row.successful = true;
                    ++flipped;
                }
            }
        }
        return flipped;
    }

    /// @brief Whether the never-fired filter may judge a counterexample-filter survivor.
    ///
    /// @details
    /// A survivor whose rule fired no conclusion in any pass has no fact
    /// instance of its premises (D-714). That shows
    /// its premises never hold together only when every variable ranges over
    /// values the facts cover; the facts name numbers only, so a variable of
    /// another definition set (a set of numbers, a function) leaves the
    /// survivor unjudged. The batch lists the covered definition sets
    /// (`ProverParameters::judgesNeverFired`). The survivor qualifies when
    /// its premises after the anchor and its conclusion are atoms or negated
    /// atoms, the conclusion is not the anchor, and every variable that is
    /// not an anchor argument has a listed definition set: the set of its
    /// slot in an atom other than an equality, or, for a variable that only
    /// equalities mention, the equality's.
    ///
    /// @param conjecture The survivor,
    ///        `(>[anchor arguments](Anchor[...])(>[...](premise)...(conclusion)))`.
    /// @param parameters The batch's prover parameters (its never-fired definition sets).
    /// @param configurations The batch's compiled expression configurations.
    /// @return True when the never-fired filter may judge the survivor.
    /// @invariant An atom whose expression has no configuration, a slot
    ///            without a definition set, or a variable that two atoms other
    ///            than equalities give two definition sets asserts.
    bool neverFiredJudgeable(const std::string& conjecture, const ProverParameters& parameters,
                             const ce::CoreExpressionMap& configurations) {
        if (parameters.neverFiredDefinitionSetCount == 0) return false;
        std::vector<std::tuple<std::string, std::vector<std::string>, std::set<std::string>>> chain;
        const std::string head = ce::disintegrateImplication(conjecture, chain, configurations);
        assert(!chain.empty() && "never-fired filter: a conjecture without its anchor premise");
        const std::string& anchor = std::get<0>(chain.front());
        const std::string anchorName = ce::extractExpression(anchor);
        const auto isAtom = [](const std::string& e) {
            const std::size_t open = (!e.empty() && e[0] == '!') ? 1 : 0;
            return e.size() > open + 1 && e[open] == '(' && e[open + 1] != '>' && e[open + 1] != '&';
        };
        if (!isAtom(head) || ce::extractExpression(head) == anchorName) return false;
        std::vector<std::string> atoms;
        for (std::size_t k = 1; k < chain.size(); ++k) {
            if (!isAtom(std::get<0>(chain[k]))) return false;
            atoms.push_back(std::get<0>(chain[k]));
        }
        atoms.push_back(head);
        const std::vector<std::string> anchorArgs = ce::getArgs(anchor);
        const std::set<std::string> anchorArguments(anchorArgs.begin(), anchorArgs.end());
        std::map<std::string, std::string> typed;     // slots of operators and relations
        std::map<std::string, std::string> equalities; // slots of equalities
        for (const std::string& atom : atoms) {
            const std::string name = ce::extractExpression(atom);
            const auto config = configurations.find(name);
            assert(config != configurations.end() && "never-fired filter: an atom without configuration");
            const std::vector<std::string> args = ce::getArgs(atom);
            for (std::size_t s = 0; s < args.size(); ++s) {
                if (anchorArguments.count(args[s])) continue;
                const auto slot = config->second.definitionSets.find(std::to_string(s + 1));
                assert(slot != config->second.definitionSets.end()
                    && "never-fired filter: a slot without a definition set");
                if (name == "=") {
                    equalities.emplace(args[s], slot->second.first);
                    continue;
                }
                const auto placed = typed.emplace(args[s], slot->second.first);
                assert((placed.second || placed.first->second == slot->second.first)
                    && "never-fired filter: a variable with two definition sets");
            }
        }
        for (const auto& variable : typed)
            if (!parameters.judgesNeverFired(variable.second)) return false;
        for (const auto& variable : equalities)
            if (typed.count(variable.first) == 0 && !parameters.judgesNeverFired(variable.second)) return false;
        return true;
    }

    /// @brief Drop the survivors whose rule never fired, among those the filter may judge.
    ///
    /// @details
    /// The never-fired filter (D-714) runs after the
    /// last counterexample pass. A survivor is dropped when its rule fired
    /// no conclusion in any pass, the fact join judged it, and
    /// `neverFiredJudgeable` holds; every other survivor is kept. A survivor
    /// the join held out is a conjecture the join does not read: its zero
    /// firings show nothing about its premises, so it is kept. Both lists keep
    /// the survivors' order.
    ///
    /// @param survivors The counterexample filter's survivors, in file order.
    /// @param firings Conclusions fired per conjecture over every pass
    ///        (`Prover::ceFiringsByConjecture`).
    /// @param heldOut The conjectures the fact join held out
    ///        (`Prover::ceHeldOutConjectures`).
    /// @param parameters The batch's prover parameters.
    /// @param configurations The batch's compiled expression configurations.
    /// @param dropped Out: the dropped survivors are appended, in file order.
    /// @return The kept survivors, in file order.
    /// @invariant A survivor without a firing count asserts: every survivor
    ///            ran a clone in every pass; a held-out survivor fired nothing
    ///            (asserted).
    std::vector<std::string> dropNeverFiredSurvivors(const std::vector<std::string>& survivors,
        const std::unordered_map<std::string, int64_t>& firings,
        const std::unordered_set<std::string>& heldOut, const ProverParameters& parameters,
        const ce::CoreExpressionMap& configurations, std::vector<std::string>& dropped) {
        std::vector<std::string> kept;
        kept.reserve(survivors.size());
        for (const std::string& conjecture : survivors) {
            const auto fired = firings.find(conjecture);
            assert(fired != firings.end() && "never-fired filter: a survivor ran no clone");
            const bool held = heldOut.count(conjecture) != 0;
            assert((!held || fired->second == 0)
                && "never-fired filter: a conjecture its clones held no rule for fired");
            if (!held && fired->second == 0 && neverFiredJudgeable(conjecture, parameters, configurations))
                dropped.push_back(conjecture);
            else
                kept.push_back(conjecture);
        }
        return kept;
    }

    /// @brief Judge a list of conjectures by the fact join on every fact
    ///        file, outside the counterexample passes.
    ///
    /// @details
    /// Per fact file: the rows are built once (`CeFactJoin::build`), every
    /// eligible conjecture is read (`ceReadJoinRule`) and, when read, judged
    /// (`CeFactJoin::judge`) across worker threads (sequentially below 128
    /// conjectures), and the rows are released (`CeFactJoin::reset`). A
    /// conjecture's tally counts the files that read it, records a refutation
    /// in any file and sums the firings. When @p skipDecided is true,
    /// conjectures already refuted or not read in an earlier file are skipped
    /// on subsequent passes. Nothing of the counterexample rounds runs: no
    /// contradiction table, no census line, no mirror refutation.
    ///
    /// @param join The batch's fact join, not active.
    /// @param factFiles The lines of every fact file, in pass order.
    /// @param conjectures The conjectures to judge.
    /// @param skipDecided When true, skip conjectures already refuted or
    ///        missed by an earlier fact file on subsequent passes.
    /// @return One tally per conjecture, in the order of @p conjectures.
    /// @invariant The join is not active on entry (asserted by
    ///            `CeFactJoin::build`) and not active on return.
    /// @see dropUnneededPremiseConjectures, CeFactJoin::judge.
    std::vector<CeFactJoinTally> judgeByFactJoin(CeFactJoin& join,
        const std::vector<std::vector<std::string>>& factFiles,
        const std::vector<std::string>& conjectures,
        bool skipDecided) {
        std::vector<CeFactJoinTally> tallies(conjectures.size());
        const unsigned hw = std::thread::hardware_concurrency();
        const std::size_t maxWorkers = std::max<std::size_t>(
            1u, std::min<std::size_t>(hw > 0 ? static_cast<std::size_t>(hw) : 1u, 16u));
        constexpr std::size_t kParallelThreshold = 128;
        constexpr std::size_t kChunkSize = 64;
        for (std::size_t passIdx = 0; passIdx < factFiles.size(); ++passIdx) {
            join.build(factFiles[passIdx]);
            const auto runOne = [&](std::size_t i, CeJoinRule& rule) {
                if (skipDecided && passIdx > 0
                    && (tallies[i].refuted || tallies[i].passesRead < static_cast<int32_t>(passIdx))) {
                    return;
                }
                if (!ceReadJoinRule(StrSpan(conjectures[i]), join.names, rule)) return;
                CeFactJoinTally& tally = tallies[i];
                ++tally.passesRead;
                const CeJoinVerdict verdict = join.judge(rule);
                tally.firings += verdict.firings;
                if (verdict.refuted) tally.refuted = true;
            };
            if (conjectures.size() < kParallelThreshold || maxWorkers <= 1) {
                CeJoinRule rule;
                for (std::size_t i = 0; i < conjectures.size(); ++i) runOne(i, rule);
            } else {
                const std::size_t workerCount = std::min(
                    maxWorkers, (conjectures.size() + kChunkSize - 1) / kChunkSize);
                std::atomic<std::size_t> next{ 0 };
                std::vector<std::thread> workers;
                workers.reserve(workerCount);
                for (std::size_t w = 0; w < workerCount; ++w) {
                    workers.emplace_back([&]() {
                        CeJoinRule rule;
                        while (true) {
                            const std::size_t begin = next.fetch_add(kChunkSize, std::memory_order_relaxed);
                            if (begin >= conjectures.size()) break;
                            const std::size_t end = std::min(conjectures.size(), begin + kChunkSize);
                            for (std::size_t i = begin; i < end; ++i) runOne(i, rule);
                        }
                    });
                }
                for (std::thread& worker : workers) worker.join();
            }
            join.reset();
        }
        return tallies;
    }

    /// @brief Split a counterexample pass into the mirror rounds.
    ///
    /// @details
    /// A conjecture's verdict after the mirror pass is its own refutation or
    /// the refutation of a partner (`applyMirrorRefutations`). For a pair
    /// whose two members are each other's only partner present in the pass,
    /// a refuted lower member therefore decides the higher one, and the
    /// higher one cannot flip anything its partner did not already decide,
    /// so running it is waste: the higher index is deferred and runs only if
    /// the lower survived. Conjectures with several partners present, a
    /// partner absent from the pass, or themselves as partner stay in the
    /// first round, which keeps the final verdicts identical to running
    /// every conjecture. The first occurrence of a repeated conjecture
    /// string is its slot, as in `applyMirrorRefutations`.
    ///
    /// @param conjectures The pass's conjecture strings, index-aligned with
    ///                    the contradiction table.
    /// @param partners    Symmetric partner map from `loadMirrorPairs`.
    /// @return The first-round indices and the deferred pairs.
    /// @see applyMirrorRefutations, Prover::filterConjecturesWithCE.
    MirrorRoundPlan planMirrorRounds(const std::vector<std::string>& conjectures,
        const MirrorPartnerMap& partners) {
        constexpr std::size_t kNone = static_cast<std::size_t>(-1);
        std::unordered_map<std::string, std::size_t> slotOf;
        slotOf.reserve(conjectures.size());
        for (std::size_t i = 0; i < conjectures.size(); ++i)
            slotOf.emplace(conjectures[i], i);
        // The one partner present in the pass, or kNone for none or several.
        std::vector<std::size_t> onlyPartner(conjectures.size(), kNone);
        for (std::size_t i = 0; i < conjectures.size(); ++i) {
            const auto it = partners.find(conjectures[i]);
            if (it == partners.end()) continue;
            std::size_t present = kNone;
            int presentCount = 0;
            for (const std::string& partner : it->second) {
                const auto slot = slotOf.find(partner);
                if (slot == slotOf.end()) continue;
                present = slot->second;
                ++presentCount;
            }
            if (presentCount == 1) onlyPartner[i] = present;
        }
        MirrorRoundPlan plan;
        plan.first.reserve(conjectures.size());
        for (std::size_t i = 0; i < conjectures.size(); ++i) {
            const std::size_t partner = onlyPartner[i];
            if (partner != kNone && partner < i && onlyPartner[partner] == i)
                plan.deferred.emplace_back(i, partner);
            else
                plan.first.push_back(i);
        }
        return plan;
    }

    /// @brief Write the `[CE-CLONE]` diagnostics line of one conjecture into
    ///        a caller buffer.
    ///
    /// @details
    /// `key=value` fields in a fixed order: batch, pass, conjecture index,
    /// verdict and firing count. No trailing newline, no heap string.
    ///
    /// @param line     The buffer.
    /// @param capacity Its size in bytes; a line that does not fit asserts.
    /// @param batch    The batch (anchor) name.
    /// @param pass     The pass number within the process, from 1.
    /// @param clone    The conjecture's census.
    /// @return The line's length, without a terminator.
    /// @see CeCloneCensus, Prover::runCeFactJoinRound.
    int formatCeCloneLineTo(char* line, int capacity, const std::string& batch, int pass,
        const CeCloneCensus& clone) {
        assert(line != nullptr && capacity > 0);
        const int n = std::snprintf(line, static_cast<std::size_t>(capacity),
            "[CE-CLONE] batch=%s pass=%d index=%zu refuted=%d firings=%lld",
            batch.c_str(), pass, clone.index, clone.refuted ? 1 : 0,
            static_cast<long long>(clone.firings));
        assert(n > 0 && n < capacity && "formatCeCloneLineTo: line exceeds its buffer");
        return n;
    }

    /// @brief Format the `[CE-CLONE]` diagnostics line of one conjecture.
    ///
    /// @details The line of `formatCeCloneLineTo` as a string.
    ///
    /// @param batch The batch (anchor) name.
    /// @param pass  The pass number within the process, from 1.
    /// @param clone The conjecture's census.
    /// @return The complete line without a line terminator.
    /// @see CeCloneCensus, Prover::filterConjecturesWithCE.
    std::string formatCeCloneLine(const std::string& batch, int pass,
        const CeCloneCensus& clone) {
        char line[512];
        const int n = formatCeCloneLineTo(line, static_cast<int>(sizeof(line)), batch, pass, clone);
        return std::string(line, static_cast<std::size_t>(n));
    }

    /// @brief Format the `[CE-PASS]` diagnostics line of one filter pass.
    ///
    /// @details
    /// `key=value` fields in a fixed order: batch, pass, the workload and
    /// outcome counts (mirror rounds included), the stage walls, then the fact
    /// join's counts, wall and rounds. Seconds with six decimals; no trailing
    /// newline.
    ///
    /// @param pass The pass census.
    /// @return The complete line without a line terminator.
    /// @see CePassCensus, Prover::filterConjecturesWithCE.
    std::string formatCePassLine(const CePassCensus& pass) {
        char line[768];
        const int n = std::snprintf(line, sizeof(line),
            "[CE-PASS] batch=%s pass=%d conjectures=%zu facts=%d"
            " refuted_by_filter=%d mirror_flipped=%d deferred=%zu skipped=%zu survivors=%zu"
            " load_seconds=%.6f main_seconds=%.6f release_seconds=%.6f"
            " mirror_seconds=%.6f collect_seconds=%.6f total_seconds=%.6f"
            " joined=%zu join_seconds=%.6f unread=%zu inline_rounds=%zu"
            " pool_rounds=%zu",
            pass.batch.c_str(), pass.pass, pass.conjectures, pass.facts, pass.refutedByFilter,
            pass.mirrorFlipped, pass.deferred, pass.skipped, pass.survivors, pass.loadSeconds,
            pass.mainSeconds, pass.releaseSeconds, pass.mirrorSeconds, pass.collectSeconds,
            pass.totalSeconds, pass.joined, pass.joinSeconds, pass.unread,
            pass.inlineRounds, pass.poolRounds);
        assert(n > 0 && n < static_cast<int>(sizeof(line))
            && "formatCePassLine: line exceeds its buffer");
        return std::string(line, static_cast<std::size_t>(n));
    }

} // namespace gl
