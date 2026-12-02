/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "join_firing.hpp"
#include "burst_stop_line.hpp"
#include "hash_request_generator.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../logical_block/canonicalizer.hpp"
#include "../infra/rt_tracker.hpp"
#include "../logical_block/shared_fact_store.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <type_traits>

namespace gl {

namespace {

    /// @brief The seed rows of one seeded batch and the row flags that make
    ///        a row a seed.
    ///
    /// @details
    /// The same mask selects the seed rows (`JoinFiring::seedRows`) and keeps
    /// the premises before the seed premise off them (`BlockJoin::accept`),
    /// so a binding is found once per batch, at its first premise on a seed
    /// row. `visitPool` is the logical rule pool the batch stands for (the
    /// rules mailed this burst, all rules or the local rules): its novelty
    /// condition, and the bit a joined rule records in its visits, whatever
    /// physical pool the batch reads (a theorem-store side reads its own).
    struct JoinSeeds {
        const JoinRow* rows = nullptr;
        int32_t count = 0;
        uint8_t mask = 0;
        int32_t visitPool = 0;
    };

    /// @brief One block's join in one burst: what the binder's visitor and a
    ///        complete binding read.
    ///
    /// @details
    /// The visitor of `joinDescend`: `accept` keeps the premises before the
    /// seed premise off the seed set, `complete` fires a binding in the first
    /// pool of the burst whose novelty condition it meets and watches for a
    /// deactivating head.
    struct BlockJoin {
        const Memory& body;
        HashRuleEvaluator& evaluator;
        unsigned coreId;
        SealedPageSet& sealedPages;
        std::atomic<int64_t>& doomLine;
        ScratchArena& genArena;
        const JoinBlockRows& rows;
        JoinRowTable table;
        SealedRecordCursor<FiringRecord> cursor;
        int32_t currentPool = 0;     ///< the logical pool being joined
        int32_t completedPools = 0;  ///< the pools the current rule already joined this burst
        const JoinRuleView* rule = nullptr;
        int32_t seedPremise = -1;
        uint8_t seedMask = 0;
        int64_t rulesRead = 0;       ///< the rules read in the current batch (runtime tracker)
        bool stopped = false;
        // The numbered work of the block (JoinFiring::fireBlock): the steps
        // walked so far, the chunk this part holds, the chunk of the step
        // being fired, the block's shared claim counter, this part's place
        // among the block's parts and the rows its join tried.
        int64_t step = 0;
        int64_t heldChunk = -1;
        int64_t firedChunk = 0;
        std::atomic<int64_t>* chunkClaims = nullptr;
        int32_t ordinal = 0;
        int64_t work = 0;
        // A block fired as one part holds every chunk: its steps are
        // numbered, and it claims nothing and reads no stop line of others.
        bool wholeBlock = true;
        FiringPremises premises;
        JoinCitationCache citations;  ///< the burst's shared citations (D-874)
        // The restricted setting (ProverParameters::join_request_limits,
        // join_distinct_binding): a complete binding passes the hash
        // engine's request gates; every rule binds distinct values.
        const HashRequestGenerator* requestGates = nullptr;
        bool requestLimits = false;
        bool distinctBinding = false;

        /// @brief Whether a row may stand for a premise.
        ///
        /// @details
        /// A premise holding by reflexivity (`kJoinReflexiveRow`) is no row
        /// of any set, so it may stand everywhere.
        ///
        /// @param premise The premise's index in the rule.
        /// @param row     The row's index in the block rows, or
        ///                `kJoinReflexiveRow`.
        /// @param done    The premises matched before this one. In the
        ///                unseeded batch a first row (`done` 0) is one step
        ///                of the block's numbered work (`takeStep`).
        /// @return False for a premise before the seed premise and a row of
        ///         the seed set, and for a first row of the unseeded batch
        ///         whose step this part does not fire.
        bool accept(int32_t premise, int32_t row, int32_t done) {
            if (done == 0) {
                assert(seedPremise < 0 && "BlockJoin::accept: only the unseeded batch descends from no premise");
                return takeStep();
            }
            ++work;
            return row == kJoinReflexiveRow || premise > seedPremise || (rows.flags[row] & seedMask) == 0;
        }

        /// @brief Pass over the steps before the chunk this part holds.
        ///
        /// @details
        /// The steps between the walk and the first step of the held chunk
        /// belong to chunks other parts hold. A run of seed rows is passed
        /// by counting, without a look at its rows, so a part's walk costs
        /// one range lookup per rule and premise, not one visit per row.
        ///
        /// @param available The steps the caller can pass now (the seed rows
        ///                  left in its range; `>= 1`).
        /// @return The steps passed and counted, at most @p available; 0
        ///         when the next step is in the held chunk or a claim is
        ///         due (`takeStep` decides it).
        int64_t passSteps(int64_t available) {
            assert(available >= 1 && "BlockJoin::passSteps: the caller holds a step to pass");
            if (wholeBlock || stopped || heldChunk < 0) return 0;
            const int64_t before = heldChunk * JoinFiring::kJoinChunkSteps - step;
            if (before <= 0) return 0;
            const int64_t passed = before < available ? before : available;
            step += passed;
            return passed;
        }

        /// @brief Whether the block's stop line lies before a chunk.
        ///
        /// @param chunk A chunk of the block's numbered work.
        /// @return True when a deactivating head fired in an earlier chunk:
        ///         the finalize leaves this chunk's records out.
        bool stopLineBefore(int64_t chunk) const {
            const int64_t line = doomLine.load(std::memory_order_relaxed);
            return line != kNoDoomLine && doomLinePosition(line) < chunk;
        }

        /// @brief Count one step of the block's numbered work and say
        ///        whether this part fires it.
        ///
        /// @details
        /// Every part of a block walks the same steps in the same order.
        /// A part holds one chunk at a time; when its walk leaves that
        /// chunk it claims the block's next free one, which is never behind
        /// its walk because claims are handed out in ascending order. It
        /// fires the steps of the chunk it holds and passes over the others,
        /// which other parts hold. A chunk after the stop line's ends the
        /// part: its claims only ascend.
        ///
        /// @return True when the step is fired by this part.
        /// @see passSteps — the walk's fast way over other parts' chunks.
        bool takeStep() {
            if (stopped) return false;
            const int64_t chunk = step++ / JoinFiring::kJoinChunkSteps;
            if (wholeBlock) {
                assert(chunk <= INT32_MAX && "BlockJoin::takeStep: the chunk number overflows the record field");
                firedChunk = chunk;
                ++work;
                return true;
            }
            if (chunk > heldChunk) {
                heldChunk = chunkClaims->fetch_add(1, std::memory_order_relaxed);
                assert(heldChunk >= chunk && "BlockJoin::takeStep: a claimed chunk lies behind the walk");
            }
            if (chunk != heldChunk) return false;
            if (stopLineBefore(chunk)) {
                stopped = true;
                return false;
            }
            assert(chunk <= INT32_MAX && "BlockJoin::takeStep: the chunk number overflows the record field");
            firedChunk = chunk;
            ++work;
            return true;
        }

        /// @brief Fire one complete binding.
        ///
        /// @param binding The variables' values.
        /// @param rowOf   Per premise, its row's index in the block rows.
        /// @return False when a fired head deactivated the block.
        bool complete(const NameId* binding, const int32_t* rowOf);

        /// @brief Whether the current rule's head under a binding is a row
        ///        of the block at `main`.
        ///
        /// @param binding The variables' values (complete).
        /// @return True when some row has the head's content and its
        ///         statement's scope is `main`.
        bool headIsMainRow(const NameId* binding) const {
            const JoinRow probe = joinAtomRow(rule->head, binding);
            const std::pair<int32_t, int32_t> range = table.rowsLike(probe, probe.arity);
            for (int32_t r = range.first; r < range.second; ++r)
                if (body.intEncodedStatements[rows.rows[r].source].validityId == NameMap::MAIN_ID) return true;
            return false;
        }
    };

    bool BlockJoin::complete(const NameId* binding, const int32_t* rowOf) {
        const int32_t count = rule->premiseCount;
        uint8_t used = 0;
        for (int32_t q = 0; q < count; ++q)
            if (rowOf[q] != kJoinReflexiveRow) used = static_cast<uint8_t>(used | rows.flags[rowOf[q]]);
        // The pools whose novelty condition this binding meets: the rules
        // mailed this burst need a local row, all rules a new local row or a
        // mail row with a local row, the local rules a mail row, the new
        // local rules any rows. The binding fires in the first pool of the
        // burst that meets it and is skipped in every later one, so one rule
        // in several pools fires each binding once
        // (D-873).
        int32_t eligible = JoinRuleStore::kPoolNewLocal;
        if ((used & JoinFiring::kRowLocal) != 0) eligible |= JoinRuleStore::kPoolMailed;
        if ((used & JoinFiring::kRowNewLocal) != 0
            || ((used & JoinFiring::kRowMail) != 0 && (used & JoinFiring::kRowLocal) != 0))
            eligible |= JoinRuleStore::kPoolAll;
        if ((used & JoinFiring::kRowMail) != 0) eligible |= JoinRuleStore::kPoolLocal;
        if ((eligible & currentPool) == 0) return true;
        if ((eligible & completedPools) != 0) return true;
        // A deactivating head of an earlier chunk ended the block's join
        // (another part's: a block fired as one part stops itself).
        if (!wholeBlock && stopLineBefore(firedChunk)) {
            stopped = true;
            return false;
        }
        // A head that is a row of the block at `main` is known: the binding
        // is not fired (D-872). The evaluator decides
        // the same for a head the block knows without reading it as a row.
        if (premises.skipKnownHead && rule->headIsRow && headIsMainRow(binding)) return true;

        const IntEncodedExpr* premiseRows[FiringPremises::kMaxPremises];
        IntEncodedExpr reflexive[FiringPremises::kMaxPremises];
        for (int32_t q = 0; q < count; ++q) {
            if (rowOf[q] != kJoinReflexiveRow) {
                premiseRows[q] = &body.intEncodedStatements[rows.rows[rowOf[q]].source];
                continue;
            }
            const JoinAtom& atom = rule->premises[q];
            const NameId value = atom.variable[0] >= 0 ? binding[atom.variable[0]] : atom.fixedId[0];
            JoinFiring::reflexivePremise(atom.nameId, value, reflexive[q]);
            premiseRows[q] = &reflexive[q];
        }
        // The hash engine's request gates: one hypothesis scope within its
        // key length, the cap on distinct secondary variables. No key length
        // limit: the binding is one rule's own premises, and a theorem of
        // the store may have more premises than every rule of the block.
        if (requestLimits
            && !requestGates->requestGatesPass(premiseRows, static_cast<NameId>(count), body,
                                               NameMap::MAIN_ID)) return true;
        RT_SCOPE_HERE("JOIN_FIRE_BINDING");
        const ArenaOffset mark = genArena.cursor();
        citations.rowOf = rowOf;
        if (evaluator.prepareFiringPremises(body, premiseRows, count, genArena, premises)) {
            ScratchArena& scratchArena = scratchArenas().forSlot(coreId);
            ScratchScope decimals(scratchArena);
            StrReplacement pairs[ExecutionParameters::MAX_KEY_SLOTS];
            for (int32_t v = 0; v < rule->variableCount; ++v) {
                assert(binding[v] != 0 && "JoinFiring: a complete binding leaves a variable unbound");
                char digits[12];
                const int length = std::snprintf(digits, sizeof(digits), "%d", v + 1);
                assert(length > 0);
                pairs[v].key = StrSpan(ScratchString::copyFrom(scratchArena, digits, length));
                pairs[v].value = body.nameMap.decodeView(binding[v]);
            }
            const LmvBlobView lmv(rule->data, rule->dataLength);
            premises.joinChunk = static_cast<int32_t>(firedChunk);
            evaluator.fireRuleRecord(body, premises, lmv, *rule->ruleIn, rule->fromStore, pairs,
                                     static_cast<NameId>(rule->variableCount), coreId, sealedPages);
        }
        genArena.popTo(mark);

        // A head that deactivates the block ends its join at once (markers
        // and demands never deactivate).
        while (const FiringRecord* fr = cursor.next()) {
            if (fr->isMarker || fr->isOrdis2Demand) continue;
            if (evaluator.burstDeactivates(body, *fr)) {
                lowerDoomLine(doomLine, packDoomLine(firedChunk, ordinal));
                stopped = true;
                return false;
            }
        }
        return true;
    }

    /// @brief Join one rule over the block rows: unseeded, or once per
    ///        premise with that premise on the seed rows.
    ///
    /// @param join The block's join.
    /// @param rule The rule.
    /// @param seed The batch's seed rows and mask (nullptr: an unseeded join).
    void joinRule(BlockJoin& join, const JoinRuleView& rule, const JoinSeeds* seed) {
        join.rule = &rule;
        join.citations.rule = SealedExpressionWithValidity{};
        join.citations.remainingSealed = false;
        NameId binding[ExecutionParameters::MAX_KEY_SLOTS];
        std::memset(binding, 0, sizeof(binding));
        bool matched[FiringPremises::kMaxPremises] = {};
        int32_t rowOf[FiringPremises::kMaxPremises];
        // The distinct-values rule of this rule: the fixed names of its
        // premises and its variable count.
        NameId fixedNames[ExecutionParameters::MAX_KEY_SLOTS];
        JoinDistinct distinctRule;
        const JoinDistinct* distinct = nullptr;
        if (join.distinctBinding) {
            int32_t fixedCount = 0;
            for (int32_t p = 0; p < rule.premiseCount; ++p) {
                const JoinAtom& atom = rule.premises[p];
                for (int32_t a = 0; a < atom.arity; ++a) {
                    if (atom.variable[a] >= 0 || atom.fixedId[a] == 0) continue;
                    assert(fixedCount < ExecutionParameters::MAX_KEY_SLOTS
                        && "joinRule: a rule's premises fix more names than a key has slots");
                    fixedNames[fixedCount++] = atom.fixedId[a];
                }
            }
            distinctRule = JoinDistinct{ fixedNames, fixedCount, rule.variableCount };
            distinct = &distinctRule;
        }
        if (seed == nullptr) {
            join.seedPremise = -1;
            join.seedMask = 0;
            joinDescend(join.table, rule.premises, rule.premiseCount, 0, matched, binding, rowOf, join,
                        distinct);
            return;
        }
        // The premises before the seed premise take rows outside the seed
        // set (`BlockJoin::accept`), so each binding is found once, at its
        // first premise on a seed row.
        join.seedMask = seed->mask;
        assert(join.seedMask != 0 && "joinRule: a seeded batch names its seed rows' flags");
        JoinRowTable seedTable;
        seedTable.rows = seed->rows;
        seedTable.rowCount = seed->count;
        for (int32_t p = 0; p < rule.premiseCount && !join.stopped; ++p) {
            join.seedPremise = p;
            const std::pair<int32_t, int32_t> range = seedTable.candidates(rule.premises[p], binding);
            for (int32_t r = range.first; r < range.second && !join.stopped; ++r) {
                // One seed row of one premise is one step of the block's
                // numbered work; this part fires the steps of its chunks and
                // passes over the run of steps before the chunk it holds.
                const int64_t passed = join.passSteps(range.second - r);
                if (passed > 0) {
                    r += static_cast<int32_t>(passed) - 1;
                    continue;
                }
                if (!join.takeStep()) continue;
                int32_t bound[ExecutionParameters::MAX_ARITY];
                int32_t boundCount = 0;
                if (!joinBindAtom(rule.premises[p], seed->rows[r], binding, bound, boundCount, distinct))
                    continue;
                matched[p] = true;
                rowOf[p] = seed->rows[r].source;
                joinDescend(join.table, rule.premises, rule.premiseCount, 1, matched, binding, rowOf, join,
                            distinct);
                matched[p] = false;
                for (int32_t b = 0; b < boundCount; ++b) binding[bound[b]] = 0;
            }
        }
    }

    /// @brief Join every rule of one pool of a store.
    ///
    /// @param join       The block's join.
    /// @param store      The rule store (the block's or the theorem store's).
    /// @param pool       The pool bit.
    /// @param storeNames The theorem store's name map, nullptr for the
    ///                   block's own store.
    /// @param ruleIn     The interner of the records' data ids.
    /// @param side       The theorem store side (its own-theorem exclusion),
    ///                   nullptr for the block's own store.
    /// @param seed       The batch's seed rows and mask (nullptr: unseeded
    ///                   joins, the new local rules).
    /// @param visited    Per record of @p store, the logical pools it was
    ///                   already joined in during this burst of this block;
    ///                   the batch adds its own (nullptr only for a store
    ///                   without records).
    /// @param marks      The predicates of the batch's seed rows in the
    ///                   store's name space (`joinMarkSeedPredicates`): a
    ///                   rule none of whose premises carries one has no
    ///                   binding in the batch and is not read. nullptr for an
    ///                   unseeded batch.
    /// @param markCount  The length of @p marks.
    void joinPool(BlockJoin& join, const JoinRuleStore& store, int32_t pool,
                  const NameMap* storeNames, const ValueInterner& ruleIn, const StoreSide* side,
                  const JoinSeeds* seed, uint8_t* visited, const uint8_t* marks, int32_t markCount) {
        assert((seed == nullptr) == (marks == nullptr)
            && "joinPool: a seeded batch brings its seed predicates, an unseeded one none");
        join.currentPool = seed == nullptr ? JoinRuleStore::kPoolNewLocal : seed->visitPool;
        JoinRuleView rule;
        const NameId equalityName = join.body.nameMap.lookup(StrSpan("=", 1));
        // The join reads used rows only, so every premise it binds has a used
        // core (an equality and an anchor always count as used).
        const auto assertPremiseCoresUsed = [&](const JoinRuleView& view) {
            for (int32_t p = 0; p < view.premiseCount; ++p) {
                const JoinAtom& atom = view.premises[p];
                if (atom.nameId == equalityName
                    || startsWithSpan(join.body.nameMap.decodeView(atom.nameId), "Anchor", 6)) continue;
                assert(usedAsPremiseCore(join.body, atom.nameId, atom.negation)
                    && "JoinFiring: a rule premise reads a core that is not used as a premise");
            }
        };
        for (int32_t i = 0; i < store.rules.size() && !join.stopped; ++i) {
            const JoinRuleRecord record = store.rules[i];
            // An owner-only record (`JoinRuleStore::appendOwnerOnly`) is in
            // no pool: every record the join binds has premises.
            if (!store.inPool(record, pool)) continue;
            assert(record.premiseCount > 0
                && "JoinFiring::joinPool: a record in a pool has premises");
            if (marks != nullptr && !store.anyPremiseSeeded(record, marks, markCount)) continue;
            ++join.rulesRead;
            const ArenaOffset mark = join.genArena.cursor();
            if (JoinFiring::readRule(store, record, join.body, storeNames, ruleIn, join.genArena, rule)
                && (side == nullptr || side->allowsCopy(StoreRuleId{
                        LmvBlobView(rule.data, rule.dataLength).originalImplicationId() }))) {
                assertPremiseCoresUsed(rule);
                // The head of a plain head rule as an atom, for a join that
                // does not fire a binding whose head is a row of the block.
                if (join.premises.skipKnownHead) {
                    const LmvBlobView lmv(rule.data, rule.dataLength);
                    rule.headIsRow = !lmv.ordis2Demand() && !lmv.isMarker()
                        && JoinFiring::readHeadAtom(ruleIn.decodeView(lmv.valueId()), join.body.nameMap,
                                                    rule.variableCount, rule.head);
                }
                join.completedPools = visited[i];
                joinRule(join, rule, seed);
                visited[i] = static_cast<uint8_t>(visited[i] | join.currentPool);
            }
            join.genArena.popTo(mark);
        }
    }

} // namespace

/// @brief Bind the join to the prover's parameters and evaluator.
///
/// @details
/// The join keeps no state of its own between blocks; every block's rows
/// and bindings live in `fireBlock`.
///
/// @param parameters    The prover parameters (iteration cap).
/// @param evaluator     The evaluator whose firing gates and record half the
///                      join calls.
/// @param canonicalizer The door's representative rule, read by the
///                      canonical-row assert of `buildRows`.
/// @param requestGates  The hash engine's request generator, whose request
///                      gates a binding passes under `join_request_limits`.
JoinFiring::JoinFiring(const ProverParameters& parameters, HashRuleEvaluator& evaluator,
                       const Canonicalizer& canonicalizer, const HashRequestGenerator& requestGates)
    : parameters(parameters), evaluator(evaluator), canonicalizer(canonicalizer),
      requestGates(requestGates) {}

/// @brief Collect, sort and flag the rows of one block.
///
/// @details
/// A statement of `intEncodedStatements` becomes a row when it is registered
/// in `intKnownStatements`, its `maxIteration` is within the iteration cap
/// and no frozen OR branch holds its scope or an ancestor scope (I-206). The
/// join reads used rows only (`usedAsPremise`: a premise core of the block's
/// rules, an equality, a negated equality or an anchor). With
/// `join_canonical_rows` they are canonical: outside compressor mode every
/// used row other than an equality, a negated equality or an anchor is its
/// canonical form at its scope, asserted with the door's rule
/// (`Canonicalizer::representativeAt`, D-863); without it the join reads
/// every stored row. With `join_reflexivity` a row `(=[x,x])` is left out:
/// the join reads that premise by reflexivity (D-864). With
/// `join_request_limits` the rows end at `maxNumberFilteredStatements`
/// statements, in statement order, as the hash engine's request window. The
/// row's arguments are the statement's `argFullId`, the names the hash
/// engine's request key compared with a rule's fixed names; its source is
/// the statement's index. The rows are sorted by `JoinRowTable::rowLess`.
/// The flags mark the statements of the block's local, new local and mail
/// lists, matched by statement key through a set on the gen-scratch arena.
///
/// @param body     The block.
/// @param genArena The worker's gen-scratch arena (rows and flags).
/// @param out      Receives the rows.
void JoinFiring::buildRows(const Memory& body, ScratchArena& genArena, JoinBlockRows& out) const {
    out = JoinBlockRows{};
    const int32_t n = body.intEncodedStatements.size();
    if (n == 0) return;
    JoinRow* rows = reinterpret_cast<JoinRow*>(genArena.resolve(genArena.alloc(
        n * static_cast<int32_t>(sizeof(JoinRow)), static_cast<int32_t>(alignof(JoinRow)))));
    int32_t count = 0;
    {
        RT_SCOPE_HERE("JOIN_ROWS_COLLECT");
        const bool anyFrozen = !body.frozenOrBranches.empty();
        const NameId equalityName = body.nameMap.lookup(StrSpan("=", 1));
        // The hash engine's request window: at most this many statements enter a
        // block's requests, in statement order (0: no limit).
        const int32_t rowLimit = parameters.join_request_limits ? parameters.maxNumberFilteredStatements : 0;
        assert(rowLimit >= 0 && "JoinFiring::buildRows: the request window is a count");
        for (int32_t i = 0; i < n && (rowLimit == 0 || count < rowLimit); ++i) {
            const IntEncodedExpr& s = body.intEncodedStatements[i];
            if (s.maxIteration > parameters.maxIterationNumberVariable) continue;
            if (anyFrozen) {
                bool frozen = false;
                for (NameId scope = s.validityId; scope != 0 && !frozen; scope = body.nameMap.parentOf(scope))
                    frozen = body.frozenOrBranches.lookup(scope) != 0;
                if (frozen) continue;
            }
            if (body.intKnownStatements.find(StatementKey{ s.originalId, s.validityId }) == nullptr) continue;
            if (!usedAsPremise(body, s, equalityName)) continue;
            assert(s.arity >= 0 && s.arity <= ExecutionParameters::MAX_ARITY);
            // `(=[x,x])` is read by reflexivity, never from a row: the witness of
            // a `!(=[x,x])` or of a goal `x = x` (D-866)
            // would give the same binding a second time.
            if (parameters.join_reflexivity && equalityName != 0 && s.nameId == equalityName
                && s.negation == 0 && s.arity == 2 && s.argFullId[0] == s.argFullId[1]) continue;
            if (parameters.join_canonical_rows && !parameters.compressor_mode && s.isAnchor == 0
                && (equalityName == 0 || s.nameId != equalityName)) {
                for (int32_t k = 0; k < s.arity; ++k) {
                    const NameId representative =
                        canonicalizer.representativeAt(body, s.argFullId[k], s.validityId, genArena);
                    assert((representative == 0 || representative == s.argFullId[k])
                        && "JoinFiring::buildRows: the join reads a row that is not canonical at its scope");
                    (void)representative;
                }
            }
            JoinRow row;
            row.nameId = s.nameId;
            row.negation = s.negation;
            row.arity = s.arity;
            for (int32_t k = 0; k < s.arity; ++k) row.arg[k] = s.argFullId[k];
            row.source = i;
            rows[count++] = row;
        }
        RT_NOTE_ITERATIONS_HERE(count);
    }
    {
        RT_SCOPE_HERE("JOIN_ROWS_SORT");
        std::sort(rows, rows + count, JoinRowTable::rowLess);
        RT_NOTE_ITERATIONS_HERE(count);
    }

    uint8_t* flags = nullptr;
    {
        RT_SCOPE_HERE("JOIN_ROWS_FLAGS");
        int32_t* keyId = reinterpret_cast<int32_t*>(genArena.resolve(genArena.alloc(
            (count + 1) * static_cast<int32_t>(sizeof(int32_t)), static_cast<int32_t>(alignof(int32_t)))));
        uint8_t* bits = reinterpret_cast<uint8_t*>(genArena.resolve(genArena.alloc(count + 1, 1)));
        std::memset(bits, 0, static_cast<std::size_t>(count) + 1);
        flags = reinterpret_cast<uint8_t*>(genArena.resolve(genArena.alloc(count + 1, 1)));
        {
            DirtyState keysDirty = DirtyState::Clean;
            ColdHashSet<PodKeyStore<int64_t>> keys(&genArena, &keysDirty);
            for (int32_t r = 0; r < count; ++r) {
                const IntEncodedExpr& s = body.intEncodedStatements[rows[r].source];
                keyId[r] = keys.mint(packStatementKey(s.originalId, s.validityId));
                assert(keyId[r] >= 1 && keyId[r] <= count);
            }
            const auto markList = [&](const SharedExpressionList& list, uint8_t bit) {
                for (int32_t j = 0; j < list.size(); ++j) {
                    const int32_t id = keys.lookup(packStatementKey(list[j].originalId, list[j].validityId));
                    if (id != 0) bits[id] = static_cast<uint8_t>(bits[id] | bit);
                }
            };
            markList(body.intLocalEncodedStatements, kRowLocal);
            markList(body.intLocalEncodedStatementsDelta, kRowNewLocal);
            markList(body.intExternalStatements, kRowMail);
        }
        for (int32_t r = 0; r < count; ++r) flags[r] = bits[keyId[r]];
    }
    out.rows = rows;
    out.count = count;
    out.flags = flags;
}

/// @brief Prepare the further sort orders of a block's rows: their memory
///        now, their sort when a premise first reads them.
///
/// @details
/// Counts the rows per arity, then, for each argument position p from 1 to
/// `kJoinBlockOrderPositions`, the rows whose arity is greater than p. The
/// count does not grow with p, so the positions with at least
/// `kJoinOrderMinimumRows` such rows are 1 to some last one; each gets an
/// index array of one entry per row and is marked not built. The first
/// premise that reads the order (`JoinRowTable::bestCandidates`) sorts the
/// array by predicate, negation, arity, the argument at p, then the row
/// number (`buildJoinRowOrder`). The arrays and the `JoinRowOrder` array are
/// taken from @p genArena's byte-bump tier before the join starts, since the
/// join rewinds the arena to a mark per binding (`BlockJoin::complete`); they
/// live until `fireBlock` rewinds the arena, as the rows do. A bound
/// variable or fixed name at a later position of a premise then narrows the
/// premise's candidates; every candidate set still holds all rows that fit,
/// so the bindings the join finds do not change (D-902).
///
/// @param rows     The block rows, sorted (`buildRows`); receives the orders
///                 and their count (0 orders: nullptr).
/// @param genArena The worker's gen-scratch arena.
/// @return Nothing.
void JoinFiring::prepareOrders(JoinBlockRows& rows, ScratchArena& genArena) {
    static_assert(kJoinBlockOrderPositions < ExecutionParameters::MAX_ARITY,
                  "JoinFiring::prepareOrders: every ordered position is an argument position");
    rows.orders = nullptr;
    rows.orderCount = 0;
    int32_t ofArity[ExecutionParameters::MAX_ARITY + 1] = {};
    for (int32_t r = 0; r < rows.count; ++r) {
        const int32_t arity = rows.rows[r].arity;
        assert(arity >= 0 && arity <= ExecutionParameters::MAX_ARITY
            && "JoinFiring::prepareOrders: a row's arity is within MAX_ARITY");
        ++ofArity[arity];
    }
    // The rows whose arity is greater than the position.
    int32_t reaching = rows.count - ofArity[0];
    int32_t orderCount = 0;
    for (int32_t position = 1; position <= kJoinBlockOrderPositions; ++position) {
        reaching -= ofArity[position];
        if (reaching < kJoinOrderMinimumRows) break;
        orderCount = position;
    }
    if (orderCount == 0) return;
    JoinRowOrder* orders = reinterpret_cast<JoinRowOrder*>(genArena.resolve(genArena.alloc(
        orderCount * static_cast<int32_t>(sizeof(JoinRowOrder)), static_cast<int32_t>(alignof(JoinRowOrder)))));
    assert(rows.count <= INT32_MAX / static_cast<int32_t>(sizeof(int32_t))
        && "JoinFiring::prepareOrders: an index array fits one arena allocation");
    for (int32_t o = 0; o < orderCount; ++o) {
        int32_t* index = reinterpret_cast<int32_t*>(genArena.resolve(genArena.alloc(
            rows.count * static_cast<int32_t>(sizeof(int32_t)), static_cast<int32_t>(alignof(int32_t)))));
        orders[o] = JoinRowOrder{ o + 1, index, false };
    }
    rows.orders = orders;
    rows.orderCount = orderCount;
}

/// @brief The rows whose flags meet a mask, as a table of their own.
///
/// @details
/// The block rows are walked in order and every row with one of the mask's
/// flags is copied, its `source` set to its index in the block rows; equal
/// contents keep ascending sources, so the copy is sorted by
/// `JoinRowTable::rowLess` like the block rows.
///
/// @param rows     The block rows.
/// @param mask     The flags a row needs one of.
/// @param genArena The worker's gen-scratch arena.
/// @param count    Receives how many rows the table holds.
/// @return The table's rows (nullptr when none).
JoinRow* JoinFiring::seedRows(const JoinBlockRows& rows, uint8_t mask, ScratchArena& genArena,
                              int32_t& count) {
    count = 0;
    for (int32_t r = 0; r < rows.count; ++r)
        if ((rows.flags[r] & mask) != 0) ++count;
    if (count == 0) return nullptr;
    JoinRow* out = reinterpret_cast<JoinRow*>(genArena.resolve(genArena.alloc(
        count * static_cast<int32_t>(sizeof(JoinRow)), static_cast<int32_t>(alignof(JoinRow)))));
    int32_t w = 0;
    for (int32_t r = 0; r < rows.count; ++r) {
        if ((rows.flags[r] & mask) == 0) continue;
        out[w] = rows.rows[r];
        out[w].source = r;
        ++w;
    }
    return out;
}

/// @brief Read one record of a join rule store as the join reads it.
///
/// @details
/// The premises and the rule data are copied out of the store (the data
/// onto the gen-scratch arena). A theorem store's record is in the store's
/// names: its predicates and fixed names are looked up in the block's name
/// map without minting. A predicate the block does not know leaves the rule
/// unable to match any row, and the call answers false; a fixed name the
/// block does not know becomes id 0, which no row carries.
///
/// @param store      The store the record is in.
/// @param record     The record: a rule with premises, never an owner-only
///                   record (asserted).
/// @param body       The firing block.
/// @param storeNames The store's name map, nullptr for the block's own
///                   store.
/// @param ruleIn     The interner of the record's data ids.
/// @param genArena   The worker's gen-scratch arena (the data copy).
/// @param out        Receives the rule.
/// @return True when the rule can match a row of the block.
bool JoinFiring::readRule(const JoinRuleStore& store, const JoinRuleRecord& record,
                          const Memory& body, const NameMap* storeNames,
                          const ValueInterner& ruleIn, ScratchArena& genArena,
                          JoinRuleView& out) {
    // An owner-only record (`JoinRuleStore::appendOwnerOnly`) is in no pool,
    // so the join never reads one.
    assert(record.premiseCount > 0
        && "JoinFiring::readRule: the join binds and fires only a record with premises");
    assert(record.premiseCount >= 1 && record.premiseCount <= FiringPremises::kMaxPremises
        && "JoinFiring::readRule: premise count outside the firing bounds");
    store.copyPremises(record, out.premises);
    out.premiseCount = record.premiseCount;
    out.variableCount = record.variableCount;
    char* data = reinterpret_cast<char*>(genArena.resolve(genArena.alloc(record.dataLength, 1)));
    store.copyData(record, data);
    out.data = data;
    out.dataLength = record.dataLength;
    out.ruleIn = &ruleIn;
    out.fromStore = storeNames != nullptr;
    out.headIsRow = false;
    if (storeNames == nullptr) return true;
    for (int32_t p = 0; p < out.premiseCount; ++p) {
        JoinAtom& atom = out.premises[p];
        const NameId name = body.nameMap.lookup(storeNames->decodeView(atom.nameId));
        if (name == 0) return false;
        atom.nameId = name;
        for (int32_t a = 0; a < atom.arity; ++a)
            if (atom.variable[a] < 0)
                atom.fixedId[a] = body.nameMap.lookup(storeNames->decodeView(atom.fixedId[a]));
    }
    return true;
}

/// @brief Read a rule's head template as an atom over the rule's variables.
///
/// @details
/// See the declaration: a flat atom whose tokens are variable decimals
/// (1 to @p variableCount) or fixed names, each fixed name looked up in
/// @p names after one `u_` prefix is removed.
///
/// @param text          The head template.
/// @param names         The firing block's name map.
/// @param variableCount How many variables the rule's premises number.
/// @param out           Receives the head atom.
/// @return True when the head can be a row of the block.
/// @invariant Pure; reads the name map only.
/// @see JoinRuleView::head, readRule.
bool JoinFiring::readHeadAtom(const StrSpan& text, const NameMap& names, int32_t variableCount,
                              JoinAtom& out) {
    int32_t negation = 0;
    int32_t argCount = 0;
    StrSpan name;
    StrSpan args[ExecutionParameters::MAX_ARITY];
    if (!SharedFactStore::flatAtom(text, negation, name, args, argCount)) return false;
    out = JoinAtom{};
    out.nameId = names.lookup(name);
    if (out.nameId == 0) return false;
    out.negation = negation;
    out.arity = argCount;
    for (int32_t a = 0; a < argCount; ++a) {
        const StrSpan token = args[a];
        int32_t number = 0;
        bool decimal = token.len <= 9;
        for (int32_t i = 0; i < token.len && decimal; ++i) {
            decimal = token.ptr[i] >= '0' && token.ptr[i] <= '9';
            if (decimal) number = number * 10 + (token.ptr[i] - '0');
        }
        if (decimal && number >= 1 && number <= variableCount && token.ptr[0] != '0') {
            out.variable[a] = number - 1;
            continue;
        }
        StrSpan fixed = token;
        if (startsWithSpan(fixed, "u_", 2)) fixed = StrSpan(fixed.ptr + 2, fixed.len - 2);
        if (fixed.len == 0 || startsWithSpan(fixed, "u_", 2)) return false;
        out.variable[a] = -1;
        out.fixedId[a] = names.lookup(fixed);
        if (out.fixedId[a] == 0) return false;
    }
    return true;
}

/// @brief The premise a binding holds by reflexivity, as the firing reads a
///        premise.
///
/// @details
/// A positive equality premise whose two sides take one name holds without a
/// row (`kJoinReflexiveRow`, D-864). Its
/// stand-in statement is `(=[v,v])` at `main`: no statement id (`originalId`
/// 0, the mark of a reflexive premise), no iteration, no level, no anchor;
/// both arguments are @p value. The firing seals its text from the arguments
/// (`HashRuleEvaluator::sealFiringPremises`).
///
/// @param equalityId The block's id of the predicate `=` (nonzero, asserted).
/// @param value      The name both sides take (nonzero, asserted).
/// @param out        Receives the stand-in statement.
/// @return Nothing.
/// @invariant Pure; writes @p out only.
/// @see joinReflexiveValue, HashRuleEvaluator::prepareFiringPremises.
void JoinFiring::reflexivePremise(NameId equalityId, NameId value, IntEncodedExpr& out) {
    assert(equalityId != 0 && value != 0 && "reflexivePremise: an equality over a known name");
    std::memset(&out, 0, sizeof(out));
    out.nameId = equalityId;
    out.negation = 0;
    out.arity = 2;
    out.maxIteration = -1;
    out.originalId = 0;
    out.validityId = NameMap::MAIN_ID;
    for (int32_t a = 0; a < ExecutionParameters::MAX_ARITY; ++a) out.argIteration[a] = -1;
    for (int32_t a = 0; a < 2; ++a) {
        out.argId[a] = value;
        out.argFullId[a] = value;
    }
}

/// @brief Fire one block's rules on its rows for one burst.
///
/// @details
/// Builds the rows, prepares their further sort orders (`prepareOrders`;
/// each is sorted when a premise first reads it) and builds the three seed
/// tables (local rows; new local and mail rows; mail rows); the seed tables
/// get no further orders, since each seed row is one numbered step.
/// Then runs the four batches in order, each over the
/// block's own store and, where the hash engine read one, the theorem
/// store's side (not in shadow mode, where the block holds the theorems
/// itself):
/// 1. the mailed pool and the store's window, seeded on local rows;
/// 2. the all-rules pool and the store's cumulative rules, seeded on new
///    local and mail rows, with a new local row or a mail row and a local
///    row;
/// 3. the local pool, seeded on mail rows;
/// 4. the new-local pool, unseeded.
/// A seeded batch reads only the rules that have a premise on a predicate of
/// one of its seed rows (`joinMarkSeedPredicates`,
/// `JoinRuleStore::anyPremiseSeeded`): every binding of the batch holds a
/// seed row, so no other rule has one. A deactivating head ends the join
/// (`BlockJoin::complete`). The scratch of the call is reclaimed at its end.
///
/// The work is numbered in steps and chunks (`BlockJoin::takeStep`): each
/// first row a rule is joined from is one step, `kJoinChunkSteps` steps are
/// one chunk, and this part fires the chunks it claims from @p chunkClaims.
/// Every part walks the same batches, rules and steps and marks the same
/// rules as joined, so what a part fires in a chunk does not depend on the
/// chunks it passed over.
///
/// @param body        The block (read-only, phase 2).
/// @param coreId      The worker's scratch slot.
/// @param sealedPages The task's page set.
/// @param doomLine    The block's doom line (`kNoDoomLine` at entry), packed
///                    from the deactivating chunk and @p ordinal.
/// @param chunkClaims The block's next free chunk, shared by its parts;
///                    nullptr for a block fired as one part.
/// @param ordinal     This part's place among the block's parts.
/// @return The rows this part's join tried.
int64_t JoinFiring::fireBlock(const Memory& body, unsigned coreId, SealedPageSet& sealedPages,
                              std::atomic<int64_t>& doomLine,
                              std::atomic<int64_t>* chunkClaims, int32_t ordinal) {
    ScratchArena& genArena = genScratchArenas().forSlot(coreId);
    const ArenaOffset mark = genArena.cursor();
    JoinBlockRows rows;
    {
        RT_SCOPE_HERE("JOIN_BUILD_ROWS");
        buildRows(body, genArena, rows);
        RT_NOTE_ITERATIONS_HERE(rows.count);
    }
    {
        RT_SCOPE_HERE("JOIN_BUILD_ORDERS");
        prepareOrders(rows, genArena);
        RT_NOTE_ITERATIONS_HERE(rows.orderCount);
    }
    const auto makeSeeds = [&](uint8_t mask, int32_t visitPool) {
        JoinSeeds seeds;
        seeds.mask = mask;
        seeds.visitPool = visitPool;
        seeds.rows = seedRows(rows, mask, genArena, seeds.count);
        return seeds;
    };
    const JoinSeeds localSeed = makeSeeds(kRowLocal, JoinRuleStore::kPoolMailed);
    const JoinSeeds freshSeed = makeSeeds(static_cast<uint8_t>(kRowNewLocal | kRowMail), JoinRuleStore::kPoolAll);
    const JoinSeeds mailSeed = makeSeeds(kRowMail, JoinRuleStore::kPoolLocal);

    BlockJoin join{ body, evaluator, coreId, sealedPages, doomLine, genArena, rows,
                    JoinRowTable{}, SealedRecordCursor<FiringRecord>(sealedPages) };
    join.table.rows = rows.rows;
    join.table.rowCount = rows.count;
    // A premise that knows a later argument but not its first finds its
    // candidates by that argument; an order is sorted when a premise first
    // reads it, and a small own range is read without one
    // (D-902).
    join.table.orders = rows.orders;
    join.table.orderCount = rows.orderCount;
    join.table.orderSkipRange = kJoinOrderSkipRange;
    // One citation cell per row, on the block's scratch arena, empty until
    // the row's first record seals it (D-874).
    join.premises.citations = &join.citations;
    join.premises.skipKnownHead = parameters.join_skip_known_heads;
    join.premises.dropKnownHead = parameters.join_drop_known_heads;
    join.chunkClaims = chunkClaims;
    join.wholeBlock = chunkClaims == nullptr;
    join.ordinal = ordinal;
    assert((chunkClaims != nullptr || ordinal == 0)
        && "JoinFiring::fireBlock: a block fired as one part is part 0");
    join.requestGates = &requestGates;
    join.requestLimits = parameters.join_request_limits;
    join.distinctBinding = parameters.join_distinct_binding;
    assert(!(parameters.join_distinct_binding && parameters.join_reflexivity)
        && "JoinFiring::fireBlock: distinct binding reads x = x from its rows, never by reflexivity");
    if (rows.count > 0) {
        static_assert(std::is_trivially_destructible_v<SealedExpressionWithValidity>);
        assert(rows.count <= INT32_MAX / static_cast<int32_t>(sizeof(SealedExpressionWithValidity)));
        join.citations.rows = reinterpret_cast<SealedExpressionWithValidity*>(genArena.resolve(genArena.alloc(
            rows.count * static_cast<int32_t>(sizeof(SealedExpressionWithValidity)),
            alignof(SealedExpressionWithValidity))));
        std::uninitialized_value_construct_n(join.citations.rows, rows.count);
    }
    // A positive equality premise holds by reflexivity when both its sides
    // take one name (D-864); without reflexivity
    // the table names no reflexive predicate and the premise needs a row.
    join.table.reflexiveNameId = parameters.join_reflexivity ? body.nameMap.lookup(StrSpan("=", 1)) : 0;

    const Memory* storeBlock = (body.theoremStore != nullptr)
        ? body.theoremStore->storeBlock(*body.theoremStoreStream) : nullptr;
    const StoreSide windowSide = (body.theoremStore != nullptr)
        ? body.theoremStore->windowSide(body) : StoreSide{};
    const StoreSide cumulativeSide = (body.theoremStore != nullptr)
        ? body.theoremStore->cumulativeSide(body) : StoreSide{};
    // Per record, the logical pools it was joined in this burst: the block's
    // own store and the theorem store each keep one array.
    const auto visitedRules = [&](const JoinRuleStore& store) -> uint8_t* {
        const int32_t size = store.rules.size();
        if (size == 0) return nullptr;
        auto* bits = reinterpret_cast<uint8_t*>(genArena.resolve(genArena.alloc(size, 1)));
        std::memset(bits, 0, static_cast<size_t>(size));
        return bits;
    };
    uint8_t* const localVisits = visitedRules(body.joinRules);
    uint8_t* const sharedVisits = storeBlock == nullptr ? nullptr : visitedRules(storeBlock->joinRules);
    // A seeded batch reads only the rules with a premise on a predicate of
    // one of its seed rows: no other rule has a binding in it.
    int32_t markCount = 0;
    const auto seedMarks = [&](const JoinSeeds& seeds, const NameMap* storeNames) -> const uint8_t* {
        markCount = (storeNames != nullptr ? storeNames->nameCount() : body.nameMap.nameCount()) + 2;
        auto* marks = reinterpret_cast<uint8_t*>(genArena.resolve(genArena.alloc(markCount, 1)));
        std::memset(marks, 0, static_cast<size_t>(markCount));
        joinMarkSeedPredicates(seeds.rows, seeds.count, [&](NameId predicate) -> NameId {
            return storeNames != nullptr ? storeNames->lookup(body.nameMap.decodeView(predicate))
                                         : predicate;
        }, marks, markCount);
        return marks;
    };
    const auto joinOwnPool = [&](int32_t pool, const JoinSeeds& seeds) {
        if (body.joinRules.rules.size() == 0) return;
        RT_SCOPE_HERE("JOIN_OWN_RULES");
        const uint8_t* const marks = seedMarks(seeds, nullptr);
        join.rulesRead = 0;
        joinPool(join, body.joinRules, pool, nullptr, body.ruleInterner, nullptr, &seeds,
                 localVisits, marks, markCount);
        RT_NOTE_ITERATIONS_HERE(join.rulesRead);
    };
    const auto joinStoreSide = [&](const StoreSide& side, const JoinSeeds& seeds) {
        if (!side.active() || side.shadow) return;
        assert(storeBlock != nullptr && side.cumulative->joinRules == &storeBlock->joinRules
            && (side.pool == JoinRuleStore::kPoolAll || side.pool == JoinRuleStore::kPoolMailed)
            && "JoinFiring: a store side reads a pool of the stream's store block");
        if (storeBlock->joinRules.rules.size() == 0) return;
        RT_SCOPE_HERE("JOIN_STORE_RULES");
        const uint8_t* const marks = seedMarks(seeds, &storeBlock->nameMap);
        join.rulesRead = 0;
        joinPool(join, storeBlock->joinRules, side.pool, &storeBlock->nameMap,
                 storeBlock->ruleInterner, &side, &seeds, sharedVisits, marks, markCount);
        RT_NOTE_ITERATIONS_HERE(join.rulesRead);
    };

    if (localSeed.count > 0) {
        joinOwnPool(JoinRuleStore::kPoolMailed, localSeed);
        if (!join.stopped) joinStoreSide(windowSide, localSeed);
    }
    if (!join.stopped && freshSeed.count > 0) {
        joinOwnPool(JoinRuleStore::kPoolAll, freshSeed);
        if (!join.stopped) joinStoreSide(cumulativeSide, freshSeed);
    }
    if (!join.stopped && mailSeed.count > 0) {
        joinOwnPool(JoinRuleStore::kPoolLocal, mailSeed);
    }
    if (!join.stopped) {
        RT_SCOPE_HERE("JOIN_NEW_LOCAL_RULES");
        join.rulesRead = 0;
        joinPool(join, body.joinRules, JoinRuleStore::kPoolNewLocal, nullptr, body.ruleInterner,
                 nullptr, nullptr, localVisits, nullptr, 0);
        RT_NOTE_ITERATIONS_HERE(join.rulesRead);
    }
    genArena.popTo(mark);
    return join.work;
}

} // namespace gl
