/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "join_core.hpp"
#include "hash_rule_evaluator.hpp"
#include "../memory_infra/join_rule_store.hpp"

#include <atomic>
#include <cstdint>

namespace gl {

    struct StoreSide;
    class Canonicalizer;
    class HashRequestGenerator;

    /// @brief The rows one block's join reads in one burst.
    ///
    /// @details
    /// `rows` are the block's known statements (`intEncodedStatements`
    /// registered in `intKnownStatements`) within the iteration cap and
    /// outside frozen OR branches, sorted by `JoinRowTable::rowLess`; a row's
    /// arguments are the statement's `argFullId` and its `source` is the
    /// statement's index in `intEncodedStatements`. `flags` holds per row the
    /// lists the statement is in (`JoinFiring::kRowLocal`, `kRowNewLocal`,
    /// `kRowMail`). `orders` holds the rows' further sort orders
    /// (`JoinFiring::prepareOrders`), one per argument position 1 to
    /// `orderCount`, each sorted when a premise first reads it; nullptr and
    /// 0 for rows without them. Everything rides
    /// the worker's gen-scratch arena.
    struct JoinBlockRows {
        JoinRow* rows = nullptr;
        int32_t count = 0;
        uint8_t* flags = nullptr;
        const JoinRowOrder* orders = nullptr;
        int32_t orderCount = 0;
    };

    /// @brief One rule as the join reads it: premise atoms in the block's
    ///        names, the rule data and where the ids of the data live.
    struct JoinRuleView {
        JoinAtom premises[FiringPremises::kMaxPremises];
        int32_t premiseCount = 0;
        int32_t variableCount = 0;
        const char* data = nullptr;
        int32_t dataLength = 0;
        const ValueInterner* ruleIn = nullptr;
        bool fromStore = false;
        /// The rule's head as an atom in the block's names, when the head is
        /// a flat atom every name of which the block holds (`headIsRow`):
        /// the join then sees without firing whether a binding's head is a
        /// row of the block (`JoinFiring::readHeadAtom`). `readRule` leaves
        /// `headIsRow` false; a join that skips known heads reads the head
        /// of a plain head rule after it.
        JoinAtom head{};
        bool headIsRow = false;
    };

    /// @brief The join engine's Phase 2 for one logic block: its rules
    ///        joined over its rows, each complete binding fired through the
    ///        evaluator's firing gates and record half.
    ///
    /// @details
    /// Five batches, in this order, each a seeded join over one rule pool
    /// with the novelty condition of the hash engine's request batch it
    /// replaces:
    /// 1. the rules mailed this burst (the block's mailed pool and the
    ///    theorem store's window) with a local row;
    /// 2. all rules (the block's and the store's cumulative rules) with a
    ///    new local row, or with a mail row and a local row;
    /// 3. the local rules with a mail row;
    /// 4. the new local rules with any rows.
    /// A seeded join binds its seed premise to a row of the seed set first;
    /// premises before the seed premise take only rows outside the seed set,
    /// so each binding is found once per batch. A rule in several pools
    /// fires each binding once: in the first batch whose novelty condition
    /// the binding meets; every record keeps the batches it was joined in
    /// during the burst (D-873). In the incubators'
    /// setting two variables may take one name and one row may fill two
    /// premises. In the restricted setting of a batch whose phases 1 and 3
    /// stay a hash batch's (`ProverParameters::join_distinct_binding`,
    /// `join_reflexivity`, `join_canonical_rows`, `join_request_limits`)
    /// every variable of a rule takes a different value, none a fixed name
    /// of the rule's premises, no row fills two premises, `x = x` is read
    /// from its row, the rows are read as stored, and a complete binding
    /// passes the hash engine's request gates.
    ///
    /// A complete binding passes `HashRuleEvaluator::prepareFiringPremises`
    /// and is fired by `HashRuleEvaluator::fireRuleRecord`. A head record
    /// that deactivates the block (`HashRuleEvaluator::burstDeactivates`)
    /// ends the block's join at once and lowers the block's doom line with
    /// the number of bindings visited and part 0. The join reads the block
    /// and the store and writes only the task's sealed pages (D-116); its
    /// scratch rides the worker's gen-scratch slot.
    class JoinFiring {
    public:
        static constexpr uint8_t kRowLocal = 1;
        static constexpr uint8_t kRowNewLocal = 2;
        static constexpr uint8_t kRowMail = 4;

        /// @brief Bind the join to the prover's parameters, evaluator and
        ///        canonicalizer.
        ///
        /// @param parameters    The prover parameters (iteration cap).
        /// @param evaluator     The evaluator whose firing gates and record
        ///                      half the join calls.
        /// @param canonicalizer The door's representative rule, read by the
        ///                      canonical-row assert of `buildRows`.
        /// @param requestGates  The hash engine's request generator, whose
        ///                      request gates a binding passes under
        ///                      `join_request_limits`.
        JoinFiring(const ProverParameters& parameters, HashRuleEvaluator& evaluator,
                   const Canonicalizer& canonicalizer, const HashRequestGenerator& requestGates);

        /// @brief Fire one block's rules on its rows for one burst.
        ///
        /// @details
        /// Builds the rows (`buildRows`), prepares their further sort orders
        /// (`prepareOrders`), runs the four batches and appends
        /// every record to @p sealedPages. Ends early at the first head
        /// record that deactivates the block.
        ///
        /// The work of the call is numbered: each first row a rule is joined
        /// from (a seed row of a seeded batch, a row of the first premise of
        /// the unseeded batch) is one step, and `kJoinChunkSteps` consecutive
        /// steps are one chunk. A chunk is fired by the part that claimed it
        /// from @p chunkClaims; a part walks the whole enumeration and fires
        /// only its chunks. Every part of a block walks the same steps, so
        /// the parts' records together are the unsplit block's, and each
        /// carries its chunk (`FiringRecord::joinChunk`). A deactivating head
        /// lowers @p doomLine to its chunk; a part does not fire a chunk
        /// after the line's.
        ///
        /// @param body        The block (read-only, phase 2).
        /// @param coreId      The worker's scratch slot.
        /// @param sealedPages The task's page set.
        /// @param doomLine    The block's doom line (`kNoDoomLine` at entry),
        ///                    packed from the deactivating chunk and
        ///                    @p ordinal.
        /// @param chunkClaims The block's next free chunk, shared by its
        ///                    parts (0 at the burst's start); nullptr for a
        ///                    block fired as one part.
        /// @param ordinal     This part's place among the block's parts.
        /// @return The rows this part's join tried: the block's work figure
        ///         of the split policy when summed over its parts.
        int64_t fireBlock(const Memory& body, unsigned coreId, SealedPageSet& sealedPages,
                          std::atomic<int64_t>& doomLine,
                          std::atomic<int64_t>* chunkClaims = nullptr, int32_t ordinal = 0);

        /// @brief The steps of one chunk of a block's join (`fireBlock`).
        ///
        /// @details
        /// Most steps are cheap (a seed row that binds nothing further), so
        /// a small chunk makes the parts of a block meet at the claim
        /// counter more often than they work; 256 steps keep a claim rare
        /// and a chunk small against a block worth splitting.
        static constexpr int64_t kJoinChunkSteps = 256;

        /// @brief The least work of a burst, in rows the join tried, for
        ///        which a block's join is split (about 0.3 s on one core).
        static constexpr int64_t kSplitMinimumWork = 400000;

        /// @brief The work one part of a split block should hold, in rows
        ///        the join tried (about 70 ms on one core).
        static constexpr int64_t kSplitWorkPerPart = 100000;

        /// @brief The number of parts a block's join is split into.
        ///
        /// @details
        /// One part per `kSplitWorkPerPart` of the block's work of the last
        /// burst, at most one per core: every part builds the block's rows
        /// and walks its rules, so a part must hold enough work to pay for
        /// that.
        ///
        /// @param work  The block's work of the last burst (`>= 0`).
        /// @param cores The machine's core count (`>= 1`).
        /// @return The part count, 1 to @p cores.
        /// @invariant Pure integer arithmetic: the same verdict in every run.
        static int splitParts(int64_t work, int cores) {
            assert(work >= 0 && cores >= 1 && "JoinFiring::splitParts: work is a count, cores at least one");
            const int64_t byWork = work / kSplitWorkPerPart;
            if (byWork <= 1) return 1;
            return byWork < cores ? static_cast<int>(byWork) : cores;
        }

        /// @brief Read a rule's head template as an atom over the rule's
        ///        variables.
        ///
        /// @details
        /// A head template is the head's text with the decimal of a variable's
        /// number plus one at each variable slot and a `u_` prefix on each
        /// fixed name (`(=[1,3])`, `(in3[1,2,3,u_+])`). The call reads a flat
        /// atom: its predicate and fixed names are looked up in @p names
        /// without minting; a decimal from 1 to @p variableCount is that
        /// variable, every other token a fixed name (one `u_` prefix is
        /// removed, as the firing's substitution removes it). The answer is
        /// false, and @p out is undefined, when the template is no flat atom,
        /// a fixed name keeps a second `u_` prefix, or the predicate or a
        /// fixed name is not in @p names: no row of the block then has the
        /// head's content.
        ///
        /// @param text          The head template.
        /// @param names         The firing block's name map.
        /// @param variableCount How many variables the rule's premises number.
        /// @param out           Receives the head atom.
        /// @return True when the head can be a row of the block.
        /// @invariant Pure; reads the name map only.
        /// @see JoinRuleView::head, readRule.
        static bool readHeadAtom(const StrSpan& text, const NameMap& names, int32_t variableCount,
                                 JoinAtom& out);

        /// @brief Collect, sort and flag the rows of one block.
        ///
        /// @details
        /// Keeps a statement of `intEncodedStatements` when it is registered
        /// in `intKnownStatements`, its `maxIteration` is within the
        /// iteration cap and its scope is no frozen OR branch nor below one
        /// (I-206) and it is used (`usedAsPremise`: a premise core of the
        /// block's rules, an equality, a negated equality or an anchor).
        /// With `join_canonical_rows`, outside compressor mode, every such
        /// row other than an equality, a negated equality or an anchor is
        /// its canonical form at its scope (asserted, D-863). With
        /// `join_reflexivity` a row `(=[x,x])` is left out. With
        /// `join_request_limits` the rows end at
        /// `maxNumberFilteredStatements` statements, in statement order.
        /// The flags come from the block's local, new local and mail lists,
        /// matched by statement key.
        ///
        /// @param body     The block.
        /// @param genArena The worker's gen-scratch arena (rows and flags).
        /// @param out      Receives the rows.
        void buildRows(const Memory& body, ScratchArena& genArena, JoinBlockRows& out) const;

        /// @brief The last argument position a block's rows get a further
        ///        sort order for (`prepareOrders`); positions 1 to this one.
        static constexpr int32_t kJoinBlockOrderPositions = 7;

        /// @brief The fewest rows reaching an argument position for which
        ///        a block's rows get a sort order by that position.
        ///
        /// @details
        /// Below it the predicate's rows are few, and walking them costs less
        /// than sorting the block's rows once more.
        static constexpr int32_t kJoinOrderMinimumRows = 32;

        /// @brief The largest candidate range of a block row table's own
        ///        order that the join reads as it is
        ///        (`JoinRowTable::orderSkipRange`).
        ///
        /// @details
        /// Walking at most this many rows costs less than consulting, and
        /// perhaps first sorting, a further order.
        static constexpr int32_t kJoinOrderSkipRange = 16;

        /// @brief Prepare the further sort orders of a block's rows: their
        ///        memory now, their sort when a premise first reads them.
        ///
        /// @details
        /// For each argument position p from 1 to `kJoinBlockOrderPositions`
        /// at which at least `kJoinOrderMinimumRows` rows have an argument
        /// (arity greater than p), the rows get one more sort order by
        /// predicate, negation, arity, the argument at p, then the row
        /// number. An atom of a rule that knows a later argument but not its
        /// first then finds its candidates by that argument
        /// (`JoinRowTable::bestCandidates`) instead of walking every row of
        /// its predicate. The positions that qualify are 1 to some last one,
        /// since fewer rows reach a later position; the orders are stored in
        /// that sequence. Each order gets its index array here and is marked
        /// not built: `bestCandidates` sorts it (`buildJoinRowOrder`) at the
        /// first premise that reads it, so a burst that never reads an order
        /// never sorts it. The index arrays and the order array ride
        /// @p genArena with the rows' lifetime and are taken before the join
        /// starts, since the join rewinds the arena to a mark per binding
        /// (D-902).
        ///
        /// @param rows     The block rows, sorted (`buildRows`); receives the
        ///                 orders and their count (0 orders: nullptr).
        /// @param genArena The worker's gen-scratch arena.
        /// @return Nothing.
        /// @invariant Allocates on @p genArena only; the rows are not
        ///            changed; every prepared order has `built` false.
        /// @see JoinRowOrder, JoinRowTable::orders.
        static void prepareOrders(JoinBlockRows& rows, ScratchArena& genArena);

        /// @brief The rows whose flags meet a mask, as a table of their own.
        ///
        /// @details
        /// Each row of the result has the content of a block row and, as
        /// `source`, that row's index in the block rows; the result keeps the
        /// block rows' order, so it is sorted by `JoinRowTable::rowLess`.
        ///
        /// @param rows     The block rows.
        /// @param mask     The flags a row needs one of.
        /// @param genArena The worker's gen-scratch arena.
        /// @param count    Receives how many rows the table holds.
        /// @return The table's rows (nullptr when none).
        static JoinRow* seedRows(const JoinBlockRows& rows, uint8_t mask, ScratchArena& genArena,
                                 int32_t& count);

        /// @brief Read one record of a join rule store as the join reads it.
        ///
        /// @details
        /// A block's own record is read as it is. A theorem store's record is
        /// translated into the block's names (predicates and fixed names); a
        /// name the block does not hold leaves the rule unable to match, and
        /// the call answers false.
        ///
        /// @param store      The store the record is in.
        /// @param record     The record: a rule with premises, never an
        ///                   owner-only record (asserted).
        /// @param body       The firing block.
        /// @param storeNames The store's name map, nullptr for the block's
        ///                   own store.
        /// @param ruleIn     The interner of the record's data ids.
        /// @param genArena   The worker's gen-scratch arena (the data copy).
        /// @param out        Receives the rule.
        /// @return True when the rule can match a row of the block.
        static bool readRule(const JoinRuleStore& store, const JoinRuleRecord& record,
                             const Memory& body, const NameMap* storeNames,
                             const ValueInterner& ruleIn, ScratchArena& genArena,
                             JoinRuleView& out);

        /// @brief The premise a binding holds by reflexivity, as the firing
        ///        reads a premise.
        ///
        /// @details
        /// A positive equality premise whose two sides take one name holds
        /// without a row (`kJoinReflexiveRow`,
        /// D-864). Its stand-in statement is
        /// `(=[v,v])` at `main`: no statement id (`originalId` 0, the mark
        /// of a reflexive premise), no iteration, no level, no anchor; both
        /// arguments are @p value. The firing seals its text from the
        /// arguments (`HashRuleEvaluator::sealFiringPremises`).
        ///
        /// @param equalityId The block's id of the predicate `=` (nonzero,
        ///                   asserted).
        /// @param value      The name both sides take (nonzero, asserted).
        /// @param out        Receives the stand-in statement.
        /// @return Nothing.
        /// @invariant Pure; writes @p out only.
        /// @see joinReflexiveValue, HashRuleEvaluator::prepareFiringPremises.
        static void reflexivePremise(NameId equalityId, NameId value, IntEncodedExpr& out);

    private:
        const ProverParameters& parameters;
        HashRuleEvaluator& evaluator;
        const Canonicalizer& canonicalizer;
        const HashRequestGenerator& requestGates;
    };

} // namespace gl
