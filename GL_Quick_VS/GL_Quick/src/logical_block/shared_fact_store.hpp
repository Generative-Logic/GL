/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../mail_log.hpp"
#include "../inference/join_core.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace gl {

    class CompiledDefinitionRegistry;

    /// @brief The relay flags of the statements of one mail batch: statement
    ///        and scope to the packed flag value (`packMailStatementFlag`).
    using MailStatementFlags = std::map<ExpressionWithValidity, int32_t>;

    /// @brief One fact of the incubator's anchor block as the blocks below it
    ///        read it.
    ///
    /// @details
    /// `row` is the fact as a join row in the shared name space: predicate and
    /// arguments are ids of the global mail string table (`mailInterner`), and
    /// `source` is the fact's index in the store. A fact whose text is no flat
    /// atom `(name[a,b])` or `!(name[a,b])` has `row.nameId` 0 and is found by
    /// its text only. `textId` is the text's id in the mail string table.
    /// `blobStart` and `blobLen` locate the fact's detached mail blob: its
    /// statement and the history it rests on.
    ///
    /// `kind` says how a block whose classes rewrite one of the fact's names
    /// reads it, as the deposit door decides (`canonicalFormAtScope`): a
    /// plain fact in its canonical form, as a row of the block's own; a
    /// negated equality as stated, and it contradicts a class that holds both
    /// its sides; an anchor row, and a fact that is no flat atom, as stated.
    struct SharedFact {
        /// The door rewrites the fact by the reading block's classes.
        static constexpr int32_t kPlain = 0;
        /// `!(=[a,b])`: never rewritten; contradicts a class holding a and b.
        static constexpr int32_t kDisequality = 1;
        /// An anchor row or no flat atom: always read as stated.
        static constexpr int32_t kStated = 2;

        JoinRow row;
        int32_t kind = kStated;
        int32_t textId = 0;
        std::uint32_t blobStart = 0;
        std::uint32_t blobLen = 0;
    };

    /// @brief The facts of an incubator batch's anchor block, held once for
    ///        every block below it.
    ///
    /// @details
    /// In a batch with shared anchor facts (`ProverParameters::shared_anchor_facts`)
    /// the anchor block's outgoing statements are split at the commit seam
    /// (`divert`): rule carriers and positive equalities stay mail, every
    /// other statement becomes a fact of this store and is no longer mailed.
    /// A block below the anchor takes a fact in through the ordinary mail
    /// absorb only when its own rows need it (`SharedFactIntake`), instead of
    /// absorbing a copy of every fact
    /// (D-868).
    ///
    /// The store is written only at single-threaded seams (the grid build's
    /// startup commit and the commit barrier) and read, unchanged, by the
    /// workers of the parallel phases. Its tables are heap vectors owned by
    /// the one process-wide store; readers read them through pointers and
    /// allocate nothing.
    class SharedFactStore {
    public:
        /// An id no row and no name carries: the stand-in for a rule's fixed
        /// name that neither the shared name space nor the reading block
        /// holds, so the premise matches nothing.
        static constexpr NameId kNoName = INT32_MIN;

        /// @brief Empty the store and switch it off.
        ///
        /// @details
        /// Called where a batch's mail log is cleared, before its grid is
        /// built. Drops every fact, table and history line and the counters.
        ///
        /// @return Nothing.
        /// @invariant Single-threaded.
        void reset();

        /// @brief Switch the store on or off for the running batch.
        ///
        /// @param on Whether the batch shares its anchor facts.
        /// @return Nothing.
        /// @invariant Single-threaded, before the first commit of the batch.
        void setActive(bool on) { active_ = on; }

        /// @brief Whether the running batch shares its anchor facts.
        /// @return True between `setActive(true)` and the next `reset`.
        bool active() const { return active_; }

        /// @brief How many facts the store holds.
        /// @return The fact count; fact indices run from 0 to it.
        int32_t count() const { return static_cast<int32_t>(facts_.size()); }

        /// @brief One fact by index.
        ///
        /// @param index The fact's index (0 to `count() - 1`, asserted).
        /// @return The fact.
        const SharedFact& fact(int32_t index) const {
            assert(index >= 0 && index < count() && "SharedFactStore::fact: index out of range");
            return facts_[static_cast<std::size_t>(index)];
        }

        /// @brief The rows of the facts that are flat atoms, sorted by
        ///        `JoinRowTable::rowLess`.
        /// @return The first row (nullptr when there is none); each row's
        ///         `source` is its fact's index.
        const JoinRow* sortedRows() const { return sorted_.empty() ? nullptr : sorted_.data(); }

        /// @brief How many rows `sortedRows` holds.
        /// @return The row count.
        int32_t sortedCount() const { return static_cast<int32_t>(sorted_.size()); }

        /// The argument positions the store keeps a further sort order for:
        /// the second, third and fourth argument (the first leads the rows'
        /// own order).
        static constexpr int32_t kOrderCount = 3;

        /// @brief The further sort orders of `sortedRows`, one per argument
        ///        position 1 to `kOrderCount`.
        ///
        /// @details
        /// A join over the facts finds the candidates of an atom that knows
        /// a later argument but not its first by binary search
        /// (`JoinRowTable::bestCandidates`) instead of walking every fact of
        /// the predicate.
        ///
        /// @return `kOrderCount` orders over the current rows.
        const JoinRowOrder* orders() const { return orders_; }

        /// @brief The fact with a given text.
        ///
        /// @details
        /// Looks the text up in the mail string table without minting and
        /// maps its id to the fact. Reads only; safe from the parallel
        /// phases, where the table is frozen.
        ///
        /// @param text The statement text, with its `!` when negated.
        /// @return The fact's index, or -1 when no fact has that text.
        int32_t factOfText(const StrSpan& text) const;

        /// @brief The facts that name a given argument.
        ///
        /// @param name  A name's id in the mail string table.
        /// @param count Receives how many facts name it.
        /// @return The fact indices in ascending order (nullptr when none);
        ///         a fact naming it twice is listed once.
        const int32_t* factsNaming(NameId name, int32_t& count) const;

        /// @brief Split a text into the parts of a flat atom.
        ///
        /// @details
        /// A flat atom is `(name[a1,...,an])` or `!(name[a1,...,an])` with
        /// one to `MAX_ARITY` arguments, none of them empty and none holding
        /// a bracket, a parenthesis or `!`. Every other text (a conjunction,
        /// a nested term) is no flat atom. The spans point into @p text.
        ///
        /// @param text     The statement text.
        /// @param negation Receives 1 for a negated atom, else 0.
        /// @param name     Receives the predicate name.
        /// @param args     Receives the arguments (`MAX_ARITY` cells).
        /// @param argCount Receives the argument count.
        /// @return True when @p text is a flat atom; the outputs are then
        ///         set, otherwise undefined.
        /// @invariant Pure.
        static bool flatAtom(const StrSpan& text, int32_t& negation, StrSpan& name,
                             StrSpan* args, int32_t& argCount);

        /// @brief Take the facts out of one batch of the anchor block's mail.
        ///
        /// @details
        /// Every history line of the batch joins the store's history. A
        /// statement for which @p staysMailed answers true stays mail: it is
        /// copied into the returned batch together with the history lines it
        /// rests on. Every other statement becomes a fact (once; a repeated
        /// text keeps its first entry): its row in the shared name space,
        /// its text id, and one detached mail blob holding the statement and
        /// one derivation of it (`MailLog::appendDetachedBlob`). The history
        /// a mailed statement rests on is its own lines and, through their
        /// dependencies, the lines of every expression that is no mailed
        /// statement (a mailed statement brought its own history along). A
        /// fact's derivation is the first line recorded for the fact and,
        /// through that line's dependencies, the first line of every such
        /// expression: a block that takes the fact in receives a complete
        /// derivation, not every derivation the anchor block recorded.
        ///
        /// A fact's blob carries the fact's relay flag, when it has one, so
        /// the block that takes the fact in reads the flag the mailed
        /// statement had.
        ///
        /// @tparam StaysMailed Callable `bool(const ExpressionWithValidity&)`.
        /// @param batch       The anchor block's outgoing batch, decoded.
        /// @param flags       The relay flags of the batch's statements.
        /// @param log         The batch's mail log (receives the blobs).
        /// @param staysMailed Whether a statement stays ordinary mail.
        /// @return The batch that is still to be committed as the anchor's
        ///         mail; empty when everything was a fact.
        /// @invariant Single-threaded seam; every diverted statement is at
        ///            `main` (asserted).
        /// @see commitAnchorMailThroughStore, SharedFactIntake::run.
        template <class StaysMailed>
        Mail divert(const Mail& batch, const MailStatementFlags& flags, MailLog& log,
                    StaysMailed&& staysMailed) {
            assert(active_ && "SharedFactStore::divert: the batch does not share its anchor facts");
            for (const auto& keyed : batch.exprOriginMap) {
                std::vector<OriginLine>& lines = history_[keyed.first];
                for (const OriginLine& line : keyed.second)
                    if (std::find(lines.begin(), lines.end(), line) == lines.end()) lines.push_back(line);
            }
            // The mailed statements are named first: a fact's history does
            // not run through a statement mailed in the same batch.
            Mail kept;
            const std::size_t before = facts_.size();
            for (const auto& statement : batch.statements) {
                if (!staysMailed(statement.first)) continue;
                kept.statements.insert(statement);
                mailed_.insert(statement.first);
                ++keptStatements;
            }
            for (const auto& statement : batch.statements) {
                const ExpressionWithValidity& key = statement.first;
                if (mailed_.count(key) != 0) continue;
                assert(key.validityName == "main"
                    && "SharedFactStore::divert: routing mail is main-only (I-26)");
                const auto flag = flags.find(key);
                addFact(key, statement.second, flag == flags.end() ? nullptr : &flag->second, log);
            }
            for (const auto& statement : kept.statements)
                collectHistory(statement.first, kept, /*oneDerivation=*/false);
            if (facts_.size() != before) rebuildSorted();
            return kept;
        }

        /// How many facts the blocks below the anchor took in (all blocks,
        /// all bursts); observation only.
        std::atomic<int64_t> intakes{ 0 };
        /// How many statements of the anchor's mail stayed mail; observation
        /// only.
        int64_t keptStatements = 0;
        /// How many intakes searched a block's whole rows, and how many read
        /// only the newer facts of an unchanged block; observation only.
        std::atomic<int64_t> fullIntakes{ 0 };
        std::atomic<int64_t> newFactIntakes{ 0 };
        /// @brief Whole searches whose older rules were joined only on the rows the
        ///        block's last intake had not read (`SharedFactIntake::run`).
        std::atomic<int64_t> unseenRowIntakes{ 0 };
        /// @brief Whole searches that could not join on unseen rows only, by the
        ///        first reason found: no rows kept from the last intake, or a class
        ///        of the block rewrites a name.
        std::atomic<int64_t> wholeForNoRows{ 0 };
        std::atomic<int64_t> wholeForClasses{ 0 };

    private:
        /// @brief Add one statement as a fact.
        ///
        /// @param key    The statement and its scope (`main`).
        /// @param levels The statement's levels.
        /// @param flag   The statement's packed relay flag, nullptr for none.
        /// @param log    The mail log that receives the fact's blob.
        /// @return Nothing.
        void addFact(const ExpressionWithValidity& key, const std::set<int>& levels,
                     const int32_t* flag, MailLog& log);

        /// @brief Copy the history a statement rests on into a batch.
        ///
        /// @param root          The statement.
        /// @param out           The batch whose history map receives the
        ///                      lines.
        /// @param oneDerivation Take only the first recorded line of each
        ///                      expression (a fact's blob); false for every
        ///                      line (a statement that stays mail).
        /// @return Nothing.
        void collectHistory(const ExpressionWithValidity& root, Mail& out, bool oneDerivation) const;

        /// @brief Rebuild the sorted row table from the facts.
        /// @return Nothing.
        void rebuildSorted();

        bool active_ = false;
        std::vector<SharedFact> facts_;
        std::vector<JoinRow> sorted_;
        std::vector<int32_t> orderIndex_[kOrderCount];    ///< per order, row numbers of `sorted_`
        JoinRowOrder orders_[kOrderCount];
        std::vector<int32_t> factOfTextId_;               ///< text id -> fact index + 1
        std::vector<std::vector<int32_t>> factsOfName_;   ///< name id -> fact indices
        std::map<ExpressionWithValidity, std::vector<OriginLine>> history_;
        std::set<ExpressionWithValidity> mailed_;
    };

    /// @brief The process's shared fact store.
    ///
    /// @details
    /// One store per process, like the mail string table: every batch runs in
    /// its own process and resets the store before its grid is built.
    ///
    /// @return The store.
    SharedFactStore& sharedFactStore();

    /// @brief Read the relay flags of a serialized mail batch.
    ///
    /// @details
    /// Walks the blob's layout (statements, history, flags; every field a
    /// 32-bit value) to its flag section and decodes each flagged statement
    /// through the mail string table. The blob is consumed to its last byte
    /// (asserted).
    ///
    /// @param blob A serialized batch (`Codec<Mail>::serialize`).
    /// @return The flagged statements with their packed values.
    /// @invariant Reads only.
    /// @see setMailBlobStatementFlags.
    MailStatementFlags mailBlobStatementFlags(const std::vector<char>& blob);

    /// @brief Write the relay flags into a serialized mail batch that has
    ///        none.
    ///
    /// @details
    /// A batch serialized from a heap `Mail` ends with an empty flag section
    /// (asserted). The section is replaced by @p flags: the count, then per
    /// flag the statement's and the scope's ids in the mail string table and
    /// the packed value.
    ///
    /// @param blob  The serialized batch; rewritten in place.
    /// @param flags The flags to write (may be empty: the blob is unchanged).
    /// @return Nothing.
    /// @invariant Single-threaded seam (mints into the mail string table).
    /// @see mailBlobStatementFlags.
    void setMailBlobStatementFlags(std::vector<char>& blob, const MailStatementFlags& flags);

    /// @brief Whether a statement of the anchor block's mail stays ordinary
    ///        mail in a batch with shared anchor facts.
    ///
    /// @details
    /// Two kinds stay mail, because their arrival does work in the receiving
    /// block that no later intake could repeat on demand: a positive
    /// statement of an implication (the carrier a block installs its rule
    /// from) and a positive equality (the block builds its class from it).
    /// Everything else is a fact.
    ///
    /// @param key         The statement and its scope.
    /// @param definitions The batch's compiled definitions.
    /// @return True when the statement stays mail.
    /// @invariant Pure.
    bool anchorStatementStaysMailed(const ExpressionWithValidity& key,
                                    const CompiledDefinitionRegistry& definitions);

    /// @brief Commit the anchor block's outgoing mail in a batch with shared
    ///        anchor facts.
    ///
    /// @details
    /// Decodes the anchor's mailbox, moves its facts into the store
    /// (`SharedFactStore::divert`) and commits what stays mail as the
    /// anchor's batch; nothing is committed when nothing stays. The caller
    /// holds the anchor's claim and clears the mailbox afterwards, as for
    /// every other block. The relay flags of the mailbox's statements travel
    /// on: a fact's flag in its blob, the flags of what stays mail in the
    /// committed batch.
    ///
    /// @param anchor      The anchor block, resident and claimed.
    /// @param log         The batch's mail log.
    /// @param definitions The batch's compiled definitions.
    /// @return Nothing.
    /// @invariant Single-threaded seam.
    /// @see SharedFactStore::divert, MailLog::commit.
    void commitAnchorMailThroughStore(Memory& anchor, MailLog& log,
                                      const CompiledDefinitionRegistry& definitions);

} // namespace gl
