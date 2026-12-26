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
        std::int32_t blobChunk = 0;
        std::uint32_t blobStart = 0;
        std::uint32_t blobLen = 0;
    };

    /// @brief One theorem-store rule pre-translated into shared fact store IDs.
    ///
    /// @details Built once at single-threaded prover seams per store block and
    /// stored flat inside `SharedStoreRuleIndex` so parallel workers read it
    /// without allocating or hashing store names repeatedly.
    struct PretranslatedStoreRule {
        int32_t originalIndex = 0;
        int32_t firstAtom = 0;
        int16_t premiseCount = 0;
        /// True iff any premise predicate or fixed argument was absent from `mailInterner()`.
        uint8_t hasUnsharedPremise = 0;
        /// Bit `p` is set iff premise `p` is neither in `factPredNegPresent_` nor reflexive `=`.
        uint64_t nonFactPremiseMask = 0;
    };
    static_assert(ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS <= 64,
        "PretranslatedStoreRule::nonFactPremiseMask requires at most 64 premises");

    /// @brief Frozen per-store-block predicate index and pre-translated rule atoms
    ///        for `SharedFactIntake`.
    ///
    /// @details Covers all active rules in `storeBlock->joinRules` belonging to
    /// `JoinRuleStore::kPoolAll` that have at least one premise matching a flat
    /// `(predicate, negation)` present in `SharedFactStore`. Built only at serial
    /// seams (`prepareStoreRuleIndex`) and read-only during parallel Phase 1.
    struct SharedStoreRuleIndex {
        const Memory* storeBlock = nullptr;
        int32_t ruleCount = 0;
        uint64_t ruleMutationVersion = 0;
        int32_t mailInternerCount = 0;
        int32_t factCount = 0;
        uint64_t factRebuildVersion = 0;

        LbArena arena{ &staticMemory() };
        PretranslatedStoreRule* rules = nullptr;
        int32_t rulesCount = 0;
        JoinAtom* atoms = nullptr;
        int32_t atomsCount = 0;
        int32_t* postingOffsets = nullptr;
        int32_t postingOffsetsCount = 0;
        int32_t* postingRuleIds = nullptr;
        int32_t postingRuleIdsCount = 0;
        int32_t* unsharedPredRules = nullptr;
        int32_t unsharedPredRulesCount = 0;

        /// @brief Release all arena-backed arrays and reset metadata, pointers, and counts.
        /// @details Zeroes `storeBlock`, version/count metadata, and every cached
        ///          pointer and element count before calling `arena.releaseAll()` so all
        ///          pool blocks return to `staticMemory()` and subsequent
        ///          `findStoreRuleIndex()` lookups cannot match a cleared slot.
        /// @return Nothing.
        void clear() {
            storeBlock = nullptr;
            ruleCount = 0;
            ruleMutationVersion = 0;
            mailInternerCount = 0;
            factCount = 0;
            factRebuildVersion = 0;
            rules = nullptr;
            rulesCount = 0;
            atoms = nullptr;
            atomsCount = 0;
            postingOffsets = nullptr;
            postingOffsetsCount = 0;
            postingRuleIds = nullptr;
            postingRuleIdsCount = 0;
            unsharedPredRules = nullptr;
            unsharedPredRulesCount = 0;
            arena.releaseAll();
        }

        /// @brief Return candidate indices in `rules` whose premises include `(sharedPred, neg)`.
        /// @param sharedPred Predicate id in `mailInterner()`.
        /// @param neg        Negation flag (0 or 1).
        /// @param out        Receives pointer to contiguous rule indices (or nullptr).
        /// @param count      Receives candidate count.
        /// @return Nothing.
        void postingsFor(NameId sharedPred, int32_t neg, const int32_t*& out, int32_t& count) const {
            out = nullptr;
            count = 0;
            if (sharedPred <= 0) return;
            const std::size_t slot =
                (static_cast<std::size_t>(sharedPred) << 1) | (neg != 0 ? 1u : 0u);
            if (slot + 1 >= static_cast<std::size_t>(postingOffsetsCount)) return;
            const int32_t begin = postingOffsets[slot];
            const int32_t end = postingOffsets[slot + 1];
            if (end <= begin) return;
            out = postingRuleIds + begin;
            count = end - begin;
        }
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
    /// workers of the parallel phases. Its read-side tables live on lazy
    /// `LbArena`s bound to `staticMemory()` (matching `runMemory()`'s block
    /// size for contiguous `allocLarge` arrays); `history_` and `mailed_`
    /// remain host-only barrier-commit structures never read in Phases 1/2/3.
    class SharedFactStore {
    public:
        /// Maximum distinct theorem-store blocks cached simultaneously.
        static constexpr int32_t kMaxStoreRuleIndexes = 16;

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
        int32_t count() const { return facts_.size(); }

        /// @brief One fact by index.
        ///
        /// @param index The fact's index (0 to `count() - 1`, asserted).
        /// @return The fact.
        const SharedFact& fact(int32_t index) const {
            assert(index >= 0 && index < count() && "SharedFactStore::fact: index out of range");
            return facts_[index];
        }

        /// @brief The rows of the facts that are flat atoms, sorted by
        ///        `JoinRowTable::rowLess`.
        /// @return The first row (nullptr when there is none); each row's
        ///         `source` is its fact's index.
        const JoinRow* sortedRows() const { return sortedCount_ == 0 ? nullptr : sorted_; }

        /// @brief How many rows `sortedRows` holds.
        /// @return The row count.
        int32_t sortedCount() const { return sortedCount_; }

        /// Maximum argument positions the store can keep further sort orders
        /// for: positions `1 .. MAX_ARITY - 1` (position `0` leads the rows'
        /// own sorted order).
        static constexpr int32_t kMaxOrderCount = ExecutionParameters::MAX_ARITY - 1;

        /// @brief How many further sort orders `orders()` currently holds.
        ///
        /// @details Counts active sorted argument positions `1..MAX_ARITY-1`
        ///          that have at least one multi-row predicate slice reaching them.
        /// @return Number of active `JoinRowOrder` entries (`0 <= orderCount() <= kMaxOrderCount`).
        int32_t orderCount() const { return orderCount_; }

        /// @brief The further sort orders of `sortedRows`, one per active
        ///        position from `1` to `MAX_ARITY - 1`.
        ///
        /// @details
        /// A join over the facts finds the candidates of an atom that knows
        /// a later argument by O(1) lookup (`JoinArgRangeTable` on
        /// `orders()[o].argSlots`) instead of walking every fact of the predicate.
        ///
        /// @return `orderCount()` orders over the current rows.
        const JoinRowOrder* orders() const { return orders_; }

        /// @brief Open-addressed O(1) slice table mapping `(nameId, negation, arity)`
        ///        to its contiguous range `[first, last)` in `sortedRows()`.
        ///
        /// @details All `NameId`s stored in this table are positive `mailInterner()`
        ///          identifiers; negative or missing IDs return `nullptr`.
        /// @return Immutable reference to the store's `JoinPredSliceTable`.
        const JoinPredSliceTable& predSlices() const { return predSlices_; }

        /// @brief Open-addressed O(1) lookup table mapping `(sliceId, arg[0])`
        ///        to its contiguous range `[first, last)` in `sortedRows()`.
        ///
        /// @details Built alongside `predSlices()` in `rebuildSorted()`.
        /// @return Immutable reference to the store's argument-0 `JoinArgRangeTable`.
        const JoinArgRangeTable& arg0Index() const { return arg0Index_; }

        /// @brief Number of rows belonging to predicate slice @p sliceId.
        ///
        /// @details Reads the precomputed slice size recorded by `rebuildSorted()`.
        /// @param sliceId Zero-based slice identifier (`0 <= sliceId < predSlices().sliceCount`, asserted).
        /// @return Row count (`>= 1`) of slice @p sliceId in `sortedRows()`.
        int32_t sliceRowCount(int32_t sliceId) const {
            assert(sliceId >= 0 && sliceId < predSlices_.sliceCount && sliceId < sliceRowCountLen_
                && "SharedFactStore::sliceRowCount: sliceId out of range");
            return sliceRowCount_[sliceId];
        }

        /// @brief Slice identifier of stored fact @p factIndex, or `-1` if non-flat.
        ///
        /// @details Returns the O(1) precomputed slice index in `factSliceId_` written by `rebuildSorted()`.
        /// @param factIndex Fact index (`0 <= factIndex < count()`, asserted).
        /// @return Slice index in `[0, predSlices().sliceCount)`, or `-1` for non-flat facts.
        int32_t factSliceId(int32_t factIndex) const {
            assert(factIndex >= 0 && factIndex < count() && factIndex < factSliceIdCount_
                && "SharedFactStore::factSliceId: factIndex out of range");
            return factSliceId_[factIndex];
        }

        /// @brief Dense array mapping each fact index `0..count()-1` to its
        ///        predicate slice id, or `-1` for non-flat facts.
        ///
        /// @details Exposes the contiguous read-only backing buffer for tight `SharedFactIntake` loops.
        /// @return Pointer to `factSliceId_` data (`nullptr` when empty).
        const int32_t* factSliceIds() const {
            return factSliceIdCount_ == 0 ? nullptr : factSliceId_;
        }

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
            const int32_t before = facts_.size();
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

        /// @brief Whether the store holds at least one flat atom fact with `(sharedPred, neg)`.
        /// @param sharedPred Predicate id in `mailInterner()`.
        /// @param neg        Negation flag (0 or 1).
        /// @return True when such a flat fact is in the store.
        bool hasFactPredNeg(NameId sharedPred, int32_t neg) const {
            if (sharedPred <= 0) return false;
            const std::size_t slot =
                (static_cast<std::size_t>(sharedPred) << 1) | (neg != 0 ? 1u : 0u);
            return slot < static_cast<std::size_t>(factPredNegCount_)
                && factPredNegPresent_[slot] != 0;
        }

        /// @brief Total pool blocks currently held by all read-side arenas.
        /// @details Sums the live block counts across `factDataArena_`,
        ///          `sortedIndexArena_`, and every cached `SharedStoreRuleIndex::arena`
        ///          entry so tests and telemetry can verify complete release on `reset()`.
        /// @return Sum of blocks held by `factDataArena_`, `sortedIndexArena_`,
        ///         and every cached `SharedStoreRuleIndex::arena` (0 after `reset()`).
        int64_t readSideBlocksHeld() const;

        /// @brief Whether the store holds any positive non-flat fact.
        /// @return True if `facts_` contains a positive statement that is not a flat atom.
        bool hasNonFlatPositiveFacts() const { return hasNonFlatPos_; }

        /// @brief Whether the store holds any negated non-flat fact.
        /// @return True if `facts_` contains a negated statement that is not a flat atom.
        bool hasNonFlatNegatedFacts() const { return hasNonFlatNeg_; }

        /// @brief Build or refresh the frozen store-rule index for @p storeBlock.
        ///
        /// @param storeBlock Resident theorem-store block whose `joinRules` are indexed.
        /// @return Nothing.
        /// @invariant Single-threaded seam only (`reset` clears all cached indexes).
        void prepareStoreRuleIndex(const Memory& storeBlock);

        /// @brief Look up an up-to-date frozen store-rule index for @p storeBlock.
        ///
        /// @param storeBlock Resident theorem-store block.
        /// @return Pointer to fresh index, or `nullptr` if absent or stale.
        /// @invariant Thread-safe read during parallel Phase 1 after `prepareStoreRuleIndex`.
        const SharedStoreRuleIndex* findStoreRuleIndex(const Memory& storeBlock) const;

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
        LbArena factDataArena_{ &staticMemory() };
        DirtyState factDataDirty_{ DirtyState::Clean };
        PagedVector<SharedFact> facts_{ &factDataArena_, &factDataDirty_ };
        PagedVector<int32_t> factOfTextId_{ &factDataArena_, &factDataDirty_ };   ///< text id -> fact index + 1

        LbArena sortedIndexArena_{ &staticMemory() };
        JoinRow* sorted_ = nullptr;
        int32_t sortedCount_ = 0;
        JoinPredSliceSlot* predSliceSlots_ = nullptr;
        JoinPredSliceTable predSlices_{};
        JoinArgRangeSlot* arg0Slots_ = nullptr;
        JoinArgRangeTable arg0Index_{};
        int32_t* factSliceId_ = nullptr;
        int32_t factSliceIdCount_ = 0;
        int32_t* sliceRowCount_ = nullptr;
        int32_t sliceRowCountLen_ = 0;
        int32_t* orderIndex_[kMaxOrderCount]{};             ///< per order, row numbers of `sorted_`
        JoinArgRangeSlot* orderArgSlots_[kMaxOrderCount]{};
        JoinRowOrder orders_[kMaxOrderCount]{};
        int32_t orderCount_ = 0;
        // CSR offsets indexed by NameId (`[0..factsOfNameCap_]`).
        int32_t* factsOfNameStart_ = nullptr;
        // Max indexed NameId + 1.
        int32_t factsOfNameCap_ = 0;
        // Flat ascending fact indices per NameId.
        int32_t* factsOfNameEntries_ = nullptr;
        int32_t factsOfNameEntriesCount_ = 0;
        uint8_t* factPredNegPresent_ = nullptr;
        int32_t factPredNegCount_ = 0;

        // Host-only barrier-commit structures (never read in Phases 1/2/3).
        std::map<ExpressionWithValidity, std::vector<OriginLine>> history_;
        std::set<ExpressionWithValidity> mailed_;
        bool hasNonFlatPos_ = false;
        bool hasNonFlatNeg_ = false;
        uint64_t rebuildVersion_ = 0;
        SharedStoreRuleIndex storeRuleIndexes_[kMaxStoreRuleIndexes];
        int32_t storeRuleIndexCount_ = 0;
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
