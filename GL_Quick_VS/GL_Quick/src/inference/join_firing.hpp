/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../compiler/definition_expansion.hpp"
#include "join_core.hpp"
#include "hash_rule_evaluator.hpp"
#include "../logical_block/theorem_store.hpp"
#include "../memory_infra/join_rule_store.hpp"
#include "../memory_infra/own_join_rule_index.hpp"

#include <atomic>
#include <cstdint>

namespace gl {

    class Canonicalizer;
    class HashRequestGenerator;

    /// @brief Precomputed per-row metadata on the owner's gen-scratch arena for O(1)
    ///        incremental pruning during Phase 2 join descent and known-head checks.
    struct JoinRowMeta {
        /// Statement scope id.
        NameId validityId = 0;
        /// Statement expression id in block `nameMap`.
        NameId originalId = 0;
        /// Index in `JoinScopeTable` (`-1` on overflow).
        int16_t scopeIdx = 0;
        /// Non-`_if_` projection index in `JoinScopeTable`.
        int16_t nonIfScopeIdx = 0;
        /// `1` when no argument carries an un-enrolled witness iteration.
        uint8_t isPure = 0;
        /// `1` when statement lives in a `_hypo_` scope.
        uint8_t isHypo = 0;
        /// `1` when statement is an anchor at `NameMap::MAIN_ID`.
        uint8_t isMainAnchor = 0;
        /// `1` when statement is an anchor at any scope.
        uint8_t isAnchor = 0;
        /// Distinct secondary witness count (`0xFF` when `> 4`).
        uint8_t secCount = 0;
        /// Copy of `rows.flags[r]`.
        uint8_t flags = 0;
        /// `1` when any argument carries an unchangeable `"u_"` prefix (`s.argUnchangeable[a] != 0`).
        uint8_t hasUnchangeableArg = 0;
        /// `1` when `(originalId, validityId)` is in `body.intLocalEncodedStatementsSet` (incubator mode).
        uint8_t inLocalSet = 0;
        /// `1` when any non-negative statement level is `>= 64` (disables 64-bit `levelMask` fast path).
        uint8_t levelOverflow = 0;
        /// Statement `maxIteration` field.
        int32_t maxIteration = -1;
        /// 64-bit bitmask of non-negative statement levels in `[0, 63]`.
        uint64_t levelMask = 0;
        /// Up to 4 distinct secondary values under `unknownValueOf`.
        NameId sec[4]{};
    };

    /// @brief Precomputed small-scope lookup and compatibility matrices for one block's
    ///        Phase 2 burst.
    ///
    /// @details
    /// Collects `NameMap::MAIN_ID`, all live row scopes, all alive own-rule scopes, and
    /// parents of `_if_` scopes (so `joinFactScopes` outputs stay closed inside the set).
    /// When the scope count exceeds `kMaxFastScopes`, `overflow` is set and join callers
    /// transparently execute `ScopeSyntax::joinFactScopes` and ancestor checks directly.
    struct JoinScopeTable {
        static constexpr int32_t kMaxFastScopes = 128;

        /// @brief Open-addressed slot mapping `scopeId -> compact index`.
        struct MapSlot {
            NameId scopeId = 0;
            int16_t idx = -1;
        };

        /// Dense array of `scopeCount` scopes (`scopes[0] == MAIN_ID`).
        NameId* scopes = nullptr;
        /// `scopeCount * scopeCount`: exact `joinFactScopes` index, or `-1`.
        int16_t* joinMatrix = nullptr;
        /// `scopeCount * scopeCount`: `deeperOf(nonIf(a), nonIf(b))` index, or `-1`.
        int16_t* nonIfJoinMatrix = nullptr;
        /// `scopeCount * scopeCount`: `1` iff `a` is ancestor-or-self of `b`.
        uint8_t* isAncMatrix = nullptr;
        /// Length `scopeCount`: non-`_if_` parent projection index.
        int16_t* nonIfOf = nullptr;
        /// Length `scopeCount`: `1` iff an ancestor is in `intValidityNamesToFilter`.
        uint8_t* scopeFiltered = nullptr;
        /// Length `scopeCount`: `1` iff scope name contains `_orint_`.
        uint8_t* scopeIsOrint = nullptr;
        /// Power-of-two lookup hash table.
        MapSlot* mapSlots = nullptr;
        /// Power-of-two mask (`size - 1`).
        int32_t mapMask = 0;
        /// Number of distinct scopes in `scopes`.
        int32_t scopeCount = 0;
        /// True when distinct scopes exceeded `kMaxFastScopes`.
        bool overflow = false;
        /// True when at least one collected scope is an `_if_` scope.
        bool hasAnyIfScope = false;
        /// When `!overflow && scopeCount <= 64`, bit `t` of `nonIfCompatMask[s]` is `1` iff
        /// `nonIfJoinMatrix[s * scopeCount + t] >= 0` and `scopeFiltered[joined] == 0`.
        uint64_t nonIfCompatMask[64]{};

        /// @brief Look up the compact index of @p scopeId in this table.
        /// @details Returns `-1` when the table overflowed or @p scopeId was not indexed.
        /// @param scopeId Block `NameMap` scope identifier.
        /// @return Index in `[0, scopeCount)`, or `-1`.
        int16_t findIdx(NameId scopeId) const noexcept {
            if (overflow || mapSlots == nullptr || scopeId <= 0) return -1;
            const uint64_t h = JoinPredSliceTable::mixKey(
                static_cast<uint64_t>(static_cast<uint32_t>(scopeId)));
            int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(mapMask));
            while (mapSlots[pos].scopeId != 0) {
                if (mapSlots[pos].scopeId == scopeId) return mapSlots[pos].idx;
                pos = (pos + 1) & mapMask;
            }
            return -1;
        }
    };

    /// @brief The seed rows of one seeded batch and the row flags that make
    ///        a row a seed.
    struct JoinSeeds {
        const JoinRow* rows = nullptr;
        int32_t count = 0;
        uint8_t mask = 0;
        int32_t visitPool = 0;
        JoinPredSliceTable predSlices{};
        JoinArgRangeTable arg0Index{};
    };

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
    /// `orderCount`, each sorted when a premise first reads it (or prebuilt by
    /// `JoinFiring::prebuildOrders` before helper parts join); nullptr and
    /// 0 for rows without them. `flags` also holds `JoinFiring::kRowFrame`
    /// for an anchor row and a typing row and `JoinFiring::kRowUnit` for a
    /// unit fact (`JoinFiring::markUnitRows`); `unitRows` says that some row
    /// carries `kRowUnit`, and `unitAnchorArgs` then holds the
    /// `unitAnchorArgCount` arguments of the block's anchor rows at `main`
    /// (`JoinFiring::ruleNamesAnchorOnly` reads them). Everything rides the
    /// owner's gen-scratch arena.
    struct JoinBlockRows {
        JoinRow* rows = nullptr;
        int32_t count = 0;
        uint8_t* flags = nullptr;
        JoinRowOrder* orders = nullptr;
        int32_t orderCount = 0;
        bool unitRows = false;
        const NameId* unitAnchorArgs = nullptr;
        int32_t unitAnchorArgCount = 0;
    };

    /// @brief What a block's unit laws are read against: its anchor rows.
    ///
    /// @details
    /// `anchorRows` are the block's positive anchor rows at `main`;
    /// `anchorArgs` their arguments without repetition, and `anchorNames`
    /// the same arguments as their class representatives at `main` (an anchor
    /// constant and its copies are one name). `membership` and `equality`
    /// are the block's ids of the predicates `in` and `=` (0 when the block
    /// does not know the name).
    struct JoinUnitFrame {
        static constexpr int32_t kMaxAnchorRows = 16;
        static constexpr int32_t kMaxAnchorArgs = 128;
        NameId membership = 0;
        NameId equality = 0;
        JoinRow anchorRows[kMaxAnchorRows];
        int32_t anchorRowCount = 0;
        NameId anchorArgs[kMaxAnchorArgs];
        NameId anchorNames[kMaxAnchorArgs];
        int32_t anchorArgCount = 0;

        /// @brief The position of a name among the anchor arguments.
        ///
        /// @details
        /// A linear search of the at most `kMaxAnchorArgs` arguments; the
        /// index also addresses `anchorNames`.
        ///
        /// @param id A name of the block.
        /// @return Its index in `anchorArgs`, or -1 when it is no argument
        ///         of an anchor row.
        /// @invariant Pure; reads the frame only.
        int32_t anchorArgIndex(NameId id) const {
            for (int32_t i = 0; i < anchorArgCount; ++i)
                if (anchorArgs[i] == id) return i;
            return -1;
        }

        /// @brief Whether a predicate is the predicate of an anchor row.
        ///
        /// @details
        /// A linear search of the at most `kMaxAnchorRows` rows.
        ///
        /// @param nameId A predicate id of the block.
        /// @return True when some anchor row carries it.
        /// @invariant Pure; reads the frame only.
        bool isAnchorPredicate(NameId nameId) const {
            for (int32_t i = 0; i < anchorRowCount; ++i)
                if (anchorRows[i].nameId == nameId) return true;
            return false;
        }
    };

    /// @brief A rule as the unit facts read it.
    ///
    /// @details
    /// `informative` is the number of the rule's premises that are neither
    /// an anchor atom, nor a typing, nor an equality that fixes a variable
    /// to an anchor argument: 0 for a unit law, 1 for a rule that carries a
    /// unit law over. `premise` is that one premise (`informative` 1) and
    /// `head` the rule's head, both with every variable the anchor or a
    /// fixing equality binds replaced by the anchor argument's name
    /// (`JoinUnitFrame::anchorNames`); the other variables keep the rule's
    /// numbers.
    struct JoinUnitRule {
        int32_t informative = 0;
        JoinAtom premise{};
        JoinAtom head{};
    };

    /// @brief Shared, read-only-once-built Phase 2 join snapshot for one block,
    ///        allowing concurrent helper workers to join chunks dynamically.
    struct JoinPreparedBlock {
        JoinBlockRows rows{};
        const JoinRowMeta* rowMeta = nullptr;
        /// Dense per-row `nonIfScopeIdx` array populated when `!scopeTable.overflow && scopeTable.scopeCount <= 64`.
        const int16_t* rowNonIfIdx = nullptr;
        JoinPredSliceTable predSlices{};
        JoinArgRangeTable arg0Index{};
        JoinExactRowTable exactRowIndex{};
        JoinScopeTable scopeTable{};
        JoinSeeds localSeed{};
        JoinSeeds freshSeed{};
        JoinSeeds mailSeed{};
        const Memory* storeBlock = nullptr;
        StoreSide windowSide{};
        StoreSide cumulativeSide{};
        const uint8_t* ownLocalMarks = nullptr;
        int32_t ownLocalMarkCount = 0;
        const uint8_t* ownFreshMarks = nullptr;
        int32_t ownFreshMarkCount = 0;
        const uint8_t* ownMailMarks = nullptr;
        int32_t ownMailMarkCount = 0;
        const uint8_t* storeWindowMarks = nullptr;
        int32_t storeWindowMarkCount = 0;
        const uint8_t* storeCumMarks = nullptr;
        int32_t storeCumMarkCount = 0;
        /// Per-block NameId bitmask built in `prepareBlock`: bit `0x01` = positive row (or `=`
        /// under `join_reflexivity`), `0x02` = negated row, `0x04` = positive premise core in
        /// `usedAsPremiseCorePairs`, `0x08` = negated premise core. `prepareBlock` also pre-marks
        /// `=` and `"Anchor*"` predicates with `0x0C` so `assertPremiseCoresUsed` avoids repeated
        /// `decodeView` calls.
        const uint8_t* rowPredMarks = nullptr;
        int32_t rowPredMarkCount = 0;
        /// 64-bit Bloom bitmask over present own-block signed predicates (including positive `=` under
        /// `join_reflexivity`), matching `OwnJoinRuleIndex::predBloomBit`.
        uint64_t ownPresentBloom = 0;
        /// Per-store-NameId bitmask built in `prepareBlock`: bit `0x01` = positive row (or `=` under
        /// `join_reflexivity`), `0x02` = negated row in `body`.
        const uint8_t* storeRowPredMarks = nullptr;
        int32_t storeRowPredMarkCount = 0;
        /// 64-bit Bloom bitmask over present store-mapped signed predicates.
        uint64_t storePresentBloom = 0;
        /// Per 64-rule word of `storeBlock->joinRules`, bit `ri` is `1` iff every premise
        /// `(pred, neg, arity)` of rule `ri` is present in `body` (or reflexive `=`) and
        /// `requiresPure` holds when `!anyPureRow && reflexiveNameId == 0`; `nullptr` when
        /// store bitsets are unused.
        const uint64_t* storeEligiblePresent = nullptr;
        /// Length of `storeEligiblePresent` in `uint64_t` words.
        int32_t storeEligibleWordCount = 0;
        /// Per-NameId flag built in `prepareBlock`: `2` when decoded name contains `"u_"`, `1` otherwise, `0` unseen.
        const uint8_t* argHasU = nullptr;
        int32_t argHasUCount = 0;
        bool ordersPrebuilt = false;
        bool anyPureRow = false;
        /// True when any row argument's resolved `NameId` text contains `"u_"`.
        bool anyRowArgHasEmbeddedU = false;
    };

    /// @brief One rule as the join reads it: premise atoms in the block's
    ///        names, the rule data and where the ids of the data live.
    struct JoinRuleView {
        JoinAtom premises[FiringPremises::kMaxPremises];
        /// Pre-resolved `JoinPredSliceSlot*` for each premise against the block's `predSlices`.
        const JoinPredSliceSlot* premSlices[FiringPremises::kMaxPremises]{};
        int32_t premiseCount = 0;
        int32_t variableCount = 0;
        const char* data = nullptr;
        int32_t dataLength = 0;
        int32_t dataOffset = 0;
        const JoinRuleStore* store = nullptr;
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
        /// The record is a plain head rule: neither a marker nor a demand.
        /// False in a new view; `readRule` does not write it, the pool join
        /// sets it for every rule it reads.
        bool headRule = false;
        /// The record is a non-goal admission marker (`lmv.isMarker()` whose
        /// justification is neither `RuleJustification::goalDemand` nor
        /// `RuleJustification::goalBacktrack`). False in a new view; `readRule`
        /// does not write it, the pool join sets it for every rule it reads.
        bool markerRule = false;
        /// The rule is one of the block's own: a record of the block's own
        /// store in the pool of the local or the new local rules, whatever
        /// pool the running batch joins. `readRule` does not set it; the
        /// pool join sets it for every rule it reads.
        bool ownRule = false;
        /// Cached `GatedOrCopyRegistry` index (-1 when not a gated OR copy).
        int32_t gatedEntry = -1;
        /// Cached `BracketLemmaRegistry` membership (`true` when registered).
        bool isBracketRule = false;
        /// Static metadata flags resolved from `LmvBlobView` or `JoinRuleStaticMeta`.
        bool isHeadRule = false;
        bool isDemandRule = false;
        bool isMarkerRule = false;
        bool isGoalNearMiss = false;
        bool requiresPure = false;
        bool isGoalBacktrack = false;
        bool isInductionHypothesis = false;
        bool disintegrationAllowed = true;
        bool allowOrDisintegration = false;
        bool ruleLevelOverflow = false;
        bool usedVarMaskValid = false;
        uint64_t ruleLevelMask = 0;
        uint64_t usedVarMask = 0;
        NameId lmvValidityId = NameMap::MAIN_ID;
        int16_t ruleScopeIdx = 0;
        int16_t ruleNonIfScopeIdx = 0;
    };

    /// @brief Decoded rule-kind and purity classification extracted from an `LmvBlobView`.
    ///
    /// @details Shares the exact rule, marker, goal-backtrack, and purity predicates across
    ///          `JoinFiring::syncRuleIndexMeta` and the `joinPool` fallback path.
    struct JoinRuleLmvFlags {
        bool isHeadRule = false;
        bool isNonGoalMarker = false;
        bool isGoalBacktrack = false;
        bool requiresPure = false;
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
        /// An anchor row or a typing row: no informative premise.
        static constexpr uint8_t kRowFrame = 8;
        /// A unit fact: an instance of a unit pattern of the block.
        static constexpr uint8_t kRowUnit = 16;
        /// The most unit patterns one block has in one burst (asserted).
        static constexpr int32_t kMaxUnitPatterns = 96;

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

        /// @brief Prepare a block's sorted rows, order buffers, seed tables, and
        ///        seeded-predicate masks onto @p prepArena.
        /// @details Materializes `JoinBlockRows` once per burst for @p body so both the owner
        ///          and mid-burst helping workers read a shared lock-free snapshot.
        /// @param body      Read-only logic block being joined.
        /// @param prepArena Owner's generation scratch arena (`popTo` runs after helpers join).
        /// @param out       Prepared block snapshot populated on @p prepArena.
        /// @return Nothing.
        void prepareBlock(const Memory& body, ScratchArena& prepArena, JoinPreparedBlock& out) const;

        /// @brief Eagerly sort any unbuilt further row orders on @p prepared
        ///        before concurrent helpers read @p prepared lock-free.
        /// @details Builds every remaining `JoinRowOrder` on the exclusive owning worker before
        ///          publishing the `InFlightSlot` as open to concurrent helpers.
        /// @param prepared Block snapshot whose order slots are finalized in place.
        /// @return Nothing.
        static void prebuildOrders(JoinPreparedBlock& prepared);

        /// @brief Synchronize structural postings, static metadata, unit-rule candidates, and
        ///        optional exact premise-triple bitsets on @p index from @p store under exclusive
        ///        block ownership.
        ///
        /// @details
        /// Calls `index.sync(store)`, refreshes `gatedEntry` and `isBracketRule` on
        /// existing head rules whenever `GatedOrCopyRegistry::count()` or
        /// `BracketLemmaRegistry::count()` advanced, populates `JoinRuleStaticMeta`
        /// (LMV flags, validity id, registry classifications, and parsed flat head atoms
        /// when structurally flat) and `index.unitCandidateRules()` for every newly
        /// appended rule in @p store, and updates exact per-`(pred, neg, arity)` rule
        /// bitsets via `index.syncBitsets(store)` when @p buildBitsets is true (never-deloaded
        /// theorem store blocks). Zero heap allocation; reads LMV bytes through stack
        /// scratch or worker gen-scratch for blobs larger than 4096 bytes.
        ///
        /// @param index        Derived `OwnJoinRuleIndex` to synchronize.
        /// @param store        Source `JoinRuleStore` whose records are indexed.
        /// @param names        `NameMap` of @p store's owning block.
        /// @param ruleIn       `ValueInterner` of @p store's data string ids.
        /// @param buildBitsets True to build/refresh exact `(pred, neg, arity)` rule bitsets.
        /// @return Nothing.
        /// @invariant Call only under exclusive block ownership (`WorkerOwned` claim in
        ///            `Prover::performElemPhase1`) or single-threaded `TheoremStore::syncJoinRuleIndexes`;
        ///            Phase 2 reads @p index read-only.
        /// @see OwnJoinRuleIndex, JoinRuleStaticMeta.
        static void syncRuleIndexMeta(OwnJoinRuleIndex& index, const JoinRuleStore& store,
                                      const NameMap& names, const ValueInterner& ruleIn,
                                      bool buildBitsets = false);

        /// @brief Fire a block's rules using an already-prepared @p prepared
        ///        snapshot and @p coreId's per-worker gen-scratch arena.
        /// @details Claims chunks dynamically from @p chunkClaims (or runs the whole block
        ///          when @p chunkClaims is null), firing `onChunkAdvance` when advancing chunks.
        /// @param body              Read-only logic block being joined.
        /// @param prepared          Pre-built immutable row/order/seed snapshot.
        /// @param coreId            Executing worker's scratch slot.
        /// @param sealedPages       Task's output `SealedPageSet` receiving firing records.
        /// @param doomLine          Shared atomic minimum `(chunk, ordinal)` termination line.
        /// @param chunkClaims       Shared chunk counter for helpers/owner, or `nullptr`.
        /// @param ordinal           Part ordinal among cooperating workers.
        /// @param onChunkAdvance    Optional callback invoked on owner chunk advancement.
        /// @param onChunkAdvanceCtx Opaque context pointer passed to @p onChunkAdvance.
        /// @return Number of binding steps attempted by this part.
        int64_t firePreparedBlock(const Memory& body, const JoinPreparedBlock& prepared,
                                  unsigned coreId, SealedPageSet& sealedPages,
                                  std::atomic<int64_t>& doomLine,
                                  std::atomic<int64_t>* chunkClaims = nullptr,
                                  int32_t ordinal = 0,
                                  void (*onChunkAdvance)(void*) = nullptr,
                                  void* onChunkAdvanceCtx = nullptr);

        /// @brief The steps of one chunk of a block's join (`fireBlock`).
        ///
        /// @details
        /// Finer chunks (32 steps) let idle workers join long blocks mid-burst
        /// without uneven chunk tails.
        static constexpr int64_t kJoinChunkSteps = 32;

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
        /// a fixed name keeps any `"u_"` substring after stripping one leading
        /// `u_`, or the predicate or a fixed name is not in @p names: no row
        /// of the block then has the head's content.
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
        /// `maxNumberFilteredStatements` statements: when the block holds more
        /// statements than that window, `main`-scope rows are collected first
        /// (in statement order) and non-`main` rows fill the remainder (in
        /// statement order), so speculative sub-scopes cannot evict `main`
        /// facts. The flags come from the block's local, new local and mail lists,
        /// matched by statement key.
        ///
        /// @param body     The block.
        /// @param genArena The worker's gen-scratch arena (rows and flags).
        /// @param out      Receives the rows.
        void buildRows(const Memory& body, ScratchArena& genArena, JoinBlockRows& out) const;

        /// @brief Read a rule as a unit law or as a rule that carries a unit
        ///        law over.
        ///
        /// @details
        /// A premise is a frame premise when it is positive and is an anchor
        /// atom (its predicate is an anchor row's; its variables take that
        /// row's arguments), a typing `(in[v,S])` with S an anchor argument,
        /// or an equality `(=[v,c])` or `(=[c,v])` of a variable not bound so
        /// far with an anchor argument c (the variable takes c). Every other
        /// premise is informative. The rule is read when it has no
        /// informative premise or one positive informative premise, its head
        /// is a positive atom that is no typing, no equality and no anchor
        /// atom, every fixed name of the head and of the informative premise
        /// is an anchor argument, and every variable of the head that no
        /// frame premise binds has a typing premise or stands in the
        /// informative premise. A rule that names an object of the block
        /// other than the anchor's is no law for every object, and a rule
        /// without an informative premise whose head holds no variable
        /// states a fact of the anchor's constants: neither is read.
        ///
        /// @param premises     The rule's premises, names in the block's ids.
        /// @param premiseCount Their number (1 to `FiringPremises::kMaxPremises`).
        /// @param head         The rule's head atom (`readHeadAtom`).
        /// @param frame        The block's anchor rows.
        /// @param out          Receives the rule as read.
        /// @return True when the rule is read; false for every other rule.
        /// @invariant Pure; reads its arguments only.
        /// @see markUnitRows, unitPatternOfRule.
        static bool readUnitRule(const JoinAtom* premises, int32_t premiseCount, const JoinAtom& head,
                                 const JoinUnitFrame& frame, JoinUnitRule& out);

        /// @brief Number a unit pattern's variables by their first occurrence.
        ///
        /// @details
        /// Two patterns that differ only in their variables' numbers become
        /// equal byte for byte, so a pattern is found again by comparison.
        ///
        /// @param pattern The pattern; its variables are renumbered from 0.
        /// @return Nothing.
        /// @invariant Pure; writes @p pattern only.
        static void canonicalUnitPattern(JoinAtom& pattern);

        /// @brief The unit pattern a rule with one informative premise gives
        ///        from a unit pattern.
        ///
        /// @details
        /// The rule's premise must hold for every instance of the pattern:
        /// same predicate and arity; a fixed name of the premise meets the
        /// same fixed name of the pattern; a variable of the premise takes
        /// the pattern's argument at its position, the same one at every
        /// position it stands. The result is the rule's head under that
        /// assignment; a head variable the premise does not hold (a typed
        /// variable of the rule) is a variable of the result. The result is
        /// numbered by `canonicalUnitPattern`.
        ///
        /// @param pattern A unit pattern (numbered by `canonicalUnitPattern`).
        /// @param rule    A rule read with one informative premise (asserted).
        /// @param out     Receives the pattern of the rule's head.
        /// @return True when the premise holds for every instance of
        ///         @p pattern.
        /// @invariant Pure; reads its arguments only.
        /// @see readUnitRule, markUnitRows.
        static bool unitPatternOfRule(const JoinAtom& pattern, const JoinUnitRule& rule, JoinAtom& out);

        /// @brief Whether a row is an instance of a unit pattern.
        ///
        /// @details
        /// The caller has compared predicate, sign and arity. Names are
        /// compared as class representatives of one scope (`markUnitRows`
        /// takes the row's): a fixed name of the pattern meets its own name,
        /// and one variable of the pattern takes one name at every position
        /// it stands.
        ///
        /// @param pattern   A unit pattern (numbered by `canonicalUnitPattern`).
        /// @param arguments The row's arguments as representatives.
        /// @param fixed     Per position of a fixed name of the pattern, that
        ///                  name's representative.
        /// @return True when the row is an instance of the pattern.
        /// @invariant Pure; reads its arguments only.
        static bool rowIsUnitFact(const JoinAtom& pattern, const NameId* arguments, const NameId* fixed);

        /// @brief Whether a rule names no object but the anchor's.
        ///
        /// @details
        /// A rule that names only arguments of the block's anchor rows holds
        /// for every typed object: fired on unit facts alone it gives an
        /// instance of a law again. A rule that names another object of the
        /// block (a premise variable, a witness, a set of the block) is the
        /// block's own knowledge, and its firing on unit facts says
        /// something about that object. The fixed names of the premise
        /// atoms are read as ids. The head is read as text, so a head that
        /// is no flat atom is read too: every argument token `u_<name>` is
        /// a fixed name (a repeated prefix is one prefix, as the firing
        /// reads it). A name the block does not hold is no object of the
        /// block.
        ///
        /// @param premises       The rule's premise atoms in the block's names.
        /// @param premiseCount   Their number.
        /// @param headText       The rule's head as the rule data holds it.
        /// @param names          The block's name map.
        /// @param anchorArgs     The arguments of the block's anchor rows at
        ///                       `main` (`JoinBlockRows::unitAnchorArgs`).
        /// @param anchorArgCount Their number.
        /// @return True when every fixed name of the premises, and every
        ///         fixed name of the head that the block holds, is an
        ///         anchor argument.
        /// @invariant Pure; reads its arguments only.
        static bool ruleNamesAnchorOnly(const JoinAtom* premises, int32_t premiseCount, const StrSpan& headText,
                                        const NameMap& names, const NameId* anchorArgs, int32_t anchorArgCount);

        /// @brief Whether a complete binding of a head rule or non-goal marker
        ///        stands on unit facts alone.
        ///
        /// @details
        /// True when the record is a plain head rule (`JoinRuleView::headRule`)
        /// or a non-goal admission marker (`JoinRuleView::markerRule`:
        /// `ordis2Demand`, `goalDemand`, and `goalBacktrack` records are never
        /// refused) and its informative premise rows (no `kRowFrame`; a premise
        /// read by reflexivity is no row) are two or more and all carry
        /// `kRowUnit`. `BlockJoin::complete` leaves such a binding unfired when
        /// the rule also names no object but the anchor's (`ruleNamesAnchorOnly`).
        ///
        /// @param rule  The rule being joined.
        /// @param rowOf Per premise, its row's index in the block rows, or
        ///              `kJoinReflexiveRow`.
        /// @param rows  The block's rows with their flags (`markUnitRows`).
        /// @return True when the binding stands on unit facts alone.
        /// @invariant Pure; reads its arguments only.
        /// @see D-1147.
        static bool unitFactsAlone(const JoinRuleView& rule, const int32_t* rowOf, const JoinBlockRows& rows);

        /// @brief Flag the anchor rows, the typing rows and the unit facts of
        ///        a block's rows.
        ///
        /// @details
        /// With `ProverParameters::unit_facts_alone_fire_nothing` off
        /// nothing is flagged; without an anchor row at `main` no row gets
        /// `kRowUnit`. Otherwise:
        /// 1. Every positive anchor row and every positive typing row
        ///    `(in[x,S])` with S an argument of an anchor row at `main` gets
        ///    `kRowFrame`.
        /// 2. The block's unit patterns are collected: the heads of the unit
        ///    laws among the block's own rules at `main` and the theorems
        ///    of its store that the block may fire (`readUnitRule` with no
        ///    informative premise), then, until nothing new appears, what
        ///    the rules with one informative premise give from the patterns
        ///    found so far (`unitPatternOfRule`). Marker and demand records
        ///    are no rules of this reading. A block has at most
        ///    `kMaxUnitPatterns` patterns (asserted).
        /// 3. Every positive row that is no frame row and is an instance of
        ///    a pattern (`rowIsUnitFact`) gets `kRowUnit`. The row's names
        ///    and the pattern's fixed names are read as class representatives
        ///    at the row's scope: a row in a case is judged by what the case
        ///    knows.
        /// Nothing is kept between bursts: the patterns are read from the
        /// rules of the burst.
        ///
        /// @param body           The block (read-only, phase 2).
        /// @param storeBlock     The block's store block, or nullptr.
        /// @param cumulativeSide The store side of all theorems the block
        ///                       may fire.
        /// @param arena          The owner's gen-scratch arena: the anchor
        ///                       arguments stay on it for the burst
        ///                       (`JoinBlockRows::unitAnchorArgs`), the
        ///                       scratch is rewound before the return.
        /// @param rows           The block's rows (`buildRows`); their flags,
        ///                       `unitRows` and the anchor arguments are
        ///                       written.
        /// @return Nothing.
        /// @see unitFactsAlone (the firing gate that reads the flags),
        ///      D-1147.
        void markUnitRows(const Memory& body, const Memory* storeBlock, const StoreSide& cumulativeSide,
                          ScratchArena& arena, JoinBlockRows& rows) const;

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
        /// @param record     The record: a rule with premises (asserted).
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

        /// @brief Allocate an aligned typed array of @p count elements from @p arena.
        ///
        /// @details Asserts positive count and byte-size bounds before bumping and resolving on
        ///          @p arena, replacing repeated cast-resolve-alloc boilerplate.
        ///
        /// @tparam T    Element type to allocate.
        /// @param arena Scratch arena owning the allocation.
        /// @param count Number of elements (`> 0`).
        /// @return Resolved non-null pointer to @p count elements of `T`.
        /// @invariant Zero heap allocation; asserts bounds on entry.
        template <typename T>
        GL_FORCEINLINE static T* allocScratchArray(ScratchArena& arena, int32_t count) {
            assert(count > 0 && count <= INT32_MAX / static_cast<int32_t>(sizeof(T))
                && "JoinFiring::allocScratchArray: count outside arena byte bounds");
            return reinterpret_cast<T*>(arena.resolve(arena.alloc(
                count * static_cast<int32_t>(sizeof(T)),
                static_cast<int32_t>(alignof(T)))));
        }

        /// @brief Allocate a zero-initialized aligned typed array of @p count elements from @p arena.
        ///
        /// @details Allocates via `allocScratchArray<T>` and clears all bytes with `std::memset`.
        ///
        /// @tparam T    Trivially zero-initializable element type.
        /// @param arena Scratch arena owning the allocation.
        /// @param count Number of elements (`> 0`).
        /// @return Resolved non-null pointer to @p count zeroed elements of `T`.
        /// @invariant Zero heap allocation; asserts bounds on entry.
        template <typename T>
        GL_FORCEINLINE static T* allocZeroedScratchArray(ScratchArena& arena, int32_t count) {
            T* pointer = allocScratchArray<T>(arena, count);
            std::memset(pointer, 0, static_cast<std::size_t>(count) * sizeof(T));
            return pointer;
        }

        /// @brief Compute the power-of-two open-addressed table capacity for @p entryCount entries.
        ///
        /// @details Returns the smallest power of two at least `16` and at least `entryCount * 2`
        ///          so linear-probed scratch tables keep load factor at or below 0.5.
        ///
        /// @param entryCount Expected distinct entry count (`>= 0`, `<= 1 << 29`).
        /// @return Power-of-two slot capacity fitting signed `int32_t`.
        /// @invariant Pure; asserts non-negative and overflow-safe range.
        GL_FORCEINLINE static int32_t nextHashTableCapacity(int32_t entryCount) noexcept {
            assert(entryCount >= 0 && entryCount <= (1 << 29)
                && "JoinFiring::nextHashTableCapacity: entry count out of range");
            int32_t capacity = 16;
            while (capacity < entryCount * 2) capacity <<= 1;
            return capacity;
        }

        /// @brief Allocate a lazy `storeNameId -> blockNameId` cache initialized to `-1` on @p arena.
        ///
        /// @details Sets @p countOut to `storeNames.nameCount() + 1` and fills every slot with `-1`.
        ///
        /// @param storeNames Theorem store `NameMap` defining the id range.
        /// @param arena      Scratch arena owning the cache array.
        /// @param countOut   Receives the allocated cache length.
        /// @return Resolved pointer to the `-1`-initialized cache array.
        /// @invariant Zero heap allocation.
        GL_FORCEINLINE static int32_t* allocStoreToBlockCache(const NameMap& storeNames,
                                                              ScratchArena& arena, int32_t& countOut) {
            countOut = storeNames.nameCount() + 1;
            int32_t* cache = allocScratchArray<int32_t>(arena, countOut);
            std::fill_n(cache, countOut, -1);
            return cache;
        }

        /// @brief Translate one theorem-store `NameId` into @p blockNames using a lazy cache array.
        ///
        /// @details Looks up `storeNames.decodeView(storeId)` without minting on first access and
        ///          caches the resulting id (including `0` for absent names) in @p storeToBlock.
        ///
        /// @param storeId           Positive name id in @p storeNames.
        /// @param storeNames        Source theorem-store `NameMap`.
        /// @param blockNames        Target firing block `NameMap`.
        /// @param storeToBlock      Lazy cache array filled with `-1`.
        /// @param storeToBlockCount Length of @p storeToBlock.
        /// @return Corresponding id in @p blockNames, or `0` when absent.
        /// @invariant Asserts range preconditions; zero heap allocation.
        GL_FORCEINLINE static NameId resolveCachedStoreName(NameId storeId, const NameMap& storeNames,
                                                            const NameMap& blockNames,
                                                            int32_t* storeToBlock,
                                                            int32_t storeToBlockCount) {
            assert(storeToBlock != nullptr && storeId > 0 && storeId < storeToBlockCount
                && "JoinFiring::resolveCachedStoreName: store name id out of range");
            int32_t cached = storeToBlock[storeId];
            if (cached < 0) {
                cached = blockNames.lookup(storeNames.decodeView(storeId));
                storeToBlock[storeId] = cached;
            }
            return cached;
        }

        /// @brief Translate or validate one `JoinAtom`'s predicate and fixed arguments into @p blockNames.
        ///
        /// @details When @p storeNames is non-null, maps `atom.nameId` and every fixed `atom.fixedId[a]`
        ///          through `resolveCachedStoreName`, returning `false` if any name is absent. When
        ///          @p storeNames is null, checks that `atom.nameId` and every fixed argument are nonzero.
        ///
        /// @param atom              Atom updated in place when translating from a theorem store.
        /// @param storeNames        Source store `NameMap`, or `nullptr` for the block's own store.
        /// @param blockNames        Target block `NameMap`.
        /// @param storeToBlock      Lazy translation cache when @p storeNames is non-null.
        /// @param storeToBlockCount Length of @p storeToBlock.
        /// @return True when all predicate and fixed names are present in @p blockNames.
        /// @invariant Zero heap allocation.
        GL_FORCEINLINE static bool translateJoinAtomToBlock(JoinAtom& atom, const NameMap* storeNames,
                                                            const NameMap& blockNames,
                                                            int32_t* storeToBlock,
                                                            int32_t storeToBlockCount) {
            if (storeNames != nullptr) {
                const NameId predicateId = resolveCachedStoreName(
                    atom.nameId, *storeNames, blockNames, storeToBlock, storeToBlockCount);
                if (predicateId == 0) return false;
                atom.nameId = predicateId;
                for (int32_t slot = 0; slot < atom.arity; ++slot) {
                    if (atom.variable[slot] < 0) {
                        const NameId fixedId = resolveCachedStoreName(
                            atom.fixedId[slot], *storeNames, blockNames, storeToBlock, storeToBlockCount);
                        if (fixedId == 0) return false;
                        atom.fixedId[slot] = fixedId;
                    }
                }
                return true;
            }
            if (atom.nameId == 0) return false;
            for (int32_t slot = 0; slot < atom.arity; ++slot) {
                if (atom.variable[slot] < 0 && atom.fixedId[slot] == 0) return false;
            }
            return true;
        }

        /// @brief Classify an `LmvBlobView` record into head, marker, goal-backtrack, and purity flags.
        ///
        /// @details Centralizes the justification classification shared by `syncRuleIndexMeta` and
        ///          the unindexed `joinPool` fallback path.
        ///
        /// @param lmv Decoded rule blob view.
        /// @return Populated `JoinRuleLmvFlags`.
        /// @invariant Pure; reads @p lmv only.
        GL_FORCEINLINE static JoinRuleLmvFlags classifyJoinRuleLmv(const LmvBlobView& lmv) noexcept {
            const RuleJustification justification = lmv.justification();
            const bool ordis2Demand = lmv.ordis2Demand();
            const bool marker = !ordis2Demand && lmv.isMarker();
            const bool headRule = !ordis2Demand && !marker;
            JoinRuleLmvFlags flags;
            flags.isHeadRule = headRule;
            flags.isNonGoalMarker = marker
                && justification != RuleJustification::goalDemand
                && justification != RuleJustification::goalBacktrack;
            flags.isGoalBacktrack = ordis2Demand && (justification == RuleJustification::goalBacktrack);
            flags.requiresPure = ordis2Demand
                ? (justification != RuleJustification::integration
                   && justification != RuleJustification::goalDemand
                   && justification != RuleJustification::goalBacktrack)
                : (marker ? (justification != RuleJustification::goalDemand) : false);
            return flags;
        }

        /// @brief Classify and pre-parse a candidate flat rule head against @p names.
        ///
        /// @details Returns `0` when @p text is non-flat or a fixed token retains any `"u_"`
        ///          substring after stripping one leading `u_`, `1` when flat and every name
        ///          resolved in @p names (populating @p out), and `2` when structurally flat
        ///          but a predicate or fixed name is absent (resetting @p out).
        ///
        /// @param text          Rule head template string.
        /// @param names         Name map used for non-minting resolution.
        /// @param variableCount Rule variable count.
        /// @param out           Receives parsed `JoinAtom` when return value is `1`.
        /// @return Parse status code (`0`, `1`, or `2`).
        /// @invariant Pure; reads @p names only.
        /// @see readHeadAtom, syncRuleIndexMeta.
        static uint8_t classifyHeadAtom(const StrSpan& text, const NameMap& names,
                                        int32_t variableCount, JoinAtom& out);

        /// @brief Record predicate presence in a block or store byte mask and 64-bit Bloom filter.
        ///
        /// @details Sets bit `0x02` for negated or `0x01` for positive predicates and ORs the
        ///          corresponding `OwnJoinRuleIndex::predBloomBit`.
        ///
        /// @param predicateId Positive predicate `NameId`.
        /// @param negation    Nonzero when negated.
        /// @param marks       Byte mask array updated in place.
        /// @param markCount   Length of @p marks.
        /// @param bloom       64-bit Bloom mask updated in place.
        /// @return Nothing.
        /// @invariant Asserts pointer and id bounds; zero allocation.
        GL_FORCEINLINE static void markPredicatePresence(NameId predicateId, int32_t negation,
                                                         uint8_t* marks, int32_t markCount,
                                                         uint64_t& bloom) noexcept {
            assert(marks != nullptr && predicateId > 0 && predicateId < markCount
                && "JoinFiring::markPredicatePresence: predicate id out of range");
            marks[predicateId] = static_cast<uint8_t>(
                marks[predicateId] | (negation != 0 ? uint8_t{ 0x02 } : uint8_t{ 0x01 }));
            bloom |= OwnJoinRuleIndex::predBloomBit(predicateId, negation);
        }

        /// @brief Decide whether an already-known `main`-scope head must still fire.
        ///
        /// @details Retains a known `main` head when it is the sole goal in `intToBeProved`,
        ///          or when the block is primed for contradiction or part of recursion and the
        ///          head's negation is known at `main`. Touches worker string scratch and
        ///          `decodeView` only when entering the contradiction or recursion branch.
        ///
        /// @param body     Firing logic block (read-only).
        /// @param headId   Known `NameId` of the head in `body.nameMap`, or `0` if not yet interned.
        /// @param headText Preformatted head text span (may be empty when @p headId is nonzero).
        /// @param coreId   Worker slot selecting string scratch when negating.
        /// @return True when the known head must not be dropped.
        /// @invariant Asserts at least one of @p headId or @p headText is supplied; zero heap.
        GL_FORCEINLINE static bool mainKnownHeadMustBeKept(const Memory& body, NameId headId,
                                                           const StrSpan& headText, unsigned coreId) {
            assert((headId != 0 || headText.len > 0)
                && "JoinFiring::mainKnownHeadMustBeKept: headId or headText required");
            if (headId != 0 && body.intToBeProved.count() == 1
                && body.intToBeProved.lookup(packStatementKey(headId, NameMap::MAIN_ID)) != 0) {
                return true;
            }
            if (body.primedForContradiction || body.isPartOfRecursion) {
                ScratchArena& scratchArena = scratchArenas().forSlot(coreId);
                ScratchScope negationScope(scratchArena);
                const StrSpan text = headText.len > 0 ? headText : body.nameMap.decodeView(headId);
                const NameId negationId = body.nameMap.lookup(
                    gl::DefinitionExpansion::negateScratch(scratchArena, text));
                return negationId != 0
                    && body.intKnownStatements.find(
                        StatementKey{ negationId, NameMap::MAIN_ID }) != nullptr;
            }
            return false;
        }

        /// @brief Raise @p variableLimit past every variable slot referenced by @p atom.
        ///
        /// @details Scans all `atom.arity` slots, ignoring fixed arguments (`variable[slot] < 0`),
        ///          and updates @p variableLimit to at least `atom.variable[slot] + 1`.
        ///
        /// @param atom          Atom whose argument slots are scanned.
        /// @param variableLimit Running upper bound (`maxVariableIndex + 1`).
        /// @return Nothing.
        /// @invariant Pure.
        GL_FORCEINLINE static void noteAtomVariableLimit(const JoinAtom& atom, int32_t& variableLimit) noexcept {
            for (int32_t slot = 0; slot < atom.arity; ++slot) {
                if (atom.variable[slot] >= variableLimit) variableLimit = atom.variable[slot] + 1;
            }
        }

        /// @brief Find the exclusive end index of the contiguous `(nameId, negation, arity)` slice at @p start.
        ///
        /// @details Advances from `start + 1` through rows sorted by `JoinRowTable::rowLess` until
        ///          predicate id, negation flag, or arity differs from `rows[start]`, or @p count is reached.
        ///
        /// @param rows  Sorted row array.
        /// @param count Total row count.
        /// @param start Inclusive start index (`0 <= start < count`).
        /// @return Exclusive end index in `[start + 1, count]`.
        /// @invariant Pure; asserts index bounds.
        GL_FORCEINLINE static int32_t findPredicateSliceEnd(const JoinRow* rows, int32_t count,
                                                            int32_t start) noexcept {
            assert(rows != nullptr && start >= 0 && start < count
                && "JoinFiring::findPredicateSliceEnd: start out of range");
            const JoinRow& representative = rows[start];
            int32_t sliceEnd = start + 1;
            while (sliceEnd < count && rows[sliceEnd].nameId == representative.nameId
                   && rows[sliceEnd].negation == representative.negation
                   && rows[sliceEnd].arity == representative.arity) {
                ++sliceEnd;
            }
            return sliceEnd;
        }

        /// @brief Find the exclusive end index of the contiguous equal-content row run at @p start.
        ///
        /// @details Advances from `start + 1` through rows sorted by `JoinRowTable::rowLess` while
        ///          `JoinRowTable::sameContent(rows[start], rows[runEnd])` holds, ignoring `source`.
        ///
        /// @param rows  Sorted row array.
        /// @param count Total row count.
        /// @param start Inclusive start index (`0 <= start < count`).
        /// @return Exclusive end index in `[start + 1, count]`.
        /// @invariant Pure; asserts index bounds.
        GL_FORCEINLINE static int32_t findSameContentEnd(const JoinRow* rows, int32_t count,
                                                         int32_t start) noexcept {
            assert(rows != nullptr && start >= 0 && start < count
                && "JoinFiring::findSameContentEnd: start out of range");
            int32_t runEnd = start + 1;
            while (runEnd < count && JoinRowTable::sameContent(rows[start], rows[runEnd])) ++runEnd;
            return runEnd;
        }

    private:
        const ProverParameters& parameters;
        HashRuleEvaluator& evaluator;
        const Canonicalizer& canonicalizer;
        const HashRequestGenerator& requestGates;
    };

} // namespace gl
