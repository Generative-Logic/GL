/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../memory_infra/theorem_store_ids.hpp"

namespace gl {

class LbStore;
class StatementMemory;
class IntegrationProcessor;
class HashRuleInstaller;

/// @brief One captured disintegration history row for a closed theorem compact at main.
struct PreOrigin {
    int32_t exprId = 0;        ///< Expression text id in `ArrivalCatalog::textTable`.
    uint8_t tag = 0;           ///< `OriginTag` code.
    uint8_t toMailOut = 0;     ///< Nonzero when `addMailOutOrigin` was also written.
    int32_t depBegin = 0;      ///< Start index into `ArrivalCatalog::originDepExprIds`.
    int32_t depCount = 0;      ///< Dependency count at main.
};

/// @brief One multiplied copy of a normal rule expanded from a closed theorem compact.
struct PreCopy {
    int32_t copyTextId = 0;          ///< Copy implication text id in `ArrivalCatalog::textTable`.
    int32_t premBegin = 0;           ///< Start index into `ArrivalCatalog::premiseAtomIds`.
    int32_t premCount = 0;           ///< Number of premises in this copy.
    int32_t headId = 0;              ///< Copy head atom id in `ArrivalCatalog::textTable`.
    int32_t normPremId = 0;          ///< Pre-normalized composition premise id (0 when unneeded).
    int32_t normHeadId = 0;          ///< Pre-normalized composition head id (0 when unneeded).
    int32_t headSigCoreId = 0;       ///< Normalized head universal core id (0 when unneeded).
    int32_t headSigArityNeg = 0;     ///< `2 * arity + (neg ? 1 : 0)` for `store.heads`.
    int32_t premSigCoreId = 0;       ///< Normalized sole premise universal core id (0 when unneeded).
    uint8_t hasAdmissionDemand = 0;  ///< Nonzero when `updateAdmissionMap` may file a single-marker demand.
};

/// @brief One expanded implication rule of a closed theorem compact at main.
struct PreRule {
    int32_t ruleTextId = 0;       ///< Unmultiplied expanded rule text id in `ArrivalCatalog::textTable`.
    int32_t copyBegin = 0;        ///< Start index into `ArrivalCatalog::copies`.
    int32_t copyCount = 0;        ///< Multiplied copy count (`0` for deferred/gated/bracket rules).
    int32_t coreBegin = 0;        ///< Start index into `ArrivalCatalog::premiseCoreIds`.
    int32_t coreCount = 0;        ///< Deduplicated premise core count in first-occurrence order.
    int32_t gatedCopyBegin = 0;   ///< Start index into `ArrivalCatalog::gatedCopyIds`.
    int32_t gatedCopyCount = 0;   ///< Prebuilt gated OR copy count when `orHeadGated != 0`.
    uint8_t demandBuilt = 0;      ///< Nonzero when `RejectedSourceReplay::deferDemandBuiltRule` claimed the rule.
    uint8_t orHeadGated = 0;      ///< Nonzero when `RejectedSourceReplay::gatesOrHeadedRule` claimed the rule.
    uint8_t bracketLemma = 0;     ///< Nonzero when `BracketOpeningProcessor::recordBracketLemma >= 0`.
};

/// @brief Precompiled arrival plan for one closed theorem compact `(implication<N>[])` at main.
struct CompactArrivalPlan {
    int32_t compactCoreId = 0;       ///< Predicate core name id (`implication<N>`) in `ArrivalCatalog::textTable`.
    int32_t segment = 0;             ///< Store segment in which this compact arrived.
    uint8_t pubTagCode = 0;          ///< `OriginTag + 1`, or 0 until `notePublicationTag`.
    uint8_t usable = 0;              ///< Nonzero when safe for the direct arrival door path.
    uint8_t hasAnchorContext = 0;    ///< Nonzero when stream store had `anchorContext != nullptr`.
    uint8_t hasDisintOrigins = 0;    ///< Nonzero when disintegration history rows were captured.
    uint8_t pureStoreOnly = 0;       ///< Nonzero when every rule is normal multi-premise with no admission demand (carrier-free arrival eligible when `!trackHistory` in join mode).
    int32_t originBegin = 0;         ///< Start index into `ArrivalCatalog::origins`.
    int32_t originCount = 0;         ///< Captured disintegration history row count.
    int32_t ruleBegin = 0;           ///< Start index into `ArrivalCatalog::rules`.
    int32_t ruleCount = 0;           ///< Expanded implication rule count.
    int32_t capturedSupportingCount = 0;          ///< Entity `supportingImplications.size()` at install time.
    int32_t capturedComposedSupportingCount = 0;  ///< Entity `composedSupportingImplications.size()` at install time.
    int32_t capturedContrapositiveCount = 0;      ///< Entity `contrapositives.size()` at install time.
};

/// @brief Arena-backed precompiled closed-theorem arrival catalog for one stream store block.
/// @details Owned by a stream's `TheoremStore` state on the store block's never-deloaded
/// pages (`lbMemory.manager`), read-only during parallel proof bursts, and released before
/// store block teardown.
struct ArrivalCatalog {
    ColdStringTable textTable;
    PagedVector<int32_t> originDepExprIds;
    PagedVector<PreOrigin> origins;
    PagedVector<int32_t> premiseAtomIds;
    PagedVector<PreCopy> copies;
    PagedVector<int32_t> premiseCoreIds;
    PagedVector<int32_t> gatedCopyIds;
    PagedVector<PreRule> rules;
    PagedVector<CompactArrivalPlan> plans;
    ColdHashMap<PodKeyStore<NameId>, int32_t> compactToPlan;

    /// @brief Bind catalog columns to a never-deloaded store block's arena.
    /// @param block Stream store block whose pages outlive the catalog.
    /// @return Empty arrival catalog.
    explicit ArrivalCatalog(Memory& block)
        : textTable(&block.lbMemory.manager, &block.lbMemory.dirty),
          originDepExprIds(&block.lbMemory.manager, &block.lbMemory.dirty),
          origins(&block.lbMemory.manager, &block.lbMemory.dirty),
          premiseAtomIds(&block.lbMemory.manager, &block.lbMemory.dirty),
          copies(&block.lbMemory.manager, &block.lbMemory.dirty),
          premiseCoreIds(&block.lbMemory.manager, &block.lbMemory.dirty),
          gatedCopyIds(&block.lbMemory.manager, &block.lbMemory.dirty),
          rules(&block.lbMemory.manager, &block.lbMemory.dirty),
          plans(&block.lbMemory.manager, &block.lbMemory.dirty),
          compactToPlan(&block.lbMemory.manager, &block.lbMemory.dirty) {}

    /// @brief Decode an interned catalog string by id.
    /// @param id Positive id minted into `textTable`.
    /// @return Zero-copy span over the store block's persistent bytes.
    StrSpan text(int32_t id) const { return textTable.view(id); }

    /// @brief Release cold hash index and string table before store block teardown.
    /// @return Nothing.
    void release() {
        compactToPlan.release();
        textTable.release();
    }
};

/// @brief Single-lookup result returned by `TheoremStore::lookupArrivalPlan`.
struct CompactArrivalLookup {
    const ArrivalCatalog* catalog = nullptr;
    int32_t planIndex = -1;
    bool withdrawn = false;

    /// @brief Read the matched plan, or nullptr on a miss.
    /// @return Pointer into `catalog->plans`, or nullptr.
    const CompactArrivalPlan* plan() const {
        return (catalog != nullptr && planIndex >= 0) ? &catalog->plans[planIndex] : nullptr;
    }
};

/// @brief Single-threaded capture state active only during `TheoremStore::install`.
struct StoreArrivalCapture {
    ArrivalCatalog* catalog = nullptr;
    StrSpan compact{};
    int32_t originBegin = 0;
    int32_t ruleBegin = 0;
    int32_t installSegment = 0;
    PagedVector<int32_t>* unaryRuleSegments = nullptr;
    PagedVector<int32_t>* unaryRuleLatestSegments = nullptr;
    PagedVector<int32_t>* unarySourceSegments = nullptr;
    PagedVector<int32_t>* unarySourceLatestSegments = nullptr;
    int32_t* maxPositiveEqMultiPremiseSegment = nullptr;
    PreRule currentRule{};
    bool ruleOpen = false;
    bool capturingNormalRule = false;
    bool usable = true;

    /// @brief Record one disintegration history row at main.
    /// @param expr      Target expression text.
    /// @param validity  Target validity scope (non-`"main"` marks `usable = false`).
    /// @param tag       Origin tag.
    /// @param deps      Dependencies (`validity != "main"` marks `usable = false`).
    /// @param depN      Dependency count.
    /// @param toMailOut Whether `addMailOutOrigin` also ran.
    /// @return Nothing.
    void recordDisintOrigin(StrSpan expr, StrSpan validity, OriginTag tag,
                            const OriginDep* deps, int32_t depN, bool toMailOut);

    /// @brief Open capture for one expanded implication rule.
    /// @param ruleText     Expanded rule text.
    /// @param impValidity  Rule validity scope (non-`"main"` marks `usable = false`).
    /// @param carrier      Carrier statement (must equal `compact`).
    /// @param demandBuilt  Whether `deferDemandBuiltRule` claimed the rule.
    /// @param orHeadGated  Whether `gatesOrHeadedRule` claimed the rule.
    /// @param bracketLemma Whether `recordBracketLemma >= 0` claimed the rule.
    /// @return Nothing.
    void beginRule(StrSpan ruleText, StrSpan impValidity, StrSpan carrier,
                   bool demandBuilt, bool orHeadGated, bool bracketLemma);

    /// @brief Append one gated copy text to the active rule.
    /// @param gatedCopy Gated copy text.
    /// @return Nothing.
    void addGatedCopy(StrSpan gatedCopy);

    /// @brief Record one multiplied copy of the active normal rule.
    /// @param copyText             Copy implication text.
    /// @param premises             Ordered premise atom spans.
    /// @param premN                Premise count.
    /// @param head                 Head atom span.
    /// @param remN                 Remaining argument count (non-zero marks `usable = false`).
    /// @param hasAdmissionDemand   Whether `updateAdmissionMap` may file a single-marker demand.
    /// @param normPremise          Pre-normalized composition premise (or empty).
    /// @param normHead             Pre-normalized composition head (or empty).
    /// @param headSigCore          Normalized head universal core (or empty).
    /// @param headSigArityNeg      `2 * arity + neg` of normalized head.
    /// @param premSigCore          Normalized unary premise universal core (or empty).
    /// @return Nothing.
    void recordCopy(StrSpan copyText, const StrSpan* premises, int32_t premN, StrSpan head,
                    int32_t remN, bool hasAdmissionDemand,
                    StrSpan normPremise, StrSpan normHead,
                    StrSpan headSigCore, int32_t headSigArityNeg,
                    StrSpan premSigCore);

    /// @brief Close capture for the active expanded implication rule.
    /// @return Nothing.
    void endRule();

    /// @brief Record a new or re-touched unary rule/source ordinal during `TheoremStore::install`.
    /// @details Appends `installSegment` to both first-arrival and latest-touch segment columns for
    ///          newly minted ordinals, updates the latest-touch column when an existing ordinal is
    ///          re-touched (catching exact-same-proof reactivation after withdrawal), and advances
    ///          `maxPositiveEqMultiPremiseSegment` when @p isPositiveEqMultiPremise is true.
    /// @param ruleId                   Positive ordinal in `storeBlock->lbMemory.unaryComposition.ruleInfo`.
    /// @param sourceId                 Positive ordinal in `sourceInfo`, or `0` during rebuild publishing.
    /// @param isPositiveEqMultiPremise True iff the touched rule has `premiseCount > 1` and `kHasPositiveEqPremise`.
    /// @return Nothing.
    /// @invariant `installSegment > 0`, all column pointers non-null, and `ruleId > 0` (asserted); zero heap allocation.
    /// @see TheoremStore::install, TheoremStore::storeUnaryRuleActiveInSegmentRange, UnaryRuleMemory::rememberUnaryImplicationPrecomputed.
    void noteUnaryTouch(int32_t ruleId, int32_t sourceId, bool isPositiveEqMultiPremise);
};

/// @brief The active theorem-store implementation.
///
/// @details Production uses shared mode 1 on both execution routes. Modes 0
/// (private indexes) and 2 (shadow assertions) are unit-test oracles only.
/// @return Shared mode 1 in production, or the selected unit-test oracle.
int theoremStoreMode();

/// @brief Set the theorem-store mode (unit tests only).
///
/// @details
/// The unit tests drive the arrival and the readers in modes 1 and 2 without
/// the environment variable; a test restores the previous mode before it
/// returns. Never called by the pipeline.
///
/// @param mode The mode, 0, 1 or 2 (asserted).
/// @return The previous mode.
int setTheoremStoreMode(int mode);

/// @brief Identify the sole original theorem supplying a shared rule copy.
///
/// @details Closed source copies have main-scope owners, read from the copy's
/// join records in the pool of all rules (`JoinRuleStore::copyRuleOwners`). A
/// copy with multiple original owners is shared and returns zero, so excluding
/// any single original leaves it usable. Missing copy ownership is an invalid
/// source index (asserted).
///
/// @param source The source block's join records.
/// @param copy A positive rule identifier in that source's interner.
/// @return The sole original identifier, or zero when multiple originals own it.
/// @invariant Reads install ownership only, never proof history; allocates
/// nothing.
StoreRuleId exclusiveTheoremOriginal(const JoinRuleStore& source, StoreRuleId copy);

/// @brief The store side a request generator unions with a block's own rule
///        index.
///
/// @details
/// `pool` names the rules the batch reads: the store's latest segment (its
/// mailed pool, `JoinRuleStore::kPoolMailed`) or the cumulative store (its
/// pool of all rules, `JoinRuleStore::kPoolAll`), both pools of the store
/// block's join rule store. `cumulative` holds the premise patterns and
/// the rule records, always the cumulative store. `names` is the store's name
/// table: a block key is translated into it before a probe. `shadow` (mode
/// 2) asks every probe to assert that the block's own index agrees instead of
/// widening it. A default side is inactive.
struct StoreSide {
    int32_t pool = 0;
    const HashMemory* cumulative = nullptr;
    const NameMap* names = nullptr;
    bool shadow = false;
    StoreRuleId excludedOriginal{};

    /// @brief Decide whether a source copy survives this reader's exclusion.
    /// @details An ordinary reader excludes nothing. Compressor readers retain
    /// copies supplied by another original, including multiply-owned copies.
    /// @param copy Source-owned copy identity.
    /// @return True when the copy remains available.
    /// @invariant The exclusion is transient; source identifiers never enter block state.
    bool allowsCopy(StoreRuleId copy) const {
        if (excludedOriginal.value == 0) return true;
        assert(cumulative->joinRules != nullptr && cumulative->joinPool == JoinRuleStore::kPoolAll
            && "StoreSide::allowsCopy: the cumulative store reads its pool of all rules");
        return exclusiveTheoremOriginal(*cumulative->joinRules, copy).value != excludedOriginal.value;
    }

    /// @brief Decide whether at least one owner of a key or chain survives.
    /// @details Owners are source copy identities at main. This covers the
    /// originals chains.
    /// @tparam Key The rule index's key type.
    /// @param map Source-owned key or chain owner runs.
    /// @param id Positive key identifier in that map.
    /// @return True when an owner remains, or when this reader excludes nothing.
    template<class Key>
    bool allowsOwners(const TypedColdBlobMap<Key, RuleOwnerRec>& map, int32_t id) const {
        if (excludedOriginal.value == 0) return true;
        const int32_t count = map.runLen(id);
        assert(count > 0 && "shared theorem key has no copy owners");
        for (int32_t i = 0; i < count; ++i) {
            const uint64_t owner = static_cast<uint64_t>(readRuleOwnerAt(map, id, i));
            assert(static_cast<NameId>(owner & 0xffffffffu) == NameMap::MAIN_ID);
            if (allowsCopy(StoreRuleId{static_cast<int32_t>(owner >> 32)})) return true;
        }
        return false;
    }

    /// @brief Whether the side has a store to probe.
    /// @return True iff `pool` is set.
    bool active() const { return pool != 0; }

    /// @brief Combine a block probe with its store twin.
    ///
    /// @details
    /// Mode 1 unions the two answers: the block's own index and the store
    /// together hold what the block's own index held before the store. Mode 2
    /// (shadow) keeps the block's answer and asserts that the store admits
    /// nothing the block does not: the block installed every theorem itself.
    /// @param blockHit The probe's answer on the block's own index.
    /// @param storeHit The same probe on the store, translated.
    /// @return The gate's answer.
    bool admits(bool blockHit, bool storeHit) const {
        if (shadow) {
            assert((!storeHit || blockHit)
                && "theorem store shadow: the store admits what the block's own index does not");
            return blockHit;
        }
        return blockHit || storeHit;
    }
};

/// @brief One copy of every theorem a batch circulates, per mail stream: the
///        hash-memory rules of closed theorem compacts, built once instead of
///        once per logic block.
///
/// @details
/// A batch circulates its theorems as closed compacts `(implication<N>[])`
/// through the mail log of a stream logic block: the root sentinel's log, and
/// in incubator mode also the anchor block's log (I-220). Every block that
/// pulls such a log installs every compact into its own hash memory today.
/// The store holds those rules once per stream, in a dedicated store block: a
/// `Memory` built outside the grid, its cold state on the never-deloaded
/// LB-body pool, never registered with the steward, the mail log or the
/// chapter export. Its name map and rule interner are the store's own name
/// table and rule interner (D-663).
///
/// A theorem enters its stream's store through the same status-3 door a
/// block's mail absorb uses (`StatementMemory::addExprToMemoryBlock`), so the
/// expansion, the multiplied copies and every index record equal a block's,
/// written in the store's ids. Installs run only at the single-threaded seams
/// that commit theorem compacts to a stream log (`broadcastTheorems`, the
/// barrier's compaction drain), in their order.
///
/// **Segments.** The store block's mailed rule pool holds the rules of the
/// theorems installed since the last proof burst: the latest segment. The
/// first install after a burst opens a new segment (the mailed pool is
/// emptied) and raises the segment number, so every install of one seam
/// window lands in one segment. Per segment the store records the chain count
/// at its end; per compact its segment; per premise core the segment it first
/// appeared in.
///
/// **Readers.** A block whose `theoremStore` is set reads the store of its
/// `theoremStoreStream`. Every block that runs a burst pulls every commit of
/// that stream, so its arrival window at phase 2 is empty, the latest
/// segment, or everything from 0 (its first pull); `windowSide` asserts it.
///
/// @invariant Written only at single-threaded seams; read concurrently only
///            through non-minting lookups (I-83).
/// @invariant Store ids never enter a block's state
///            (I-370).
/// @see D-663, BlockMailProcessor::broadcastTheorems,
///      ProofBarrier::finish.
class TheoremStore {
public:
    /// @brief Bind the store to the components it installs through.
    ///
    /// @details
    /// No block is created here: a stream's store block is created by the
    /// stream's first install, so a batch without theorems builds none.
    /// @param lbStore              The prover's block store; the store blocks
    ///                             live in it and are destroyed by `clear`.
    /// @param statementMemory      The install door every block uses.
    /// @param integrationProcessor Builds the store's rule-head index at the
    ///                             seam, which blocks then read in parallel.
    /// @param parameters           The prover's parameters (mode checks).
    /// @param proofBurstNumber     The prover's burst counter; a new segment
    ///                             opens at the first install after it moved.
    /// @return None; construction binds the references.
    TheoremStore(LbStore& lbStore, StatementMemory& statementMemory,
                 const IntegrationProcessor& integrationProcessor,
                 const ProverParameters& parameters, const int& proofBurstNumber);

    /// @brief Build the compressor's immutable source from its complete pool.
    /// @details Installs each expanded theorem once using the compressor's
    /// existing direct-rule policy and a single staging window. An empty pool
    /// creates no source block.
    /// @param theorems Expanded pool strings in their existing input order.
    /// @param installer The prover's rule installer.
    /// @return Nothing.
    /// @invariant Called once on an empty store while compression is active.
    void installCompressionPool(const std::vector<std::string>& theorems,
        HashRuleInstaller& installer);

    /// @brief Bind a compressor node to the frozen source and its exclusion.
    /// @details The node stores its own theorem text in its local state interner.
    /// Its arrival window is empty because direct compressor rule loading creates
    /// cumulative rules, without a working-rule arrival.
    /// @param reader Independent compressor node after ordinary input registration.
    /// @param ownTheorem Expanded theorem excluded by this node.
    /// @return Nothing.
    void bindCompressionReader(Memory& reader, StrSpan ownTheorem) const;

    /// @brief Bind a redundancy-filter node to the whole frozen source.
    /// @details A redundancy check fires every rule of the pool: no theorem of
    /// the pool is the node's own, so the node excludes none. Every exclusion
    /// reader already treats an excluded original of zero as no exclusion; the
    /// node's flag
    /// `Memory::theoremStoreWholePool` tells `cumulativeSide` that the missing
    /// exclusion is intended (D-757). The arrival window
    /// is empty, as for a compressor node.
    /// @param reader Independent redundancy-filter node after its rule
    ///        registration, bound to no source yet.
    /// @return Nothing.
    /// @invariant Called while compression is active on a frozen nonempty
    ///            source; each reader is bound once (asserted).
    /// @see bindCompressionReader, cumulativeSide, filterRedundantConjectures.
    void bindWholePoolReader(Memory& reader) const;

    /// @brief Report whether this store has the compressor ownership policy.
    /// @details The policy is set when its pool is built and cleared on teardown.
    /// @return True for a dedicated compressor source.
    bool hasCompressionExclusion() const;

    /// @brief Destroy the store after grid teardown.
    /// @return None.
    ~TheoremStore();

    /// @brief Read the count of nonempty native theorem streams.
    /// @details Stream ordinals follow their first installation order.
    /// @return Number of stream blocks.
    int32_t streamCount() const;

    /// @brief Read one native stream's immutable store block.
    /// @details The caller observes the frozen store between mutation seams.
    /// @param index Stream ordinal, smaller than streamCount().
    /// @return Native block whose rule columns belong to that stream.
    const Memory& blockAt(int32_t index) const;



    TheoremStore(const TheoremStore&) = delete;
    TheoremStore& operator=(const TheoremStore&) = delete;

    /// @brief Install one closed theorem compact into the store of the
    ///        stream whose log carries it.
    ///
    /// @details
    /// Creates the stream's store block on its first install. Opens a new
    /// segment when a proof burst ran since the stream's last install. A
    /// compact the store already holds is a defined no-op, as a second
    /// arrival is in a block (Site F): two published theorems can compile
    /// to the same compact. Otherwise the compact runs through the status-3
    /// door on the store block, which registers the carrier and installs its
    /// rules into the store block's overall and working memories; the
    /// compact's segment, the segment's chain end and the new premise cores
    /// are recorded, and while blocks read the store its rule-head index is
    /// brought up to date. A closed theorem's rules carry no `u_` literal:
    /// the store's only remaining-argument set is the empty one (asserted).
    /// @param streamLb The block whose mail log the compact is committed to
    ///                 (the root sentinel or the incubator anchor block).
    /// @param compact  The closed compact `(implication<N>[])`, already
    ///                 compiled into the definition registry.
    /// An explicit installation window defers index flush and derived-reader
    /// metadata until endInstallWindow; otherwise this call closes its own window.
    /// @return Nothing.
    /// @pre Single-threaded seam; neither compressor mode nor the
    ///      counterexample filter is active.
    /// @param original Published expanded spelling; empty for component-only direct installs.
    void install(const Memory& streamLb, StrSpan compact, StrSpan original = StrSpan{});

    /// @brief Retire compression inputs without changing when they are published.
    /// @details Removed expanded spellings are remembered even before their natural
    /// broadcast. A known compact is withdrawn only after all published spellings
    /// supplying it have been retired. Duplicate compacts retain their no-op arrival.
    /// @param removed Expanded inputs removed by the compressor.
    /// @param installer Existing index installer, borrowed until batch teardown.
    /// @return Nothing.
    /// @invariant Called at a quiescent normal-batch seam.
    void retireInputs(const std::vector<std::string>& removed, HashRuleInstaller& installer);

    /// @brief Whether compression has retired an expanded input spelling.
    /// @details Includes inputs whose scheduled publication has not happened yet.
    /// @param original Expanded spelling used by the compressor pool.
    /// @return True when a prior compression retired this input.
    bool inputRetired(StrSpan original) const;

    /// @brief Read the monotonic count of retired compression inputs.
    /// @details Returns the cumulative number of inputs marked retired in `PublicationCatalog`
    /// since the batch started (zero when no compression inputs exist).
    /// @return Count of retired expanded input spellings.
    int32_t retiredInputCount() const { return publications_ ? publications_->retiredCount : 0; }


    /// @brief Open one single-threaded theorem publication installation window.
    /// @details Each touched stream holds its ordinary rule-index staging until
    /// endInstallWindow, preserving the input order while flushing each map once.
    /// No shared reader or proof burst may enter this window.
    /// @return Nothing.
    /// @invariant Windows do not nest and close before mail publication.
    void beginInstallWindow();

    /// @brief Flush every touched stream without applying input retirements.
    /// @details Closes ordinary rule-index staging, records segment chain ends,
    /// new premise cores, and head-index metadata, and closes the open
    /// installation window without calling `applyInputRetirements` (used by
    /// `endInstallWindow` before checking retirements and by `withdraw` during
    /// stream rebuilds where `refilling_` is true).
    /// @return Nothing.
    /// @invariant Exactly one prior `beginInstallWindow` remains open.
    void closeInstallWindowNoRetire();

    /// @brief Flush every touched stream before theorem mail becomes readable.
    /// @details Calls `closeInstallWindowNoRetire()` and then applies pending
    /// input retirements when not inside a stream refill.
    /// @return Nothing.
    /// @invariant Exactly one prior beginInstallWindow remains open.
    void endInstallWindow();

    /// @brief Record a block that pulls a stream's log: the stream's store
    ///        installs with that block's anchor element.
    ///
    /// @details
    /// The demand-built criterion (`RejectedSourceReplay::deferDemandBuiltRule`)
    /// and the admission builders read a block's anchor arguments, the first
    /// anchor key on its chain; a store block's chain carries none. Every block
    /// of one stream shares one anchor element (asserted on the anchor
    /// arguments), and the first noted reader becomes the stream's store block's
    /// `Memory::anchorContext`, so the store installs exactly what its readers
    /// would. Called for every grid block at the mail registration, before any
    /// install of the batch (asserted).
    /// @param streamLb   The stream block whose log the reader pulls.
    /// @param reader     The reading block.
    /// @param anchorName The batch anchor's name.
    /// @return Nothing.
    void noteStreamReader(const Memory& streamLb, const Memory& reader, StrSpan anchorName);

    /// @brief Whether the stream's store holds a compact.
    ///
    /// @details
    /// A non-minting probe of the store block's statement registry, safe
    /// while blocks run in parallel. A stream without a store block holds
    /// nothing.
    /// @param streamLb The stream block.
    /// @param compact  The compact text.
    /// @return True exactly when the compact was installed into this
    ///         stream's store.
    bool holds(const Memory& streamLb, StrSpan compact) const;

    /// @brief Whether the stream's store holds a rule text as one of its
    ///        installed copies.
    ///
    /// @details
    /// A non-minting lookup of the text in the store's rule interner, then of
    /// the permanent copy catalog, including copies withdrawn from active indexes.
    /// @param streamLb The stream block.
    /// @param ruleText A rule (copy) text.
    /// @return True when the store installed that copy.
    bool holdsRule(const Memory& streamLb, StrSpan ruleText) const;

    /// @brief Whether a compact's installed store expansion includes a given rule text.
    ///
    /// @details
    /// A non-minting lookup of @p compact and @p ruleText inside the stream
    /// store's permanent `compactExpansions` table (keyed by `compactId` at `main`).
    /// Used when an owning compact absorbs an auxiliary helper rule via
    /// `supportingImplications` that was attached after the store installed the
    /// owner: only rules present in the store's own expansion may elide local
    /// installation in a reader block.
    /// @param streamLb The stream block.
    /// @param compact  The owning compact expression text.
    /// @param ruleText The expanded implication rule text.
    /// @return True when the stream's store recorded @p ruleText under @p compact.
    bool hasExpansionFor(const Memory& streamLb, StrSpan compact, StrSpan ruleText) const;

    /// @brief Whether a shared copy still has an active theorem owner.
    /// @details Unlike permanent ownership, this probe reads the current index.
    /// @param streamLb Publishing stream block.
    /// @param ruleText Exact copy text in the reader's identifier space.
    /// @return True when at least one surviving theorem supplies the copy.
    bool hasActiveRule(const Memory& streamLb, StrSpan ruleText) const;

    /// @brief Whether this source has withdrawn any arrived theorem.
    /// @details The flag is monotonic within a batch and avoids ownership probes
    /// in unary composition before the first compression.
    /// @return True after an effective withdrawal, until teardown.
    bool hasWithdrawals() const { return withdrawals_; }


    /// @brief The segment a held compact was installed in.
    ///
    /// @details
    /// A binary search over the stream's compacts, kept sorted by the
    /// compact's id in the store's name table; non-minting.
    /// @param streamLb The stream block.
    /// @param compact  A compact the stream's store holds (asserted).
    /// @return Its segment, `>= 1`.
    int32_t segmentOf(const Memory& streamLb, StrSpan compact) const;

    /// @brief Record how a held compact was published: the history tag of
    ///        its theorem's own grounding row.
    ///
    /// @details
    /// D-750. The publication seams install a
    /// compact and then name its tag: `BlockMailProcessor::broadcastTheorems`
    /// the tag it gives the theorem in the broadcast mail (`broadcast` for a
    /// theorem an earlier batch proved, `externally provided theorem` for an
    /// external), the in-batch compaction drain `theorem`. The first
    /// publication of a compact wins: a theorem this batch proves again keeps
    /// the earlier batch's tag. A binary search over the stream's compacts,
    /// as `segmentOf`.
    /// @param streamLb The stream block.
    /// @param compact  A compact the stream's store holds (asserted).
    /// @param tag      `broadcast`, `externally provided theorem` or
    ///                 `theorem` (asserted).
    /// @return Nothing.
    /// @pre Single-threaded publication seam, as `install`.
    /// @see publicationTag, install.
    void notePublicationTag(const Memory& streamLb, StrSpan compact, OriginTag tag);

    /// @brief The history tag a held compact was first published with.
    ///
    /// @details
    /// D-750. A block that installs a rule from
    /// a carrier the store holds grounds the rule with this tag
    /// (`CompactRuleProcessor::installExpandedImplication`), as if it had read
    /// the publication's own mail. Non-minting; safe while blocks run in
    /// parallel (the column changes only at publication seams).
    /// @param streamLb The stream block.
    /// @param compact  A compact the stream's store holds and whose tag was
    ///                 noted (both asserted).
    /// @return The noted tag.
    /// @see notePublicationTag.
    OriginTag publicationTag(const Memory& streamLb, StrSpan compact) const;

    /// @brief The store block of a stream.
    /// @param streamLb The stream block.
    /// @return The store block, or `nullptr` while the stream has had no
    ///         install (a contracted result: such a stream holds nothing).
    const Memory* storeBlock(const Memory& streamLb) const;

    /// @brief The latest segment number of a stream.
    /// @param streamLb The stream block.
    /// @return The number of segments opened so far, 0 before any install.
    int32_t latestSegment(const Memory& streamLb) const;

    /// @brief The store's chain count at the end of a segment.
    /// @param streamLb The stream block.
    /// @param segment  A segment number, `0..latestSegment` (0 = before any).
    /// @return The number of chains the segments `1..segment` installed.
    int32_t chainEndOfSegment(const Memory& streamLb, int32_t segment) const;

    /// @brief The number of theorems a stream's store holds.
    /// @param streamLb The stream block.
    /// @return The count of distinct compacts installed, 0 before any.
    int32_t theoremCount(const Memory& streamLb) const;

    /// @brief Return the number of distinct signed premise cores recorded for @p streamLb.
    /// @details Reads `Stream::coreCount` (maintained monotonically as new cores enter the store
    ///          unless a withdrawal rebuild occurs); returns `0` when @p streamLb has no stream.
    /// @param streamLb The publishing stream block.
    /// @return Count of recorded `(storeCore, polarity)` pairs for @p streamLb.
    /// @invariant Read-only; allocates and mints nothing.
    /// @see forEachCoreUpTo, storeCoresCacheState.
    int32_t coreCount(const Memory& streamLb) const;

    /// @brief The store side batch 1 of a block reads: the theorems that
    ///        arrived in its burst window.
    ///
    /// @details
    /// The window `(theoremStoreCursorBefore, theoremStoreCursor]` is empty
    /// (an inactive side), exactly the latest segment (the store's working
    /// memory), or any wider catch-up window `0 <= before < cursor - 1` (the
    /// block's first pull or wake after stratified parking across multiple
    /// segments: the cumulative store). A negative `before` asserts.
    /// @param block A block that reads a store.
    /// @return The side.
    StoreSide windowSide(const Memory& block) const;

    /// @brief Refresh a reader's premise eligibility when its source was rebuilt.
    /// @details Runs after the phase-1 cursor update and before any deposition.
    /// Ordinary installs keep the source identity and the existing absorb-window
    /// refresh; a refill changes the identity and triggers one lazy refresh per reader.
    /// @param reader Resident, claimed block bound to this theorem source.
    /// @return Nothing.
    /// @invariant No eager reload of other blocks and no identifier minting.
    void refreshReaderPremisesAfterRefill(Memory& reader) const;


    /// @brief The store side of the batches that read the cumulative rule
    ///        index (batch 2+3, the stump producer, the firing).
    /// @param block A block that reads a store.
    /// @return The side over the cumulative store; inactive while the
    ///         block has received nothing.
    StoreSide cumulativeSide(const Memory& block) const;

    /// @brief Visit the store's premise cores that first appeared in a
    ///        segment up to a bound.
    /// @tparam Visit Callable `void(NameId storeCore, int32_t polarity)`.
    /// @param streamLb   The stream block.
    /// @param maxSegment The largest segment visited.
    /// @param visit      The consumer.
    /// @return Nothing.
    template <typename Visit>
    void forEachCoreUpTo(const Memory& streamLb, int32_t maxSegment, Visit&& visit) const {
        const Stream* s = findStream(streamLb);
        if (s == nullptr) return;
        for (int32_t i = 0; i < s->coreCount; ++i) {
            if (s->columns->coreSegments[i] > maxSegment) continue;
            const uint64_t packed = static_cast<uint64_t>(s->columns->cores[i]);
            visit(static_cast<NameId>(static_cast<int32_t>(packed >> 32)),
                  static_cast<int32_t>(static_cast<uint32_t>(packed & 0xffffffffu)));
        }
    }

    /// @brief Withdraw arrived compacts and rebuild surviving indexes in arrival order.
    /// @details History, interned identifiers, carrier records and original segment
    /// labels remain permanent. Active index bytes are rebuilt without arrival
    /// effects, and each rebuilt block takes a new seminaive identity.
    /// @param compacts Closed compacts removed by compression, each known to a stream.
    /// @param installer Existing exact index installer.
    /// @return Nothing.
    /// @invariant Single-threaded seam with no open installation or compression window.
    void withdraw(const std::vector<std::string>& compacts, HashRuleInstaller& installer);

    /// @brief Whether an arrived compact has been withdrawn from this stream.
    /// @details This is independent of permanent arrival and proof registration.
    /// @param streamLb The publishing stream block.
    /// @param compact A compact already held by that stream.
    /// @return True exactly when compression removed the compact.
    bool isWithdrawn(const Memory& streamLb, StrSpan compact) const;

    /// @brief Single-lookup probe of the precompiled closed-theorem arrival catalog.
    /// @details Non-minting and read-only during parallel bursts; checks withdrawal live.
    /// @param streamLb Publishing stream block.
    /// @param compact  Closed compact text.
    /// @return Lookup holding the catalog, plan index (or -1), and withdrawal flag.
    CompactArrivalLookup lookupArrivalPlan(const Memory& streamLb, StrSpan compact) const;

    /// @brief Segment in which a shared unary composition rule entered the stream's store.
    /// @param streamLb    Publishing stream block.
    /// @param storeRuleId Positive rule ordinal in the store block's `unaryComposition.ruleInfo`.
    /// @return 1-based arrival segment.
    int32_t storeUnaryRuleSegment(const Memory& streamLb, int32_t storeRuleId) const;

    /// @brief Whether a shared unary composition rule is visible up to `maxSegment` and active.
    /// @details Fast O(1) when `!hasWithdrawals()` and segment `<= maxSegment`; checks live copy
    /// ownership and surviving equivalent store sources up to `maxSegment` after withdrawal.
    /// @param streamLb       Publishing stream block.
    /// @param storeRuleId    Positive rule ordinal in the store block's `unaryComposition.ruleInfo`.
    /// @param maxSegment     Reader's `theoremStoreCursor`.
    /// @param activeProofOut Optional out-parameter receiving an active surviving source proof id.
    /// @return True when visible and backed by at least one active surviving source.
    bool storeUnaryRuleAvailable(const Memory& streamLb, int32_t storeRuleId, int32_t maxSegment,
                                 int32_t* activeProofOut = nullptr) const;

    /// @brief Whether a shared unary composition rule has any active source in `(afterSegment, maxSegment]`.
    /// @details Without withdrawals, checks the primary rule's arrival segment in O(1); under
    /// withdrawals, also detects alternate surviving sources whose arrival reactivated an
    /// already-minted rule ordinal in `(afterSegment, maxSegment]`.
    /// @param streamLb     Publishing stream block.
    /// @param storeRuleId  Positive rule ordinal in the store block's `unaryComposition.ruleInfo`.
    /// @param afterSegment Exclusive lower bound (`store.walkedStoreSegment`).
    /// @param maxSegment   Inclusive upper bound (`mb.theoremStoreCursor`).
    /// @return True iff at least one active source for @p storeRuleId arrived in `(afterSegment, maxSegment]`.
    bool storeUnaryRuleActiveInSegmentRange(const Memory& streamLb, int32_t storeRuleId,
                                            int32_t afterSegment, int32_t maxSegment) const;

    /// @brief Whether the stream store gained any multi-premise rule carrying a positive equality premise after @p afterSegment.
    /// @details Compares the stream's high-water segment recorded during `TheoremStore::install` against @p afterSegment and ensures @p afterSegment lies strictly below @p maxSegment. Conservatively returns `true` when the high-water segment exceeds @p maxSegment; callers filter individual rules via `storeUnaryRuleAvailable`.
    /// @param streamLb     Publishing stream block.
    /// @param afterSegment Exclusive lower segment bound (`store.transferStoreSegment`).
    /// @param maxSegment   Inclusive upper segment bound (`mb.theoremStoreCursor`).
    /// @return `true` iff a multi-premise positive-equality rule may have arrived or reactivated in `(afterSegment, maxSegment]`.
    /// @invariant Closed installation window and non-negative segment bounds (asserted); pure read, 0% heap.
    /// @see UnaryRuleInfo::kHasPositiveEqPremise, UnaryIntegrationProcessor::transferUnaryIntegrationDemands.
    bool hasPositiveEqMultiPremiseAfter(const Memory& streamLb, int32_t afterSegment, int32_t maxSegment) const;

    /// @brief Accumulate per-core spelling-capability stamps from the reading block's
    ///        shared `TheoremStore` stream.
    ///
    /// @details
    /// Translates each stored `(storeCore, polarity)` entry from the stream's cached
    /// `StreamColumns::patternCores` into the reading block's `NameMap` (non-minting;
    /// uninterned cores contribute nothing) and adds its capability sum to @p sums.
    /// In shadow mode or compression exclusion, mixes the reader's `theoremStoreCursor`
    /// into @p shared instead.
    ///
    /// @param block  Reading block bound to this `TheoremStore`.
    /// @param cores  In/out: signed-core set (`packInt32Pair(core, polarity)`).
    /// @param sums   In/out: parallel capability sum column indexed by `cores` slot minus one.
    /// @param shared In/out: shared capability sum applied to every core.
    /// @return Nothing.
    /// @see addStorePatternStamps, patternStampVersion.
    void addPatternStamps(const Memory& block, ColdHashSet<PodKeyStore<int64_t>>& cores,
                          PagedVector<int64_t>& sums, uint64_t& shared) const;

    /// @brief Return an O(1) version token for the store pattern capabilities visible
    ///        to @p block.
    ///
    /// @details
    /// Returns `0` when `block.theoremStoreCursor == 0`, `StreamColumns::patternStampVersion`
    /// in mode 1 outside compression exclusion, and a high-bit-tagged cursor value
    /// otherwise.
    ///
    /// @param block Reading block bound to this `TheoremStore`.
    /// @return Pattern-capability version token.
    /// @see storePatternStampVersion, addPatternStamps.
    uint64_t patternStampVersion(const Memory& block) const;

    /// @brief Accessor for the single-threaded arrival capture active inside `install`.
    /// @return Pointer to active capture state, or nullptr outside `TheoremStore::install`.
    static StoreArrivalCapture* activeArrivalCapture();

    /// @brief Synchronize derived join-rule indices and cached static metadata across
    ///        every active stream's theorem-store block at a single-threaded seam.
    /// @details Asserts `!installWindowOpen_` and calls `JoinFiring::syncRuleIndexMeta`
    ///          on each active `streams_[i].block` before parallel Phase 2 reads begin.
    /// @return Nothing.
    /// @see JoinFiring::syncRuleIndexMeta, OwnJoinRuleIndex.
    void syncJoinRuleIndexes();

    /// @brief Release every store block (batch teardown).
    ///
    /// @details
    /// Empties each store block's cold containers before its arena goes,
    /// as `ProofGridBuilder::destroyGrid` does for grid blocks, destroys the
    /// block in the block store and forgets every stream.
    /// @return Nothing.
    void clear();

private:
    /// @brief One stream's store: its stream block, store block, segment
    ///        number, the burst its segment opened at, its theorem count, and
    ///        the per-segment, per-compact and per-core records.
    /// @brief Permanent source ownership and publication order on source-owned pages.
    struct SourceCatalog {
        ColdHashSet<PodKeyStore<int32_t>> copies;
        PagedVector<NameId> arrivalOrder;
        ColdHashSet<PodKeyStore<NameId>> withdrawn;

        /// @brief Bind permanent catalog columns to the source block's arena.
        /// @details Only source-owned identifiers are stored; no reader allocation grows.
        /// @param block Source block whose pages outlive the catalog.
        /// @return Empty permanent ownership and arrival columns.
        explicit SourceCatalog(Memory& block)
            : copies(&block.lbMemory.manager, &block.lbMemory.dirty),
              arrivalOrder(&block.lbMemory.manager, &block.lbMemory.dirty),
              withdrawn(&block.lbMemory.manager, &block.lbMemory.dirty) {}
    };

    /// @brief A stream's growing per-segment, per-compact and per-core
    ///        records on its store block's pages (any count).
    struct StreamColumns {
        PagedVector<int32_t> segmentChainEnd;   ///< `originals` count at each segment's end; index = segment.
        PagedVector<NameId> compactIds;         ///< Compact name ids, ascending.
        PagedVector<int32_t> compactSegments;   ///< Arrival segment of each `compactIds` row.
        PagedVector<uint8_t> compactTags;       ///< Publication tag of each `compactIds` row: the `OriginTag` code plus one, zero until noted.
        PagedVector<int64_t> cores;             ///< Packed premise cores, in walk order.
        PagedVector<int32_t> coreSegments;      ///< Segment of each `cores` row.
        PagedVector<int32_t> unaryRuleSegments;       ///< First-arrival segment of each `unaryComposition.ruleInfo` row.
        PagedVector<int32_t> unaryRuleLatestSegments; ///< Latest install/reactivation segment of each `unaryComposition.ruleInfo` row.
        PagedVector<int32_t> unarySourceSegments;     ///< First-arrival segment of each `unaryComposition.sourceInfo` row.
        PagedVector<int32_t> unarySourceLatestSegments; ///< Latest install/reactivation segment of each `unaryComposition.sourceInfo` row.
        PagedVector<int64_t> patternCores;        ///< Sorted stored `(storeCore, polarity)` pairs with pattern entries.
        PagedVector<uint64_t> patternSums;        ///< Exact per-core capability sums parallel to `patternCores`.
        uint64_t patternStampVersion = 1;         ///< Monotonic counter bumped only when `patternCores`/`patternSums` changes.

        /// @brief Bind the columns to the never-deloaded store block.
        /// @details They spread over as many pages as the stream needs.
        /// @param block The stream's store block.
        /// @return Empty columns.
        explicit StreamColumns(Memory& block)
            : segmentChainEnd(&block.lbMemory.manager, &block.lbMemory.dirty),
              compactIds(&block.lbMemory.manager, &block.lbMemory.dirty),
              compactSegments(&block.lbMemory.manager, &block.lbMemory.dirty),
              compactTags(&block.lbMemory.manager, &block.lbMemory.dirty),
              cores(&block.lbMemory.manager, &block.lbMemory.dirty),
              coreSegments(&block.lbMemory.manager, &block.lbMemory.dirty),
              unaryRuleSegments(&block.lbMemory.manager, &block.lbMemory.dirty),
              unaryRuleLatestSegments(&block.lbMemory.manager, &block.lbMemory.dirty),
              unarySourceSegments(&block.lbMemory.manager, &block.lbMemory.dirty),
              unarySourceLatestSegments(&block.lbMemory.manager, &block.lbMemory.dirty),
              patternCores(&block.lbMemory.manager, &block.lbMemory.dirty),
              patternSums(&block.lbMemory.manager, &block.lbMemory.dirty) {}

        /// @brief The `originals` count recorded at the end of `segment`;
        ///        zero for a segment not recorded yet (the zero start value).
        /// @param segment Segment number, >= 0.
        /// @return The recorded count.
        int32_t chainEnd(int32_t segment) const {
            assert(segment >= 0);
            return segment < segmentChainEnd.size() ? segmentChainEnd[segment] : 0;
        }

        /// @brief Record the `originals` count at the end of `segment`.
        /// @details Segments not recorded yet start at zero.
        /// @param segment Segment number, >= 0.
        /// @param value   The count.
        /// @return Nothing.
        void setChainEnd(int32_t segment, int32_t value) {
            assert(segment >= 0);
            while (segmentChainEnd.size() <= segment) segmentChainEnd.push_back(0);
            segmentChainEnd.setAt(segment, value);
        }
    };

    struct Stream {
        const Memory* streamLb = nullptr;
        Memory* block = nullptr;
        int32_t segment = 0;
        int segmentBurst = -1;
        int32_t theorems = 0;
        std::unique_ptr<StreamColumns> columns;
        int32_t coreCount = 0;
        // Join records of the store block already walked for cores.
        int32_t walkedRecords = 0;
        int32_t maxPositiveEqMultiPremiseSegment = 0;
        bool stagingOpen = false;
        std::unique_ptr<SourceCatalog> catalog;
        std::unique_ptr<ArrivalCatalog> arrivalCatalog;
    };

    /// @brief The stream record of a stream block.
    /// @param streamLb The stream block.
    /// @return The record, or `nullptr` when the stream has had no install.
    const Stream* findStream(const Memory& streamLb) const;

public:
    /// @brief Visit each active stream's resident theorem store block.
    ///
    /// @details Asserts that no single-threaded installation window is currently open.
    /// @tparam Fn Callable `void(const Memory&)`.
    /// @param fn Visitor called once per stream that currently owns a store block.
    /// @return Nothing.
    template <class Fn>
    void forEachStoreBlock(Fn&& fn) const {
        assert(!installWindowOpen_ && "TheoremStore::forEachStoreBlock: window must be closed");
        for (int32_t i = 0; i < streamCount_; ++i)
            if (streams_[i].block != nullptr) fn(*streams_[i].block);
    }

private:
    /// @brief Record the premise cores of the rules a stream's store gained
    ///        since the last walk as premise cores of the current segment.
    /// @param s The stream.
    /// @return Nothing.
    void recordNewCores(Stream& s);

    /// @brief Recompute per-core spelling-capability stamps for stream @p s and bump
    ///        `patternStampVersion` when any core or sum changes.
    ///
    /// @details
    /// Evaluates `accumulatePremisePatternMapStamps` on the store block's cumulative
    /// `premisePatterns` with `storeMode = true`, sorts the resulting `(corePair, sum)`
    /// entries deterministically by packed `corePair`, and compares against the prior
    /// cached columns. Only an actual change replaces the stored columns and increments
    /// `StreamColumns::patternStampVersion`.
    ///
    /// @param s The stream whose pattern stamps are refreshed.
    /// @return Nothing.
    /// @invariant The stream's store never closes scopes (`shared == 0`, asserted).
    /// @see accumulatePremisePatternMapStamps, closeInstallWindowNoRetire.
    void rebuildStorePatternStamps(Stream& s);

    /// @brief One pooled text catalog for publication aliases and future retirements.
    struct PublicationCatalog {
        LbArena arena{&lbMemory()};
        DirtyState dirty = DirtyState::Clean;
        ColdHashSet<BytesKeyStore> originals;
        ColdHashSet<BytesKeyStore> compacts;
        PagedVector<int32_t> compactIds;
        PagedVector<int32_t> activeSpellings;
        PagedVector<uint8_t> retired;
        int32_t retiredCount = 0;

        /// @brief Bind publication columns to the never-deloaded source pool.
        /// @details Text is stored once for the whole batch, outside reader state.
        /// @return Empty publication and retirement columns.
        PublicationCatalog()
            : originals(&arena, &dirty), compacts(&arena, &dirty),
              compactIds(&arena, &dirty), activeSpellings(&arena, &dirty),
              retired(&arena, &dirty) {}
    };

    /// @brief Record a published spelling's already compiled compact identity.
    /// @details Records aliases without compiling or changing arrival segments.
    /// @param compact Compact produced at the existing publication seam.
    /// @param original Expanded spelling published at that seam.
    /// @return Nothing.
    void notePublication(StrSpan compact, StrSpan original);

    /// @brief Withdraw arrived compacts whose published spellings are all retired.
    /// @details Future inputs remain in the catalog until their scheduled arrival.
    /// @param installer Existing exact index installer.
    /// @return Nothing.
    void applyInputRetirements(HashRuleInstaller& installer);

    std::unique_ptr<PublicationCatalog> publications_;
    HashRuleInstaller* retirementInstaller_ = nullptr;
    bool refilling_ = false;

    static constexpr int32_t kMaxStreams = 2;
    Stream streams_[kMaxStreams];
    int32_t streamCount_ = 0;
    bool compressionExclusion_ = false;
    bool withdrawals_ = false;
    bool installWindowOpen_ = false;
    int installWindowBurst_ = -1;
    /// @brief The anchor context of each stream: the first noted reader.
    struct StreamReader {
        const Memory* streamLb = nullptr;
        const Memory* reader = nullptr;
    };
    StreamReader readers_[kMaxStreams];
    int32_t readerCount_ = 0;

    LbStore& lbStore_;
    StatementMemory& statementMemory_;
    const IntegrationProcessor& integrationProcessor_;
    const ProverParameters& parameters_;
    const int& proofBurstNumber_;
};

} // namespace gl
