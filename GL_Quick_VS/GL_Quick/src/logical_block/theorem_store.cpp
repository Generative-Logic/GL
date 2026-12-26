/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "theorem_store.hpp"
#include "statement_memory.hpp"
#include "integration_processor.hpp"
#include "demand_built_rules.hpp"
#include "scope_syntax.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../compiler/compact_expression_syntax.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/hash_rule_installer.hpp"
#include "../inference/join_firing.hpp"
#include "../proof/worker_context.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gl {

namespace {
    /// @brief Thread/process single-threaded capture pointer active only inside `TheoremStore::install`.
    StoreArrivalCapture*& activeArrivalCaptureSlot() {
        static StoreArrivalCapture* slot = nullptr;
        return slot;
    }

    /// @brief RAII scope binding `activeArrivalCaptureSlot()` for one `TheoremStore::install` call.
    struct ActiveArrivalCaptureGuard {
        explicit ActiveArrivalCaptureGuard(StoreArrivalCapture* capture) {
            assert(gl::WorkerContext::coreId() < 0
                && "ActiveArrivalCaptureGuard: TheoremStore::install must run single-threaded");
            assert(activeArrivalCaptureSlot() == nullptr
                && "ActiveArrivalCaptureGuard: arrival capture does not nest");
            activeArrivalCaptureSlot() = capture;
        }
        ~ActiveArrivalCaptureGuard() {
            activeArrivalCaptureSlot() = nullptr;
        }
    };
} // namespace

/// @brief Return the active single-threaded arrival capture context inside `TheoremStore::install`.
/// @return Active `StoreArrivalCapture*`, or `nullptr` outside `TheoremStore::install`.
StoreArrivalCapture* TheoremStore::activeArrivalCapture() {
    return activeArrivalCaptureSlot();
}

/// @brief Capture one disintegration origin row for `ArrivalCatalog`.
/// @details Marks `usable = false` if `validity` or any dependency validity is non-`main`
/// or `depN` is out of range; otherwise records into `catalog->origins`.
/// @param expr      Expression text.
/// @param validity  Target scope span.
/// @param tag       Origin tag.
/// @param deps      Dependency array.
/// @param depN      Number of dependencies.
/// @param toMailOut Whether an identical row was staged into `mailOut`.
/// @return Nothing.
void StoreArrivalCapture::recordDisintOrigin(StrSpan expr, StrSpan validity, OriginTag tag,
    const OriginDep* deps, int32_t depN, bool toMailOut) {
    assert(catalog != nullptr && "StoreArrivalCapture::recordDisintOrigin: missing catalog");
    if (!usable) return;
    if (!equalSpans(validity, StrSpan("main", 4)) || depN < 0
        || depN > ExecutionParameters::kMaxOriginDeps) {
        usable = false;
        return;
    }
    for (int32_t d = 0; d < depN; ++d) {
        if (!equalSpans(deps[d].validity, StrSpan("main", 4))) {
            usable = false;
            return;
        }
    }
    PreOrigin po;
    po.exprId = catalog->textTable.intern(expr);
    po.tag = static_cast<uint8_t>(tag);
    po.toMailOut = toMailOut ? 1 : 0;
    po.depBegin = catalog->originDepExprIds.size();
    po.depCount = depN;
    for (int32_t d = 0; d < depN; ++d)
        catalog->originDepExprIds.push_back(catalog->textTable.intern(deps[d].original));
    catalog->origins.push_back(po);
}

/// @brief Open arrival capture for one expanded implication rule.
/// @param ruleText     Expanded rule text.
/// @param impValidity  Validity scope of the expanded rule.
/// @param carrier      Owning compact expression text.
/// @param demandBuilt  Whether claimed as demand-built.
/// @param orHeadGated  Whether claimed as an OR-headed gated rule.
/// @param bracketLemma Whether claimed as a bracket lemma.
/// @return Nothing.
void StoreArrivalCapture::beginRule(StrSpan ruleText, StrSpan impValidity, StrSpan carrier,
    bool demandBuilt, bool orHeadGated, bool bracketLemma) {
    assert(catalog != nullptr && "StoreArrivalCapture::beginRule: missing catalog");
    if (!equalSpans(impValidity, StrSpan("main", 4)) || !equalSpans(carrier, compact)) {
        usable = false;
    }
    currentRule = PreRule{};
    currentRule.ruleTextId = catalog->textTable.intern(ruleText);
    currentRule.copyBegin = catalog->copies.size();
    currentRule.coreBegin = catalog->premiseCoreIds.size();
    currentRule.gatedCopyBegin = catalog->gatedCopyIds.size();
    currentRule.demandBuilt = demandBuilt ? 1 : 0;
    currentRule.orHeadGated = orHeadGated ? 1 : 0;
    currentRule.bracketLemma = bracketLemma ? 1 : 0;
    ruleOpen = true;
    capturingNormalRule = usable && !demandBuilt && !orHeadGated && !bracketLemma;
}

/// @brief Append a prebuilt gated OR copy text to the open `PreRule`.
/// @param gatedCopy Gated copy expression text.
/// @return Nothing.
void StoreArrivalCapture::addGatedCopy(StrSpan gatedCopy) {
    assert(catalog != nullptr && ruleOpen
        && "StoreArrivalCapture::addGatedCopy: requires active open rule");
    catalog->gatedCopyIds.push_back(catalog->textTable.intern(gatedCopy));
    ++currentRule.gatedCopyCount;
}

/// @brief Record one multiplied copy of an active normal rule into `ArrivalCatalog`.
/// @param copyText           Multiplied copy implication text.
/// @param premises           Ordered premise spans.
/// @param premN              Premise count.
/// @param head               Head atom span.
/// @param remN               Remaining argument count (`!= 0` marks plan unusable).
/// @param hasAdmissionDemand Whether `updateAdmissionMap` may file a single-marker demand.
/// @param normPremise        Pre-normalized composition premise (or empty).
/// @param normHead           Pre-normalized composition head (or empty).
/// @param headSigCore        Normalized head universal core (or empty).
/// @param headSigArityNeg    `2 * arity + neg` of normalized head.
/// @param premSigCore        Normalized unary premise universal core (or empty).
/// @return Nothing.
void StoreArrivalCapture::recordCopy(StrSpan copyText, const StrSpan* premises, int32_t premN, StrSpan head,
    int32_t remN, bool hasAdmissionDemand,
    StrSpan normPremise, StrSpan normHead,
    StrSpan headSigCore, int32_t headSigArityNeg,
    StrSpan premSigCore) {
    assert(catalog != nullptr && "StoreArrivalCapture::recordCopy: missing catalog");
    if (!usable || !capturingNormalRule) return;
    if (remN != 0 || premN < 0) {
        usable = false;
        capturingNormalRule = false;
        return;
    }
    PreCopy pc;
    pc.copyTextId = catalog->textTable.intern(copyText);
    pc.premBegin = catalog->premiseAtomIds.size();
    pc.premCount = premN;
    pc.headId = catalog->textTable.intern(head);
    for (int32_t i = 0; i < premN; ++i) {
        catalog->premiseAtomIds.push_back(catalog->textTable.intern(premises[i]));
        const StrSpan coreSpan = extractExpressionSpan(premises[i]);
        const int32_t coreId = catalog->textTable.intern(coreSpan);
        bool seen = false;
        for (int32_t k = 0; k < currentRule.coreCount; ++k) {
            if (catalog->premiseCoreIds[currentRule.coreBegin + k] == coreId) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            catalog->premiseCoreIds.push_back(coreId);
            ++currentRule.coreCount;
        }
    }
    if (normPremise.len > 0) pc.normPremId = catalog->textTable.intern(normPremise);
    if (normHead.len > 0) pc.normHeadId = catalog->textTable.intern(normHead);
    if (headSigCore.len > 0) pc.headSigCoreId = catalog->textTable.intern(headSigCore);
    pc.headSigArityNeg = headSigArityNeg;
    if (premSigCore.len > 0) pc.premSigCoreId = catalog->textTable.intern(premSigCore);
    pc.hasAdmissionDemand = hasAdmissionDemand ? 1 : 0;
    catalog->copies.push_back(pc);
    ++currentRule.copyCount;
}

/// @brief Close and append the active `PreRule` to `catalog->rules`.
/// @return Nothing.
void StoreArrivalCapture::endRule() {
    assert(catalog != nullptr && ruleOpen
        && "StoreArrivalCapture::endRule: requires active open rule");
    catalog->rules.push_back(currentRule);
    capturingNormalRule = false;
    ruleOpen = false;
}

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
void StoreArrivalCapture::noteUnaryTouch(int32_t ruleId, int32_t sourceId,
                                         bool isPositiveEqMultiPremise) {
    assert(installSegment > 0 && unaryRuleSegments != nullptr && unaryRuleLatestSegments != nullptr
        && unarySourceSegments != nullptr && unarySourceLatestSegments != nullptr
        && maxPositiveEqMultiPremiseSegment != nullptr && ruleId > 0
        && "StoreArrivalCapture::noteUnaryTouch: invalid capture state or rule ordinal");
    if (sourceId > 0) {
        if (sourceId == unarySourceSegments->size() + 1) {
            unarySourceSegments->push_back(installSegment);
            unarySourceLatestSegments->push_back(installSegment);
        } else {
            assert(sourceId <= unarySourceSegments->size()
                && "StoreArrivalCapture::noteUnaryTouch: source ordinal skipped a slot");
            unarySourceLatestSegments->setAt(sourceId - 1, installSegment);
        }
    }
    if (ruleId == unaryRuleSegments->size() + 1) {
        unaryRuleSegments->push_back(installSegment);
        unaryRuleLatestSegments->push_back(installSegment);
    } else {
        assert(ruleId <= unaryRuleSegments->size()
            && "StoreArrivalCapture::noteUnaryTouch: rule ordinal skipped a slot");
        unaryRuleLatestSegments->setAt(ruleId - 1, installSegment);
    }
    if (isPositiveEqMultiPremise) *maxPositiveEqMultiPremiseSegment = installSegment;
}

/// @brief Identify a shared copy's sole supplying original theorem.
/// @details The copy's owning originals are the rules its join records in the
/// pool of all rules still name (`JoinRuleStore::copyRuleOwners`). Multiple
/// original owners return zero; no single exclusion removes that copy. Every
/// closed-source owner uses main scope and a positive rule id.
/// @param source The source block's join records.
/// @param copy Positive source-owned copy identifier.
/// @return Sole original identifier, or zero for a multiply-owned copy.
/// @invariant Ownership is install metadata, not proof history; reads only and
/// allocates nothing.
StoreRuleId exclusiveTheoremOriginal(const JoinRuleStore& source, StoreRuleId copy) {
    assert(copy.value > 0 && "theorem exclusion requires a positive copy identifier");
    const RuleOwner packed = packRuleOwner(copy.value, NameMap::MAIN_ID);
    assert(source.lastOfOwner.findOr(packed, -1) >= 0
        && "shared theorem copy has no ownership catalog entry");
    RuleOwner owners[JoinRuleStore::kMaxCopyRuleOwners];
    const int32_t count = source.copyRuleOwners(packed, JoinRuleStore::kPoolAll,
        owners, JoinRuleStore::kMaxCopyRuleOwners);
    assert(count > 0 && "shared theorem copy has no original owners");
    StoreRuleId sole{};
    for (int32_t i = 0; i < count; ++i) {
        const uint64_t owner = static_cast<uint64_t>(owners[i]);
        assert(static_cast<NameId>(owner & 0xffffffffu) == NameMap::MAIN_ID);
        const StoreRuleId original{static_cast<int32_t>(owner >> 32)};
        assert(original.value > 0);
        if (i == 0) sole = original;
        else assert(original.value != sole.value && "copy owners are unique at main");
    }
    return count == 1 ? sole : StoreRuleId{};
}

/// @brief The process-wide theorem-store mode used by the test oracles.
///
/// @details Production always starts with shared storage. Unit tests may select
/// the private or shadow oracle and restore the previous mode afterwards.
/// @return The mode slot, initialized to shared storage.
static int& theoremStoreModeSlot() {
    static int mode = 1;
    return mode;
}

/// @brief The active theorem-store implementation.
///
/// @details Production uses shared storage; only unit tests change the mode.
/// @return Shared mode 1 in production, or the selected unit-test oracle.
int theoremStoreMode() {
    return theoremStoreModeSlot();
}

/// @brief Set the theorem-store mode (unit tests only).
///
/// @details
/// Never called by the pipeline; a test restores the previous mode.
/// @param mode The mode, 0, 1 or 2 (asserted).
/// @return The previous mode.
int setTheoremStoreMode(int mode) {
    assert(mode >= 0 && mode <= 2 && "setTheoremStoreMode: the mode is 0, 1 or 2");
    const int previous = theoremStoreModeSlot();
    theoremStoreModeSlot() = mode;
    return previous;
}

/// @brief Add the theorem store's premise cores a block has received to the
///        block's signed-core set.
///
/// @details
/// Mode 1 only: the cores of the segments `1..theoremStoreCursor` are
/// translated through the name text into the block's ids (non-minting). A
/// core whose name the block has not minted yet is left out: no row of the
/// block carries it, and the arrival that brings its theorem encodes the
/// premises and refreshes the set. In mode 2 the block installed every
/// theorem itself and its own index already holds the cores.
/// @param body     A block that reads a store.
/// @param premises The block's signed-core set, being rebuilt.
/// @return Nothing.
void addStoreCores(const Memory& body, ColdHashSet<PodKeyStore<int64_t>>& premises) {
    assert(body.theoremStore != nullptr && body.theoremStoreStream != nullptr
        && "addStoreCores: the block reads no store");
    if (theoremStoreMode() != 1) return;
    const TheoremStore& store = *body.theoremStore;
    const Memory* storeBlock = store.storeBlock(*body.theoremStoreStream);
    if (storeBlock == nullptr) return;   // the stream has circulated nothing yet
    store.forEachCoreUpTo(*body.theoremStoreStream, body.theoremStoreCursor,
        [&](NameId storeCore, int32_t polarity) {
            const NameId core = body.nameMap.lookup(storeBlock->nameMap.decodeView(storeCore));
            if (core == 0) return;   // no row of the block carries it yet
            premises.mint(packInt32Pair(core, polarity));
        });
}

/// @brief Query cache-validation metadata for a reading block's store-derived premise cores.
///
/// @details
/// Captures the active theorem-store mode, block cursor, store seminaive identity, and
/// stream premise-core count so `refreshUsedAsPremise` can skip rebuilding
/// `usedAsPremiseCorePairs` when neither own join rules, store state, nor relevant block
/// names changed. Returns false (marking the state non-cacheable) when withdrawals are
/// active on the store.
///
/// @param body         Reading block bound to a `TheoremStore`.
/// @param outIdentity  Out: store block `seminaiveIdentity` (0 if unset or mode != 1).
/// @param outCoreCount Out: recorded stream core count (0 if unset or mode != 1).
/// @param outCursor    Out: `body.theoremStoreCursor`.
/// @param outMode      Out: `theoremStoreMode()`.
/// @return True when cache validation applies; false when withdrawals prevent memoization.
/// @invariant Read-only; mints and allocates nothing.
/// @see refreshUsedAsPremise, TheoremStore::coreCount.
bool storeCoresCacheState(const Memory& body, uint64_t& outIdentity,
                          int32_t& outCoreCount, int32_t& outCursor, int& outMode) {
    assert(body.theoremStore != nullptr && body.theoremStoreStream != nullptr
        && "storeCoresCacheState: the block reads no store");
    outMode = theoremStoreMode();
    outCursor = body.theoremStoreCursor;
    outIdentity = 0;
    outCoreCount = 0;
    if (outMode != 1) return true;
    const TheoremStore& store = *body.theoremStore;
    if (store.hasWithdrawals()) return false;
    const Memory* sb = store.storeBlock(*body.theoremStoreStream);
    if (sb == nullptr) return true;
    outIdentity = sb->seminaiveIdentity;
    outCoreCount = store.coreCount(*body.theoremStoreStream);
    return true;
}

/// @brief Add exact per-core spelling-capability stamps from a reading block's
///        bound theorem store.
///
/// @details
/// Forwards directly to `TheoremStore::addPatternStamps` using the reading
/// block's store binding. Reads only permanent stream pattern stamp columns (in
/// shared mode 1 outside compression exclusion) or mixes `theoremStoreCursor`
/// into @p shared otherwise.
/// @param body   Reading block bound to a `TheoremStore`.
/// @param cores  Out: signed-core set (`packInt32Pair(core, polarity)`) extended in place.
/// @param sums   Out: parallel capability sum column indexed by `cores` slot minus one.
/// @param shared In/out: shared capability sum applied to every core.
/// @return Nothing.
/// @see storePatternStampVersion, premisePatternStampsInto, TheoremStore::addPatternStamps.
void addStorePatternStamps(const Memory& body, ColdHashSet<PodKeyStore<int64_t>>& cores,
                           PagedVector<int64_t>& sums, uint64_t& shared) {
    assert(body.theoremStore != nullptr && body.theoremStoreStream != nullptr
        && "addStorePatternStamps: the block reads no store");
    body.theoremStore->addPatternStamps(body, cores, sums, shared);
}

/// @brief Return an O(1) change token for the theorem store's spelling capabilities visible
///        to a reading block.
///
/// @details
/// Forwards to `TheoremStore::patternStampVersion`.
/// @param body Reading block whose store version is queried.
/// @return Version token; unchanged implies store pattern capabilities did not change.
/// @see addStorePatternStamps, TheoremStore::patternStampVersion.
uint64_t storePatternStampVersion(const Memory& body) {
    assert(body.theoremStore != nullptr && body.theoremStoreStream != nullptr
        && "storePatternStampVersion: the block reads no store");
    return body.theoremStore->patternStampVersion(body);
}

/// @brief Bind the store to the components it installs through.
///
/// @details
/// No block is created here: a stream's store block is created by the
/// stream's first install, so a batch without theorems builds none.
/// @param lbStore              The prover's block store; the store blocks live
///                             in it and are destroyed by `clear`.
/// @param statementMemory      The install door every block uses.
/// @param integrationProcessor Builds the store's rule-head index at the seam.
/// @param parameters           The prover's parameters (mode checks).
/// @param proofBurstNumber     The prover's burst counter; a new segment opens
///                             at the first install after it moved.
/// @return None; construction binds the references.
TheoremStore::TheoremStore(LbStore& lbStore, StatementMemory& statementMemory,
                           const IntegrationProcessor& integrationProcessor,
                           const ProverParameters& parameters, const int& proofBurstNumber)
    : lbStore_(lbStore), statementMemory_(statementMemory),
      integrationProcessor_(integrationProcessor),
      parameters_(parameters), proofBurstNumber_(proofBurstNumber) {
}

/// @brief Build one immutable compressor source from its theorem pool.
/// @details Uses the existing direct compressor install policy once per input,
/// with one outer staging window.
/// The source has no working-rule arrival and never joins the proof grid.
/// @param theorems Expanded input strings in compressor order.
/// @param installer Prover rule installer used by the ordinary node setup.
/// @return Nothing.
/// @invariant An empty source is built once while compression is active.
void TheoremStore::installCompressionPool(const std::vector<std::string>& theorems,
    HashRuleInstaller& installer) {
    assert(parameters_.compressor_mode && "compression pool requires compressor mode");
    assert(!compressionExclusion_ && streamCount_ == 0 && !installWindowOpen_
        && "compression pool requires a fresh empty source");
    compressionExclusion_ = true;
    if (theorems.empty()) return;
    beginInstallWindow();
    Stream& stream = streams_[0];
    stream.block = lbStore_.create<Memory>(&lbMemory());
    stream.block->theoremStoreBlock = true;
    stream.streamLb = stream.block;
    stream.block->level = 0;
    stream.block->isActive = true;
    stream.block->setExprKey("CompressorTheoremStore");
    stream.catalog = std::make_unique<SourceCatalog>(*stream.block);
    stream.columns = std::make_unique<StreamColumns>(*stream.block);
    stream.segment = 1;
    stream.segmentBurst = proofBurstNumber_;
    stream.stagingOpen = true;
    ++stream.block->ruleStagingArmDepth;
    streamCount_ = 1;
    const int levels[1]{0};
    RuleIndexOp op;
    for (const std::string& theorem : theorems) {
        // Trivial inputs can produce no copy; their original identity still
        // belongs to the pool and must be available for reader exclusion.
        stream.block->ruleInterner.encode(theorem);
        StrSpan chain[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
        int32_t count = 0;
        StrSpan head;
        ce::disintegrateImplicationSpans(StrSpan(theorem), head,
            [&](StrSpan premise, const StrSpan*, int32_t) {
                assert(count < ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS);
                chain[count++] = premise;
            });
        installer.addToHashMemory(chain, count, head, nullptr, 0,
            *stream.block, JoinRuleStore::kPoolAll, levels, 1, StrSpan(theorem),
            parameters_.maxIterationNumberVariable, parameters_.standardMaxSecondaryNumber,
            false, parameters_.minNumOperatorsKey, StrSpan("implication", 11),
            false, StrSpan(theorem), StrSpan("main", 4), op);
        ++stream.theorems;
    }
    endInstallWindow();
    // The source has no working-rule arrival: no record is in the mailed pool.
    const JoinRuleStore& sourceRules = stream.block->joinRules;
    for (int32_t r = 0; r < sourceRules.rules.size(); ++r)
        assert((sourceRules.rules[r].pools & JoinRuleStore::kPoolMailed) == 0
            && "TheoremStore::installCompressionPool: a source record in the mailed pool");
}

/// @brief Bind a compressor reader while retaining its own identifier space.
/// @details The exclusion text is interned locally and translated only on reads.
/// The fixed source is fully visible and its working arrival window is empty.
/// @param reader Independent node after its other-theorem input registration.
/// @param ownTheorem Original input excluded by this node.
/// @return Nothing.
void TheoremStore::bindCompressionReader(Memory& reader, StrSpan ownTheorem) const {
    assert(parameters_.compressor_mode && compressionExclusion_ && streamCount_ == 1
        && !installWindowOpen_ && "compressor reader requires a frozen nonempty source");
    assert(reader.theoremStore == nullptr && reader.theoremStoreExcludedTextId == 0
        && "compressor reader is bound once");
    assert(streams_[0].block->ruleInterner.lookup(ownTheorem) > 0
        && "compressor exclusion must name an input theorem");
    reader.theoremStoreExcludedTextId = reader.lbStateInterner.encode(ownTheorem);
    reader.theoremStore = this;
    reader.theoremStoreStream = streams_[0].streamLb;
    reader.theoremStoreCursor = 1;
    reader.theoremStoreCursorBefore = 1;
}

/// @brief Bind a redundancy-filter node to the whole frozen source.
/// @details No exclusion is stored: the excluded original of the node's store
/// side stays zero, which every exclusion reader treats as no exclusion. The
/// flag `Memory::theoremStoreWholePool` records that the binding is intended
/// (D-757).
/// @param reader Independent redundancy-filter node, bound to no source yet.
/// @return Nothing.
/// @invariant Compression is active and the source is frozen and nonempty;
///            each reader is bound once (asserted).
/// @see bindCompressionReader, cumulativeSide.
void TheoremStore::bindWholePoolReader(Memory& reader) const {
    assert(parameters_.compressor_mode && compressionExclusion_ && streamCount_ == 1
        && !installWindowOpen_ && "a whole-pool reader requires a frozen nonempty source");
    assert(reader.theoremStore == nullptr && reader.theoremStoreExcludedTextId == 0
        && !reader.theoremStoreWholePool && "a whole-pool reader is bound once");
    reader.theoremStoreWholePool = true;
    reader.theoremStore = this;
    reader.theoremStoreStream = streams_[0].streamLb;
    reader.theoremStoreCursor = 1;
    reader.theoremStoreCursorBefore = 1;
}

/// @brief Report the source's compressor ownership policy.
/// @details A pool sets this policy before installation; teardown clears it.
/// @return Whether this is a dedicated compressor source.
bool TheoremStore::hasCompressionExclusion() const { return compressionExclusion_; }


/// @brief Destroy the store after the native grid's teardown.
/// @return None.
TheoremStore::~TheoremStore() = default;

/// @brief Read the number of existing native theorem streams.
/// @details Stream creation is serialized at the install seam.
/// @return The number of stores available for projection.
int32_t TheoremStore::streamCount() const { return streamCount_; }

/// @brief Read one existing native store block by stream ordinal.
/// @details The block is never deloaded.
/// @param index Stream ordinal in the native creation order.
/// @return The corresponding store block.
const Memory& TheoremStore::blockAt(int32_t index) const {
    assert(!installWindowOpen_ && "TheoremStore: shared readers require a closed installation window");
    assert(index >= 0 && index < streamCount_ && streams_[index].block != nullptr);
    return *streams_[index].block;
}



/// @brief The stream record of a stream block.
///
/// @details
/// A linear scan over at most two records (the root stream and, in
/// incubator mode, the anchor stream).
/// @param streamLb The stream block.
/// @return The record, or `nullptr` when the stream has had no install.
const TheoremStore::Stream* TheoremStore::findStream(const Memory& streamLb) const {
    for (int32_t i = 0; i < streamCount_; ++i)
        if (streams_[i].streamLb == &streamLb) return &streams_[i];
    return nullptr;
}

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
void TheoremStore::rebuildStorePatternStamps(Stream& s) {
    assert(s.block != nullptr && s.columns != nullptr);
    LbArena tempArena(&lbMemory());
    DirtyState tempDirty = DirtyState::Clean;
    ColdHashSet<PodKeyStore<int64_t>> cores(&tempArena, &tempDirty);
    PagedVector<int64_t> sums(&tempArena, &tempDirty);
    uint64_t shared = 0;
    accumulatePremisePatternMapStamps(s.block->overallHashMemory.premisePatterns,
        /*storeMode=*/true, cores, sums, shared);
    assert(shared == 0 && "TheoremStore::rebuildStorePatternStamps: store block must not close scopes");
    assert(sums.size() == cores.count());

    struct CoreStamp {
        int64_t corePair;
        uint64_t sum;
    };
    std::vector<CoreStamp> sorted;
    sorted.reserve(static_cast<size_t>(cores.count()));
    for (int32_t id = 1; id <= cores.count(); ++id) {
        sorted.push_back({cores.keyAt(id), static_cast<uint64_t>(sums[id - 1])});
    }
    std::sort(sorted.begin(), sorted.end(), [](const CoreStamp& a, const CoreStamp& b) {
        return a.corePair < b.corePair;
    });

    StreamColumns& cols = *s.columns;
    assert(cols.patternCores.size() == cols.patternSums.size());
    bool changed = static_cast<size_t>(cols.patternCores.size()) != sorted.size();
    if (!changed) {
        for (size_t i = 0; i < sorted.size(); ++i) {
            const int32_t idx = static_cast<int32_t>(i);
            if (cols.patternCores[idx] != sorted[i].corePair || cols.patternSums[idx] != sorted[i].sum) {
                changed = true;
                break;
            }
        }
    }
    if (changed) {
        cols.patternCores.truncate(0);
        cols.patternSums.truncate(0);
        for (const CoreStamp& entry : sorted) {
            cols.patternCores.push_back(entry.corePair);
            cols.patternSums.push_back(entry.sum);
        }
        ++cols.patternStampVersion;
    }
}

/// @brief Record the premise cores of the rules a stream's store gained since
///        the last walk as premise cores of the current segment.
///
/// @details
/// The cores `forEachPremiseCore` reads in a block: every premise atom of a
/// store rule record carries its signed predicate. Records are append-only,
/// so indexes from the last walk on are new rules; a new record in the pool of
/// all rules yields the predicate and polarity of each of its premises. Refill
/// restarts the walk at the records it appends; a recorded core keeps its
/// first surviving segment.
/// @param s The stream.
/// @return Nothing.
void TheoremStore::recordNewCores(Stream& s) {
    const JoinRuleStore& store = s.block->joinRules;
    for (int32_t r = s.walkedRecords; r < store.rules.size(); ++r) {
        const JoinRuleRecord& record = store.rules[r];
        if ((record.pools & JoinRuleStore::kPoolAll) == 0) continue;
        for (int32_t p = 0; p < record.premiseCount; ++p) {
            const JoinAtom& atom = store.atoms[record.firstAtom + p];
            assert(atom.nameId > 0 && (atom.negation == 0 || atom.negation == 1));
            const int64_t packed = packInt32Pair(atom.nameId, atom.negation);
            bool known = false;
            for (int32_t i = 0; i < s.coreCount && !known; ++i) known = s.columns->cores[i] == packed;
            if (known) continue;
            s.columns->cores.push_back(packed);
            s.columns->coreSegments.push_back(s.segment);
            ++s.coreCount;
        }
    }
    s.walkedRecords = store.rules.size();
}

/// @brief Install one closed theorem compact into the store of the stream
///        whose log carries it.
///
/// @details
/// Creates the stream's store block on its first install: a `Memory` on the
/// never-deloaded LB-body pool, level 0, active, keyed
/// `TheoremStore_<stream ordinal>`, outside the grid, the steward and the
/// mail log. Opens a new segment when a proof burst ran since the stream's
/// last segment opened (the store block's mailed pool is emptied, so it
/// holds the rules of this seam window's theorems only). A compact the store
/// already holds is a defined no-op, as a second arrival is in a block (Site
/// F). Otherwise the compact runs through the status-3 door exactly as a
/// block's mail absorb offers a mailed statement: iteration -1, the empty
/// level run, at `main`; its one history line is a zero-dependency
/// `broadcast` row (the store block's history is never read or exported).
/// Then the compact's segment, the segment's chain end and the new premise
/// cores are recorded; the store's only remaining-argument set must be the
/// empty one (a closed theorem's rules carry no `u_` literal); while blocks
/// read the store, its rule-head index is brought up to date here, at the
/// seam, because blocks read it in parallel.
/// @param streamLb The block whose mail log the compact is committed to.
/// @param compact  The closed compact `(implication<N>[])`, already compiled
///                 into the definition registry.
/// @param original Published expanded spelling; empty for direct component installs.
/// An explicit window defers the index flush and derived-reader metadata until
/// endInstallWindow; a standalone call owns one immediate window.
/// @return Nothing.
/// @pre Single-threaded seam; neither compressor mode nor the
///      counterexample filter is active.
void TheoremStore::install(const Memory& streamLb, StrSpan compact, StrSpan original) {
    assert(!parameters_.compressor_mode
        && "TheoremStore::install: compressor nodes hold their own theorems");
    assert(CompactExpressionSyntax::isCompactImplicationSpan(compact)
        && "TheoremStore::install: a theorem travels as its implication compact");
    if (original.len > 0) notePublication(compact, original);
    if (holds(streamLb, compact)) return;
    const bool ownsWindow = !installWindowOpen_;
    if (ownsWindow) beginInstallWindow();
    assert(installWindowBurst_ == proofBurstNumber_
        && "TheoremStore: a proof burst cannot cross an installation window");
    Stream* s = nullptr;
    for (int32_t i = 0; i < streamCount_; ++i)
        if (streams_[i].streamLb == &streamLb) s = &streams_[i];
    if (s == nullptr) {
        assert(streamCount_ < kMaxStreams
            && "TheoremStore::install: more streams than the root and the anchor stream");
        s = &streams_[streamCount_];
        s->streamLb = &streamLb;
        s->block = lbStore_.create<Memory>(&lbMemory());
        s->block->theoremStoreBlock = true;
        s->catalog = std::make_unique<SourceCatalog>(*s->block);
        s->columns = std::make_unique<StreamColumns>(*s->block);
        s->arrivalCatalog = std::make_unique<ArrivalCatalog>(*s->block);
        s->block->level = 0;
        s->block->isActive = true;
        s->block->setExprKey("TheoremStore_" + std::to_string(streamCount_));
        // The store installs with its readers' anchor element.
        for (int32_t i = 0; i < readerCount_; ++i)
            if (readers_[i].streamLb == &streamLb) s->block->anchorContext = readers_[i].reader;
        ++streamCount_;
    }
    if (s->segmentBurst != proofBurstNumber_) {
        assert(!s->stagingOpen && "TheoremStore: a proof burst cannot cross an installation window");
        ++s->segment;
        s->segmentBurst = proofBurstNumber_;
        s->block->joinRules.resetPool(JoinRuleStore::kPoolMailed);
        s->columns->setChainEnd(s->segment, s->columns->chainEnd(s->segment - 1));
    }
    if (!s->stagingOpen) {
        assert(s->block->ruleStagingArmDepth == 0);
        ++s->block->ruleStagingArmDepth;
        s->stagingOpen = true;
    }
    assert(s->arrivalCatalog && "TheoremStore::install: stream missing arrivalCatalog");
    ArrivalCatalog& arrivalCat = *s->arrivalCatalog;
    // The door re-offers the deposited compact as a statement and, with
    // history on, reads its first history line there; a block holds the
    // mail's rows by then. The store block's history is never read or
    // exported, so one zero-dependency `broadcast` line serves.
    {
        StoreArrivalCapture capture;
        capture.catalog = &arrivalCat;
        capture.compact = compact;
        capture.originBegin = arrivalCat.origins.size();
        capture.ruleBegin = arrivalCat.rules.size();
        capture.installSegment = s->segment;
        capture.unaryRuleSegments = &s->columns->unaryRuleSegments;
        capture.unaryRuleLatestSegments = &s->columns->unaryRuleLatestSegments;
        capture.unarySourceSegments = &s->columns->unarySourceSegments;
        capture.unarySourceLatestSegments = &s->columns->unarySourceLatestSegments;
        capture.maxPositiveEqMultiPremiseSegment = &s->maxPositiveEqMultiPremiseSegment;
        ActiveArrivalCaptureGuard captureGuard(&capture);
        statementMemory_.addExprToMemoryBlock(compact, *s->block,
            /*iteration=*/-1, /*status=*/3, /*involvedLevels=*/nullptr, /*count=*/0,
            TransientOrigin{ true, OriginTag::broadcast, nullptr, 0 },
            /*coreId=*/-1, /*auxyIndex=*/-1,
            StrSpan("main", 4), /*doNotDisintegrate=*/false);
        assert(!capture.ruleOpen && !capture.capturingNormalRule
            && "TheoremStore::install: unclosed rule capture after compact install");
        CompactArrivalPlan plan;
        const StrSpan compactCoreSpan = extractExpressionSpan(compact);
        const StaticLogicalEntity* compactEntity =
            statementMemory_.definitions.staticImage().compiledEntity(compactCoreSpan);
        assert(compactEntity != nullptr
            && "TheoremStore::install: a closed compact must have a compiled entity");
        plan.compactCoreId = arrivalCat.textTable.intern(compactCoreSpan);
        plan.segment = s->segment;
        plan.usable = capture.usable ? 1 : 0;
        plan.hasAnchorContext = s->block->anchorContext != nullptr ? 1 : 0;
        plan.hasDisintOrigins = parameters_.trackHistory ? 1 : 0;
        plan.capturedSupportingCount = static_cast<int32_t>(compactEntity->supportingImplications.size());
        plan.capturedComposedSupportingCount = static_cast<int32_t>(compactEntity->composedSupportingImplications.size());
        plan.capturedContrapositiveCount = static_cast<int32_t>(compactEntity->contrapositives.size());
        plan.originBegin = capture.originBegin;
        plan.originCount = arrivalCat.origins.size() - capture.originBegin;
        plan.ruleBegin = capture.ruleBegin;
        plan.ruleCount = arrivalCat.rules.size() - capture.ruleBegin;
        bool pureOnly = (plan.usable != 0 && plan.ruleCount > 0);
        for (int32_t ri = 0; ri < plan.ruleCount && pureOnly; ++ri) {
            const PreRule& pr = arrivalCat.rules[plan.ruleBegin + ri];
            if (pr.demandBuilt != 0 || pr.orHeadGated != 0 || pr.bracketLemma != 0) {
                pureOnly = false;
                break;
            }
            for (int32_t c = 0; c < pr.copyCount; ++c) {
                const PreCopy& cp = arrivalCat.copies[pr.copyBegin + c];
                if (cp.premCount < 2 || cp.hasAdmissionDemand != 0) {
                    pureOnly = false;
                    break;
                }
                if (c == 0) {
                    for (int32_t p = 0; p < cp.premCount; ++p) {
                        assert(!DemandBuiltRuleRegistry::instance().citesHead(
                            arrivalCat.text(arrivalCat.premiseAtomIds[cp.premBegin + p]))
                            && "TheoremStore::install: a rule cites a demand-built rule's head as a premise");
                    }
                }
            }
        }
        plan.pureStoreOnly = pureOnly ? 1 : 0;
        const int32_t planIdx = arrivalCat.plans.size();
        arrivalCat.plans.push_back(plan);
        const NameId installedCompactId = s->block->nameMap.lookup(compact);
        assert(installedCompactId != 0
            && "TheoremStore::install: a registered compact without a name id");
        arrivalCat.compactToPlan.insert(installedCompactId, planIdx);
    }
    assert(lookupStatementFlags(s->block->intKnownStatements, s->block->nameMap,
                                compact, StrSpan("main", 4)) != nullptr
        && "TheoremStore::install: the door registered no carrier for the compact");
    // The compact's segment, kept sorted by the compact's store name id.
    const NameId compactId = s->block->nameMap.lookup(compact);
    assert(compactId != 0 && "TheoremStore::install: a registered compact without a name id");
    StreamColumns& columns = *s->columns;
    {
        const auto& su = s->block->lbMemory.unaryComposition;
        assert(columns.unaryRuleSegments.size() == su.ruleInfo.size()
            && columns.unaryRuleLatestSegments.size() == su.ruleInfo.size()
            && columns.unarySourceSegments.size() == su.sourceInfo.size()
            && columns.unarySourceLatestSegments.size() == su.sourceInfo.size()
            && "TheoremStore::install: unary segment columns out of sync with store unaryComposition");
    }
    assert(columns.compactIds.size() == s->theorems);
    int32_t at = s->theorems;
    while (at > 0 && columns.compactIds[at - 1] > compactId) --at;
    assert((at == 0 || columns.compactIds[at - 1] != compactId)
        && "TheoremStore::install: a compact recorded twice");
    s->catalog->arrivalOrder.push_back(compactId);
    columns.compactIds.insertAt(at, compactId);
    columns.compactSegments.insertAt(at, s->segment);
    columns.compactTags.insertAt(at, static_cast<uint8_t>(0));
    ++s->theorems;
    if (ownsWindow) endInstallWindow();
}

/// @brief Open one single-threaded publication installation window.
/// @details Touched streams acquire their existing staging lazily; no new
/// staging registry or allocation policy is introduced. Input order is unchanged.
/// @return Nothing.
/// @invariant No nested window and no concurrent shared reader.
void TheoremStore::beginInstallWindow() {
    assert(!installWindowOpen_ && "TheoremStore: installation windows do not nest");
    installWindowOpen_ = true;
    installWindowBurst_ = proofBurstNumber_;
}

/// @brief Flush every touched stream without applying input retirements.
/// @details Closes ordinary rule-index staging, records segment chain ends,
/// new premise cores, and head-index metadata, and closes the open
/// installation window without calling `applyInputRetirements`.
/// @return Nothing.
/// @invariant One matching begin precedes this close, before mail publication.
void TheoremStore::closeInstallWindowNoRetire() {
    assert(installWindowOpen_ && "TheoremStore: closing an installation window requires an open window");
    assert(installWindowBurst_ == proofBurstNumber_
        && "TheoremStore: a proof burst cannot cross an installation window");
    for (int32_t i = 0; i < streamCount_; ++i) {
        Stream& s = streams_[i];
        if (!s.stagingOpen) continue;
        assert(s.block->ruleStagingArmDepth == 1);
        --s.block->ruleStagingArmDepth;
        // The copy catalog gains the copies of this window's join records
        // (appended since the last walk) that a rule owns in the pool of all
        // rules.
        const JoinRuleStore& windowRules = s.block->joinRules;
        for (int32_t r = s.walkedRecords; r < windowRules.rules.size(); ++r) {
            const JoinRuleRecord& record = windowRules.rules[r];
            if (!windowRules.ownedIn(record, JoinRuleStore::kPoolAll)) continue;
            const uint64_t owner = static_cast<uint64_t>(record.owner);
            assert(static_cast<NameId>(owner & 0xffffffffu) == NameMap::MAIN_ID);
            s.catalog->copies.mint(static_cast<int32_t>(owner >> 32));
        }
        HashRuleIndex::closeRuleIndexStaging(*s.block);
        s.stagingOpen = false;
        s.columns->setChainEnd(s.segment, s.block->overallHashMemory.originals.count());
        recordNewCores(s);
        if (!refilling_) rebuildStorePatternStamps(s);
        // A store rule is closed: no premise of its records holds a fixed
        // (`u_`) argument.
        const JoinRuleStore& storeRules = s.block->joinRules;
        for (int32_t atom = 0; atom < storeRules.atoms.size(); ++atom)
            for (int32_t a = 0; a < storeRules.atoms[atom].arity; ++a)
                assert(storeRules.atoms[atom].variable[a] >= 0
                    && "TheoremStore::install: a store rule with a u_ literal");
        if (theoremStoreMode() != 0) integrationProcessor_.ensureOriginalsHeadIndexBuilt(*s.block);
    }
    installWindowOpen_ = false;
}

/// @brief Publish every touched stream's staged indexes and derived readers.
/// @details Closes the install window via `closeInstallWindowNoRetire()` and
/// triggers any pending input retirements when not inside a refill.
/// @return Nothing.
/// @invariant One matching begin precedes this close, before mail publication.
void TheoremStore::endInstallWindow() {
    closeInstallWindowNoRetire();
    if (!refilling_ && publications_ && publications_->retiredCount != 0) {
        assert(retirementInstaller_ != nullptr);
        applyInputRetirements(*retirementInstaller_);
    }
}

/// @brief Record a block that pulls a stream's log: the stream's store
///        installs with that block's anchor element.
///
/// @details
/// The first reader of a stream becomes the stream's anchor context; every
/// later reader must carry the same anchor arguments (asserted), so one store
/// serves them all. The store block does not exist yet (asserted): readers are
/// noted at the mail registration, before the batch's first install.
/// @param streamLb   The stream block whose log the reader pulls.
/// @param reader     The reading block.
/// @param anchorName The batch anchor's name.
/// @return Nothing.
void TheoremStore::noteStreamReader(const Memory& streamLb, const Memory& reader, StrSpan anchorName) {
    assert(findStream(streamLb) == nullptr
        && "TheoremStore::noteStreamReader: readers are noted before the stream's first install");
    for (int32_t i = 0; i < readerCount_; ++i) {
        if (readers_[i].streamLb != &streamLb) continue;
        StrSpan first[ExecutionParameters::MAX_ARITY];
        StrSpan mine[ExecutionParameters::MAX_ARITY];
        const int32_t firstN = ScopeSyntax::anchorArgumentSpans(*readers_[i].reader, anchorName,
            first, ExecutionParameters::MAX_ARITY);
        const int32_t mineN = ScopeSyntax::anchorArgumentSpans(reader, anchorName,
            mine, ExecutionParameters::MAX_ARITY);
        bool same = firstN == mineN;
        for (int32_t a = 0; same && a < firstN; ++a) same = equalSpans(first[a], mine[a]);
        assert(same && "TheoremStore::noteStreamReader: two readers of one stream with different anchor elements");
        (void)same;
        return;
    }
    assert(readerCount_ < kMaxStreams && "TheoremStore::noteStreamReader: more streams than kMaxStreams");
    readers_[readerCount_].streamLb = &streamLb;
    readers_[readerCount_].reader = &reader;
    ++readerCount_;
}

/// @brief Whether the stream's store holds a compact.
///
/// @details
/// A non-minting probe of the stream's sorted compact table
/// (`columns->compactIds`), safe while blocks run in parallel: the store is
/// written only at single-threaded seams. Auxiliary disintegration products
/// (supporting implications, contrapositives) are never inserted into
/// `compactIds`, so `holds`, `segmentOf`, `notePublicationTag`, and
/// `publicationTag` agree on the exact set of installed top-level compacts.
/// @param streamLb The stream block.
/// @param compact  The compact text.
/// @return True exactly when the compact was installed into this stream's
///         store.
bool TheoremStore::holds(const Memory& streamLb, StrSpan compact) const {
    const Stream* s = findStream(streamLb);
    if (s == nullptr) return false;
    const NameId compactId = s->block->nameMap.lookup(compact);
    if (compactId == 0) return false;
    int32_t lo = 0;
    int32_t hi = s->theorems;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (s->columns->compactIds[mid] < compactId) lo = mid + 1;
        else hi = mid;
    }
    return lo < s->theorems && s->columns->compactIds[lo] == compactId;
}

/// @brief Whether the stream's store holds a rule text as one of its
///        installed copies.
///
/// @details
/// A non-minting lookup of the text in the store's rule interner, then of the
/// permanent copy catalog, which survives withdrawal from the active index.
/// Safe while blocks run in parallel; no source identifier enters block state.
/// @param streamLb The stream block.
/// @param ruleText A rule (copy) text.
/// @return True when the store installed that copy.
bool TheoremStore::holdsRule(const Memory& streamLb, StrSpan ruleText) const {
    const Stream* s = findStream(streamLb);
    if (s == nullptr) return false;
    const int32_t ruleId = s->block->ruleInterner.lookup(ruleText);
    if (ruleId == 0) return false;
    return s->catalog->copies.lookup(ruleId) != 0;
}

/// @brief Whether a compact's installed store expansion includes a given rule text.
///
/// @details
/// A non-minting lookup of @p compact and @p ruleText inside the stream
/// store's permanent `compactExpansions` table (keyed by `compactId` at `main`).
/// Safe while blocks run in parallel: reads only immutable store tables built at
/// single-threaded publication seams.
/// @param streamLb The stream block.
/// @param compact  The owning compact expression text.
/// @param ruleText The expanded implication rule text.
/// @return True when the stream's store recorded @p ruleText under @p compact.
bool TheoremStore::hasExpansionFor(const Memory& streamLb, StrSpan compact, StrSpan ruleText) const {
    const Stream* s = findStream(streamLb);
    if (s == nullptr) return false;
    const NameId compactId = s->block->nameMap.lookup(compact);
    if (compactId == 0) return false;
    const int32_t carrier = s->block->compactExpansions.lookup(
        packStatementKey(compactId, NameMap::MAIN_ID));
    if (carrier == 0) return false;
    const int32_t ruleId = s->block->lbStateInterner.lookup(ruleText);
    if (ruleId == 0) return false;
    for (int32_t row = 0; row < s->block->compactExpansions.runLen(carrier); ++row) {
        if (readCompactExpansionAt(s->block->compactExpansions, carrier, row).implTextId == ruleId)
            return true;
    }
    return false;
}

/// @brief Probe current shared-copy eligibility after compression.
/// @details Copy ownership is aggregated across all surviving original inputs.
/// Permanent history and ownership are not consulted to enable a withdrawn copy.
/// @param streamLb Publishing stream block.
/// @param ruleText Exact installed copy text.
/// @return Whether the current source index has an owner of this copy.
bool TheoremStore::hasActiveRule(const Memory& streamLb, StrSpan ruleText) const {
    const Stream* s = findStream(streamLb);
    if (s == nullptr) return false;
    const int32_t id = s->block->ruleInterner.lookup(ruleText);
    if (id == 0) return false;
    const RuleOwner owner = packRuleOwner(id, NameMap::MAIN_ID);
    RuleOwner owners[JoinRuleStore::kMaxCopyRuleOwners];
    return s->block->joinRules.copyRuleOwners(owner, JoinRuleStore::kPoolAll,
        owners, JoinRuleStore::kMaxCopyRuleOwners) > 0;
}

/// @brief The segment a held compact was installed in.
///
/// @details
/// A binary search over the stream's compacts, sorted by store name id.
/// @param streamLb The stream block.
/// @param compact  A compact the stream's store holds (asserted).
/// @return Its segment, `>= 1`.
int32_t TheoremStore::segmentOf(const Memory& streamLb, StrSpan compact) const {
    const Stream* s = findStream(streamLb);
    assert(s != nullptr && "TheoremStore::segmentOf: the stream holds nothing");
    const NameId compactId = s->block->nameMap.lookup(compact);
    assert(compactId != 0 && "TheoremStore::segmentOf: a compact the store does not hold");
    int32_t lo = 0;
    int32_t hi = s->theorems;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (s->columns->compactIds[mid] < compactId) lo = mid + 1;
        else hi = mid;
    }
    assert(lo < s->theorems && s->columns->compactIds[lo] == compactId
        && "TheoremStore::segmentOf: a compact the store does not hold");
    return s->columns->compactSegments[lo];
}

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
void TheoremStore::notePublicationTag(const Memory& streamLb, StrSpan compact, OriginTag tag) {
    assert((tag == OriginTag::broadcast || tag == OriginTag::externallyProvidedTheorem
            || tag == OriginTag::theorem)
        && "TheoremStore::notePublicationTag: a theorem's publication tag");
    Stream* s = nullptr;
    for (int32_t i = 0; i < streamCount_; ++i)
        if (streams_[i].streamLb == &streamLb) s = &streams_[i];
    assert(s != nullptr && "TheoremStore::notePublicationTag: the stream holds nothing");
    const NameId compactId = s->block->nameMap.lookup(compact);
    assert(compactId != 0 && "TheoremStore::notePublicationTag: a compact the store does not hold");
    int32_t lo = 0;
    int32_t hi = s->theorems;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (s->columns->compactIds[mid] < compactId) lo = mid + 1;
        else hi = mid;
    }
    assert(lo < s->theorems && s->columns->compactIds[lo] == compactId
        && "TheoremStore::notePublicationTag: a compact the store does not hold");
    if (s->columns->compactTags[lo] == 0) {
        const uint8_t code = static_cast<uint8_t>(static_cast<uint8_t>(tag) + 1);
        s->columns->compactTags.setAt(lo, code);
        if (s->arrivalCatalog) {
            if (const int32_t* pidx = s->arrivalCatalog->compactToPlan.find(compactId)) {
                CompactArrivalPlan plan = s->arrivalCatalog->plans[*pidx];
                if (plan.pubTagCode == 0) {
                    plan.pubTagCode = code;
                    s->arrivalCatalog->plans.setAt(*pidx, plan);
                }
            }
        }
    }
}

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
OriginTag TheoremStore::publicationTag(const Memory& streamLb, StrSpan compact) const {
    const Stream* s = findStream(streamLb);
    assert(s != nullptr && "TheoremStore::publicationTag: the stream holds nothing");
    const NameId compactId = s->block->nameMap.lookup(compact);
    assert(compactId != 0 && "TheoremStore::publicationTag: a compact the store does not hold");
    int32_t lo = 0;
    int32_t hi = s->theorems;
    while (lo < hi) {
        const int32_t mid = lo + (hi - lo) / 2;
        if (s->columns->compactIds[mid] < compactId) lo = mid + 1;
        else hi = mid;
    }
    assert(lo < s->theorems && s->columns->compactIds[lo] == compactId
        && "TheoremStore::publicationTag: a compact the store does not hold");
    const uint8_t code = s->columns->compactTags[lo];
    assert(code != 0 && "TheoremStore::publicationTag: a held compact whose publication was never noted");
    return static_cast<OriginTag>(code - 1);
}

/// @brief The store block of a stream.
///
/// @details
/// The block whose overall memory is the stream's cumulative store and whose
/// mailed rule pool is its latest segment.
/// @param streamLb The stream block.
/// @return The store block, or `nullptr` while the stream has had no install
///         (a contracted result: such a stream holds nothing).
const Memory* TheoremStore::storeBlock(const Memory& streamLb) const {
    const Stream* s = findStream(streamLb);
    return s == nullptr ? nullptr : s->block;
}

/// @brief The latest segment number of a stream.
///
/// @details
/// Segments are numbered from 1 in the order they open.
/// @param streamLb The stream block.
/// @return The number of segments opened so far, 0 before any install.
int32_t TheoremStore::latestSegment(const Memory& streamLb) const {
    const Stream* s = findStream(streamLb);
    return s == nullptr ? 0 : s->segment;
}

/// @brief The store's chain count at the end of a segment.
///
/// @details
/// Segment 0 (before any install) ends at chain 0.
/// @param streamLb The stream block.
/// @param segment  A segment number, `0..latestSegment`.
/// @return The number of chains the segments `1..segment` installed.
int32_t TheoremStore::chainEndOfSegment(const Memory& streamLb, int32_t segment) const {
    const Stream* s = findStream(streamLb);
    if (s == nullptr) {
        assert(segment == 0 && "TheoremStore::chainEndOfSegment: a segment of an empty stream");
        return 0;
    }
    assert(segment >= 0 && segment <= s->segment
        && "TheoremStore::chainEndOfSegment: a segment beyond the latest");
    return s->columns->chainEnd(segment);
}

/// @brief The number of theorems a stream's store holds.
///
/// @details
/// Counts distinct compacts; a repeated install is not counted.
/// @param streamLb The stream block.
/// @return The count of distinct compacts installed, 0 before any.
int32_t TheoremStore::theoremCount(const Memory& streamLb) const {
    const Stream* s = findStream(streamLb);
    return s == nullptr ? 0 : s->theorems;
}

/// @brief Return the number of distinct signed premise cores recorded for @p streamLb.
/// @details Reads `Stream::coreCount` (maintained monotonically as new cores enter the store
///          unless a withdrawal rebuild occurs); returns `0` when @p streamLb has no stream.
/// @param streamLb The publishing stream block.
/// @return Count of recorded `(storeCore, polarity)` pairs for @p streamLb.
/// @invariant Read-only; allocates and mints nothing.
/// @see forEachCoreUpTo, storeCoresCacheState.
int32_t TheoremStore::coreCount(const Memory& streamLb) const {
    const Stream* s = findStream(streamLb);
    return s == nullptr ? 0 : s->coreCount;
}

/// @brief The store side batch 1 of a block reads.
///
/// @details
/// An empty window is an inactive side. A window of exactly the latest
/// segment reads the store's mailed pool; any wider catch-up window
/// (`0 <= before < cursor - 1`, from a block's first pull or from a block
/// waking after being parked across multiple segments) reads the cumulative
/// store. A negative `before` asserts.
/// @param block A block that reads a store.
/// @return The side.
StoreSide TheoremStore::windowSide(const Memory& block) const {
    assert(!installWindowOpen_ && "TheoremStore: shared readers require a closed installation window");
    assert(block.theoremStore == this && block.theoremStoreStream != nullptr
        && "TheoremStore::windowSide: the block reads no store");
    const int32_t before = block.theoremStoreCursorBefore;
    const int32_t cursor = block.theoremStoreCursor;
    if (before == cursor) return StoreSide{};
    assert(!compressionExclusion_ && "compressor source has no working arrival window");
    const Stream* s = findStream(*block.theoremStoreStream);
    assert(s != nullptr && cursor == s->segment && before < cursor
        && "TheoremStore::windowSide: the block's cursor is not the stream's latest segment");
    StoreSide side;
    side.cumulative = &s->block->overallHashMemory;
    side.names = &s->block->nameMap;
    side.shadow = theoremStoreMode() == 2;
    if (before == cursor - 1) {
        side.pool = JoinRuleStore::kPoolMailed;
    } else {
        assert(before >= 0
            && "TheoremStore::windowSide: negative cursor before");
        side.pool = JoinRuleStore::kPoolAll;
    }
    return side;
}

/// @brief Refresh stale shared-premise eligibility before phase-1 deposition.
/// @details The source's existing unique index identity changes on refill, not
/// ordinary publication. Each reader refreshes once when next resident; its
/// normal absorb-window close still incorporates newly arrived names and rules.
/// @param reader Resident claimed block bound to this source.
/// @return Nothing.
/// @invariant Only this reader's derived premise snapshot and identity stamp change.
void TheoremStore::refreshReaderPremisesAfterRefill(Memory& reader) const {
    assert(!installWindowOpen_ && reader.theoremStore == this
        && reader.theoremStoreStream != nullptr && reader.lbMemory.manager.resident()
        && "premise refresh requires a resident bound reader and a closed source");
    const Memory* shared = storeBlock(*reader.theoremStoreStream);
    const uint64_t identity = shared == nullptr ? 0 : shared->seminaiveIdentity;
    if (reader.theoremStorePremiseIdentity == identity) return;
    refreshUsedAsPremise(reader);
    reader.theoremStorePremiseIdentity = identity;
}

/// @brief The store side over the cumulative store.
///
/// @details
/// Inactive while the block's cursor is 0 (it has received nothing).
/// @param block A block that reads a store.
/// @return The side.
StoreSide TheoremStore::cumulativeSide(const Memory& block) const {
    assert(!installWindowOpen_ && "TheoremStore: shared readers require a closed installation window");
    assert(block.theoremStore == this && block.theoremStoreStream != nullptr
        && "TheoremStore::cumulativeSide: the block reads no store");
    if (block.theoremStoreCursor == 0) return StoreSide{};
    const Stream* s = findStream(*block.theoremStoreStream);
    assert(s != nullptr && block.theoremStoreCursor <= s->segment
        && "TheoremStore::cumulativeSide: a cursor beyond the stream's latest segment");
    StoreSide side;
    side.pool = JoinRuleStore::kPoolAll;
    side.cumulative = &s->block->overallHashMemory;
    side.names = &s->block->nameMap;
    side.shadow = theoremStoreMode() == 2;
    if (block.theoremStoreExcludedTextId != 0) {
        assert(compressionExclusion_ && !side.shadow);
        side.excludedOriginal = StoreRuleId{s->block->ruleInterner.lookup(
            block.lbStateInterner.decodeView(block.theoremStoreExcludedTextId))};
        assert(side.excludedOriginal.value > 0);
    } else {
        assert((!compressionExclusion_ || block.theoremStoreWholePool)
            && "a compressor-source reader requires its own theorem exclusion or the whole pool");
    }
    return side;
}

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
void TheoremStore::addPatternStamps(const Memory& block, ColdHashSet<PodKeyStore<int64_t>>& cores,
                                    PagedVector<int64_t>& sums, uint64_t& shared) const {
    assert(!installWindowOpen_ && "TheoremStore: shared readers require a closed installation window");
    assert(block.theoremStore == this && block.theoremStoreStream != nullptr
        && "TheoremStore::addPatternStamps: the block reads no store");
    if (block.theoremStoreCursor == 0) return;
    if (theoremStoreMode() != 1 || (compressionExclusion_ && !block.theoremStoreWholePool)) {
        shared += mixPremisePatternBits(
            0x73746f7265ull ^ static_cast<uint64_t>(block.theoremStoreCursor));
        return;
    }
    const Stream* s = findStream(*block.theoremStoreStream);
    assert(s != nullptr && block.theoremStoreCursor <= s->segment
        && "TheoremStore::addPatternStamps: a cursor beyond the stream's latest segment");
    assert(s->block != nullptr && s->columns != nullptr);
    const StreamColumns& cols = *s->columns;
    assert(cols.patternCores.size() == cols.patternSums.size());
    for (int32_t i = 0; i < cols.patternCores.size(); ++i) {
        const int64_t packedCore = cols.patternCores[i];
        const NameId storeCore = static_cast<NameId>(static_cast<uint64_t>(packedCore) >> 32);
        const int32_t polarity = static_cast<int32_t>(static_cast<uint32_t>(packedCore & 0xffffffffull));
        const NameId core = block.nameMap.lookup(s->block->nameMap.decodeView(storeCore));
        if (core == 0) continue; // block never interned this predicate
        const int32_t slot = cores.mint(packInt32Pair(core, polarity));
        while (sums.size() < slot) sums.push_back(0);
        sums.setAt(slot - 1, static_cast<int64_t>(
            static_cast<uint64_t>(sums[slot - 1]) + cols.patternSums[i]));
    }
}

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
uint64_t TheoremStore::patternStampVersion(const Memory& block) const {
    assert(!installWindowOpen_ && "TheoremStore: shared readers require a closed installation window");
    assert(block.theoremStore == this && block.theoremStoreStream != nullptr
        && "TheoremStore::patternStampVersion: the block reads no store");
    if (block.theoremStoreCursor == 0) return 0;
    if (theoremStoreMode() != 1 || (compressionExclusion_ && !block.theoremStoreWholePool)) {
        return (1ull << 63) | static_cast<uint64_t>(block.theoremStoreCursor);
    }
    const Stream* s = findStream(*block.theoremStoreStream);
    assert(s != nullptr && block.theoremStoreCursor <= s->segment
        && "TheoremStore::patternStampVersion: a cursor beyond the stream's latest segment");
    assert(s->columns != nullptr);
    return s->columns->patternStampVersion;
}


/// @brief Whether the received shared theorems have a live premise of one
///        mask record that accepts a row.
///
/// @details The store part of both store filters. Without a compression
/// exclusion it is `premiseRecordAdmitsIn` on the cumulative memory; with one,
/// an owner counts only when its copy is allowed.
///
/// @param side The reading block's store side (active).
/// @param body The reading block.
/// @param translated The row with its predicate in the store's names.
/// @param record A mask record of the row's shape.
/// @param anchors The reading block's anchor names.
/// @return True iff a live allowed store premise of the record accepts the row.
/// @see storePremisePatternAdmits, storePremiseRecordAdmits.
static bool storeRecordAccepts(const StoreSide& side, const Memory& body,
    const IntEncodedExpr& translated, int64_t record, const BlockAnchorNames& anchors) {
    if (side.excludedOriginal.value == 0)
        return premiseRecordAdmitsIn(side.cumulative->premisePatterns, body.nameMap, translated,
                                     record, anchors);
    const auto& patterns = side.cumulative->premisePatterns;
    return forEachRowPatternKey(translated, record, anchors, [&](StrSpan patternKey) {
        const int32_t pattern = patterns.inner().lookup(patternKey);
        if (pattern == 0) return false;
        for (int32_t o = 0; o < patterns.runLen(pattern); ++o) {
            const uint64_t owner = static_cast<uint64_t>(
                premisePatternRunValueAt(patterns, pattern, o));
            const NameId scope = static_cast<NameId>(owner >> 32);
            assert(scope == NameMap::MAIN_ID && !premisePatternScopeClosed(patterns, scope));
            const StoreRuleId copy{static_cast<int32_t>(owner & 0xffffffffu)};
            if (side.allowsCopy(copy)
                && body.nameMap.comparable(scope, translated.validityId)) return true;
        }
        return false;
    });
}

/// @brief Include received shared-theorem patterns in the common row filter.
///
/// @details The pattern union is the same for every request batch.
/// Translation reads existing names only. A missing store predicate
/// is an ordinary nonmatch. Closed theorem patterns have no fixed literals.
///
/// @param body Reading block with a theorem-store binding.
/// @param row Statement in that block's name space.
/// @param localAccepted Verdict from the block's private pattern maps.
/// @param anchors The reading block's anchor names, in its name space: a
///        store premise's anchor-tied slots take them (`forEachRowPatternKey`).
/// @return Union verdict, or verified private verdict in shadow mode.
/// @invariant Store scope main is the reading block's main scope.
bool storePremisePatternAdmits(const Memory& body, const IntEncodedExpr& row,
    bool localAccepted, const BlockAnchorNames& anchors) {
    assert(body.theoremStore != nullptr);
    const StoreSide side = body.theoremStore->cumulativeSide(body);
    if (!side.active()) return localAccepted;
    IntEncodedExpr translated = row;
    translated.nameId = side.names->lookup(body.nameMap.decodeView(row.nameId));
    const auto acceptsShared = [&]() {
        if (translated.nameId == 0) return false;
        const auto& patterns = side.cumulative->premisePatterns;
        char key[kMaxPremisePatternKeyBytes];
        const int32_t shapeLength = premiseShapeKeyInto(translated, key, kMaxPremisePatternKeyBytes);
        const int32_t shape = patterns.inner().lookup(StrSpan(key, shapeLength));
        if (shape == 0) return false;
        for (int32_t m = 0; m < patterns.runLen(shape); ++m) {
            const int64_t record = premisePatternRunValueAt(patterns, shape, m);
            if (storeRecordAccepts(side, body, translated, record, anchors)) return true;
        }
        return false;
    };
    return side.admits(localAccepted, acceptsShared());
}

/// @brief Include the received shared theorems in the verdict of one mask
///        record.
///
/// @details Translates the predicate into the store's names (existing names
/// only; a missing store predicate is an ordinary miss).
///
/// @param body Reading block with a theorem-store binding.
/// @param row Statement in that block's name space.
/// @param record A mask record of the row's shape.
/// @param localAccepted Verdict of the block's own pattern maps for the record.
/// @param anchors The reading block's anchor names.
/// @return Union verdict, or verified private verdict in shadow mode.
/// @see storeRecordAccepts, premiseRecordAdmits.
bool storePremiseRecordAdmits(const Memory& body, const IntEncodedExpr& row,
    int64_t record, bool localAccepted, const BlockAnchorNames& anchors) {
    assert(body.theoremStore != nullptr);
    const StoreSide side = body.theoremStore->cumulativeSide(body);
    if (!side.active()) return localAccepted;
    IntEncodedExpr translated = row;
    translated.nameId = side.names->lookup(body.nameMap.decodeView(row.nameId));
    const bool shared = translated.nameId != 0
        && storeRecordAccepts(side, body, translated, record, anchors);
    return side.admits(localAccepted, shared);
}

/// @brief Add the premises the received shared theorems hold for a row's
///        shape to a list of shape entries.
///
/// @details Translates the predicate into the store's names (existing names
/// only; a missing store predicate is an ordinary miss) and reads the shape
/// key's records and their colour words in the cumulative premise patterns.
///
/// @param body Reading block with a theorem-store binding.
/// @param row A row of the shape in that block's name space.
/// @param entries In/out: the list.
/// @param cap Its capacity.
/// @param count In/out: the number of entries.
/// @return False when the list is full and an entry was left out.
/// @see collectPremiseShapeEntriesIn, storePremisePatternAdmits.
bool storeCollectPremiseShapeEntries(const Memory& body, const IntEncodedExpr& row,
    PremiseShapeEntry* entries, int32_t cap, int32_t& count) {
    assert(body.theoremStore != nullptr);
    const StoreSide side = body.theoremStore->cumulativeSide(body);
    if (!side.active()) return true;
    IntEncodedExpr translated = row;
    translated.nameId = side.names->lookup(body.nameMap.decodeView(row.nameId));
    if (translated.nameId == 0) return true;
    return collectPremiseShapeEntriesIn(side.cumulative->premisePatterns, translated, entries, cap,
                                        count);
}

/// @brief Record the existing publication seam's compact identity.
/// @details An expanded spelling can be retired before its first publication;
/// the later publication fills its compact identity without reviving it.
/// @param compact Already compiled compact text.
/// @param original Published expanded spelling.
/// @return Nothing.
void TheoremStore::notePublication(StrSpan compact, StrSpan original) {
    assert(!compressionExclusion_ && original.len > 0);
    if (!publications_) publications_ = std::make_unique<PublicationCatalog>();
    auto& catalog = *publications_;
    int32_t id = catalog.originals.lookup(original);
    if (id == 0) {
        id = catalog.originals.mint(original);
        assert(id == catalog.compactIds.size() + 1);
        catalog.compactIds.push_back(0);
        catalog.retired.push_back(0);
    }
    const int32_t compactId = catalog.compacts.mint(compact);
    if (compactId > catalog.activeSpellings.size()) {
        assert(compactId == catalog.activeSpellings.size() + 1);
        catalog.activeSpellings.push_back(0);
    }
    const int32_t previous = catalog.compactIds[id - 1];
    assert(previous == 0 || previous == compactId);
    if (previous == 0 && !catalog.retired[id - 1]) {
        const int32_t active = catalog.activeSpellings[compactId - 1];
        assert(active < INT32_MAX);
        catalog.activeSpellings.setAt(compactId - 1, active + 1);
    }
    catalog.compactIds.setAt(id - 1, compactId);
}

/// @brief Remember removed compressor inputs, including not-yet-published inputs.
/// @details Publication identity is attached only by the normal broadcast seam.
/// Existing compact aliases prevent withdrawal while any published spelling is
/// still active. No compilation, mail publication or arrival label is advanced.
/// @param removed Expanded inputs removed by compression.
/// @param installer Existing installer, borrowed for later publication windows.
/// @return Nothing.
void TheoremStore::retireInputs(const std::vector<std::string>& removed,
    HashRuleInstaller& installer) {
    assert(!installWindowOpen_ && !compressionExclusion_ && !parameters_.compressor_mode
        && !refilling_ && "input retirement requires a quiescent normal source");
    assert(retirementInstaller_ == nullptr || retirementInstaller_ == &installer);
    retirementInstaller_ = &installer;
    if (removed.empty()) return;
    if (!publications_) publications_ = std::make_unique<PublicationCatalog>();
    auto& catalog = *publications_;
    for (const auto& original : removed) {
        assert(!original.empty());
        int32_t id = catalog.originals.lookup(StrSpan(original));
        if (id == 0) {
            id = catalog.originals.mint(StrSpan(original));
            assert(id == catalog.compactIds.size() + 1);
            catalog.compactIds.push_back(0);
            catalog.retired.push_back(0);
        }
        if (!catalog.retired[id - 1]) {
            catalog.retired.setAt(id - 1, 1);
            ++catalog.retiredCount;
            const int32_t compactId = catalog.compactIds[id - 1];
            if (compactId != 0) {
                const int32_t active = catalog.activeSpellings[compactId - 1];
                assert(active > 0);
                catalog.activeSpellings.setAt(compactId - 1, active - 1);
            }
        }
    }
    applyInputRetirements(installer);
}

/// @brief Query the permanent batch retirement of an expanded input.
/// @details Unknown inputs and a batch without a publication catalog are active.
/// No compilation or arrival is performed by this read.
/// @param original Expanded compressor input spelling.
/// @return Whether a previous compression retired the input.
bool TheoremStore::inputRetired(StrSpan original) const {
    if (!publications_) return false;
    const int32_t id = publications_->originals.lookup(original);
    return id != 0 && publications_->retired[id - 1] != 0;
}

/// @brief Apply recorded retirement to arrived compact identities.
/// @details An identity is withdrawn once all its currently published spellings
/// have been retired. Already withdrawn identities remain permanent arrivals;
/// their duplicate publications do not reinstall them.
/// @param installer Exact source index installer.
/// @return Nothing.
void TheoremStore::applyInputRetirements(HashRuleInstaller& installer) {
    assert(publications_ != nullptr && !installWindowOpen_ && !refilling_);
    auto& catalog = *publications_;
    std::vector<std::string> removedCompacts;
    for (int32_t stream = 0; stream < streamCount_; ++stream) {
        const Stream& s = streams_[stream];
        for (int32_t at = 0; at < s.catalog->arrivalOrder.size(); ++at) {
            const NameId id = s.catalog->arrivalOrder[at];
            if (s.catalog->withdrawn.lookup(id) != 0) continue;
            const StrSpan compact = s.block->nameMap.decodeView(id);
            const int32_t compactId = catalog.compacts.lookup(compact);
            assert(compactId != 0 && "retirement requires publication identity for every arrived compact");
            assert(compactId <= catalog.activeSpellings.size());
            if (catalog.activeSpellings[compactId - 1] == 0)
                removedCompacts.push_back(compact.toStdString());
        }
    }
    if (!removedCompacts.empty()) withdraw(removedCompacts, installer);
}

/// @brief Report withdrawal independently of permanent arrival registration.
/// @details Compacts remain held after withdrawal so late readers take the history door.
/// @param streamLb Publishing stream block.
/// @param compact A previously arrived closed compact.
/// @return True exactly when the active index no longer includes this compact.
bool TheoremStore::isWithdrawn(const Memory& streamLb, StrSpan compact) const {
    assert(holds(streamLb, compact) && "withdrawal lookup requires an arrived compact");
    const Stream& s = *findStream(streamLb);
    return s.catalog->withdrawn.lookup(s.block->nameMap.lookup(compact)) != 0;
}

/// @brief Look up the precompiled arrival plan for a closed theorem compact.
/// @details Asserts a closed installation window so parallel readers never race installs.
/// @param streamLb Publishing stream block.
/// @param compact  Compact expression span `(implication<N>[])`.
/// @return Lookup handle containing the catalog pointer, plan index, and withdrawal bit.
CompactArrivalLookup TheoremStore::lookupArrivalPlan(const Memory& streamLb, StrSpan compact) const {
    assert(!installWindowOpen_ && "TheoremStore::lookupArrivalPlan: shared readers require a closed window");
    const Stream* s = findStream(streamLb);
    if (s == nullptr || !s->arrivalCatalog) return CompactArrivalLookup{};
    const NameId compactId = s->block->nameMap.lookup(compact);
    if (compactId == 0) return CompactArrivalLookup{};
    const int32_t* pidx = s->arrivalCatalog->compactToPlan.find(compactId);
    if (pidx == nullptr) return CompactArrivalLookup{};
    const bool withdrawn = withdrawals_ && s->catalog->withdrawn.lookup(compactId) != 0;
    return CompactArrivalLookup{ s->arrivalCatalog.get(), *pidx, withdrawn };
}

/// @brief Read the 1-based arrival segment of a shared unary composition rule.
/// @details Asserts stream residency and `storeRuleId` bounds.
/// @param streamLb    Publishing stream block.
/// @param storeRuleId Positive rule ordinal in `unaryComposition.ruleInfo`.
/// @return 1-based arrival segment of the primary rule.
int32_t TheoremStore::storeUnaryRuleSegment(const Memory& streamLb, int32_t storeRuleId) const {
    const Stream* s = findStream(streamLb);
    assert(s != nullptr && "storeUnaryRuleSegment: missing stream");
    assert(storeRuleId > 0 && storeRuleId <= s->columns->unaryRuleSegments.size()
        && "storeUnaryRuleSegment: rule ordinal out of range");
    return s->columns->unaryRuleSegments[storeRuleId - 1];
}

/// @brief Check whether a shared unary rule is visible by `maxSegment` and has an active source.
/// @details Fast O(1) when `!hasWithdrawals()`; with withdrawals, falls back to scanning equivalent
/// active sources up to @p maxSegment and optionally reports the surviving source proof id.
/// @param streamLb       Publishing stream block.
/// @param storeRuleId    Positive rule ordinal in `unaryComposition.ruleInfo`.
/// @param maxSegment     Inclusive segment cap (`mb.theoremStoreCursor`).
/// @param activeProofOut Optional out-parameter receiving an active surviving source proof id.
/// @return True iff visible and backed by at least one active surviving source.
bool TheoremStore::storeUnaryRuleAvailable(const Memory& streamLb, int32_t storeRuleId,
                                           int32_t maxSegment, int32_t* activeProofOut) const {
    assert(!installWindowOpen_ && "storeUnaryRuleAvailable: shared readers require a closed window");
    const Stream* s = findStream(streamLb);
    assert(s != nullptr && "storeUnaryRuleAvailable: missing stream");
    const auto& su = s->block->lbMemory.unaryComposition;
    assert(storeRuleId > 0 && storeRuleId <= su.ruleInfo.size()
        && storeRuleId <= s->columns->unaryRuleSegments.size()
        && "storeUnaryRuleAvailable: shared unary rule ordinal out of range");
    const UnaryRuleInfo rule = su.ruleInfo[storeRuleId - 1];
    if (s->columns->unaryRuleSegments[storeRuleId - 1] > maxSegment) return false;
    if (!withdrawals_ || hasActiveRule(streamLb, s->block->ruleInterner.decodeView(rule.proof))) {
        if (activeProofOut != nullptr) *activeProofOut = rule.proof;
        return true;
    }
    const StrSpan normalizedKey = su.rules.keyAt(storeRuleId);
    assert(normalizedKey.len >= 16);
    for (int32_t id = 1; id <= su.sources.count(); ++id) {
        if (!su.sourceActive[id - 1]) continue;
        if (s->columns->unarySourceSegments[id - 1] > maxSegment) continue;
        const UnaryRuleInfo other = su.sourceInfo[id - 1];
        if (other.premise != rule.premise || other.head != rule.head
            || other.scope != rule.scope || other.premiseCount != rule.premiseCount) continue;
        const StrSpan sourceKey = su.sources.keyAt(id);
        if (sourceKey.len != normalizedKey.len
            || std::memcmp(sourceKey.ptr + 12, normalizedKey.ptr + 12,
                           static_cast<std::size_t>(sourceKey.len - 12)) != 0) continue;
        if (hasActiveRule(streamLb, s->block->ruleInterner.decodeView(other.proof))) {
            if (activeProofOut != nullptr) *activeProofOut = other.proof;
            return true;
        }
    }
    return false;
}

/// @brief Check whether any active source for a shared unary rule arrived in `(afterSegment, maxSegment]`.
/// @details Detects both newly created shared rules and later equivalent reactivations of rules
/// whose original source was withdrawn in an earlier compression round.
/// @param streamLb     Publishing stream block.
/// @param storeRuleId  Positive rule ordinal in `unaryComposition.ruleInfo`.
/// @param afterSegment Exclusive lower bound (`store.walkedStoreSegment`).
/// @param maxSegment   Inclusive upper bound (`mb.theoremStoreCursor`).
/// @return True iff an active source for @p storeRuleId arrived in `(afterSegment, maxSegment]`.
bool TheoremStore::storeUnaryRuleActiveInSegmentRange(const Memory& streamLb, int32_t storeRuleId,
                                                        int32_t afterSegment, int32_t maxSegment) const {
    assert(!installWindowOpen_ && "storeUnaryRuleActiveInSegmentRange: shared readers require a closed window");
    const Stream* s = findStream(streamLb);
    assert(s != nullptr && "storeUnaryRuleActiveInSegmentRange: missing stream");
    const auto& su = s->block->lbMemory.unaryComposition;
    assert(storeRuleId > 0 && storeRuleId <= su.ruleInfo.size()
        && storeRuleId <= s->columns->unaryRuleSegments.size()
        && "storeUnaryRuleActiveInSegmentRange: shared unary rule ordinal out of range");
    const int32_t primarySeg = s->columns->unaryRuleSegments[storeRuleId - 1];
    if (!withdrawals_) return primarySeg > afterSegment && primarySeg <= maxSegment;
    const UnaryRuleInfo rule = su.ruleInfo[storeRuleId - 1];
    const int32_t primaryLatest = s->columns->unaryRuleLatestSegments[storeRuleId - 1];
    if (((primarySeg > afterSegment && primarySeg <= maxSegment)
            || (primaryLatest > afterSegment && primaryLatest <= maxSegment))
        && hasActiveRule(streamLb, s->block->ruleInterner.decodeView(rule.proof))) {
        return true;
    }
    const StrSpan normalizedKey = su.rules.keyAt(storeRuleId);
    assert(normalizedKey.len >= 16);
    for (int32_t id = 1; id <= su.sources.count(); ++id) {
        if (!su.sourceActive[id - 1]) continue;
        const int32_t seg = s->columns->unarySourceSegments[id - 1];
        const int32_t latestSeg = s->columns->unarySourceLatestSegments[id - 1];
        if (!((seg > afterSegment && seg <= maxSegment)
                || (latestSeg > afterSegment && latestSeg <= maxSegment))) continue;
        const UnaryRuleInfo other = su.sourceInfo[id - 1];
        if (other.premise != rule.premise || other.head != rule.head
            || other.scope != rule.scope || other.premiseCount != rule.premiseCount) continue;
        const StrSpan sourceKey = su.sources.keyAt(id);
        if (sourceKey.len != normalizedKey.len
            || std::memcmp(sourceKey.ptr + 12, normalizedKey.ptr + 12,
                           static_cast<std::size_t>(sourceKey.len - 12)) != 0) continue;
        if (hasActiveRule(streamLb, s->block->ruleInterner.decodeView(other.proof))) return true;
    }
    return false;
}

/// @brief Whether the stream store gained any multi-premise rule carrying a positive equality premise after @p afterSegment.
/// @details Compares the stream's high-water segment recorded during `TheoremStore::install` against @p afterSegment and ensures @p afterSegment lies strictly below @p maxSegment. Conservatively returns `true` when the high-water segment exceeds @p maxSegment; callers filter individual rules via `storeUnaryRuleAvailable`.
/// @param streamLb     Publishing stream block.
/// @param afterSegment Exclusive lower segment bound (`store.transferStoreSegment`).
/// @param maxSegment   Inclusive upper segment bound (`mb.theoremStoreCursor`).
/// @return `true` iff a multi-premise positive-equality rule may have arrived or reactivated in `(afterSegment, maxSegment]`.
/// @invariant Closed installation window and non-negative segment bounds (asserted); pure read, 0% heap.
/// @see UnaryRuleInfo::kHasPositiveEqPremise, UnaryIntegrationProcessor::transferUnaryIntegrationDemands.
bool TheoremStore::hasPositiveEqMultiPremiseAfter(const Memory& streamLb,
                                                  int32_t afterSegment,
                                                  int32_t maxSegment) const {
    assert(!installWindowOpen_
        && "TheoremStore::hasPositiveEqMultiPremiseAfter: shared readers require a closed window");
    assert(afterSegment >= 0 && maxSegment >= 0
        && "TheoremStore::hasPositiveEqMultiPremiseAfter: segment bounds must be non-negative");
    const Stream* s = findStream(streamLb);
    return s != nullptr && s->maxPositiveEqMultiPremiseSegment > afterSegment && afterSegment < maxSegment;
}

/// @brief Rebuild the shared index after withdrawing known theorem compacts.
/// @details Kept carriers replay their stored installation records in original
/// publication order. Only indexes change: histories, identifier tables, arrival
/// segments and independent block state remain intact. The latest working segment
/// contains only surviving inputs from that original segment.
/// @param compacts Closed compacts removed by this compression.
/// @param installer Existing exact index installation component.
/// @return Nothing.
/// @invariant No reader or publication window overlaps this seam.
void TheoremStore::withdraw(const std::vector<std::string>& compacts,
    HashRuleInstaller& installer) {
    assert(!installWindowOpen_ && !compressionExclusion_ && !parameters_.compressor_mode
        && !refilling_ && "theorem withdrawal requires a quiescent normal source");
    if (compacts.empty()) return;
    refilling_ = true;
    bool touched[kMaxStreams]{};
    for (const auto& compact : compacts) {
        bool known = false;
        for (int32_t i = 0; i < streamCount_; ++i) {
            Stream& s = streams_[i];
            if (!holds(*s.streamLb, StrSpan(compact))) continue;
            known = true;
            const NameId id = s.block->nameMap.lookup(StrSpan(compact));
            if (s.catalog->withdrawn.lookup(id) != 0) continue;
            s.catalog->withdrawn.mint(id);
            touched[i] = true;
            withdrawals_ = true;
        }
        assert(known && "theorem withdrawal requires a known compact");
    }
    ScratchArena& strings = scratchArenas().forSlot(scratchArenas().slotCount() - 1);
    RuleIndexOp op;
    op.indexOnly = true;
    for (int32_t i = 0; i < streamCount_; ++i) {
        if (!touched[i]) continue;
        Stream& s = streams_[i];
        Memory& block = *s.block;
        assert(block.ruleStagingArmDepth == 0);
        // The mailed pool is reset right after the pool of all rules: the
        // mailed ownership that emptying the store's columns may drop
        // (`JoinRuleStore::resetPool`) is never read.
        block.overallHashMemory.resetToFresh();
        block.joinRules.resetPool(JoinRuleStore::kPoolMailed);
        block.seminaiveIdentity = Memory::nextSeminaiveIdentity();
        s.coreCount = 0;
        s.walkedRecords = block.joinRules.rules.size();
        s.columns->cores.truncate(0);
        s.columns->coreSegments.truncate(0);
        const int32_t latest = s.segment;
        int32_t arrival = 0;
        for (int32_t segment = 1; segment <= latest; ++segment) {
            s.segment = segment;
            beginInstallWindow();
            s.stagingOpen = true;
            ++block.ruleStagingArmDepth;
            while (arrival < s.catalog->arrivalOrder.size()) {
                const NameId compactId = s.catalog->arrivalOrder[arrival];
                const int32_t originalSegment = segmentOf(*s.streamLb, block.nameMap.decodeView(compactId));
                assert(originalSegment >= segment);
                if (originalSegment != segment) break;
                ++arrival;
                if (s.catalog->withdrawn.lookup(compactId) != 0) continue;
                const int32_t carrier = block.compactExpansions.lookup(
                    packStatementKey(compactId, NameMap::MAIN_ID));
                // Demand-built inputs have a registered carrier but no active rule index.
                if (carrier == 0) continue;
                for (int32_t row = 0; row < block.compactExpansions.runLen(carrier); ++row) {
                    ScratchScope frame(strings);
                    const CompactExpansionRec record = readCompactExpansionAt(block.compactExpansions, carrier, row);
                    // The store deposits every theorem at status 3: every rule
                    // it installed is an external rule.
                    assert(record.kind == RuleInstallKind::External);
                    const StrSpan ruleView = block.lbStateInterner.decodeView(record.implTextId);
                    const ScratchString rule = ScratchString::copyFrom(strings, ruleView.ptr, ruleView.len);
                    const StrSpan scopeView = block.lbStateInterner.decodeView(record.scopeId);
                    const ScratchString scope = ScratchString::copyFrom(strings, scopeView.ptr, scopeView.len);
                    assert(equalSpans(scope, StrSpan("main", 4)));
                    StrSpan chain[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                    StrSpan remaining[ExecutionParameters::MAX_ADMISSION_REM_ARGS], head;
                    int32_t chainCount = 0, remainingCount = 0;
                    installer.decomposeImplicationForInstall(rule, strings,
                        chain, chainCount, head, remaining, remainingCount);
                    assert(remainingCount == 0);
                    installer.addToHashMemory(chain, chainCount, head, remaining, remainingCount,
                        block,
                        JoinRuleStore::kPoolAll | (segment == latest ? JoinRuleStore::kPoolMailed : 0),
                        nullptr, 0, rule,
                        parameters_.maxIterationNumberVariable, parameters_.standardMaxSecondaryNumber,
                        false, parameters_.minNumOperatorsKey, StrSpan("implication", 11),
                        false, rule, scope, op,
                        false, false);
                }
            }
            closeInstallWindowNoRetire();
        }
        assert(arrival == s.catalog->arrivalOrder.size());
        s.segment = latest;
        rebuildStorePatternStamps(s);
    }
    refilling_ = false;
}

/// @brief Synchronize derived join-rule indices and cached static metadata across
///        every active stream's theorem-store block at a single-threaded seam.
///
/// @details
/// Asserts that no installation window is open and invokes
/// `JoinFiring::syncRuleIndexMeta` with `buildBitsets = true` on every stream
/// that holds a resident store block so parallel Phase 2 readers read updated
/// postings, `JoinRuleStaticMeta`, and exact per-`(pred, neg, arity)` rule
/// bitsets without locks.
///
/// @return Nothing.
/// @see JoinFiring::syncRuleIndexMeta, OwnJoinRuleIndex.
void TheoremStore::syncJoinRuleIndexes() {
    assert(!installWindowOpen_ && "TheoremStore::syncJoinRuleIndexes: window must be closed");
    for (int32_t i = 0; i < streamCount_; ++i) {
        Memory* block = streams_[i].block;
        assert(block != nullptr && block->lbMemory.manager.resident()
            && "TheoremStore::syncJoinRuleIndexes: a store block is never deloaded");
        JoinFiring::syncRuleIndexMeta(block->lbMemory.ownJoinRuleIndex, block->joinRules,
                                      block->nameMap, block->ruleInterner, /*buildBitsets=*/true);
    }
}

/// @brief Release every store block (batch teardown).
///
/// @details
/// Empties each store block's cold containers before its arena goes, as
/// `ProofGridBuilder::destroyGrid` does for grid blocks, destroys the block
/// in the block store and forgets every stream.
/// @return Nothing.
void TheoremStore::clear() {
    assert(!installWindowOpen_ && !refilling_ && "TheoremStore: close installation before teardown");
    publications_.reset();
    retirementInstaller_ = nullptr;
    for (int32_t i = 0; i < streamCount_; ++i) {
        Memory* block = streams_[i].block;
        assert(block != nullptr && block->lbMemory.manager.resident()
            && "TheoremStore::clear: a store block is never deloaded");
        if (streams_[i].arrivalCatalog) streams_[i].arrivalCatalog->release();
        streams_[i].arrivalCatalog.reset();
        streams_[i].catalog.reset();
        streams_[i].columns.reset();
        block->lbMemory.existenceLookups.clear();
        block->lbMemory.contradictionFacts.clear();
        block->lbMemory.ownJoinRuleIndex.clear();
        block->lbMemory.processedOrLookup.clear();
        block->lbMemory.clearDerivedIntakeAndContraCaches();
        block->overallHashMemory.releaseAllCold();
        block->lbMemory.localPremisePatterns.release();
        block->lbMemory.localDeltaPremisePatterns.release();
        lbStore_.destroy(block);
        streams_[i] = Stream{};
    }
    streamCount_ = 0;
    compressionExclusion_ = false;
    withdrawals_ = false;
    for (int32_t i = 0; i < readerCount_; ++i) readers_[i] = StreamReader{};
    readerCount_ = 0;
}

} // namespace gl
