/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "theorem_store.hpp"
#include "statement_memory.hpp"
#include "integration_processor.hpp"
#include "scope_syntax.hpp"
#include "../memory_infra/lb_store.hpp"
#include "../compiler/compact_expression_syntax.hpp"
#include "../inference/hash_rule_index.hpp"
#include "../inference/hash_rule_installer.hpp"

#include <cstdlib>
#include <cstring>

namespace gl {

/// @brief Identify a shared copy's sole supplying original theorem.
/// @details The copy's owning originals are the rules its join records in the
/// pool of all rules still name (`JoinRuleStore::copyRuleOwners`), the
/// owner-only record of a copy without a head record included. Multiple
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

/// @brief Record the premise cores of the rules a stream's store gained since
///        the last walk as premise cores of the current segment.
///
/// @details
/// The cores `forEachPremiseCore` reads in a block: every premise atom of a
/// store rule record carries its signed predicate. Records are append-only,
/// so indexes from the last walk on are new rules; a new record in the pool of
/// all rules yields the predicate and polarity of each of its premises. An
/// owner-only record (`JoinRuleStore::appendOwnerOnly`) is in no pool and has
/// no premise, so it yields no core. Refill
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
    // The door re-offers the deposited compact as a statement and, with
    // history on, reads its first history line there; a block holds the
    // mail's rows by then. The store block's history is never read or
    // exported, so one zero-dependency `broadcast` line serves.
    statementMemory_.addExprToMemoryBlock(compact, *s->block,
        /*iteration=*/-1, /*status=*/3, /*involvedLevels=*/nullptr, /*count=*/0,
        TransientOrigin{ true, OriginTag::broadcast, nullptr, 0 },
        /*coreId=*/-1, /*auxyIndex=*/-1,
        StrSpan("main", 4), /*doNotDisintegrate=*/false);
    assert(holds(streamLb, compact)
        && "TheoremStore::install: the door registered no carrier for the compact");
    // The compact's segment, kept sorted by the compact's store name id.
    const NameId compactId = s->block->nameMap.lookup(compact);
    assert(compactId != 0 && "TheoremStore::install: a registered compact without a name id");
    StreamColumns& columns = *s->columns;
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

/// @brief Publish every touched stream's staged indexes and derived readers.
/// @details Each stream closes its sole outer staging window before segment and
/// head-index metadata is observed. Untouched streams retain all existing state.
/// @return Nothing.
/// @invariant One matching begin precedes this close, before mail publication.
void TheoremStore::endInstallWindow() {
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
        // rules, a copy above the install key bound through its owner-only
        // record.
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
/// A non-minting probe of the store block's statement registry
/// (`lookupStatementFlags`), safe while blocks run in parallel: the store is
/// written only at single-threaded seams.
/// @param streamLb The stream block.
/// @param compact  The compact text.
/// @return True exactly when the compact was installed into this stream's
///         store.
bool TheoremStore::holds(const Memory& streamLb, StrSpan compact) const {
    const Stream* s = findStream(streamLb);
    if (s == nullptr) return false;
    return lookupStatementFlags(s->block->intKnownStatements, s->block->nameMap,
                                compact, StrSpan("main", 4)) != nullptr;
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
    if (s->columns->compactTags[lo] == 0)
        s->columns->compactTags.setAt(lo, static_cast<uint8_t>(static_cast<uint8_t>(tag) + 1));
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

/// @brief The store side batch 1 of a block reads.
///
/// @details
/// An empty window is an inactive side. A window of exactly the latest
/// segment reads the store's mailed pool; a window from 0 (the block's
/// first pull) reads the cumulative store. Any other window asserts.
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
        assert(before == 0
            && "TheoremStore::windowSide: a window neither the latest segment nor the first pull");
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
                    const CompactExpansionRec record = block.compactExpansions.recordAt(carrier, row);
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
                        false, false, installKindMultiplies(record.kind));
                }
            }
            endInstallWindow();
        }
        assert(arrival == s.catalog->arrivalOrder.size());
        s.segment = latest;
    }
    refilling_ = false;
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
        streams_[i].catalog.reset();
        streams_[i].columns.reset();
        block->lbMemory.existenceLookups.clear();
        block->lbMemory.contradictionFacts.clear();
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
