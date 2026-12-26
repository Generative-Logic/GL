/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <deque>
#include <optional>
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
#include "../proof/worker_context.hpp"
namespace gl {

/// The distance between an instance's `pi_lev_` counter and the counter of
/// its shape's generic pass (`DisintegrationProcessor::buildDiscoveryTemplate`).
/// A counter below it gets one more digit by it, so the generic pass spells
/// every name it mints differently from the first instance that checks the
/// template.
constexpr int kDiscoveryTemplateCounterShift = 1000000000;

/// @brief Whether a byte separates the tokens of an expression text.
///
/// @details
/// Brackets, parentheses, commas and `!` separate tokens; every other byte
/// belongs to one. The discover templates split instances and generic texts
/// into tokens with it.
///
/// @param c The byte.
/// @return True for a separator.
/// @invariant Pure.
/// @see DisintegrationProcessor::discoveryTemplateKey,
///      DisintegrationProcessor::compileDiscoveryTemplateText.
inline bool templateSeparator(char c) {
    return c == '[' || c == ']' || c == '(' || c == ')' || c == ',' || c == '!';
}

/// @brief The placeholder spelling of a template's arguments.
///
/// @details
/// `__gl_template_argument_` followed by the distinct argument's index. The
/// `__gl_` prefix is one no instance argument carries
/// (`DisintegrationProcessor::discoveryTemplateKey` refuses it).
///
/// @return The prefix, a span over a string literal.
/// @invariant Pure.
/// @see DisintegrationProcessor::buildDiscoveryTemplate,
///      DisintegrationProcessor::compileDiscoveryTemplateText.
inline StrSpan templateArgumentPrefix() {
    return StrSpan("__gl_template_argument_", 23);
}

/// @brief The decimal digits of a nonnegative number.
///
/// @details
/// Writes the digits into @p out, most significant first, without a
/// terminator.
///
/// @param value The number (from 0 to `INT32_MAX`, asserted).
/// @param out   Caller buffer of at least 10 bytes.
/// @return The number of digits written.
/// @invariant Pure but for @p out; allocates nothing.
/// @see DisintegrationProcessor::instantiateDiscoveryTemplate,
///      DisintegrationProcessor::buildDiscoveryTemplate.
inline int32_t templateDecimal(int64_t value, char* out) {
    assert(value >= 0 && value <= INT32_MAX && "templateDecimal: a nonnegative int32 value");
    char reversed[12];
    int32_t n = 0;
    do { reversed[n++] = static_cast<char>('0' + value % 10); value /= 10; } while (value > 0);
    for (int32_t i = 0; i < n; ++i) out[i] = reversed[n - 1 - i];
    return n;
}

/// @brief One step of a compiled template text.
///
/// @details
/// A template text is the text a discover pass of a generic instance left,
/// with the instance's arguments written as placeholders and the `pi_lev_`
/// names of that pass. Compiled, it is a run of steps: `kLiteral` copies the
/// bytes `[a, a + b)` of the generic text, `kArgument` writes the instance's
/// distinct argument `a`, `kPiName` writes `<level>_<base + a>`, where `level`
/// is the instantiating block's level and `base` is the block's `pi_lev_`
/// counter before the instance's root preparation.
struct DiscoveryTemplateOp {
    static constexpr int32_t kLiteral = 0;
    static constexpr int32_t kArgument = 1;
    static constexpr int32_t kPiName = 2;
    int32_t type;
    int32_t a;
    int32_t b;
};

/// @brief One record of a template's collection.
///
/// @details
/// The kind of `CollectedRec` (1 child, 2 ensured key, 3 deferred OR) and the
/// template-local text indices of its key and payloads (-1 for none). The
/// record is replayed through the collection door of its kind.
struct DiscoveryTemplateRecord {
    int32_t kind;
    int32_t key;
    int32_t a;
    int32_t b;
};

/// @brief One witness slot of a template.
///
/// @details
/// Every field of the `TemporaryWitnessSlot` the discover pass appended,
/// except the generation (the instance's firing generation) and the token
/// (minted from the slot number); the source is a template-local text index
/// (-1 for none).
struct DiscoveryTemplateSlot {
    TemporaryWitnessKind kind;
    int32_t parent;
    int32_t structuralPosition;
    int32_t subtreeEnd;
    int32_t integrationDepth;
    int32_t parentElement;
    int32_t source;
};

/// @brief The discover result of one shape: a head's core, the pattern of
///        equal arguments, the integration depth, the forced flag and the
///        block's level class (`0` versus `>= 1`).
///
/// @details
/// The ranges index the memo's shared columns. `usable` is false when the
/// generic pass did something a template cannot stand for (it changed the
/// root instruction, wrote an implication record or an OR mark, or left a
/// text with a malformed placeholder or a `pi_lev_` name it cannot place);
/// such a shape always runs the walk.
/// `prepareDelta` and `discoverDelta` are the names the root preparation and
/// the discover pass minted. The template's literal tokens are the ids
/// `[literalBegin, literalBegin + literalCount)` of its memo's `literals`: a
/// build mints them in one run (asserted), so the run is contiguous.
struct DiscoveryTemplate {
    bool usable;
    bool rootIsSingleWitnessExistence;
    int32_t argumentCount;
    int32_t textBegin;
    int32_t textCount;
    int32_t recordBegin;
    int32_t recordCount;
    int32_t slotBegin;
    int32_t slotCount;
    int32_t definitionBegin;
    int32_t definitionCount;
    int32_t prepareDelta;
    int32_t discoverDelta;
    int32_t literalBegin;
    int32_t literalCount;
    int32_t literalBytes;
    int32_t argRefCount;
    int32_t piRefCount;
};

/// @brief A set of discover templates: the batch store or the memo of one
///        worker slot (D-1110).
///
/// @details
/// A worker's memo (`DiscoveryTemplateStore::slotMemo`) receives the template
/// `DisintegrationProcessor::disintegrateExpr2` builds on the first instance
/// of a shape the batch store lacks. The batch store (`DiscoveryTemplateStore::batch`) holds the
/// built templates the single-threaded seams adopted from the memos, and
/// every block reads it. Every column rides the page tier of the arena the
/// memo is bound to, so the byte-tier frames the disintegrations push and pop
/// leave it alone. A template depends on the compiled definitions and the
/// key's fields only, never on a block's statements.
///
/// @invariant Heap-free; released with its arena's pages.
class DiscoveryTemplateMemo {
public:
    /// @brief Bind an empty memo to an arena's page tier.
    /// @details No column allocates before its first insertion.
    /// @param arena The arena the memo's columns draw their pages from.
    /// @return An empty memo.
    explicit DiscoveryTemplateMemo(LbArena* arena)
        : keys(arena, &dirty), templates(arena, &dirty), texts(arena, &dirty),
          localTexts(arena, &dirty), opRanges(arena, &dirty), ops(arena, &dirty),
          records(arena, &dirty), slots(arena, &dirty), definitions(arena, &dirty),
          literalTokens(arena, &dirty), literals(arena, &dirty) {}
    DiscoveryTemplateMemo(const DiscoveryTemplateMemo&) = delete;
    DiscoveryTemplateMemo& operator=(const DiscoveryTemplateMemo&) = delete;

    /// @brief The template of a key, if one was built.
    /// @details A key's template index is its key id minus one; templates are
    ///          appended in key order.
    /// @param key The shape key (`DisintegrationProcessor::discoveryTemplateKey`).
    /// @return The template's index, or -1 when the memo holds no template of
    ///         the shape (the defined miss).
    int32_t find(StrSpan key) const {
        const int32_t id = keys.lookup(key);
        return id == 0 ? -1 : id - 1;
    }

    DirtyState dirty = DirtyState::Clean;
    /// Shape keys; the id of a key is its template's index plus one.
    ColdHashSet<BytesKeyStore> keys;
    PagedVector<DiscoveryTemplate> templates;
    /// Generic texts of every template.
    ColdHashSet<BytesKeyStore> texts;
    /// Per template-local text: its id in `texts`.
    PagedVector<int32_t> localTexts;
    /// Per template-local text: its steps in `ops`, packed (start, count).
    PagedVector<int64_t> opRanges;
    PagedVector<DiscoveryTemplateOp> ops;
    PagedVector<DiscoveryTemplateRecord> records;
    PagedVector<DiscoveryTemplateSlot> slots;
    /// Definition elements in order, packed (variable text, element text) as
    /// template-local text indices.
    PagedVector<int64_t> definitions;
    /// Every literal token of the templates' texts.
    ColdHashSet<BytesKeyStore> literalTokens;
    /// Packed (template index, literal token id): the tokens no argument of an
    /// instance may equal.
    ColdHashSet<PodKeyStore<int64_t>> literals;
};

/// @brief Copy one template of a memo into another memo, under the next
///        free index of the target (D-1110).
///
/// @details
/// The adoption of `DiscoveryTemplateStore::adopt` for one template. The
/// target receives the template's key, its entry with the column ranges
/// moved to the target's columns, every template-local text (minted into the
/// target's generic texts) with a copy of its steps, the records, witness
/// slots and definition elements unchanged (they name template-local text
/// indices, which do not move), and every literal token the source records
/// for the template, under the target's index and token ids. The `usable`
/// flag, the argument count and the two name counts travel with the entry;
/// the literal run moves to the target's ids. An instance therefore takes
/// the same collection, definitions, witness slots and counter from the copy
/// as from the source.
///
/// @param from          The source memo.
/// @param templateIndex The template's index in @p from (in range, asserted).
/// @param to            The target memo; holds no template of the key (asserted).
/// @return The template's index in @p to.
/// @invariant Heap-free: appends to the target's columns only; reads the
///            source only, the template's own literal run and no other.
/// @see DiscoveryTemplateStore::adopt.
inline int32_t copyDiscoveryTemplate(const DiscoveryTemplateMemo& from, int32_t templateIndex,
    DiscoveryTemplateMemo& to) {
    assert(templateIndex >= 0 && templateIndex < from.templates.size()
        && "copyDiscoveryTemplate: a template of the source");
    const DiscoveryTemplate entry = from.templates[templateIndex];
    const StrSpan key = from.keys.keyAt(templateIndex + 1);
    assert(to.find(key) < 0 && "copyDiscoveryTemplate: the target holds no template of the key");
    const auto high = [](int64_t packed) { return static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32); };
    const auto low = [](int64_t packed) { return static_cast<int32_t>(static_cast<uint32_t>(packed)); };
    const int32_t target = to.templates.size();
    DiscoveryTemplate copied = entry;
    copied.textBegin = to.localTexts.size();
    copied.recordBegin = to.records.size();
    copied.slotBegin = to.slots.size();
    copied.definitionBegin = to.definitions.size();
    for (int32_t local = 0; local < entry.textCount; ++local) {
        to.localTexts.push_back(to.texts.mint(from.texts.keyAt(from.localTexts[entry.textBegin + local])));
        const int64_t range = from.opRanges[entry.textBegin + local];
        const int32_t first = high(range);
        const int32_t stepCount = low(range);
        const int32_t copiedFirst = to.ops.size();
        for (int32_t step = first; step < first + stepCount; ++step) to.ops.push_back(from.ops[step]);
        to.opRanges.push_back(packInt32Pair(copiedFirst, stepCount));
    }
    for (int32_t r = 0; r < entry.recordCount; ++r) to.records.push_back(from.records[entry.recordBegin + r]);
    for (int32_t w = 0; w < entry.slotCount; ++w) to.slots.push_back(from.slots[entry.slotBegin + w]);
    for (int32_t d = 0; d < entry.definitionCount; ++d)
        to.definitions.push_back(from.definitions[entry.definitionBegin + d]);
    copied.literalBegin = to.literals.count() + 1;
    for (int32_t id = entry.literalBegin; id < entry.literalBegin + entry.literalCount; ++id) {
        const int64_t literal = from.literals.keyAt(id);
        assert(high(literal) == templateIndex && "copyDiscoveryTemplate: a template's literals form one run");
        to.literals.mint(packInt32Pair(target, to.literalTokens.mint(from.literalTokens.keyAt(low(literal)))));
    }
    copied.literalCount = to.literals.count() + 1 - copied.literalBegin;
    assert(copied.literalCount == entry.literalCount && "copyDiscoveryTemplate: every literal of the run is new");
    const int32_t keyId = to.keys.mint(key);
    assert(keyId == target + 1 && "copyDiscoveryTemplate: one template per new key");
    (void)keyId;
    to.templates.push_back(copied);
    return target;
}

/// @brief What one adoption did (`DiscoveryTemplateStore::adopt`).
///
/// @details The counts of the adoption and the arena blocks it saw, for the
/// run diagnostics.
struct DiscoveryTemplateAdoption {
    /// Templates copied into the batch store.
    int32_t adopted = 0;
    /// Templates of the batch store after the adoption.
    int32_t batchTemplates = 0;
    /// Blocks the batch store's arena holds after the adoption.
    int64_t batchBlocks = 0;
    /// Blocks the slot memos' arenas held before they were emptied.
    int64_t slotBlocks = 0;
    /// The registry generation the batch store's templates belong to.
    int32_t generation = 0;
    /// Times the batch store was emptied for a new generation, this batch.
    int32_t drops = 0;
};

/// @brief The discover templates of one batch: the batch store every block
///        reads and one memo per worker slot
///        (D-1110).
///
/// @details
/// The batch store lives on an arena of its own on the never-deloaded
/// logic-block body pool, as the theorem store's arenas do, and lives as long
/// as its owner, the prover of the batch: a new batch starts with an empty
/// store. During the parallel phases it is read only. Its templates belong to
/// one generation of the compiled definitions
/// (`CompiledDefinitionRegistry::discoverWalkGeneration`): before each burst's
/// sweep `alignGeneration` empties it when the registry moved on. Each worker
/// slot (the slot of a thread outside the pool, `slotCount() - 1`, included)
/// has a memo on an arena of its own, which the per-task scratch release
/// (`releaseSlotScratch`) does not touch: a template a worker builds outlives
/// the block's statement drain and serves the worker's later blocks too. At
/// the single-threaded seam after the sweep `adopt` copies every built
/// template of the memos into the batch store and empties the memos.
///
/// @invariant Heap-free after `open` (the slot table is set up once, at the
///            prover's construction); the batch store is written only by
///            `adopt` and `alignGeneration`.
class DiscoveryTemplateStore {
public:
    /// @brief An empty store without slot memos, at generation 0.
    /// @details The batch store's arena holds no block until its first
    ///          template; `open` adds the slot memos.
    /// @return The store.
    DiscoveryTemplateStore() { batchMemo_.emplace(&batchArena_); }
    DiscoveryTemplateStore(const DiscoveryTemplateStore&) = delete;
    DiscoveryTemplateStore& operator=(const DiscoveryTemplateStore&) = delete;

    /// @brief Add one empty memo per worker slot.
    /// @details Called once, single-threaded, at the prover's construction,
    ///          with the slot count of the worker scratch registries (the
    ///          worker slots and the reserved slot of a thread outside the
    ///          pool). Each memo is bound to an arena of its own on the
    ///          logic-block body pool.
    /// @param slotCount The number of slots (positive; the store has none yet,
    ///                  asserted).
    /// @return Nothing.
    void open(unsigned slotCount) {
        assert(slots_.empty() && slotCount > 0 && "DiscoveryTemplateStore::open: once, with at least one slot");
        for (unsigned s = 0; s < slotCount; ++s) {
            Slot& slot = slots_.emplace_back();
            slot.memo.emplace(&slot.arena);
        }
    }

    /// @brief The number of slot memos.
    /// @details Fixed by `open`: the worker slots of the scratch registries
    ///          and the reserved slot of a thread outside the pool, which is
    ///          the last one.
    /// @return Zero before `open`, else its slot count.
    unsigned slotCount() const { return static_cast<unsigned>(slots_.size()); }

    /// @brief The batch store.
    /// @details Read only outside `adopt` and `alignGeneration`; every block
    ///          reads it.
    /// @return The batch's cached templates of the current generation.
    const DiscoveryTemplateMemo& batch() const { return *batchMemo_; }

    /// @brief The memo of one worker slot.
    /// @details The memo the worker of @p slot builds templates in
    ///          while the batch store lacks their shapes; only that worker (or,
    ///          for the last slot, the thread outside the pool) uses it during
    ///          a sweep, and `adopt` empties it at the seam.
    /// @param slot The slot (below `slotCount()`, asserted).
    /// @return The slot's memo.
    DiscoveryTemplateMemo& slotMemo(unsigned slot) {
        assert(slot < slots_.size() && "DiscoveryTemplateStore::slotMemo: a slot of the store");
        return *slots_[slot].memo;
    }

    /// @brief The memo of the calling thread's worker slot.
    /// @details A worker of the pool has its slot (`WorkerContext::coreId`);
    ///          a thread outside the pool (core id -1) has the store's last
    ///          slot. No two threads run with one slot at a time.
    /// @return The calling thread's memo.
    DiscoveryTemplateMemo& workerSlotMemo() {
        assert(!slots_.empty() && "DiscoveryTemplateStore::workerSlotMemo: the store is open");
        const int core = WorkerContext::coreId();
        return slotMemo(core >= 0 ? static_cast<unsigned>(core) : slotCount() - 1);
    }

    /// @brief The registry generation the batch store's templates belong to.
    /// @details Set by `alignGeneration`; 0 until the first move.
    /// @return The generation.
    int32_t generation() const { return generation_; }

    /// @brief The number of times the batch store was emptied for a new
    ///        generation.
    /// @details Counted by `alignGeneration` over the store's life (the
    ///          batch).
    /// @return The count.
    int32_t drops() const { return drops_; }

    /// @brief Tie the batch store to the registry's current generation before
    ///        a burst's sweep.
    ///
    /// @details
    /// Called only where the main thread is alone, after the burst's compile
    /// seams and before its sweep (asserted like `adopt`). The slot memos are
    /// empty there: the last seam's adoption emptied them (asserted). When
    /// @p registryGeneration differs from the store's, the batch store is
    /// emptied, its arena's blocks go back to the pool, the store takes the
    /// new generation and counts one drop; the shapes are built again in the
    /// slot memos under the new definitions.
    ///
    /// @param registryGeneration `CompiledDefinitionRegistry::discoverWalkGeneration`
    ///                           now.
    /// @return True when the batch store was emptied.
    /// @invariant Heap-free; writes the batch store only on a new generation.
    /// @see adopt, CompiledDefinitionRegistry::discoverWalkGeneration.
    bool alignGeneration(int32_t registryGeneration) {
        assert(WorkerContext::coreId() < 0 && !WorkerContext::inParallelWorkerPhase()
            && "DiscoveryTemplateStore::alignGeneration: only at a single-threaded seam, outside every parallel phase");
        for (const Slot& slot : slots_)
            assert(slot.memo->templates.size() == 0 && slot.memo->keys.count() == 0
                && "DiscoveryTemplateStore::alignGeneration: the slot memos are empty between sweeps");
        if (registryGeneration == generation_) return false;
        batchMemo_.reset();
        batchArena_.releaseAll();
        batchMemo_.emplace(&batchArena_);
        generation_ = registryGeneration;
        ++drops_;
        return true;
    }

    /// @brief Copy the built templates of every slot memo into the batch
    ///        store and empty the slot memos.
    ///
    /// @details
    /// Called only where the main thread is alone, after the parallel sweep
    /// of a burst (asserted: the calling thread is outside every worker round
    /// and every parallel phase). The slots are taken in slot order and each
    /// slot's templates in their index order. Any template whose key the batch
    /// store already holds (two workers built the same shape) is skipped. Each
    /// adopted template is copied by `copyDiscoveryTemplate`, which reads only
    /// its own literal run, so the adoption is linear in the slot memos' size.
    /// Then every slot memo is emptied and its arena's blocks go back to the
    /// pool. A template's content is fixed by its key and the registry's
    /// generation, which no sweep changes, so the batch store's templates do
    /// not depend on which worker built them; only their indices do, and no
    /// result reads an index.
    ///
    /// @return The adoption's counts, the blocks it saw, the generation and
    ///         the drops so far.
    /// @invariant Heap-free; writes the batch store and the slot memos only.
    /// @see copyDiscoveryTemplate, alignGeneration,
    ///      DisintegrationProcessor::discoverThroughTemplates.
    DiscoveryTemplateAdoption adopt() {
        assert(WorkerContext::coreId() < 0 && !WorkerContext::inParallelWorkerPhase()
            && "DiscoveryTemplateStore::adopt: only at a single-threaded seam, outside every parallel phase");
        RT_SCOPE_HERE("DISCOVER_TEMPLATE_ADOPT");
        DiscoveryTemplateAdoption adoption;
        DiscoveryTemplateMemo& batchMemo = *batchMemo_;
        for (Slot& slot : slots_) {
            const DiscoveryTemplateMemo& from = *slot.memo;
            for (int32_t t = 0; t < from.templates.size(); ++t) {
                if (batchMemo.find(from.keys.keyAt(t + 1)) >= 0) continue;
                copyDiscoveryTemplate(from, t, batchMemo);
                ++adoption.adopted;
            }
            adoption.slotBlocks += slot.arena.blocksHeld();
            slot.memo.reset();
            slot.arena.releaseAll();
            slot.memo.emplace(&slot.arena);
        }
        adoption.batchTemplates = batchMemo.templates.size();
        adoption.batchBlocks = batchArena_.blocksHeld();
        adoption.generation = generation_;
        adoption.drops = drops_;
        return adoption;
    }

private:
    /// One worker slot's memo on an arena of its own; the memo is declared
    /// after the arena, so it is destroyed first.
    struct Slot {
        LbArena arena{ &lbMemory() };
        std::optional<DiscoveryTemplateMemo> memo;
    };

    LbArena batchArena_{ &lbMemory() };
    std::optional<DiscoveryTemplateMemo> batchMemo_;
    std::deque<Slot> slots_;
    int32_t generation_ = 0;
    int32_t drops_ = 0;
};

/// @brief Bind the batch store and the calling worker's slot memo to a block
///        for one statement drain.
///
/// @details
/// When @p enable is true the guard binds the store's batch store
/// (`Memory::discoveryTemplateBatch`) and the memo of the calling thread's
/// worker slot (`Memory::discoveryTemplates`) and unbinds both on exit. The
/// statement drain of `LogicBlockOperations::standardProcessing` is the only
/// binding site, and its drains do not nest: `standardProcessing` runs its
/// two drains one after the other, and only the phase adapters of
/// `prover.cpp` call it, never a disintegration. So a guard always finds the
/// block unbound (asserted). The slot memo outlives the guard
/// (D-1110).
///
/// @invariant Non-copyable; binds nothing it does not unbind.
struct ScopedDiscoveryTemplates {
    Memory& mb;
    const DiscoveryTemplateMemo* batch = nullptr;
    DiscoveryTemplateMemo* slot = nullptr;
    bool active = false;

    /// @brief Bind the batch store and the worker's slot memo to @p mb_ when
    ///        enabled.
    /// @details The block has neither bound (asserted, enabled or not). The
    ///          store is open (asserted by its slot lookup when enabled).
    /// @param mb_    The block whose disintegrations read the templates.
    /// @param store  The batch's template store.
    /// @param enable Whether discover templates are on
    ///               (`ProverParameters::discovery_templates` with the lean
    ///               discover pass).
    /// @return The guard.
    ScopedDiscoveryTemplates(Memory& mb_, DiscoveryTemplateStore& store, bool enable) : mb(mb_) {
        assert(mb.discoveryTemplates == nullptr && mb.discoveryTemplateBatch == nullptr
            && "ScopedDiscoveryTemplates: the statement drains of one block do not nest");
        if (enable) {
            batch = &store.batch();
            slot = &store.workerSlotMemo();
            mb.discoveryTemplateBatch = batch;
            mb.discoveryTemplates = slot;
            active = true;
        }
    }

    /// @brief Unbind what the guard bound.
    /// @details Asserts that the block still points at this guard's store and
    ///          memo.
    /// @return Nothing.
    ~ScopedDiscoveryTemplates() {
        if (!active) return;
        assert(mb.discoveryTemplates == slot && mb.discoveryTemplateBatch == batch);
        mb.discoveryTemplates = nullptr;
        mb.discoveryTemplateBatch = nullptr;
    }

    ScopedDiscoveryTemplates(const ScopedDiscoveryTemplates&) = delete;
    ScopedDiscoveryTemplates& operator=(const ScopedDiscoveryTemplates&) = delete;
};
}
