/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once

#include "../memory.hpp"
#include "../memory_infra/lb_arena.hpp"
#include "../memory_infra/str_ops.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace gl {

    class CompiledDefinitionRegistry;

    /// @brief Trivially-copyable non-owning contiguous slice inside `StaticDefinitionImage`.
    /// @details Replaces `std::vector` views across the frozen definition image so
    ///          Phase 1/2/3 readers inspect contiguous pool-backed arrays with zero
    ///          heap allocation and O(1) indexing.
    /// @tparam T Trivially-copyable element type stored inside the image arena.
    /// @invariant Valid until the owning `StaticDefinitionImage` is cleared or rebuilt.
    template <typename T>
    struct StaticSpan {
        const T* ptr = nullptr;
        int32_t count = 0;

        /// @brief Return element count.
        /// @details Reads the stored 32-bit length directly.
        /// @return Number of elements in the slice (`>= 0`).
        int32_t size() const { return count; }

        /// @brief Test whether the slice contains zero elements.
        /// @details Equivalent to `count == 0`.
        /// @return True iff the slice is empty.
        bool empty() const { return count == 0; }

        /// @brief Bounds-checked indexed element read.
        /// @details Asserts `0 <= index < count` and returns a const reference.
        /// @param index Zero-based element index.
        /// @return Const reference to element at @p index.
        const T& operator[](int32_t index) const {
            assert(index >= 0 && index < count && "StaticSpan::operator[]: index out of range");
            return ptr[index];
        }

        /// @brief Return pointer to the first element.
        /// @details Allows range-for iteration over frozen image slices.
        /// @return Start pointer (`nullptr` when empty).
        const T* begin() const { return ptr; }

        /// @brief Return one-past-end pointer.
        /// @details Allows range-for iteration over frozen image slices.
        /// @return End pointer (`ptr + count`).
        const T* end() const { return ptr + count; }

        /// @brief Return the first element of a non-empty slice.
        /// @details Asserts `count > 0`.
        /// @return Const reference to `ptr[0]`.
        const T& front() const {
            assert(count > 0 && "StaticSpan::front: empty span");
            return ptr[0];
        }

        /// @brief Return the last element of a non-empty slice.
        /// @details Asserts `count > 0`.
        /// @return Const reference to `ptr[count - 1]`.
        const T& back() const {
            assert(count > 0 && "StaticSpan::back: empty span");
            return ptr[count - 1];
        }
    };

    /// @brief Compact enum encoding of `LogicalEntity::category`.
    /// @details Avoids string comparisons on hot Phase 1/2/3 category checks while
    ///          `StaticLogicalEntity::categoryText` preserves exact text spelling.
    enum class EntityCategory : uint8_t {
        Uncategorized = 0,
        Atomic = 1,
        And = 2,
        Or = 3,
        Implication = 4,
        Existence = 5,
        Other = 6
    };

    /// @brief Map a category text span to its `EntityCategory` enum value.
    /// @details Performs exact length-guarded byte comparisons against the canonical
    ///          category strings (`"Uncategorized"`, `"atomic"`, `"and"`, `"or"`,
    ///          `"implication"`, `"existence"`). Any other non-empty text maps to `Other`.
    /// @param text Category text span.
    /// @return Corresponding `EntityCategory` value.
    inline EntityCategory entityCategoryFromSpan(StrSpan text) {
        if (equalSpans(text, StrSpan("atomic", 6))) return EntityCategory::Atomic;
        if (equalSpans(text, StrSpan("and", 3))) return EntityCategory::And;
        if (equalSpans(text, StrSpan("or", 2))) return EntityCategory::Or;
        if (equalSpans(text, StrSpan("implication", 11))) return EntityCategory::Implication;
        if (equalSpans(text, StrSpan("existence", 9))) return EntityCategory::Existence;
        if (equalSpans(text, StrSpan("Uncategorized", 13))) return EntityCategory::Uncategorized;
        return EntityCategory::Other;
    }

    /// @brief One flattened `CoreExpressionConfig::definitionSets` entry.
    /// @details Stores slot key string (e.g. `"1"`), typing-set pattern, and mandatory flag.
    struct StaticDefSetEntry {
        StrSpan slotKey;
        StrSpan pattern;
        bool mandatory = false;
    };

    /// @brief Frozen pool-backed mirror of `ce::CoreExpressionConfig`.
    /// @details Holds every read field required by Phase 1/2/3 with zero heap containers.
    struct StaticCoreConfig {
        int32_t arity = 0;
        StrSpan signature;
        StaticSpan<StaticDefSetEntry> definitionSets;
        StaticSpan<StrSpan> inputArgs;
        StaticSpan<StrSpan> outputArgs;
        StaticSpan<StrSpan> uniquelyDefinableArgs;
        StaticSpan<StrSpan> noInductionArgs;
        StaticSpan<int32_t> inputIndices;
        StaticSpan<int32_t> outputIndices;
        StaticSpan<int32_t> uniquelyDefinableIndices;
        StaticSpan<int32_t> noInductionIndices;
        StaticSpan<int32_t> fixedElementIndices;
        bool symmetric = false;
        bool typedThroughElements = false;
        bool incubatorEqualityHead = true;
        bool incubatorBackReformulation = true;
        bool incubatorBroadcast = true;
        bool incubatorNegatedHeadContradiction = false;
    };

    /// @brief Frozen pool-backed mirror of `IntegrationImplication`.
    /// @details Preserves compact text, rule kind, and `cites` index.
    struct StaticIntegrationImpl {
        StrSpan compact;
        IntegrationRuleKind kind = IntegrationRuleKind::OneLevel;
        int32_t cites = -1;
    };

    /// @brief Frozen pool-backed mirror of `ContrapositionTemplate`.
    /// @details Stores source compacts and forward/reverse rule compacts as spans.
    struct StaticContraposition {
        StaticSpan<StrSpan> sources;
        StrSpan sourceRule;
        StrSpan reverseRule;
    };

    /// @brief Frozen pool-backed pair of string spans (e.g. conjunction refutations).
    /// @details Replaces `std::pair<std::string, std::string>` inside `StaticLogicalEntity`.
    struct StaticStrPair {
        StrSpan first;
        StrSpan second;
    };

    /// @brief Frozen pool-backed mirror of `DisintegrationShot`.
    /// @details Preserves universal, ordered premises, head, and binder index.
    struct StaticDisintegrationShot {
        StrSpan universal;
        StaticSpan<StrSpan> premises;
        StrSpan head;
        int32_t binder = 0;
    };

    /// @brief Frozen pool-backed mirror of `LogicalEntity`.
    /// @details Holds both compact `EntityCategory` enum and exact `categoryText`
    ///          plus every auxiliary preparation flag and list read in Phases 1/2/3.
    struct StaticLogicalEntity {
        EntityCategory category = EntityCategory::Uncategorized;
        StrSpan categoryText;
        StaticSpan<StrSpan> elements;
        StrSpan signature;
        int32_t arity = 0;
        StrSpan definedSet;
        int16_t symmetricDigitSlots[2] = { 0, 0 };
        bool caseTable = false;
        StaticSpan<StrSpan> implications;
        StaticSpan<StaticIntegrationImpl> integrationImplications;
        StaticSpan<StaticContraposition> contrapositives;
        bool contrapositionPrepared = false;
        bool contrapositionAuxiliary = false;
        StaticSpan<StaticStrPair> conjunctionRefutations;
        bool conjunctionRefutationsPrepared = false;
        StaticSpan<StrSpan> supportingImplications;
        StaticSpan<StrSpan> composedSupportingImplications;
        bool supportingImplicationsPrepared = false;
        bool supportingImplicationAuxiliary = false;
        StaticSpan<StrSpan> shotBinders;
        StaticSpan<StrSpan> shotPlaceholders;
        StaticSpan<StaticDisintegrationShot> shots;
        bool shotsPrepared = false;
        StaticSpan<int32_t> singleValuedSlots;
    };

    /// @brief Frozen pool-backed mirror of `CompiledDefinitionRegistry::CompiledOrLeaf`.
    /// @details Keeps pre-parsed leaf text, arguments, slot mappings, and shape hash
    ///          flat inside the static arena for zero-heap OR classification.
    struct StaticCompiledOrLeaf {
        StrSpan rawText;
        StrSpan headPrefix;
        StaticSpan<StrSpan> argTexts;
        int32_t sigSlot[ExecutionParameters::MAX_ARITY]{};
        int32_t sigTokIdx[ExecutionParameters::MAX_ARITY]{};
        uint64_t shapeHash = 0;
        int32_t arity = 0;
        bool negated = false;
        bool hasBrackets = false;
        bool simpleAtom = false;
    };

    /// @brief Frozen pool-backed mirror of `CompiledDefinitionRegistry::CompiledOrEntry`.
    /// @details Stores flattened signature arguments, leaves, and shape-sum metadata.
    struct StaticCompiledOrEntry {
        StrSpan name;
        StaticSpan<StrSpan> sigArgs;
        StaticSpan<StaticCompiledOrLeaf> leaves;
        uint64_t leafShapeSum = 0;
        int32_t arity = 0;
        int32_t leafCount = 0;
    };

    /// @brief Frozen sorted key mapping `(leafCount, leafShapeSum)` to a `StaticCompiledOrEntry`.
    /// @details Sorted identically to `CompiledDefinitionRegistry::compiledOrByShape`.
    struct StaticCompiledOrShapeKey {
        int32_t leafCount = 0;
        uint64_t leafShapeSum = 0;
        int32_t entryIdx = 0;
    };

    /// @brief Trivially-copyable pair of 32-bit integers (e.g. `TableJoinEntry::needed`).
    /// @details Replaces `std::pair<int, int>` inside `StaticTableJoinEntry`.
    struct StaticIntPair {
        int32_t first = 0;
        int32_t second = 0;
    };

    /// @brief Frozen pool-backed mirror of `CompiledDefinitionRegistry::TableJoinEntry`.
    /// @details Stores the joined OR compact, arity, and required inequality slot pairs.
    struct StaticTableJoinEntry {
        StrSpan compact;
        int32_t arity = 0;
        StaticSpan<StaticIntPair> needed;
    };

    /// @brief Frozen pool-backed mirror of a single-valued relation slot mark.
    /// @details Replaces `std::pair<std::string, int32_t>` in `singleValuedSlotList()`.
    struct StaticSingleValuedSlot {
        StrSpan name;
        int32_t slot = 0;
    };

    static_assert(std::is_trivially_copyable<StaticSpan<StrSpan>>::value,
        "StaticSpan must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticDefSetEntry>::value,
        "StaticDefSetEntry must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticCoreConfig>::value,
        "StaticCoreConfig must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticIntegrationImpl>::value,
        "StaticIntegrationImpl must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticContraposition>::value,
        "StaticContraposition must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticStrPair>::value,
        "StaticStrPair must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticDisintegrationShot>::value,
        "StaticDisintegrationShot must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticLogicalEntity>::value,
        "StaticLogicalEntity must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticCompiledOrLeaf>::value,
        "StaticCompiledOrLeaf must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticCompiledOrEntry>::value,
        "StaticCompiledOrEntry must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticCompiledOrShapeKey>::value,
        "StaticCompiledOrShapeKey must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticIntPair>::value,
        "StaticIntPair must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticTableJoinEntry>::value,
        "StaticTableJoinEntry must remain trivially copyable");
    static_assert(std::is_trivially_copyable<StaticSingleValuedSlot>::value,
        "StaticSingleValuedSlot must remain trivially copyable");

    /// @brief Pool-backed, zero-heap read snapshot of `CompiledDefinitionRegistry`.
    /// @details Replaces host `std::map` / `std::set` / `std::vector` / `std::string`
    ///          definition reads in Phases 1, 2, and 3 with flat arrays inside a lazy
    ///          `LbArena` bound to `staticMemory()` (matching `runMemory()` block
    ///          geometry for `allocLarge`). Hot small-key lookups (`coreConfig`,
    ///          `compiledOr`, `tableJoin`, flag checks) probe a compact 32-byte
    ///          `SmallSlot` open-addressed table; `compiledEntity` probes a direct
    ///          24-byte `EntitySlot` table; typed-equality labels scan the tiny
    ///          linear `typedEqLabels_` array; strings and sub-arrays live inside
    ///          the pool-backed `arena_`. Initial or structural changes run a
    ///          fast full `rebuild()` (no sort, single-probe insertion, headroom
    ///          on growable tables); targeted entity, core-config, OR-index,
    ///          table-join, typed-equality, and single-valued-slot updates run
    ///          O(delta) `applyIncremental()` in place without tearing down the
    ///          image, compacting deterministically via full `rebuild()` once
    ///          `deadBytes()` exceeds `kCompactDeadBytesThreshold`. Read lock-free
    ///          with zero heap allocation during parallel bursts.
    /// @invariant Holds zero pool blocks before the first `rebuild` and after `clear()`.
    ///            All returned pointers and spans remain valid until the next `rebuild`
    ///            or `clear()`.
    /// @see CompiledDefinitionRegistry, LbArena.
    class StaticDefinitionImage {
    public:
        static constexpr uint8_t kFlagOperator = 1u;
        static constexpr uint8_t kFlagConfigured = 2u;
        static constexpr uint8_t kFlagFiniteTable = 4u;
        static constexpr uint8_t kFlagConfiguredImpl = 1u << 3;
        static constexpr uint8_t kFlagConfiguredOr = 1u << 4;
        /// @brief Maximum superseded bytes retained across incremental patches before compaction.
        static constexpr int64_t kCompactDeadBytesThreshold = 32LL << 20;

        /// @brief Construct an empty lazy definition image bound to `staticMemory()`.
        /// @details Touches zero pool blocks until `rebuild` is called.
        /// @return Empty unsynced image.
        StaticDefinitionImage() = default;

        StaticDefinitionImage(const StaticDefinitionImage&) = delete;
        StaticDefinitionImage& operator=(const StaticDefinitionImage&) = delete;
        StaticDefinitionImage(StaticDefinitionImage&&) = delete;
        StaticDefinitionImage& operator=(StaticDefinitionImage&&) = delete;

        /// @brief Release all held arena blocks and reset every table pointer to empty.
        /// @details Leaves `synced() == false` and `blocksHeld() == 0`.
        /// @return Nothing.
        void clear();

        /// @brief Rebuild the complete flat definition snapshot from @p registry.
        /// @details Clears any prior snapshot, populates the cache-hot 32-byte
        ///          `SmallSlot` table (core configs, compiled OR names, table joins,
        ///          operator/configured/finite-table/impl/or flags), the direct
        ///          24-byte `EntitySlot` table (`compiledExpressions`), and the linear
        ///          `typedEqLabels_` array using two-pass sizing with 32-bit overflow
        ///          assertions, single-probe hot-key insertion (no sorting), headroom
        ///          on growable top-level arrays, and increments `rebuildCount_`.
        /// @param registry Source host registry at a single-threaded seam.
        /// @return Nothing.
        void rebuild(const CompiledDefinitionRegistry& registry);

        /// @brief Incrementally apply targeted registry mutations without full rebuild.
        /// @details Updates only the named core configs, entities, appended compiled-OR
        ///          entries, table joins, appended typed-equality entities, and appended
        ///          single-valued slots in place inside `arena_`, doubling growable
        ///          arrays/hash tables only when capacity is exceeded and tracking
        ///          superseded bytes in `deadBytes_`. Requires `synced() == true`
        ///          (asserted). Increments `patchCount_` without touching `rebuildCount_`.
        /// @param registry Live source host registry at a single-threaded seam.
        /// @param dirtyCoreConfigs Sorted unique core-config keys to insert or overwrite.
        /// @param dirtyCoreCount Number of entries in @p dirtyCoreConfigs (`>= 0`).
        /// @param dirtyEntities Sorted unique entity keys to insert or overwrite.
        /// @param dirtyEntityCount Number of entries in @p dirtyEntities (`>= 0`).
        /// @param dirtyOrIndex True when compiled-OR entries were appended via `indexCompiledOr`.
        /// @param dirtyTableJoins Sorted unique table-join keys to insert or overwrite.
        /// @param dirtyTableJoinCount Number of entries in @p dirtyTableJoins (`>= 0`).
        /// @param dirtyTypedEq True when typed-equality entities were appended.
        /// @param dirtySingleValuedSlots True when single-valued slot marks were appended.
        /// @return Nothing.
        /// @invariant Single-threaded seams only; keys fit `SmallSlot::keyLen` (`<= 65535`).
        /// @see rebuild, CompiledDefinitionRegistry::syncStaticImageNow.
        void applyIncremental(const CompiledDefinitionRegistry& registry,
                              const StrSpan* dirtyCoreConfigs, int32_t dirtyCoreCount,
                              const StrSpan* dirtyEntities, int32_t dirtyEntityCount,
                              bool dirtyOrIndex,
                              const StrSpan* dirtyTableJoins, int32_t dirtyTableJoinCount,
                              bool dirtyTypedEq,
                              bool dirtySingleValuedSlots);

        /// @brief Look up a frozen `StaticCoreConfig` by core-expression name.
        /// @details Empty spans and unknown names return `nullptr` (defined miss).
        /// @param core Core-expression name span.
        /// @return Pointer into frozen image storage, or `nullptr` if absent.
        const StaticCoreConfig* coreConfig(StrSpan core) const {
            const SmallSlot* slot = findSmallSlot(core);
            return (slot == nullptr || slot->coreConfigIdx < 0)
                ? nullptr : &coreConfigs_[slot->coreConfigIdx];
        }

        /// @brief Look up a frozen `StaticLogicalEntity` by core-expression name.
        /// @details Empty spans and unknown names return `nullptr` (defined miss).
        /// @param core Core-expression name span.
        /// @return Pointer into frozen image storage, or `nullptr` if absent.
        const StaticLogicalEntity* compiledEntity(StrSpan core) const {
            const EntitySlot* slot = findEntitySlot(core);
            return slot == nullptr ? nullptr : &entities_[slot->entityIdx];
        }

        /// @brief Look up a pre-flattened `StaticCompiledOrEntry` by core OR name.
        /// @details Empty spans and non-OR names return `nullptr` (defined miss).
        /// @param core Core OR entity name span.
        /// @return Pointer into frozen image storage, or `nullptr` if absent.
        const StaticCompiledOrEntry* compiledOr(StrSpan core) const {
            const SmallSlot* slot = findSmallSlot(core);
            return (slot == nullptr || slot->compiledOrIdx < 0)
                ? nullptr : &compiledOrEntries_[slot->compiledOrIdx];
        }

        /// @brief Visit frozen compiled OR entries matching `(leafCount, leafShapeSum)`.
        /// @details Binary-searches the sorted `compiledOrByShape_` array and invokes
        ///          @p fn on each match in ascending `entryIdx` order, stopping early
        ///          if @p fn returns `true`.
        /// @tparam Fn Callable `bool(const StaticCompiledOrEntry&)`.
        /// @param leafCount Expected flattened leaf count.
        /// @param leafShapeSum Commutative sum of flattened leaf shape digests.
        /// @param fn Read-only callback; returning `true` ends iteration.
        /// @return Nothing.
        template <typename Fn>
        void forEachCompiledOrWithShape(int32_t leafCount, uint64_t leafShapeSum, Fn&& fn) const {
            int32_t lo = 0;
            int32_t hi = compiledOrByShapeCount_;
            while (lo < hi) {
                const int32_t mid = lo + ((hi - lo) >> 1);
                const StaticCompiledOrShapeKey& k = compiledOrByShape_[mid];
                if (k.leafCount < leafCount
                    || (k.leafCount == leafCount && k.leafShapeSum < leafShapeSum)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            for (int32_t i = lo; i < compiledOrByShapeCount_; ++i) {
                const StaticCompiledOrShapeKey& k = compiledOrByShape_[i];
                if (k.leafCount != leafCount || k.leafShapeSum != leafShapeSum) break;
                if (fn(compiledOrEntries_[k.entryIdx])) return;
            }
        }

        /// @brief Test whether @p name is a registered operator name.
        /// @details Reads `kFlagOperator` from the compact `smallSlots_` table via O(1) lookup.
        /// @param name Core-expression name span.
        /// @return True iff @p name is in `operators`.
        bool isOperator(StrSpan name) const {
            const SmallSlot* slot = findSmallSlot(name);
            return slot != nullptr && (slot->flags & kFlagOperator) != 0;
        }

        /// @brief Test whether @p name is a configured expression name.
        /// @details Reads `kFlagConfigured` from the compact `smallSlots_` table via O(1) lookup.
        /// @param name Core-expression name span.
        /// @return True iff @p name is in `expressionsFromConfig`.
        bool isConfigured(StrSpan name) const {
            const SmallSlot* slot = findSmallSlot(name);
            return slot != nullptr && (slot->flags & kFlagConfigured) != 0;
        }

        /// @brief Test whether @p expression is a positive configured implication atom.
        /// @details Reads precomputed `kFlagConfiguredImpl` from `smallSlots_` in one probe.
        /// @param expression Flat expression text span.
        /// @return True iff `(name[...])` has `kFlagConfigured` and `EntityCategory::Implication`.
        bool isConfiguredImplication(StrSpan expression) const {
            if (expression.len < 3 || expression.ptr[0] != '(') return false;
            const SmallSlot* slot = findSmallSlot(extractExpressionSpan(expression));
            return slot != nullptr && (slot->flags & kFlagConfiguredImpl) != 0;
        }

        /// @brief Test whether @p expression is a positive configured OR atom.
        /// @details Reads precomputed `kFlagConfiguredOr` from `smallSlots_` in one probe.
        /// @param expression Flat expression text span.
        /// @return True iff `(name[...])` has `kFlagConfigured` and `EntityCategory::Or`.
        bool isConfiguredOr(StrSpan expression) const {
            if (expression.len < 3 || expression.ptr[0] != '(') return false;
            const SmallSlot* slot = findSmallSlot(extractExpressionSpan(expression));
            return slot != nullptr && (slot->flags & kFlagConfiguredOr) != 0;
        }

        /// @brief Test whether @p statement is a positive instance of a finite table fact.
        /// @details Reads the precomputed `kFlagFiniteTable` bit from `smallSlots_` in one probe.
        /// @param statement Statement text span.
        /// @return True iff @p statement begins with `'('` and its operator is a finite table.
        bool isFiniteTable(StrSpan statement) const {
            if (statement.len < 3 || statement.ptr[0] != '(') return false;
            const SmallSlot* slot = findSmallSlot(extractExpressionSpan(statement));
            return slot != nullptr && (slot->flags & kFlagFiniteTable) != 0;
        }

        /// @brief Look up a frozen joined-table entry by its group key.
        /// @details Returns `nullptr` when the key has not been compiled (defined miss).
        /// @param key Table-join group key span.
        /// @return Pointer into frozen image storage, or `nullptr` if absent.
        const StaticTableJoinEntry* tableJoin(StrSpan key) const {
            const SmallSlot* slot = findSmallSlot(key);
            return (slot == nullptr || slot->tableJoinIdx < 0)
                ? nullptr : &tableJoins_[slot->tableJoinIdx];
        }

        /// @brief Look up the frozen extensionality entity for a definition-set label.
        /// @details Linearly scans the tiny `typedEqLabels_` array via `equalSpans`.
        /// @param label Definition-set label span.
        /// @return Pointer into frozen image storage, or `nullptr` if absent.
        const StaticLogicalEntity* typedEqualityEntity(StrSpan label) const {
            for (int32_t i = 0; i < typedEqEntitiesCount_; ++i) {
                if (equalSpans(typedEqLabels_[i], label)) return &typedEqEntities_[i];
            }
            return nullptr;
        }

        /// @brief Look up a 1-based definition-set entry on a `StaticCoreConfig`.
        /// @details Writes the decimal key into a stack `char[16]` via
        ///          `writeDecimalDigits` and linear-scans `cfg->definitionSets`
        ///          using `equalSpans` with zero heap allocation.
        /// @param cfg Non-null `StaticCoreConfig` pointer (asserted).
        /// @param argIndexOneBased 1-based argument slot number.
        /// @return Pointer to matching `StaticDefSetEntry`, or `nullptr` on a defined miss.
        static const StaticDefSetEntry* findDefinitionSet(
            const StaticCoreConfig* cfg, int argIndexOneBased) {
            assert(cfg != nullptr && "StaticDefinitionImage::findDefinitionSet: null config");
            char dec[16];
            const int32_t n = writeDecimalDigits(dec, argIndexOneBased);
            const StrSpan key(dec, n);
            for (int32_t i = 0; i < cfg->definitionSets.count; ++i) {
                if (equalSpans(cfg->definitionSets[i].slotKey, key)) {
                    return &cfg->definitionSets[i];
                }
            }
            return nullptr;
        }

        /// @brief Return all single-valued relation slot marks in record order.
        /// @details Mirrors `CompiledDefinitionRegistry::singleValuedSlotList()`.
        /// @return Contiguous slice of `StaticSingleValuedSlot` records.
        StaticSpan<StaticSingleValuedSlot> singleValuedSlots() const {
            return StaticSpan<StaticSingleValuedSlot>{ singleValuedSlots_, singleValuedSlotsCount_ };
        }

        /// @brief Return whether `rebuild` has populated this snapshot since the last `clear`.
        /// @details Returns `true` even for an empty synced registry.
        /// @return Synced status flag.
        bool synced() const { return synced_; }

        /// @brief Return cumulative `rebuild()` invocations on this image instance.
        /// @details Monotonic counter retained across `clear()` for telemetry and
        ///          unit-test assertions; never a prover input.
        /// @return Total number of completed `rebuild()` calls.
        int64_t rebuildCount() const { return rebuildCount_; }

        /// @brief Return cumulative `applyIncremental()` invocations on this image instance.
        /// @details Monotonic counter retained across `clear()` for telemetry and
        ///          unit-test assertions; never a prover input.
        /// @return Total number of completed `applyIncremental()` calls.
        int64_t patchCount() const { return patchCount_; }

        /// @brief Return superseded bytes left in `arena_` by incremental patches.
        /// @details Reset to `0` by `clear()` and `rebuild()`; drives deterministic
        ///          compaction once above `kCompactDeadBytesThreshold`.
        /// @return Approximate dead byte count inside `arena_`.
        int64_t deadBytes() const { return deadBytes_; }

        /// @brief Return bytes currently consumed inside the image arena.
        /// @details Forwards `arena_.usedBytes()` for telemetry and tests.
        /// @return Used byte span inside `arena_`.
        int64_t bytesUsed() const { return arena_.usedBytes(); }

        /// @brief Return pool blocks currently held by the image arena.
        /// @details Forwards `arena_.blocksHeld()` (0 before first non-empty `rebuild` and after `clear`).
        /// @return Number of held blocks from `staticMemory()` / `runMemory()`.
        int64_t blocksHeld() const { return arena_.blocksHeld(); }

    private:
        struct SmallSlot {
            const char* keyPtr = nullptr;
            uint64_t hash = 0;
            int32_t coreConfigIdx = -1;
            int32_t compiledOrIdx = -1;
            int32_t tableJoinIdx = -1;
            uint16_t keyLen = 0;
            uint8_t flags = 0;
            uint8_t pad_ = 0;
        };
        static_assert(std::is_trivially_copyable<SmallSlot>::value,
            "SmallSlot must remain trivially copyable");
        static_assert(sizeof(SmallSlot) == 32,
            "SmallSlot must stay 32 bytes for cache-line density");

        struct EntitySlot {
            const char* keyPtr = nullptr;
            uint64_t hash = 0;
            int32_t entityIdx = -1;
            int32_t keyLen = 0;
        };
        static_assert(std::is_trivially_copyable<EntitySlot>::value,
            "EntitySlot must remain trivially copyable");
        static_assert(sizeof(EntitySlot) == 24,
            "EntitySlot must stay 24 bytes for cache-line density");

        /// @brief Look up a hot-key slot inside the compact `smallSlots_` hash table.
        /// @details Probes the power-of-two open-addressed table using deterministic
        ///          FNV-1a (`fnvHashBytes`) and direct `keyPtr` byte comparison.
        ///          Empty keys, keys exceeding `uint16_t`, and empty tables return `nullptr`.
        /// @param key Name or table-join key span to resolve.
        /// @return Pointer to the matching `SmallSlot`, or `nullptr` on a miss.
        const SmallSlot* findSmallSlot(StrSpan key) const {
            if (key.len <= 0 || key.len > 65535 || smallSlotMask_ < 0 || smallSlots_ == nullptr) return nullptr;
            const uint64_t h = fnvHashBytes(key.ptr, key.len);
            const uint16_t kLen = static_cast<uint16_t>(key.len);
            int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(smallSlotMask_));
            for (;;) {
                const SmallSlot& slot = smallSlots_[pos];
                if (slot.keyLen == 0) return nullptr;
                if (slot.keyLen == kLen && slot.hash == h
                    && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(kLen)) == 0) {
                    return &slot;
                }
                pos = (pos + 1) & smallSlotMask_;
            }
        }

        /// @brief Look up a compiled entity slot inside `entitySlots_` in one probe.
        /// @details Probes the power-of-two open-addressed table using deterministic
        ///          FNV-1a (`fnvHashBytes`) and direct `keyPtr` byte comparison.
        ///          Empty keys and empty tables return `nullptr`.
        /// @param key Entity core-expression name span to resolve.
        /// @return Pointer to the matching `EntitySlot`, or `nullptr` on a miss.
        const EntitySlot* findEntitySlot(StrSpan key) const {
            if (key.len <= 0 || entitySlotMask_ < 0 || entitySlots_ == nullptr) return nullptr;
            const uint64_t h = fnvHashBytes(key.ptr, key.len);
            int32_t pos = static_cast<int32_t>(h & static_cast<uint64_t>(entitySlotMask_));
            for (;;) {
                const EntitySlot& slot = entitySlots_[pos];
                if (slot.keyLen == 0) return nullptr;
                if (slot.keyLen == key.len && slot.hash == h
                    && std::memcmp(slot.keyPtr, key.ptr, static_cast<std::size_t>(key.len)) == 0) {
                    return &slot;
                }
                pos = (pos + 1) & entitySlotMask_;
            }
        }

        LbArena arena_{ &staticMemory() };
        bool synced_ = false;
        int64_t rebuildCount_ = 0;
        int64_t patchCount_ = 0;
        int64_t deadBytes_ = 0;
        SmallSlot* smallSlots_ = nullptr;
        int32_t smallSlotMask_ = -1;
        int32_t smallCount_ = 0;
        EntitySlot* entitySlots_ = nullptr;
        int32_t entitySlotMask_ = -1;

        StaticCoreConfig* coreConfigs_ = nullptr;
        int32_t coreConfigsCount_ = 0;
        int32_t coreConfigsCap_ = 0;
        StaticLogicalEntity* entities_ = nullptr;
        int32_t entitiesCount_ = 0;
        int32_t entitiesCap_ = 0;
        StaticCompiledOrEntry* compiledOrEntries_ = nullptr;
        int32_t compiledOrEntriesCount_ = 0;
        int32_t compiledOrEntriesCap_ = 0;
        StaticCompiledOrShapeKey* compiledOrByShape_ = nullptr;
        int32_t compiledOrByShapeCount_ = 0;
        int32_t compiledOrByShapeCap_ = 0;
        StaticTableJoinEntry* tableJoins_ = nullptr;
        int32_t tableJoinsCount_ = 0;
        int32_t tableJoinsCap_ = 0;
        StrSpan* typedEqLabels_ = nullptr;
        StaticLogicalEntity* typedEqEntities_ = nullptr;
        int32_t typedEqEntitiesCount_ = 0;
        int32_t typedEqCap_ = 0;
        StaticSingleValuedSlot* singleValuedSlots_ = nullptr;
        int32_t singleValuedSlotsCount_ = 0;
        int32_t singleValuedSlotsCap_ = 0;
    };

} // namespace gl
