/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "join_rule_store.hpp"
#include "paged_vector.hpp"
#include "typed_cold_map.hpp"

#include <cassert>
#include <cstdint>
#include <type_traits>

namespace gl {

    /// @brief Derived static metadata cached per record of a `JoinRuleStore`.
    ///
    /// @details
    /// Populated under exclusive block ownership (`JoinFiring::syncRuleIndexMeta` via
    /// `Prover::performElemPhase1` under `WorkerOwned` or single-threaded `TheoremStore::syncJoinRuleIndexes`) so
    /// parallel Phase 2 join evaluation reads rule-classification flags, validity scope,
    /// gated-OR / bracket-lemma identity, and pre-parsed flat head atoms without copying
    /// the LMV blob or parsing head templates unless bindings actually fire.
    /// Zero-initialized padding-free layout allows storage in `PagedVector`.
    struct JoinRuleStaticMeta {
        int32_t originalImplicationId = 0;
        int32_t valueId = 0;
        NameId lmvValidityId = 0;
        int32_t gatedEntry = -1;
        uint32_t ruleLevelMaskLo = 0;
        uint32_t ruleLevelMaskHi = 0;
        uint32_t usedVarMaskLo = 0;
        uint32_t usedVarMaskHi = 0;
        uint8_t isHeadRule = 0;
        uint8_t requiresPure = 0;
        uint8_t isBracketRule = 0;
        uint8_t isGoalBacktrack = 0;
        uint8_t headParsed = 0;
        uint8_t disintegrationAllowed = 0;
        uint8_t allowOrDisintegration = 0;
        uint8_t ruleLevelOverflow = 0;
        uint8_t isDemandRule = 0;
        uint8_t isMarkerRule = 0;
        uint8_t isGoalNearMiss = 0;
        uint8_t usedVarMaskValid = 0;
        JoinAtom headAtom{};
    };
    static_assert(std::is_trivially_copyable_v<JoinRuleStaticMeta>,
                  "JoinRuleStaticMeta rides a paged column");
    static_assert(std::has_unique_object_representations_v<JoinRuleStaticMeta>,
                  "JoinRuleStaticMeta must have no padding");

    /// @brief Derived arena-backed predicate-polarity inverted index over
    ///        a block's own `JoinRuleStore`.
    ///
    /// @details
    /// Follows the derived-index contract (`I-117`, same as
    /// `ContradictionFactIndex`): lives on the block's `LbArena` with a private
    /// `dirty_` flag, never marks `LbMemory` dirty, is never enrolled in
    /// `LbMemory::visitContainers` or the canonical deload stream, is cleared
    /// on canonical release, canonical reload, discharge and teardown, and is
    /// synchronized lazily by `SharedFactIntake`.
    ///
    /// Each rule record `ri` in `JoinRuleStore::rules` is indexed at most once
    /// per distinct premise `(nameId, negation)` via an intrusive singly-linked
    /// list (`predHead_` -> `postRule_`/`postNext_`), and local records at
    /// append time (`kPoolLocal | kPoolNewLocal`) are appended to `localRules_`.
    /// Because records in `JoinRuleStore` are append-only until `clear()` /
    /// `resetPool()` empties the columns (detected by `rules.size() < indexedCount_`),
    /// incremental updates scan only `[indexedCount_ .. rules.size())`.
    ///
    /// @invariant 0% heap; every storage page comes from the owning `LbArena`.
    /// @see JoinRuleStore, SharedFactIntake.
    class OwnJoinRuleIndex {
    public:
        /// @brief Pack `(predicateId, negation)` in block-id space.
        /// @details Maps signed predicate identifier and boolean negation flag into a single
        ///          non-negative key matching `predHead_` postings.
        /// @param pred Predicate `NameId` in the owning block.
        /// @param neg  Nonzero when negated, zero when positive.
        /// @return Packed 64-bit `(predicate, negation)` lookup key.
        static constexpr int64_t packPredNeg(NameId pred, int32_t neg) noexcept {
            return static_cast<int64_t>(pred) * 2 + (neg != 0 ? 1 : 0);
        }

        /// @brief Compute the 64-bit Bloom mask bit for one signed predicate key.
        ///
        /// @details Maps `packPredNeg(pred, neg)` modulo 64 so single-instruction
        ///          bitwise rejection drops store and own rules missing any premise
        ///          predicate before reading rule records or resolving `NameMap` ids.
        ///
        /// @param pred Predicate `NameId` in this index's `NameMap`.
        /// @param neg  Nonzero for negated premises; zero for positive premises.
        /// @return Single-bit `uint64_t` mask for `(pred, neg)`.
        static constexpr uint64_t predBloomBit(NameId pred, int32_t neg) noexcept {
            return uint64_t{ 1 } << (static_cast<uint64_t>(packPredNeg(pred, neg)) & uint64_t{ 63 });
        }

        /// @brief Pack `(predicateId, negation, arity)` in block-id space for exact bitset lookup.
        /// @details Encodes `pred` in bits `16..46`, `arity` in bits `1..15`, and `neg` in bit `0`.
        /// @param pred  Predicate `NameId` in the owning block (positive, asserted).
        /// @param neg   Nonzero when negated, zero when positive.
        /// @param arity Atom arity in `[0, ExecutionParameters::MAX_ARITY]` (asserted).
        /// @return Positive packed 64-bit `(predicate, negation, arity)` key.
        static constexpr int64_t packPredNegArity(NameId pred, int32_t neg, int32_t arity) noexcept {
            assert(pred > 0 && "OwnJoinRuleIndex::packPredNegArity: pred must be positive");
            assert(arity >= 0 && arity <= ExecutionParameters::MAX_ARITY
                && "OwnJoinRuleIndex::packPredNegArity: arity out of range");
            return (static_cast<int64_t>(pred) << 16)
                | (static_cast<int64_t>(arity) << 1)
                | static_cast<int64_t>(neg != 0 ? 1 : 0);
        }

        /// @brief Extract predicate `NameId` from a key created by `packPredNegArity`.
        /// @details Shifts bits `16..46` down to recover the owning block's predicate `NameId`.
        /// @param key Packed key returned by `packPredNegArity`.
        /// @return Predicate `NameId`.
        static constexpr NameId unpackBitsetPred(int64_t key) noexcept {
            return static_cast<NameId>(key >> 16);
        }

        /// @brief Extract negation flag (`0` or `1`) from a key created by `packPredNegArity`.
        /// @details Masks bit `0` to recover whether the premise triple is negated.
        /// @param key Packed key returned by `packPredNegArity`.
        /// @return `1` if negated, `0` if positive.
        static constexpr int32_t unpackBitsetNeg(int64_t key) noexcept {
            return static_cast<int32_t>(key & 1);
        }

        /// @brief Extract arity from a key created by `packPredNegArity`.
        /// @details Shifts and masks bits `1..15` to recover the atom arity encoded in @p key.
        /// @param key Packed key returned by `packPredNegArity`.
        /// @return Atom arity.
        static constexpr int32_t unpackBitsetArity(int64_t key) noexcept {
            return static_cast<int32_t>((key >> 1) & 0x7fff);
        }

        /// @brief Bind an empty derived index to the owning block's arena.
        /// @details Stores no heap state; allocates pages lazily on first rule append.
        /// @param arena Owning block's `LbArena` (non-null, asserted).
        /// @return Constructed empty `OwnJoinRuleIndex`.
        explicit OwnJoinRuleIndex(LbArena* arena)
            : predHead_(arena, &dirty_),
              postRule_(arena, &dirty_),
              postNext_(arena, &dirty_),
              localRules_(arena, &dirty_),
              predBloom_(arena, &dirty_),
              meta_(arena, &dirty_),
              unitCandidateRules_(arena, &dirty_),
              bitsetKeyToRow_(arena, &dirty_),
              bitsetRowKeys_(arena, &dirty_),
              bitsetWords_(arena, &dirty_),
              poolAllWords_(arena, &dirty_),
              requiresPureWords_(arena, &dirty_) {
            assert(arena != nullptr && "OwnJoinRuleIndex: null arena");
        }

        OwnJoinRuleIndex(const OwnJoinRuleIndex&) = delete;
        OwnJoinRuleIndex& operator=(const OwnJoinRuleIndex&) = delete;
        OwnJoinRuleIndex(OwnJoinRuleIndex&&) = delete;
        OwnJoinRuleIndex& operator=(OwnJoinRuleIndex&&) = delete;

        /// @brief Synchronize incrementally with `store.rules`.
        /// @details Rebuilds from scratch if `store.clearEpoch` changed or `store.rules.size() < indexedCount_`;
        ///          otherwise indexes only the appended suffix and marks raw-deload dirty if anything changed.
        /// @param store Owning block's `JoinRuleStore`.
        /// @return Nothing.
        void sync(const JoinRuleStore& store) {
            const int32_t ruleCount = store.rules.size();
            if (store.clearEpoch != indexedClearEpoch_ || ruleCount < indexedCount_) clear();
            if (ruleCount == indexedCount_ && store.clearEpoch == indexedClearEpoch_) return;
            rawDirty_ = true;
            for (int32_t ri = indexedCount_; ri < ruleCount; ++ri) {
                const JoinRuleRecord rec = store.rules[ri];
                assert(rec.premiseCount >= 1 && rec.premiseCount <= ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS
                    && "OwnJoinRuleIndex::sync: premise count outside the rule bounds");
                if ((rec.pools & (JoinRuleStore::kPoolLocal | JoinRuleStore::kPoolNewLocal)) != 0)
                    localRules_.push_back(ri);
                int64_t seen[ExecutionParameters::MAX_ADMISSION_KEY_ELEMENTS];
                int32_t seenN = 0;
                uint64_t bloom = 0;
                for (int32_t p = 0; p < rec.premiseCount; ++p) {
                    const JoinAtom& atom = store.atoms[rec.firstAtom + p];
                    bloom |= predBloomBit(atom.nameId, atom.negation);
                    const int64_t key = packPredNeg(atom.nameId, atom.negation);
                    bool dup = false;
                    for (int32_t k = 0; k < seenN && !dup; ++k) dup = seen[k] == key;
                    if (dup) continue;
                    seen[seenN++] = key;
                    const int32_t head = predHead_.findOr(key, -1);
                    const int32_t node = postRule_.size();
                    postRule_.push_back(ri);
                    postNext_.push_back(head);
                    predHead_.upsert(key, node);
                }
                predBloom_.push_back(bloom);
            }
            indexedCount_ = ruleCount;
            indexedClearEpoch_ = store.clearEpoch;
        }

        /// @brief Return the 64-bit premise-predicate Bloom mask for indexed rule @p ri.
        ///
        /// @details Reads the precomputed bitmask over all premise `(nameId, negation)`
        ///          pairs of rule @p ri in constant time.
        ///
        /// @param ri Rule index in `[0, indexedCount_)`.
        /// @return 64-bit premise-predicate Bloom mask.
        uint64_t predBloomAt(int32_t ri) const noexcept {
            assert(ri >= 0 && ri < predBloom_.size()
                && "OwnJoinRuleIndex::predBloomAt: rule index out of bounds");
            return predBloom_[ri];
        }

        /// @brief Visit every rule index containing `(pred, neg)` in its premises.
        /// @details Traverses the intrusive posting list at `predHead_[predNegKey]`.
        /// @tparam Sink Callable `void(int32_t ruleIndex)`.
        /// @param predNegKey Packed `(predicate, negation)` key from `packPredNeg`.
        /// @param sink       Callback invoked once per matching rule index.
        /// @return Nothing.
        template <typename Sink>
        void forEachRule(int64_t predNegKey, Sink&& sink) const {
            for (int32_t node = predHead_.findOr(predNegKey, -1); node >= 0; node = postNext_[node])
                sink(postRule_[node]);
        }

        /// @brief Return whether any rule containing `(pred, neg)` satisfies `predFn(ri)`.
        /// @details Stops early as soon as `predFn(ri)` returns `true`.
        /// @tparam Pred Callable `bool(int32_t ruleIndex)`.
        /// @param predNegKey Packed `(predicate, negation)` key from `packPredNeg`.
        /// @param predFn     Predicate evaluated for each matching rule index.
        /// @return True iff at least one matching rule index satisfies `predFn`.
        template <typename Pred>
        bool anyRule(int64_t predNegKey, Pred&& predFn) const {
            for (int32_t node = predHead_.findOr(predNegKey, -1); node >= 0; node = postNext_[node]) {
                if (predFn(postRule_[node])) return true;
            }
            return false;
        }

        /// @brief Rule indices appended with `kPoolLocal` or `kPoolNewLocal`.
        /// @details Preserves append order across incremental `sync` passes until `clear()`.
        /// @return Const reference to the arena-backed local rule index vector.
        const PagedVector<int32_t>& localRules() const { return localRules_; }

        /// @brief Rule indices that are static unit-rule candidates at `MAIN_ID`.
        /// @details Populated by `JoinFiring::syncRuleIndexMeta` via `appendUnitCandidate` so
        ///          `JoinFiring::markUnitRows` avoids scanning non-unit rules when all anchor
        ///          predicates carry the `"Anchor"` prefix.
        /// @return Const reference to the arena-backed candidate rule index vector.
        const PagedVector<int32_t>& unitCandidateRules() const noexcept { return unitCandidateRules_; }

        /// @brief Record one static unit-rule candidate index and mark derived raw state dirty.
        /// @details Called strictly by `JoinFiring::syncRuleIndexMeta` under exclusive block ownership.
        /// @param ri Rule index in `[0, metaCount())`.
        /// @return Nothing.
        void appendUnitCandidate(int32_t ri) {
            unitCandidateRules_.push_back(ri);
            rawDirty_ = true;
        }

        /// @brief Report whether per-`(pred, neg, arity)` rule bitsets are current for @p store.
        /// @details Verifies `bitsetBuilt_`, synchronized metadata, rule count, and
        ///          `store.existingStateChangeEpoch` without mutating state.
        /// @param store Source `JoinRuleStore`.
        /// @return True iff bitsets cover every record and pool flag of @p store.
        bool hasBitsetsFor(const JoinRuleStore& store) const noexcept {
            return bitsetBuilt_ && hasMetaFor(store)
                && bitsetRuleCount_ == store.rules.size()
                && bitsetExistingEpoch_ == store.existingStateChangeEpoch;
        }

        /// @brief Number of distinct `(pred, neg, arity)` rows in the rule bitset table.
        /// @details Returns the size of `bitsetRowKeys_` covering every premise triple seen so far.
        /// @return Row count (`0` when unbuilt).
        int32_t bitsetRowCount() const noexcept { return bitsetRowKeys_.size(); }

        /// @brief Number of active 64-rule words covering `[0, bitsetRuleCount_)`.
        /// @details Computes `(bitsetRuleCount_ + 63) / 64` for iterating active bitset words.
        /// @return `(bitsetRuleCount_ + 63) / 64`.
        int32_t bitsetWordCount() const noexcept { return (bitsetRuleCount_ + 63) / 64; }

        /// @brief Allocated word stride per row of `bitsetWords_`.
        /// @details Grows monotonically in powers of two starting at `64` whenever `neededWords > bitsetWordStride_`.
        /// @return Stride in `uint64_t` words (`>= bitsetWordCount()` when built).
        int32_t bitsetWordStride() const noexcept { return bitsetWordStride_; }

        /// @brief Return the packed `(pred, neg, arity)` key for bitset @p row.
        /// @details Reads the dense row-to-key mapping stored in `bitsetRowKeys_` after asserting bounds.
        /// @param row Dense row index in `[0, bitsetRowCount())` (asserted).
        /// @return Packed key created by `packPredNegArity`.
        int64_t bitsetRowKey(int32_t row) const {
            assert(row >= 0 && row < bitsetRowKeys_.size()
                && "OwnJoinRuleIndex::bitsetRowKey: row out of bounds");
            return bitsetRowKeys_[row];
        }

        /// @brief Look up the dense bitset row for `(pred, neg, arity)`.
        /// @details Returns `-1` when bitsets are unbuilt or inputs are out of range, otherwise probes `bitsetKeyToRow_`.
        /// @param pred  Predicate `NameId` in this index's `NameMap`.
        /// @param neg   Nonzero when negated, zero when positive.
        /// @param arity Atom arity.
        /// @return Dense row index in `[0, bitsetRowCount())`, or `-1` when absent.
        int32_t findBitsetRow(NameId pred, int32_t neg, int32_t arity) const {
            if (!bitsetBuilt_ || pred <= 0 || arity < 0 || arity > ExecutionParameters::MAX_ARITY) {
                return -1;
            }
            return bitsetKeyToRow_.findOr(packPredNegArity(pred, neg, arity), -1);
        }

        /// @brief Read one 64-rule bitset word for dense @p row and @p wordIdx.
        /// @details Reads `bitsetWords_[row * bitsetWordStride_ + wordIdx]` from row-major bitset storage after bounds assertions.
        /// @param row     Dense row index in `[0, bitsetRowCount())` (asserted).
        /// @param wordIdx Word index in `[0, bitsetWordCount())` (asserted).
        /// @return 64-bit mask where bit `b` is set iff rule `(wordIdx << 6) + b` has this premise triple.
        uint64_t bitsetWordAt(int32_t row, int32_t wordIdx) const {
            assert(row >= 0 && row < bitsetRowKeys_.size()
                && "OwnJoinRuleIndex::bitsetWordAt: row out of bounds");
            assert(wordIdx >= 0 && wordIdx < bitsetWordCount()
                && "OwnJoinRuleIndex::bitsetWordAt: word index out of bounds");
            return bitsetWords_[row * bitsetWordStride_ + wordIdx];
        }

        /// @brief Read one 64-rule `kPoolAll` membership word.
        /// @details Reads the precomputed `kPoolAll` pool-membership mask for @p wordIdx from `poolAllWords_`.
        /// @param wordIdx Word index in `[0, bitsetWordCount())` (asserted).
        /// @return 64-bit mask where bit `b` is set iff rule `(wordIdx << 6) + b` is in `kPoolAll`.
        uint64_t poolAllWord(int32_t wordIdx) const {
            assert(wordIdx >= 0 && wordIdx < bitsetWordCount()
                && "OwnJoinRuleIndex::poolAllWord: word index out of bounds");
            return poolAllWords_[wordIdx];
        }

        /// @brief Read one 64-rule `requiresPure` metadata word.
        /// @details Reads the cached `requiresPure` mask for @p wordIdx from `requiresPureWords_`.
        /// @param wordIdx Word index in `[0, bitsetWordCount())` (asserted).
        /// @return 64-bit mask where bit `b` is set iff `metaAt((wordIdx << 6) + b).requiresPure != 0`.
        uint64_t requiresPureWord(int32_t wordIdx) const {
            assert(wordIdx >= 0 && wordIdx < bitsetWordCount()
                && "OwnJoinRuleIndex::requiresPureWord: word index out of bounds");
            return requiresPureWords_[wordIdx];
        }

        /// @brief Build or incrementally update exact per-`(pred, neg, arity)` rule bitsets for @p store.
        /// @details Requires `hasMetaFor(store)` (asserted). Extends row-major bitset storage in place
        ///          while `neededWords <= bitsetWordStride_`, doubles stride and repopulates on growth,
        ///          and refreshes `poolAllWords_` whenever `store.existingStateChangeEpoch` advanced.
        /// @param store Source `JoinRuleStore` whose premises and pool flags are indexed.
        /// @return Nothing.
        /// @invariant Zero heap allocation; call only under exclusive block ownership.
        void syncBitsets(const JoinRuleStore& store) {
            assert(hasMetaFor(store) && "OwnJoinRuleIndex::syncBitsets: metadata must be synced first");
            const int32_t ruleCount = store.rules.size();
            const int32_t neededWords = (ruleCount + 63) / 64;
            if (!bitsetBuilt_ || bitsetRuleCount_ > ruleCount) {
                bitsetKeyToRow_.resetToFresh();
                bitsetRowKeys_.clear();
                bitsetWords_.clear();
                poolAllWords_.clear();
                requiresPureWords_.clear();
                bitsetWordStride_ = 0;
                bitsetRuleCount_ = 0;
            }
            if (ruleCount == 0) {
                bitsetRuleCount_ = 0;
                bitsetExistingEpoch_ = store.existingStateChangeEpoch;
                bitsetBuilt_ = true;
                rawDirty_ = true;
                return;
            }

            const bool growing = (neededWords > bitsetWordStride_);
            for (int32_t ri = bitsetRuleCount_; ri < ruleCount; ++ri) {
                const JoinRuleRecord rec = store.rules[ri];
                for (int32_t p = 0; p < rec.premiseCount; ++p) {
                    const JoinAtom& atom = store.atoms[rec.firstAtom + p];
                    const int64_t key = packPredNegArity(atom.nameId, atom.negation, atom.arity);
                    if (bitsetKeyToRow_.findOr(key, -1) < 0) {
                        const int32_t newRow = bitsetRowKeys_.size();
                        bitsetKeyToRow_.upsert(key, newRow);
                        bitsetRowKeys_.push_back(key);
                        if (!growing) {
                            for (int32_t w = 0; w < bitsetWordStride_; ++w) bitsetWords_.push_back(0);
                        }
                    }
                }
            }

            if (growing) {
                int32_t newStride = bitsetWordStride_ > 0 ? bitsetWordStride_ : 64;
                while (newStride < neededWords) newStride *= 2;
                assert(static_cast<int64_t>(bitsetRowKeys_.size()) * newStride <= INT32_MAX
                    && "OwnJoinRuleIndex::syncBitsets: bitset word table exceeds int32 indexing");
                bitsetWords_.clear();
                const int32_t totalWords = bitsetRowKeys_.size() * newStride;
                for (int32_t i = 0; i < totalWords; ++i) bitsetWords_.push_back(0);
                bitsetWordStride_ = newStride;

                poolAllWords_.clear();
                requiresPureWords_.clear();
                for (int32_t w = 0; w < neededWords; ++w) {
                    poolAllWords_.push_back(0);
                    requiresPureWords_.push_back(0);
                }

                for (int32_t ri = 0; ri < ruleCount; ++ri) {
                    const JoinRuleRecord rec = store.rules[ri];
                    const int32_t wIdx = ri >> 6;
                    const uint64_t bit = uint64_t{ 1 } << (ri & 63);
                    for (int32_t p = 0; p < rec.premiseCount; ++p) {
                        const JoinAtom& atom = store.atoms[rec.firstAtom + p];
                        const int64_t key = packPredNegArity(atom.nameId, atom.negation, atom.arity);
                        const int32_t row = bitsetKeyToRow_.findOr(key, -1);
                        assert(row >= 0 && "OwnJoinRuleIndex::syncBitsets: missing bitset row during rebuild");
                        const int32_t idx = row * newStride + wIdx;
                        bitsetWords_.setAt(idx, bitsetWords_[idx] | bit);
                    }
                    if (store.inPool(rec, JoinRuleStore::kPoolAll)) {
                        poolAllWords_.setAt(wIdx, poolAllWords_[wIdx] | bit);
                    }
                    if (meta_[ri].requiresPure != 0) {
                        requiresPureWords_.setAt(wIdx, requiresPureWords_[wIdx] | bit);
                    }
                }
            } else {
                while (poolAllWords_.size() < neededWords) poolAllWords_.push_back(0);
                while (requiresPureWords_.size() < neededWords) requiresPureWords_.push_back(0);
                if (bitsetExistingEpoch_ != store.existingStateChangeEpoch) {
                    for (int32_t w = 0; w < neededWords; ++w) poolAllWords_.setAt(w, 0);
                    for (int32_t ri = 0; ri < ruleCount; ++ri) {
                        if (store.inPool(store.rules[ri], JoinRuleStore::kPoolAll)) {
                            const int32_t wIdx = ri >> 6;
                            poolAllWords_.setAt(wIdx, poolAllWords_[wIdx] | (uint64_t{ 1 } << (ri & 63)));
                        }
                    }
                }
                for (int32_t ri = bitsetRuleCount_; ri < ruleCount; ++ri) {
                    const JoinRuleRecord rec = store.rules[ri];
                    const int32_t wIdx = ri >> 6;
                    const uint64_t bit = uint64_t{ 1 } << (ri & 63);
                    for (int32_t p = 0; p < rec.premiseCount; ++p) {
                        const JoinAtom& atom = store.atoms[rec.firstAtom + p];
                        const int64_t key = packPredNegArity(atom.nameId, atom.negation, atom.arity);
                        const int32_t row = bitsetKeyToRow_.findOr(key, -1);
                        assert(row >= 0 && "OwnJoinRuleIndex::syncBitsets: missing bitset row during append");
                        const int32_t idx = row * bitsetWordStride_ + wIdx;
                        bitsetWords_.setAt(idx, bitsetWords_[idx] | bit);
                    }
                    if (bitsetExistingEpoch_ == store.existingStateChangeEpoch
                        && store.inPool(rec, JoinRuleStore::kPoolAll)) {
                        poolAllWords_.setAt(wIdx, poolAllWords_[wIdx] | bit);
                    }
                    if (meta_[ri].requiresPure != 0) {
                        requiresPureWords_.setAt(wIdx, requiresPureWords_[wIdx] | bit);
                    }
                }
            }

            bitsetRuleCount_ = ruleCount;
            bitsetExistingEpoch_ = store.existingStateChangeEpoch;
            bitsetBuilt_ = true;
            rawDirty_ = true;
        }

        /// @brief Report whether the structural posting index matches @p store.
        /// @details Checks both record count and `clearEpoch` without mutating state.
        /// @param store Store to compare against.
        /// @return True when `indexedCount_` and `indexedClearEpoch_` match @p store.
        bool isSyncedWith(const JoinRuleStore& store) const noexcept {
            return indexedCount_ == store.rules.size() && indexedClearEpoch_ == store.clearEpoch;
        }

        /// @brief Report whether both structural postings and cached `JoinRuleStaticMeta` match @p store.
        /// @details Used in read-only Phase 2 to verify per-rule cached metadata covers every record of @p store.
        /// @param store Store to compare against.
        /// @return True when postings and `meta_` entries match `store.rules.size()`.
        bool hasMetaFor(const JoinRuleStore& store) const noexcept {
            return isSyncedWith(store) && metaCount_ == store.rules.size();
        }

        /// @brief Number of cached `JoinRuleStaticMeta` entries currently stored.
        /// @details Equals `meta_.size()` and advances monotonically until `clear()`.
        /// @return Non-negative cached metadata entry count.
        int32_t metaCount() const noexcept { return metaCount_; }

        /// @brief Read cached static metadata for rule record @p ri.
        /// @details Asserts bounds against `metaCount_`; read-only safe in Phase 2.
        /// @param ri Rule record index in `[0, metaCount())`.
        /// @return Const reference to the cached `JoinRuleStaticMeta`.
        const JoinRuleStaticMeta& metaAt(int32_t ri) const {
            assert(ri >= 0 && ri < metaCount_ && "OwnJoinRuleIndex::metaAt: index out of range");
            return meta_[ri];
        }

        /// @brief Last synchronized `GatedOrCopyRegistry::count()`.
        /// @details Used to detect newly registered gated OR copies both at sync seams and in read-only Phase 2.
        /// @return Cached registry count, or -1 before first metadata sync.
        int32_t indexedGatedCount() const noexcept { return indexedGatedCount_; }

        /// @brief Last synchronized `BracketLemmaRegistry::count()`.
        /// @details Used to detect newly registered bracket lemmas both at sync seams and in read-only Phase 2.
        /// @return Cached registry count, or -1 before first metadata sync.
        int32_t indexedBracketCount() const noexcept { return indexedBracketCount_; }

        /// @brief Append one cached `JoinRuleStaticMeta` record and mark derived raw state dirty.
        /// @details Called strictly by `JoinFiring::syncRuleIndexMeta` under exclusive block ownership.
        /// @param meta Metadata entry matching `store.rules[metaCount_]`.
        /// @return Nothing.
        void appendMeta(const JoinRuleStaticMeta& meta) {
            meta_.push_back(meta);
            ++metaCount_;
            rawDirty_ = true;
        }

        /// @brief Update cached `JoinRuleStaticMeta` at @p ri and mark derived raw state dirty.
        /// @details Refreshes registry classification entries after new global registry additions.
        /// @param ri   Rule record index in `[0, metaCount())`.
        /// @param meta Replacement metadata entry.
        /// @return Nothing.
        void setMetaAt(int32_t ri, const JoinRuleStaticMeta& meta) {
            assert(ri >= 0 && ri < metaCount_ && "OwnJoinRuleIndex::setMetaAt: index out of range");
            meta_.setAt(ri, meta);
            rawDirty_ = true;
        }

        /// @brief Record metadata watermark and observed global registry counts after sync.
        /// @details Asserts `@p count == meta_.size()`.
        /// @param count        Total metadata entries matching `store.rules.size()`.
        /// @param gatedCount   Observed `GatedOrCopyRegistry::count()`.
        /// @param bracketCount Observed `BracketLemmaRegistry::count()`.
        /// @return Nothing.
        void setMetaCounts(int32_t count, int32_t gatedCount, int32_t bracketCount) noexcept {
            assert(count == meta_.size() && "OwnJoinRuleIndex::setMetaCounts: count mismatch");
            metaCount_ = count;
            indexedGatedCount_ = gatedCount;
            indexedBracketCount_ = bracketCount;
        }

        /// @brief Mark derived raw-image state dirty after external updates.
        /// @details Ensures raw eviction does not skip writing updated derived pages.
        /// @return Nothing.
        void markRawDirty() noexcept { rawDirty_ = true; }

        /// @brief Free every derived page and reset the watermark.
        /// @details Marks `rawDirty_` if non-empty pages are released so raw deload skips no image.
        /// @return Nothing.
        void clear() {
            const bool hadState = indexedCount_ > 0 || indexedClearEpoch_ != 0
                || predHead_.count() > 0 || postRule_.size() > 0
                || postNext_.size() > 0 || localRules_.size() > 0
                || predBloom_.size() > 0 || metaCount_ > 0 || meta_.size() > 0
                || unitCandidateRules_.size() > 0
                || bitsetKeyToRow_.count() > 0 || bitsetRowKeys_.size() > 0
                || bitsetWords_.size() > 0 || poolAllWords_.size() > 0
                || requiresPureWords_.size() > 0 || bitsetBuilt_;
            if (hadState) rawDirty_ = true;
            predHead_.resetToFresh();
            postRule_.clear();
            postNext_.clear();
            localRules_.clear();
            predBloom_.clear();
            meta_.clear();
            unitCandidateRules_.clear();
            bitsetKeyToRow_.resetToFresh();
            bitsetRowKeys_.clear();
            bitsetWords_.clear();
            poolAllWords_.clear();
            requiresPureWords_.clear();
            indexedCount_ = 0;
            indexedClearEpoch_ = 0;
            metaCount_ = 0;
            indexedGatedCount_ = -1;
            indexedBracketCount_ = -1;
            bitsetWordStride_ = 0;
            bitsetRuleCount_ = 0;
            bitsetExistingEpoch_ = 0;
            bitsetBuilt_ = false;
            dirty_ = DirtyState::Clean;
        }

        /// @brief Report whether derived pages changed since the last raw arena snapshot.
        /// @details Read by `Memory::dumpStaticContainersRaw` to gate skip-clean raw eviction.
        /// @return True iff `sync`, `appendMeta`, `setMetaAt`, `appendUnitCandidate`, `syncBitsets`, `markRawDirty`, or a non-empty `clear` mutated pages since `markRawClean`.
        bool hasRawChanges() const noexcept { return rawDirty_; }

        /// @brief Acknowledge the derived pages after a raw arena snapshot is written.
        /// @details Leaves logical index contents and watermarks intact.
        /// @return Nothing.
        void markRawClean() noexcept { rawDirty_ = false; }

        /// @brief Retained derived bytes for the memory census.
        /// @details Sums arena-backed page bytes across all twelve derived containers.
        /// @return Total retained derived bytes.
        int64_t liveBytes() const {
            return peak_snapshot::measure("predHead_", predHead_, [&] { return predHead_.liveBytes(); })
                + peak_snapshot::measure("postRule_", postRule_, [&] { return postRule_.liveBytes(); })
                + peak_snapshot::measure("postNext_", postNext_, [&] { return postNext_.liveBytes(); })
                + peak_snapshot::measure("localRules_", localRules_, [&] { return localRules_.liveBytes(); })
                + peak_snapshot::measure("predBloom_", predBloom_, [&] { return predBloom_.liveBytes(); })
                + peak_snapshot::measure("meta_", meta_, [&] { return meta_.liveBytes(); })
                + peak_snapshot::measure("unitCandidateRules_", unitCandidateRules_,
                    [&] { return unitCandidateRules_.liveBytes(); })
                + peak_snapshot::measure("bitsetKeyToRow_", bitsetKeyToRow_,
                    [&] { return bitsetKeyToRow_.liveBytes(); })
                + peak_snapshot::measure("bitsetRowKeys_", bitsetRowKeys_,
                    [&] { return bitsetRowKeys_.liveBytes(); })
                + peak_snapshot::measure("bitsetWords_", bitsetWords_,
                    [&] { return bitsetWords_.liveBytes(); })
                + peak_snapshot::measure("poolAllWords_", poolAllWords_,
                    [&] { return poolAllWords_.liveBytes(); })
                + peak_snapshot::measure("requiresPureWords_", requiresPureWords_,
                    [&] { return requiresPureWords_.liveBytes(); });
        }

    private:
        DirtyState dirty_ = DirtyState::Clean;
        TypedColdMap<int64_t, int32_t> predHead_;
        PagedVector<int32_t> postRule_;
        PagedVector<int32_t> postNext_;
        PagedVector<int32_t> localRules_;
        PagedVector<uint64_t> predBloom_;
        PagedVector<JoinRuleStaticMeta> meta_;
        PagedVector<int32_t> unitCandidateRules_;
        TypedColdMap<int64_t, int32_t> bitsetKeyToRow_;
        PagedVector<int64_t> bitsetRowKeys_;
        PagedVector<uint64_t> bitsetWords_;
        PagedVector<uint64_t> poolAllWords_;
        PagedVector<uint64_t> requiresPureWords_;
        int32_t indexedCount_ = 0;
        uint64_t indexedClearEpoch_ = 0;
        int32_t metaCount_ = 0;
        int32_t indexedGatedCount_ = -1;
        int32_t indexedBracketCount_ = -1;
        int32_t bitsetWordStride_ = 0;
        int32_t bitsetRuleCount_ = 0;
        uint64_t bitsetExistingEpoch_ = 0;
        bool bitsetBuilt_ = false;
        bool rawDirty_ = false;
    };

} // namespace gl
